// Command stream translation: compute dispatch, copies, queries, memory waits, piece splitting, and dispatch loop.

#include "xbox/d3d12/command_execute_internal.hpp"
#include "xbox/d3d12/texture_layout.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

namespace ame::xbox::d3d12
{
    void Translation::mark(const Cmd& c)
    {
        if (!mark_queue || marks.size() >= 0xFFFF)
        {
            return;
        }
        GpuMark m{c.op, static_cast<uint32_t>(programs.size()), std::exchange(mark_args, {})};
        m.piece_index = piece_index;
        m.open_queries = open_queries;
        if (c.op == Cmd::Kind::execute_indirect)
        {
            m.indirect_args = c.b;
            m.indirect_count = c.size;
            m.indirect_stride = reinterpret_cast<const CommandSignatureObj*>(c.a)->byte_stride;
            m.args = {c.count, 0, 0};
            m.indirect_snapshot = std::exchange(mark_snapshot, 0u);
        }
        marks.push_back(m);
        vk.writeMarker(cb, *mark_queue, (mark_tag << 16) | static_cast<uint32_t>(marks.size()));
    }

    void Translation::maybeSplit()
    {
        if (!split_queue || split_draws == 0)
        {
            return;
        }
        if (++draws_since_split < split_draws)
        {
            return;
        }
        if (open_queries != 0)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "command list splitting deferred while %u query/queries are open", open_queries);
            return;
        }
        cut();
    }

    uint64_t Translation::submitPiece(VkQueueState& q)
    {
        // Make GPU writes visible to CPU reads of the guest pages once the fence/progress value is reached.
        fullBarrier(VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT);
        vkEndCommandBuffer(cb);
        const VkCommandBuffer piece = cb;
        cb = VK_NULL_HANDLE;
        VkBackend& backend = vk;
        auto piece_arenas = std::exchange(arenas, {});
        arena = nullptr;
        data_arena = nullptr;
        bound_res_pool = 0;
        bound_smp_pool = 0;
        auto piece_completions = std::exchange(completions, {});
        auto piece_spills =
            std::make_shared<std::vector<std::unique_ptr<Device::SpillChunk>>>(std::exchange(spill_chunks, {}));
        auto piece_writes = std::exchange(segment_writes, {});
        auto keep = batch_keepalive;
        Device* dev_ptr = &dev;
        const uint64_t vq_pt = vq_submitted ? (vq_submitted->fetch_add(1, std::memory_order_relaxed) + 1) : 0;
        const std::pair<VkSemaphore, uint64_t> sig{vq_timeline, vq_pt};
        const std::span<const std::pair<VkSemaphore, uint64_t>> sigs =
            vq_timeline != VK_NULL_HANDLE ? std::span(&sig, 1)
                                          : std::span<const std::pair<VkSemaphore, uint64_t>>{};
        const uint64_t value =
            backend.submit(q, std::span(&piece, 1), waits, sigs,
                           [&backend, &q, piece, piece_arenas = std::move(piece_arenas), piece_spills, dev_ptr,
                            keep = std::move(keep)] {
                               backend.freeCommands(q, piece);
                               for (auto* a : piece_arenas)
                               {
                                   backend.releaseArena(a);
                               }
                               if (!piece_spills->empty())
                               {
                                   dev_ptr->releaseSpillChunks(std::move(*piece_spills));
                               }
                           });
        waits.clear();
        publishCrumb(q, mark_tag, value, programs, published_programs, marks, published_marks, !published);
        published = true;
        published_programs = programs.size();
        published_marks = marks.size();
        if (!piece_completions.empty())
        {
            enqueueCompletions(backend, q, value, std::move(piece_completions));
        }
        if (!piece_writes.empty() && vq_timeline != VK_NULL_HANDLE)
        {
            promoteWritesToSubmitted(backend, piece_writes, vq_timeline, vq_pt);
        }
        return value;
    }

    bool Translation::cut()
    {
        VkCommandBuffer next = vk.beginCommands(*split_queue);
        if (next == VK_NULL_HANDLE)
        {
            return false;
        }
        draws_since_split = 0;
        piece_work = 0;
        ++piece_index;
        submitPiece(*split_queue);
        // submit() subtracted only `piece` from recording, so `next` stayed counted throughout.
        cb = next;
        // As at the start of a list: the work after a memory wait reads what other queues wrote.
        recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        return true;
    }

    // Wait32/64BitValueX: evaluate guard rules 1-5 (pass, chain onto a known producer VQ's timeline semaphore,
    // or pause translation and park only this D3D12 VQ on its executor thread).
    void Translation::waitValue(const Cmd& c)
    {
        if (open_queries != 0)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "memory wait on 0x%llX inside a query ignored", static_cast<unsigned long long>(c.a));
            return;
        }
        const MemoryWait w{.va = c.a, .bytes = c.count, .func = c.index, .reference = c.b, .mask = c.size};
        const WaitResolution res = resolveMemoryWait(vk, vq_id, *split_queue, w);
        if (res.action == WaitResolution::Action::pass)
        {
            fullBarrier();
            return;
        }
        if (res.action == WaitResolution::Action::gpu_wait)
        {
            if (res.wait_semaphore == vq_timeline || res.wait_semaphore == split_queue->progress)
            {
                fullBarrier();
                return;
            }
            if (piece_work != 0 && !cut())
            {
                return;
            }
            waits.emplace_back(res.wait_semaphore, res.wait_value);
            return;
        }
        paused_wait = std::pair<MemoryWait, uint64_t>{w, res.own_entry_id};
    }

    void Translation::fullBarrier(VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
    {
        endRendering();
        recordMemoryBarrier(cb, dst_stage, dst_access);
        attachments_written = false;
        copies_written = false;
    }

    void Translation::orderCopies()
    {
        if (std::exchange(copies_written, true))
        {
            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                                VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        }
    }

    // Highest FSSM user-data dword index referenced by a compute program's root layout. Dwords >= 16 live in
    // a GPU spill table passed in s[0:1] (xgs12_pc_xs.dll CComputeCommandList::CommitParameterSpill).
    uint32_t Translation::maxUserDataDword(const shader::NativeProgram& program) noexcept
    {
        uint32_t max_dw = 0;
        for (const auto& rl : program.root_layout)
        {
            if (rl.user_sgprs != 0)
            {
                max_dw = std::max(max_dw, rl.first_user_data_dword + rl.user_sgprs);
            }
        }
        return max_dw;
    }

    void Translation::dispatch(const ExecState& st, const Cmd& c)
    {
        PipelineStateObj* pso = st.pso;
        if (!pso || pso->shader == VK_NULL_HANDLE)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "Dispatch skipped: pipeline %p has no translated shader", static_cast<void*>(pso));
            return;
        }
        if (c.op == Cmd::Kind::dispatch && (c.xyz[0] == 0u || c.xyz[1] == 0u || c.xyz[2] == 0u))
        {
            return;
        }
        endRendering();
        const uint32_t max_dword = maxUserDataDword(pso->program);
        const bool has_spill = max_dword > kUserDataDwords;
        std::vector<uint32_t> full_user(std::max(max_dword, kUserDataDwords), 0u);
        userData(st, st.compute, pso->program, full_user.data(), static_cast<uint32_t>(full_user.size()));
        std::lock_guard il(dev.images->mutex());
        const bool any_bindless = pso->has_bindless_resources || pso->has_bindless_samplers;
        if (any_bindless && !prepareBindless(st, pso->has_bindless_resources, pso->has_bindless_samplers,
                                             pso->has_bindless_storage_images))
        {
            return;
        }
        uint64_t spill_va = 0;
        uint32_t spill_bytes = 0;
        if (has_spill)
        {
            spill_bytes = static_cast<uint32_t>((max_dword - kUserDataDwords) * sizeof(uint32_t));
            // Allocate from this submission's exclusive spill chunks AFTER prepareBindless() (which may cut())
            // and BEFORE writeSet() so writeAddressTable() imports any new chunk; retired only once the GPU
            // completes this submission (P9).
            if (const auto [spill_ptr, va] = allocateSpill(spill_bytes); spill_ptr != nullptr)
            {
                spill_va = va;
                std::memcpy(spill_ptr, full_user.data() + kUserDataDwords, spill_bytes);
                full_user[0] = static_cast<uint32_t>(spill_va);
                full_user[1] = static_cast<uint32_t>(spill_va >> 32);
            }
        }
        VkDeviceSize offset = 0;
        if (!writeSet(st, st.compute, pso->program, pso->plan, pso->set_layout_size, pso->set_layout_size,
                      pso->binding_offsets, pso->binding_counts, offset))
        {
            return;
        }
        flushPending();
        if (spill_va != 0)
        {
            if (auto r = vk.resolve(spill_va, spill_bytes))
            {
                vkCmdUpdateBuffer(cb, r->buffer, r->offset, spill_bytes, full_user.data() + kUserDataDwords);
                recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
            }
        }
        if (any_bindless)
        {
            const std::array<uint32_t, kComputeSets> buf_indices{
                0u, pso->has_bindless_resources ? res_pool_buf_index : 0u,
                pso->has_bindless_samplers ? smp_pool_buf_index : 0u};
            const std::array<VkDeviceSize, kComputeSets> buf_offsets{offset, 0u, 0u};
            vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pso->pipeline_layout, 0,
                                                  kComputeSets, buf_indices.data(), buf_offsets.data());
        }
        else
        {
            const uint32_t buffer_index = 0;
            vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pso->pipeline_layout, 0, 1,
                                                  &buffer_index, &offset);
        }

        std::array<uint32_t, kComputePushDwords> push_data{};
        std::copy_n(full_user.data(), kUserDataDwords, push_data.data());
        uint32_t gx = 0;
        uint32_t gy = 0;
        uint32_t gz = 0;
        if (c.op == Cmd::Kind::dispatch && (c.index & kDispatchFlagUseThreadDimensions) != 0u)
        {
            const uint32_t lx = std::max<uint32_t>(1u, pso->program.threadgroup_size[0]);
            const uint32_t ly = std::max<uint32_t>(1u, pso->program.threadgroup_size[1]);
            const uint32_t lz = std::max<uint32_t>(1u, pso->program.threadgroup_size[2]);
            gx = 1u + (c.xyz[0] - 1u) / lx;
            gy = 1u + (c.xyz[1] - 1u) / ly;
            gz = 1u + (c.xyz[2] - 1u) / lz;
            push_data[shader::kComputeDispatchLimitOffsetDwords + 0u] = c.xyz[0];
            push_data[shader::kComputeDispatchLimitOffsetDwords + 1u] = c.xyz[1];
            push_data[shader::kComputeDispatchLimitOffsetDwords + 2u] = c.xyz[2];
        }
        else
        {
            gx = c.xyz[0];
            gy = c.xyz[1];
            gz = c.xyz[2];
            push_data[shader::kComputeDispatchLimitOffsetDwords + 0u] = 0xFFFFFFFFu;
            push_data[shader::kComputeDispatchLimitOffsetDwords + 1u] = 0xFFFFFFFFu;
            push_data[shader::kComputeDispatchLimitOffsetDwords + 2u] = 0xFFFFFFFFu;
        }

        vkCmdPushConstants(cb, pso->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           kComputePushDwords * sizeof(uint32_t), push_data.data());
        const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
        vk.vkCmdBindShadersEXT(cb, 1, &stage, &pso->shader);
        if (c.op == Cmd::Kind::execute_indirect)
        {
            if (auto args = vk.resolve(c.b, sizeof(DispatchArguments)))
            {
                vkCmdDispatchIndirect(cb, args->buffer, args->offset);
            }
            return;
        }
        mark_args = {gx, gy, gz};
        vkCmdDispatch(cb, gx, gy, gz);
    }

    void Translation::writeValue(const Cmd& c)
    {
        auto dst = vk.resolve(c.a, c.count);
        fullBarrier(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const bool timestamp = (c.index & (kWriteValueGpuTimestamp | kWriteValueSystemTimestamp)) != 0;
        uint64_t entry_id = 0;
        if (!timestamp)
        {
            if (batch_write_ids && !batch_write_ids->empty())
            {
                entry_id = batch_write_ids->front();
                batch_write_ids->pop_front();
            }
            else
            {
                entry_id = noteSnapshottedWrite(vq_id, c.a, c.b, c.count);
            }
            noteTranslatedWrite(entry_id, c.a, dst.has_value());
            segment_writes.emplace_back(entry_id, c.a);
        }
        uint32_t q = 0;
        VkQueryPool pool = timestamp ? timestampPool(dev, q) : VK_NULL_HANDLE;
        if (pool != VK_NULL_HANDLE)
        {
            vkCmdResetQueryPool(cb, pool, q, 1);
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, q);
        }
        if (!dst)
        {
            // Memory the GPU cannot import (e.g. ordinary title heap without host-pointer import): the CPU
            // stores the value once the submission has completed, which is when the GPU write would land.
            VkDevice device = vk.device();
            const uint64_t va = c.a;
            const uint32_t bytes = c.count;
            const uint64_t value = c.b;
            completions.emplace_back([device, pool, q, va, bytes, value, entry_id] {
                uint64_t v = value;
                if (pool != VK_NULL_HANDLE)
                {
                    vkGetQueryPoolResults(device, pool, q, 1, sizeof(v), &v, sizeof(v), VK_QUERY_RESULT_64_BIT);
                }
                std::memcpy(reinterpret_cast<void*>(va), &v, bytes);
                if (entry_id != 0)
                {
                    noteCpuWriteLanded(entry_id, va);
                }
                else
                {
                    notifyMemoryWaiters();
                }
            });
            return;
        }
        if (pool != VK_NULL_HANDLE)
        {
            vkCmdCopyQueryPoolResults(cb, pool, q, 1, dst->buffer, dst->offset, c.count,
                                      (c.count == 8 ? VK_QUERY_RESULT_64_BIT : 0) | VK_QUERY_RESULT_WAIT_BIT);
        }
        else if (c.count == 4)
        {
            vkCmdFillBuffer(cb, dst->buffer, dst->offset, 4, static_cast<uint32_t>(c.b));
        }
        else
        {
            vkCmdUpdateBuffer(cb, dst->buffer, dst->offset, 8, &c.b);
        }
        recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_HOST_BIT,
                            VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT);
    }

    void Translation::query(const Cmd& c)
    {
        auto* heap = reinterpret_cast<QueryHeapObj*>(c.a);
        endRendering();
        if (!heap || heap->pool == VK_NULL_HANDLE || c.index >= heap->desc.count)
        {
            return;
        }
        if (c.count == kQueryTypeTimestamp)
        {
            if (c.op == Cmd::Kind::end_query)
            {
                vkCmdResetQueryPool(cb, heap->pool, c.index, 1);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, heap->pool, c.index);
                if (c.index < heap->written.size())
                {
                    heap->written[c.index] = 1u;
                }
            }
            return;
        }
        if (c.op == Cmd::Kind::begin_query)
        {
            vkCmdResetQueryPool(cb, heap->pool, c.index, 1);
            vkCmdBeginQuery(cb, heap->pool, c.index, c.count == kQueryTypeOcclusion ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
            ++open_queries;
        }
        else
        {
            vkCmdEndQuery(cb, heap->pool, c.index);
            if (c.index < heap->written.size())
            {
                heap->written[c.index] = 1u;
            }
            open_queries -= open_queries != 0 ? 1 : 0;
        }
    }

    void Translation::resolveQuery(const Cmd& c)
    {
        auto* heap = reinterpret_cast<QueryHeapObj*>(c.a);
        const uint32_t type = c.xyz[0];
        const uint64_t stride = type == kQueryTypePipelineStatistics ? 11 * 8 : 8;

        if (!heap || heap->pool == VK_NULL_HANDLE || c.index > heap->desc.count ||
            c.count > heap->desc.count - c.index)
        {
            return;
        }

        auto dst = vk.resolve(c.b, stride * c.count);
        if (!dst)
        {
            return;
        }

        fullBarrier(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        // Only copy slots that have had EndQuery recorded: vkCmdCopyQueryPoolResults with WAIT_BIT hangs
        // forever on an unwritten query slot, whereas xgs12_pc_xs.dll ResolveQueryData never waits (C7).
        uint32_t i = 0;
        while (i < c.count)
        {
            while (i < c.count && (c.index + i >= heap->written.size() || heap->written[c.index + i] == 0u))
            {
                ++i;
            }
            const uint32_t run_start = i;
            while (i < c.count && c.index + i < heap->written.size() && heap->written[c.index + i] != 0u)
            {
                ++i;
            }
            if (i > run_start)
            {
                vkCmdCopyQueryPoolResults(cb, heap->pool, c.index + run_start, i - run_start, dst->buffer,
                                          dst->offset + uint64_t(run_start) * stride, stride,
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            }
        }
        if (type == kQueryTypeBinaryOcclusion)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "binary occlusion queries resolve to sample counts (%s)", "non-zero = visible");
        }
    }

    void Translation::copy(const Cmd& c)
    {
        auto dst = vk.resolve(c.a, c.size);
        auto src = vk.resolve(c.b, c.size);
        if (!dst || !src)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "copy of 0x%llX bytes skipped: range not GPU-visible",
                    static_cast<unsigned long long>(c.size));
            return;
        }
        endRendering();
        orderCopies();
        VkBufferCopy region{src->offset, dst->offset, c.size};
        vkCmdCopyBuffer(cb, src->buffer, dst->buffer, 1, &region);
    }

    // CopyTextureRegion between a texture's shadow image and buffer memory (placed footprints, linear rows)
    // or another texture.
    void Translation::copyTexture(const TextureCopyPayload& p)
    {
        // xgs12_pc_xs.dll C9: an empty source box is a no-op.
        if (p.has_box && (p.src_box.right <= p.src_box.left || p.src_box.bottom <= p.src_box.top ||
                          p.src_box.back <= p.src_box.front))
        {
            return;
        }
        endRendering();
        std::lock_guard il(dev.images->mutex());
        struct Endpoint
        {
            VkGuestImage* image{nullptr};
            uint32_t mip{0};
            uint32_t layer{0};
            VkImageAspectFlags aspect{VK_IMAGE_ASPECT_COLOR_BIT};
            std::optional<VkGpuRange> buffer{};
            SubresourceFootprint footprint{};
        };
        auto open = [&](const TextureCopyPayload::Side& s, bool source) {
            Endpoint e{};
            if (s.location.type == kTextureCopyPlacedFootprint)
            {
                e.footprint = s.location.placed_footprint.footprint;
                // C9: placed-footprint size is format-aware (block rows for BC) and row_pitch must be 256-aligned.
                constexpr uint32_t kTextureDataPitchAlignment = 256u;
                if (e.footprint.row_pitch == 0 || (e.footprint.row_pitch % kTextureDataPitchAlignment) != 0)
                {
                    return e;
                }
                const bool bc = (dxgiFormat(e.footprint.format).flags & kFormatBlockCompressed) != 0;
                const uint32_t rows =
                    bc ? (std::max(1u, e.footprint.height) + 3u) / 4u : std::max(1u, e.footprint.height);
                const uint64_t bytes = uint64_t(e.footprint.row_pitch) * rows * std::max(1u, e.footprint.depth);
                e.buffer = vk.resolve(s.va + s.location.placed_footprint.offset, bytes);
                return e;
            }
            if (s.resource.dimension == kResourceDimensionBuffer)
            {
                return e;
            }
            VkImageDesc want{};
            if (s.resource.dimension != 0 && s.resource.dimension != kResourceDimensionBuffer && s.resource.width != 0)
            {
                want = dev.imageDescFromResource(s.va, s.resource, nullptr, false);
            }
            else
            {
                want = dev.imageDescAt(s.va, nullptr);
            }
            e.image = dev.images->acquire(want, source ? ImageRole::sampled : ImageRole::storage);
            if (e.image)
            {
                const uint32_t mips = std::max<uint32_t>(1, s.resource.mip_levels);
                const uint32_t layers = s.resource.dimension == kResourceDimensionTexture3D
                                            ? 1u
                                            : std::max<uint32_t>(1, s.resource.depth_or_array_size);
                const uint32_t plane_stride = mips * layers;
                const uint32_t plane = s.location.subresource_index / plane_stride;
                const uint32_t in_plane = s.location.subresource_index % plane_stride;
                e.mip = in_plane % mips;
                e.layer = in_plane / mips;
                const bool has_stencil = (e.image->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
                const uint32_t max_planes = has_stencil ? 2u : 1u;
                if (plane >= max_planes || e.mip >= e.image->desc.mips || e.layer >= e.image->desc.layers)
                {
                    e.image = nullptr;
                    return e;
                }
                e.aspect = plane == 1u ? VK_IMAGE_ASPECT_STENCIL_BIT
                                       : (e.image->aspects & ~VkImageAspectFlags(VK_IMAGE_ASPECT_STENCIL_BIT));
                if (dev.images->needsPrepare(*e.image, source))
                {
                    // As in flushPending: earlier work may still use the image or write its guest memory.
                    recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
                    dev.images->prepare(cb, *e.image, source, &completions);
                }
            }
            return e;
        };
        const Endpoint src = open(p.src, true);
        const Endpoint dst = open(p.dst, false);

        recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        copies_written = true;

        auto extent_of = [](const Endpoint& e) {
            if (e.image)
            {
                return VkExtent3D{std::max(1u, e.image->desc.width >> e.mip),
                                  std::max(1u, e.image->desc.height >> e.mip),
                                  std::max(1u, e.image->desc.depth >> e.mip)};
            }
            return VkExtent3D{e.footprint.width, e.footprint.height, std::max(1u, e.footprint.depth)};
        };

        const VkExtent3D src_max = extent_of(src);
        const VkExtent3D dst_max = extent_of(dst);
        VkExtent3D extent = src_max;
        VkOffset3D src_offset{0, 0, 0};

        if (p.has_box)
        {
            if (p.src_box.right <= p.src_box.left || p.src_box.bottom <= p.src_box.top ||
                p.src_box.back < p.src_box.front)
            {
                return;
            }
            src_offset = {static_cast<int32_t>(p.src_box.left), static_cast<int32_t>(p.src_box.top),
                          static_cast<int32_t>(p.src_box.front)};
            extent = {p.src_box.right - p.src_box.left, p.src_box.bottom - p.src_box.top,
                      std::max(1u, p.src_box.back - p.src_box.front)};
        }

        const VkOffset3D dst_offset{static_cast<int32_t>(p.dst_xyz[0]), static_cast<int32_t>(p.dst_xyz[1]),
                                    static_cast<int32_t>(p.dst_xyz[2])};

        const bool src_oob = src_offset.x < 0 || src_offset.y < 0 || src_offset.z < 0 ||
                             static_cast<uint32_t>(src_offset.x) >= src_max.width ||
                             static_cast<uint32_t>(src_offset.y) >= src_max.height ||
                             static_cast<uint32_t>(src_offset.z) >= src_max.depth;
        const bool dst_oob = dst_offset.x < 0 || dst_offset.y < 0 || dst_offset.z < 0 ||
                             static_cast<uint32_t>(dst_offset.x) >= dst_max.width ||
                             static_cast<uint32_t>(dst_offset.y) >= dst_max.height ||
                             static_cast<uint32_t>(dst_offset.z) >= dst_max.depth;
        if (src_oob || dst_oob)
        {
            return;
        }

        extent.width = std::min({extent.width, src_max.width - static_cast<uint32_t>(src_offset.x),
                                 dst_max.width - static_cast<uint32_t>(dst_offset.x)});
        extent.height = std::min({extent.height, src_max.height - static_cast<uint32_t>(src_offset.y),
                                  dst_max.height - static_cast<uint32_t>(dst_offset.y)});
        extent.depth = std::min({extent.depth, src_max.depth - static_cast<uint32_t>(src_offset.z),
                                 dst_max.depth - static_cast<uint32_t>(dst_offset.z)});
        if (extent.width == 0 || extent.height == 0 || extent.depth == 0)
        {
            return;
        }
        auto row_length = [](const Endpoint& e) {
            const uint32_t bpp = dxgiFormat(e.footprint.format).bytes;
            const bool bc = (dxgiFormat(e.footprint.format).flags & kFormatBlockCompressed) != 0;
            return bpp ? e.footprint.row_pitch / bpp * (bc ? 4u : 1u) : 0u;
        };
        if (src.image && dst.image)
        {
            VkImageCopy region{};
            region.srcSubresource = {src.aspect, src.mip, src.layer, 1};
            region.dstSubresource = {dst.aspect, dst.mip, dst.layer, 1};
            region.srcOffset = src_offset;
            region.dstOffset = dst_offset;
            region.extent = extent;
            vkCmdCopyImage(cb, src.image->image, VK_IMAGE_LAYOUT_GENERAL, dst.image->image, VK_IMAGE_LAYOUT_GENERAL, 1,
                           &region);
            dst.image->loaded = dst.image->gpu_written = true;
            touched.push_back(dst.image);
        }
        else if (src.image && dst.buffer)
        {
            VkBufferImageCopy region{};
            region.bufferOffset = dst.buffer->offset;
            region.bufferRowLength = row_length(dst);
            region.imageSubresource = {src.aspect, src.mip, src.layer, 1};
            region.imageOffset = src_offset;
            region.imageExtent = extent;
            vkCmdCopyImageToBuffer(cb, src.image->image, VK_IMAGE_LAYOUT_GENERAL, dst.buffer->buffer, 1, &region);
        }
        else if (src.buffer && dst.image)
        {
            if (trace_draws)
            {
                AME_LOG_INFO("d3d12_xs",
                             "frame dump: copy buffer 0x%llX -> image %011llx %ux%u mip %u at (%d,%d) %ux%u (%s)",
                             static_cast<unsigned long long>(p.src.va),
                             static_cast<unsigned long long>(dst.image->desc.va), dst.image->desc.width,
                             dst.image->desc.height, dst.mip, dst_offset.x, dst_offset.y, extent.width, extent.height,
                             dst.image->gpu_written ? "GPU-written"
                             : dst.image->loaded    ? "uploaded"
                                                    : "not loaded");
            }
            VkBufferImageCopy region{};
            VkDeviceSize box_offset = 0;
            if (p.has_box)
            {
                // Account for non-zero source box origin in buffer-to-image copies (P8).
                const DxgiFormatInfo& fi = dxgiFormat(src.footprint.format);
                const bool bc = (fi.flags & kFormatBlockCompressed) != 0;
                const uint32_t bw = bc ? 4u : 1u;
                const uint32_t bpp = fi.bytes;
                const uint32_t rows_per_slice =
                    bc ? (std::max(1u, src.footprint.height) + 3u) / 4u : std::max(1u, src.footprint.height);
                const uint64_t slice_bytes = uint64_t(src.footprint.row_pitch) * rows_per_slice;
                box_offset = uint64_t(src_offset.z) * slice_bytes +
                             uint64_t(src_offset.y / bw) * src.footprint.row_pitch +
                             uint64_t(src_offset.x / bw) * bpp;
            }
            region.bufferOffset = src.buffer->offset + box_offset;
            region.bufferRowLength = row_length(src);
            region.imageSubresource = {dst.aspect, dst.mip, dst.layer, 1};
            region.imageOffset = dst_offset;
            region.imageExtent = extent;
            vkCmdCopyBufferToImage(cb, src.buffer->buffer, dst.image->image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
            dst.image->loaded = dst.image->gpu_written = true;
            touched.push_back(dst.image);
        }
        else
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "CopyTextureRegion between these locations is not supported (%s)",
                    "buffer to buffer or unresolved memory");
        }
    }

    size_t Translation::runStream(const CommandListStream& stream, bool minimal_state, bool is_start, ExecState& st,
                                  size_t start_cmd)
    {
        if (start_cmd == 0 && is_start && !minimal_state)
        {
            st = {};
        }
        for (size_t ci = start_cmd; ci < stream.commands.size(); ++ci)
        {
            const Cmd& c = stream.commands[ci];
            runOne(c, stream, st);
            if (paused_wait)
            {
                endRendering();
                return ci + 1;
            }
            // Proposal §3 Rule 3: cut after BottomOfPipe writes to non-monotonically watched addresses so
            // segment completion matches the intermediate value landing.
            if (c.op == Cmd::Kind::write_value && open_queries == 0 && ci + 1 < stream.commands.size() &&
                isWatchedNonMonotonic(c.a))
            {
                cut();
            }
        }
        endRendering();
        return stream.commands.size();
    }

    void Translation::runOne(const Cmd& c, const CommandListStream& list, ExecState& st)
    {
        switch (c.op)
        {
        case Cmd::Kind::set_pipeline: {
            auto* pso = reinterpret_cast<PipelineStateObj*>(c.a);
            (pso && pso->graphics ? st.gfx_pso : st.pso) = pso;
            break;
        }
        case Cmd::Kind::clear_state:
            // xgs12_pc_xs.dll D3d12GraphicsCommandList_ClearState (0x180088440): resets render targets,
            // default graphics state and PSO, but preserves root signatures, root tables and heaps (C12).
            st.gfx = {};
            st.pso = nullptr;
            st.gfx_pso = nullptr;
            break;
        case Cmd::Kind::set_root_signature: {
            // xgs12_pc_xs.dll: NULL root signature is an error (does not wipe graphics state, C12), and
            // re-setting the same root signature keeps existing root arguments intact (C8).
            if (c.a == 0)
            {
                break;
            }
            RootState& r = st.roots(c.graphics);
            auto* next_rs = reinterpret_cast<RootSignatureObj*>(c.a);
            if (r.root_signature.get() != next_rs)
            {
                r.root_signature = next_rs;
                r.params.clear();
            }
            break;
        }
        case Cmd::Kind::set_root_table:
            if (c.index <= kRootParameterMaxIndex)
            {
                st.roots(c.graphics).param(c.index).table = c.a;
            }
            break;
        case Cmd::Kind::set_root_va:
            if (c.index <= kRootParameterMaxIndex)
            {
                st.roots(c.graphics).param(c.index).va = c.a;
            }
            break;
        case Cmd::Kind::set_descriptor_heaps:
            st.resource_heap = c.a;
            st.sampler_heap = c.b;
            break;
        case Cmd::Kind::set_root_constants: {
            if (c.index <= kRootParameterMaxIndex)
            {
                auto& p = st.roots(c.graphics).param(c.index);
                for (uint32_t k = 0; k < c.count && c.b + k < p.constants.size(); ++k)
                {
                    p.constants[c.b + k] = list.constants[c.constants_offset + k];
                }
            }
            break;
        }
        case Cmd::Kind::dispatch: dispatch(st, c); break;
        case Cmd::Kind::copy_buffer: copy(c); break;
        case Cmd::Kind::barrier: fullBarrier(); break;
        case Cmd::Kind::set_topology: st.gfx.topology = c.index; break;
        case Cmd::Kind::set_viewports: st.gfx.viewports = payload<Viewport>(list, c, c.count); break;
        case Cmd::Kind::set_scissors: st.gfx.scissors = payload<Rect>(list, c, c.count); break;
        case Cmd::Kind::set_blend_factor:
            std::memcpy(st.gfx.blend_factor, list.data.data() + c.data_offset, sizeof(st.gfx.blend_factor));
            break;
        case Cmd::Kind::set_stencil_ref: st.gfx.stencil_ref = c.index; break;
        case Cmd::Kind::set_depth_bounds:
            std::memcpy(st.gfx.depth_bounds, list.data.data() + c.data_offset, sizeof(st.gfx.depth_bounds));
            break;
        case Cmd::Kind::set_index_buffer: st.gfx.index_buffer = payload<IndexBufferView>(list, c, 1)[0]; break;
        case Cmd::Kind::set_vertex_buffers: {
            const auto views = payload<VertexBufferView>(list, c, c.count);
            std::copy(views.begin(), views.end(), st.gfx.vertex_buffers.begin() + c.index);
            break;
        }
        case Cmd::Kind::set_render_targets: {
            auto views = payload<TargetViewDescriptor>(list, c, c.count + 1);
            st.gfx.dsv = views.back();
            views.pop_back();
            st.gfx.rtvs = std::move(views);
            break;
        }
        case Cmd::Kind::clear_rtv:
            ++dev.clears;
            clearRtv(c, list);
            break;
        case Cmd::Kind::clear_dsv:
            ++dev.clears;
            clearDsv(c, list);
            break;
        case Cmd::Kind::clear_uav:
            ++dev.clears;
            clearUav(c, list);
            break;
        case Cmd::Kind::draw:
        case Cmd::Kind::draw_indexed:
        case Cmd::Kind::dispatch_mesh: draw(st, c, &list); break;
        case Cmd::Kind::execute_indirect: executeIndirect(st, c); break;
        case Cmd::Kind::write_value: writeValue(c); break;
        case Cmd::Kind::begin_query:
        case Cmd::Kind::end_query: query(c); break;
        case Cmd::Kind::resolve_query: resolveQuery(c); break;
        case Cmd::Kind::copy_texture: copyTexture(payload<TextureCopyPayload>(list, c, 1)[0]); break;
        case Cmd::Kind::blit_texture: {
            endRendering();
            copies_written = true;
            const bool has_gfx = !split_queue || split_queue->has_graphics;
            const TextureBlitResult r =
                executeTextureBlit(dev, cb, has_gfx, payload<TextureBlitPayload>(list, c, 1)[0], completions);
            if (r.dst_image)
            {
                touched.push_back(r.dst_image);
            }
            if (r.rebound_descriptors && arena)
            {
                bindDescriptorBuffers();
            }
            break;
        }
        case Cmd::Kind::wait_value: waitValue(c); break;
        }
        switch (c.op)
        {
        case Cmd::Kind::dispatch:
        case Cmd::Kind::copy_buffer:
        case Cmd::Kind::clear_rtv:
        case Cmd::Kind::clear_dsv:
        case Cmd::Kind::clear_uav:
        case Cmd::Kind::draw:
        case Cmd::Kind::draw_indexed:
        case Cmd::Kind::dispatch_mesh:
        case Cmd::Kind::execute_indirect:
        case Cmd::Kind::write_value:
        case Cmd::Kind::resolve_query:
        case Cmd::Kind::copy_texture:
        case Cmd::Kind::blit_texture:
            ++piece_work;
            mark(c);
            break;
        default: break;
        }
        switch (c.op)
        {
        case Cmd::Kind::dispatch:
        case Cmd::Kind::draw:
        case Cmd::Kind::draw_indexed:
        case Cmd::Kind::dispatch_mesh:
        case Cmd::Kind::execute_indirect: maybeSplit(); break;
        default: break;
        }
    }
} // namespace ame::xbox::d3d12
