// Occlusion and pipeline statistics queries (Translation::QueryStream), timestamps, ResolveQueryData and
// SetPredication.
//
// xgs12_pc_xs.dll WriteQuery writes per-render-backend begin/end sample counter pairs into the query's slot of the
// heap, so a query counts every sample between its own BeginQuery and EndQuery whatever else is open: GTA 6 nests
// per-object occlusion queries inside a per-context one. ResolveQueryData reads the heap memory with an internal
// compute shader and never waits, so slots no query ended keep what they held. CQueryHeap::Initialize fills an
// occlusion heap with 0xFF, taken here to resolve to 0 (the resolve shaders were not read). Binary occlusion has its
// own resolve shader: 0 or 1, as D3D12 specifies.

#include "xbox/d3d12/command_execute_internal.hpp"
#include "common/config.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <span>

namespace ame::xbox::d3d12
{
    namespace
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
        alignas(4) constexpr uint8_t kQuerySumSpirv[] = {
#embed "query_sum.spv"
        };
#pragma clang diagnostic pop

        // query_sum.comp's push constants and job records.
        struct QuerySumParams
        {
            uint64_t jobs;
            uint64_t ordinals;
            uint32_t count;
            uint32_t pad;
        };
        static_assert(sizeof(QuerySumParams) == 24);
        struct QuerySumJob
        {
            uint64_t dst;
            uint64_t base;
            uint32_t seg_first;
            uint32_t seg_count;
            uint32_t words;
            uint32_t flags;
        };
        static_assert(sizeof(QuerySumJob) == 32);
        constexpr uint32_t kQuerySumGroup = 64; // query_sum.comp local_size_x
        constexpr uint32_t kQueryFlagBinary = 1u;
        constexpr uint32_t kQueryFlagAccumulate = 2u;

        constexpr uint32_t kStreamOcclusion = Translation::kQueryStreamOcclusion;
        constexpr uint32_t kStreamStatistics = Translation::kQueryStreamStatistics;
        constexpr uint32_t kSegmentsPerPool = 256;

        uint32_t streamOf(uint32_t query_type) noexcept
        {
            return query_type == kQueryTypePipelineStatistics ? kStreamStatistics : kStreamOcclusion;
        }

        uint32_t streamWords(uint32_t stream) noexcept
        {
            return queryResultBytes(stream == kStreamStatistics ? kQueryHeapTypePipelineStatistics
                                                                : kQueryHeapTypeOcclusion) /
                   8u;
        }

        VkQueryPool acquireSegmentPool(Device& dev, uint32_t stream)
        {
            {
                std::lock_guard lock(dev.query_mutex);
                auto& pools = dev.query_segment_pools[stream];
                if (!pools.empty())
                {
                    const VkQueryPool pool = pools.back();
                    pools.pop_back();
                    return pool;
                }
            }
            if (stream == kStreamStatistics && !dev.vk->pipelineStatisticsQuery())
            {
                return VK_NULL_HANDLE;
            }
            VkQueryPoolCreateInfo qi{};
            qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            qi.queryCount = kSegmentsPerPool;
            if (stream == kStreamStatistics)
            {
                qi.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
                // D3D12_QUERY_DATA_PIPELINE_STATISTICS lists its 11 counters in Vulkan's flag-bit order.
                qi.pipelineStatistics = (1u << 11) - 1u;
            }
            else
            {
                qi.queryType = VK_QUERY_TYPE_OCCLUSION;
            }
            VkQueryPool pool = VK_NULL_HANDLE;
            if (vkCreateQueryPool(dev.vk->device(), &qi, nullptr, &pool) != VK_SUCCESS)
            {
                return VK_NULL_HANDLE;
            }
            return pool;
        }

        bool querySumReady(Device& dev)
        {
            std::lock_guard lock(dev.query_mutex);
            if (dev.query_sum_tried)
            {
                return dev.query_sum_shader != VK_NULL_HANDLE;
            }
            dev.query_sum_tried = true;
            const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(QuerySumParams)};
            VkPipelineLayoutCreateInfo li{};
            li.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            li.pushConstantRangeCount = 1;
            li.pPushConstantRanges = &range;
            if (vkCreatePipelineLayout(dev.vk->device(), &li, nullptr, &dev.query_sum_layout) != VK_SUCCESS)
            {
                dev.query_sum_layout = VK_NULL_HANDLE;
                AME_LOG_ERROR("d3d12_xs", "query results unavailable (pipeline layout)");
                return false;
            }
            VkShaderCreateInfoEXT si{};
            si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
            si.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
            si.codeSize = sizeof(kQuerySumSpirv);
            si.pCode = kQuerySumSpirv;
            si.pName = "main";
            si.pushConstantRangeCount = 1;
            si.pPushConstantRanges = &range;
            if (VkResult r = dev.vk->createShader(si, 0, &dev.query_sum_shader); r != VK_SUCCESS)
            {
                dev.query_sum_shader = VK_NULL_HANDLE;
                AME_LOG_ERROR("d3d12_xs", "query results unavailable (shader object: %d)", r);
                return false;
            }
            return true;
        }
    } // namespace

    namespace
    {
        void memoryBarrier(VkCommandBuffer cb, VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                           VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
        {
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = src_stage;
            mb.srcAccessMask = src_access;
            mb.dstStageMask = dst_stage;
            mb.dstAccessMask = dst_access;
            VkDependencyInfo di{};
            di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            di.memoryBarrierCount = 1;
            di.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cb, &di);
        }

        // query_sum.comp over `jobs`, whose segments are at seg_first in `ordinals` (querySumReady first).
        bool recordQuerySum(Translation& tr, std::span<const QuerySumJob> jobs, std::span<const uint32_t> ordinals)
        {
            VkDeviceAddress jobs_address = 0;
            VkDeviceAddress ordinals_address = 0;
            uint8_t* jobs_data = tr.allocateData(jobs.size_bytes(), jobs_address);
            uint8_t* ordinals_data = tr.allocateData(std::max<size_t>(ordinals.size_bytes(), 4), ordinals_address);
            if (!jobs_data || !ordinals_data)
            {
                return false;
            }
            std::memcpy(jobs_data, jobs.data(), jobs.size_bytes());
            std::memcpy(ordinals_data, ordinals.data(), ordinals.size_bytes());
            const QuerySumParams pc{jobs_address, ordinals_address, static_cast<uint32_t>(jobs.size()), 0};
            const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
            tr.vk.vkCmdBindShadersEXT(tr.cb, 1, &stage, &tr.dev.query_sum_shader);
            vkCmdPushConstants(tr.cb, tr.dev.query_sum_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(tr.cb, (pc.count + kQuerySumGroup - 1) / kQuerySumGroup, 1, 1);
            return true;
        }
    } // namespace

    uint32_t Translation::openQueryCount() const noexcept
    {
        return exec_state ? static_cast<uint32_t>(exec_state->queries.size()) : 0u;
    }

    // Begins a segment on each stream that has open queries and none active.
    void Translation::openQuerySegments()
    {
        if (!exec_state)
        {
            return;
        }
        for (uint32_t s = 0; s < query_streams.size(); ++s)
        {
            QueryStream& qs = query_streams[s];
            bool any = false;
            bool precise = false;
            for (const OpenQuery& q : exec_state->queries)
            {
                if (streamOf(q.type) == s)
                {
                    any = true;
                    // The driver turns perfect occlusion counting on for OCCLUSION queries, not binary ones.
                    precise = precise || q.type == kQueryTypeOcclusion;
                }
            }
            if (!any || qs.active)
            {
                continue;
            }
            if (qs.pool != VK_NULL_HANDLE && qs.next == kSegmentsPerPool)
            {
                completions.push_back([d = &dev, s, pool = qs.pool] {
                    std::lock_guard lock(d->query_mutex);
                    d->query_segment_pools[s].push_back(pool);
                });
                qs.pool = VK_NULL_HANDLE;
            }
            if (qs.pool == VK_NULL_HANDLE)
            {
                qs.pool = acquireSegmentPool(dev, s);
                qs.next = 0;
                if (qs.pool == VK_NULL_HANDLE)
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "%s queries count nothing: no query pool",
                            s == kStreamStatistics ? "pipeline statistics" : "occlusion");
                    continue;
                }
            }
            endRendering();
            const uint32_t index = qs.next++;
            vkCmdResetQueryPool(cb, qs.pool, index, 1);
            vkCmdBeginQuery(cb, qs.pool, index,
                            precise && vk.occlusionQueryPrecise() ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
            const uint32_t ordinal = qs.ordinals++;
            if (!qs.ranges.empty() && qs.ranges.back().pool == qs.pool &&
                qs.ranges.back().first + qs.ranges.back().count == index)
            {
                ++qs.ranges.back().count;
            }
            else
            {
                qs.ranges.push_back({qs.pool, index, 1, ordinal});
            }
            qs.active = ordinal;
            for (OpenQuery& q : exec_state->queries)
            {
                if (streamOf(q.type) == s)
                {
                    q.segments.push_back(ordinal);
                }
            }
            // Recorded work: its results must reach the heap even if nothing else follows (piece_work == 0 discards).
            ++piece_work;
        }
    }

    void Translation::closeQuerySegments(uint32_t stream)
    {
        QueryStream& qs = query_streams[stream];
        if (!qs.active)
        {
            return;
        }
        endRendering();
        const QueryStream::Range& r = qs.ranges.back();
        vkCmdEndQuery(cb, r.pool, r.first + r.count - 1u);
        qs.active.reset();
    }

    void Translation::addQueryJob(QueryJob job)
    {
        for (QueryJob& j : query_jobs)
        {
            if (j.dst != job.dst)
            {
                continue;
            }
            if ((job.flags & kQueryFlagAccumulate) != 0u)
            {
                j.segments.insert(j.segments.end(), job.segments.begin(), job.segments.end());
            }
            else
            {
                // BeginQuery again on a slot ended since the last flush: the later query replaces it.
                j = std::move(job);
            }
            return;
        }
        query_jobs.push_back(std::move(job));
    }

    // Ends the active segments and sums every segment recorded so far into the heap slots: the results of the
    // queries ended since the last flush, and what open queries counted so far (they add the rest later).
    void Translation::flushQueries()
    {
        for (uint32_t s = 0; s < query_streams.size(); ++s)
        {
            closeQuerySegments(s);
        }
        if (exec_state)
        {
            for (OpenQuery& q : exec_state->queries)
            {
                if (q.segments.empty())
                {
                    continue;
                }
                const uint32_t flags = (q.type == kQueryTypeBinaryOcclusion ? kQueryFlagBinary : 0u) |
                                       (q.accumulate ? kQueryFlagAccumulate : 0u);
                addQueryJob({q.heap->results_address + uint64_t{q.index} * queryResultBytes(q.heap->desc.type),
                             streamOf(q.type), flags, std::exchange(q.segments, {})});
                q.accumulate = true;
            }
        }
        auto reset = [this] {
            query_jobs.clear();
            for (QueryStream& qs : query_streams)
            {
                qs.ranges.clear();
                qs.ordinals = 0;
            }
        };
        if (query_jobs.empty())
        {
            reset();
            return;
        }
        if (!querySumReady(dev))
        {
            reset();
            return;
        }
        endRendering();
        // Segment results, each stream's in ordinal order.
        std::array<VkDeviceAddress, 2> bases{};
        for (uint32_t s = 0; s < query_streams.size(); ++s)
        {
            const QueryStream& qs = query_streams[s];
            if (qs.ordinals == 0)
            {
                continue;
            }
            const uint64_t stride = uint64_t{streamWords(s)} * 8u;
            if (!allocateData(stride * qs.ordinals, bases[s]))
            {
                AME_LOG_ERROR("d3d12_xs", "query results lost: no data arena");
                reset();
                return;
            }
            const VkDeviceSize offset = bases[s] - data_arena->address;
            for (const QueryStream::Range& r : qs.ranges)
            {
                vkCmdCopyQueryPoolResults(cb, r.pool, r.first, r.count, data_arena->buffer,
                                          offset + uint64_t{r.ordinal} * stride, stride,
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            }
        }
        std::vector<QuerySumJob> jobs;
        std::vector<uint32_t> ordinals;
        jobs.reserve(query_jobs.size());
        for (const QueryJob& j : query_jobs)
        {
            jobs.push_back({j.dst, bases[j.stream], static_cast<uint32_t>(ordinals.size()),
                            static_cast<uint32_t>(j.segments.size()), streamWords(j.stream), j.flags});
            ordinals.insert(ordinals.end(), j.segments.begin(), j.segments.end());
        }
        // The segment results copied above, and the heap slots' earlier uses: resolves (transfer reads) and flushes
        // (shader writes) before this one, which writes them again.
        memoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        if (!recordQuerySum(*this, jobs, ordinals))
        {
            AME_LOG_ERROR("d3d12_xs", "query results lost: no data arena");
        }
        reset();
    }

    // A list starts with no query open (BeginQuery and EndQuery pair within a list).
    void Translation::dropOpenQueries(ExecState& st)
    {
        if (st.queries.empty())
        {
            return;
        }
        static std::atomic<bool> logged{false};
        logOnce(logged, "%u query/queries left open at the end of a command list",
                static_cast<uint32_t>(st.queries.size()));
        for (uint32_t s = 0; s < query_streams.size(); ++s)
        {
            closeQuerySegments(s);
        }
        st.queries.clear();
    }

    void Translation::query(const Cmd& c)
    {
        auto* heap = reinterpret_cast<QueryHeapObj*>(c.a);
        endRendering();
        if (!heap || c.index >= heap->desc.count)
        {
            return;
        }
        if (c.count == kQueryTypeTimestamp)
        {
            if (c.op == Cmd::Kind::end_query && heap->pool != VK_NULL_HANDLE)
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
        if (heap->results == VK_NULL_HANDLE || !exec_state)
        {
            return;
        }
        auto& open = exec_state->queries;
        const auto it = std::find_if(open.begin(), open.end(),
                                     [&](const OpenQuery& q) { return q.heap == heap && q.index == c.index; });
        const uint32_t stream = streamOf(c.count);
        if (c.op == Cmd::Kind::begin_query)
        {
            if (it != open.end())
            {
                static std::atomic<bool> logged{false};
                logOnce(logged, "BeginQuery on slot %u, which is open already: ignored", c.index);
                return;
            }
            closeQuerySegments(stream);
            open.push_back({heap, c.index, c.count});
            openQuerySegments();
            return;
        }
        if (it == open.end())
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "EndQuery on slot %u without BeginQuery: ignored", c.index);
            return;
        }
        closeQuerySegments(stream);
        OpenQuery q = std::move(*it);
        open.erase(it);
        const uint32_t flags = (q.type == kQueryTypeBinaryOcclusion ? kQueryFlagBinary : 0u) |
                               (q.accumulate ? kQueryFlagAccumulate : 0u);
        addQueryJob({heap->results_address + uint64_t{c.index} * queryResultBytes(heap->desc.type), stream, flags,
                     std::move(q.segments)});
        ++piece_work;
        openQuerySegments();
    }

    void Translation::resolveQuery(const Cmd& c)
    {
        auto* heap = reinterpret_cast<QueryHeapObj*>(c.a);
        const uint32_t type = c.xyz[0];
        if (!heap || c.index > heap->desc.count || c.count > heap->desc.count - c.index)
        {
            return;
        }
        const uint64_t stride = queryResultBytes(heap->desc.type);
        auto dst = vk.resolve(c.b, stride * c.count);
        if (!dst)
        {
            return;
        }
        if (type == kQueryTypeTimestamp)
        {
            if (heap->pool == VK_NULL_HANDLE)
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
            return;
        }
        if (heap->results == VK_NULL_HANDLE)
        {
            return;
        }
        if (!query_jobs.empty())
        {
            flushQueries();
            openQuerySegments();
        }
        fullBarrier(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        if ((type == kQueryTypeOcclusion || type == kQueryTypeBinaryOcclusion) && ame::config().debug.occlusion_visible)
        {
            // Both dwords non-zero: a large sample count, and visible for binary and 32-bit reads alike.
            vkCmdFillBuffer(cb, dst->buffer, dst->offset, stride * c.count, 0x00100000u);
            return;
        }
        const VkBufferCopy region{uint64_t{c.index} * stride, dst->offset, stride * c.count};
        vkCmdCopyBuffer(cb, heap->results, dst->buffer, 1, &region);
    }

    void Translation::setPredication(const Cmd& c, ExecState& st)
    {
        st.predicate_va = c.a;
        st.predicate_op = c.index;
        predicate_buffer = VK_NULL_HANDLE;
        if (c.a != 0)
        {
            reducePredicate();
        }
    }

    // The predicate as it is now, to 0 or 1 in a data arena word. The console reads it when SET_PREDICATION runs;
    // after a cut or a parked wait it is read again (a title that rewrites it under predication would see a change).
    void Translation::reducePredicate()
    {
        predicate_buffer = VK_NULL_HANDLE;
        if (!exec_state || exec_state->predicate_va == 0)
        {
            return;
        }
        if (!vk.conditionalRendering())
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "SetPredication on 0x%llX ignored: no VK_EXT_conditional_rendering",
                    static_cast<unsigned long long>(exec_state->predicate_va));
            return;
        }
        const auto src = vk.resolve(exec_state->predicate_va, 8);
        VkDeviceAddress word = 0;
        if (!src || !querySumReady(dev) || !allocateData(8, word))
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "SetPredication on 0x%llX ignored: predicate not GPU-visible",
                    static_cast<unsigned long long>(exec_state->predicate_va));
            return;
        }
        const VkBuffer buffer = data_arena->buffer;
        const VkDeviceSize offset = word - data_arena->address;
        endRendering();
        // Earlier writes of the predicate, such as a ResolveQueryData into it.
        memoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        const QuerySumJob job{word, src->address, 0, 1, 1, kQueryFlagBinary};
        const uint32_t ordinal = 0;
        if (!recordQuerySum(*this, std::span(&job, 1), std::span(&ordinal, 1)))
        {
            return;
        }
        // The reduced word, to the conditional rendering reads of the draws and dispatches that follow.
        memoryBarrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_CONDITIONAL_RENDERING_BIT_EXT,
                      VK_ACCESS_2_CONDITIONAL_RENDERING_READ_BIT_EXT);
        predicate_buffer = buffer;
        predicate_offset = offset;
    }

    // D3D12_PREDICATION_OP_EQUAL_ZERO skips the work while the 64-bit predicate is 0, NOT_EQUAL_ZERO while it is
    // not; conditional rendering skips it while the reduced word (0 or 1) is 0, or with INVERTED while it is not.
    bool Translation::beginPredicated()
    {
        if (!exec_state || exec_state->predicate_va == 0 || predicate_buffer == VK_NULL_HANDLE)
        {
            return false;
        }
        VkConditionalRenderingBeginInfoEXT ci{};
        ci.sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT;
        ci.buffer = predicate_buffer;
        ci.offset = predicate_offset;
        ci.flags = exec_state->predicate_op != 0 ? VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT : 0;
        vk.vkCmdBeginConditionalRenderingEXT(cb, &ci);
        return true;
    }
} // namespace ame::xbox::d3d12
