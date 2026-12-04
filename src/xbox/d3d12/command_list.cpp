// ID3D12GraphicsCommandList recording and ID3D12CommandQueue.

#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/memory_wait.hpp"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <set>
#include <utility>

namespace ame::xbox::d3d12
{
    namespace
    {
        using Cmd = RecordedCommand;

        template <class T>
        void logOnce(std::atomic<bool>& flag, const char* fmt, T arg)
        {
            if (!flag.exchange(true))
            {
                AME_LOG_WARN("d3d12_xs", fmt, arg);
            }
        }

        void recordLocked(CommandListObj* self, const Cmd& c)
        {
            if (!self->open)
            {
                static std::atomic<bool> logged{false};
                logOnce(logged, "command recorded into a closed list %p", static_cast<void*>(self));
                return;
            }
            self->stream->commands.push_back(c);
        }

        void record(CommandListObj* self, const Cmd& c)
        {
            std::lock_guard lock(self->record_mutex);
            recordLocked(self, c);
        }

        uint32_t AME_WINABI list_get_type(CommandListObj* self)
        {
            return self->g.type;
        }

        Hresult AME_WINABI list_close(CommandListObj* self)
        {
            CommandQueueObj* q = nullptr;
            bool need_flush = false;
            {
                std::lock_guard lock(self->record_mutex);
                // xgs12_pc_xs.dll treats a second Close on an already-closed list as a no-op (P12).
                if (!self->open)
                {
                    return kHrOk;
                }
                self->open = false;
                q = std::exchange(self->attached_queue, nullptr);
                need_flush = q != nullptr && self->submitted_commands < self->stream->commands.size();
            }
            if (q)
            {
                if (need_flush)
                {
                    flushOpenCommandList(*q, *self);
                }
                std::lock_guard lock(self->record_mutex);
                self->submitted_commands = 0;
            }
            return kHrOk;
        }

        void AME_WINABI list_kickoff_x(CommandListObj* self)
        {
            CommandQueueObj* q = nullptr;
            {
                std::lock_guard lock(self->record_mutex);
                if (self->open && self->attached_queue && self->submitted_commands < self->stream->commands.size())
                {
                    q = self->attached_queue;
                }
            }
            if (q)
            {
                flushOpenCommandList(*q, *self);
            }
        }

        void AME_WINABI list_set_pipeline_state(CommandListObj* self, PipelineStateObj* pso)
        {
            std::lock_guard lock(self->record_mutex);
            if (!self->open)
            {
                return;
            }
            if (pso)
            {
                objectAddRef(pso->refCount());
                self->stream->referenced_psos.push_back(pso);
                prioritizePipelineCompiles(*self->dev, *pso);
            }
            recordLocked(self, {.op = Cmd::Kind::set_pipeline, .a = reinterpret_cast<uint64_t>(pso)});
        }

        Hresult AME_WINABI list_reset(CommandListObj* self, CommandAllocatorObj* allocator,
                                      PipelineStateObj* pso)
        {
            {
                std::lock_guard lock(self->record_mutex);
                self->clearRecording();
                self->open = true;
                self->minimal_state = false;
                self->attached_queue = nullptr;
                self->submitted_commands = 0;
                self->allocator = allocator;
            }
            if (pso)
            {
                list_set_pipeline_state(self, pso);
            }
            return kHrOk;
        }

        Hresult AME_WINABI list_reset_x(CommandListObj* self, CommandAllocatorObj* allocator, PipelineStateObj* pso,
                                        uint32_t flags)
        {
            const Hresult hr = list_reset(self, allocator, pso);
            std::lock_guard lock(self->record_mutex);
            self->minimal_state = (flags & kCommandListResetFlagMinimalState) != 0;
            return hr;
        }

        void AME_WINABI list_resource_barrier_x(CommandListObj* self, uint32_t count, const ResourceBarrier* b,
                                                uint32_t /*flags*/, void* actions);

        // Scratch memory that lives as long as the list's allocator is not reset (constants and arguments the title
        // writes for this list's GPU work). An unimplemented slot returned E_NOTIMPL as the pointer, so the title
        // wrote through it and handed the GPU garbage addresses (the device loss at the first world frames).
        void* AME_WINABI list_allocate_from_command_allocator_x(CommandListObj* self, uint32_t size,
                                                                uint32_t alignment)
        {
            void* p = self->allocator ? self->allocator->allocate(size, alignment) : nullptr;
            if (!p)
            {
                AME_LOG_WARN("d3d12_xs", "AllocateFromCommandAllocatorX(%u, %u) failed%s", size, alignment,
                             self->allocator ? "" : ": the list has no allocator");
            }
            return p;
        }

        void AME_WINABI list_clear_state(CommandListObj* self, PipelineStateObj* pso)
        {
            record(self, {.op = Cmd::Kind::clear_state});
            list_set_pipeline_state(self, pso);
        }

        void AME_WINABI list_dispatch(CommandListObj* self, uint32_t x, uint32_t y, uint32_t z)
        {
            record(self, {.op = Cmd::Kind::dispatch, .xyz = {x, y, z}});
        }

        void AME_WINABI list_dispatch_x(CommandListObj* self, uint32_t x, uint32_t y, uint32_t z, uint32_t flags)
        {
            record(self, {.op = Cmd::Kind::dispatch, .index = flags, .xyz = {x, y, z}});
        }

        void AME_WINABI list_copy_buffer_region(CommandListObj* self, ResourceObj* dst, uint64_t dst_offset,
                                                ResourceObj* src, uint64_t src_offset, uint64_t bytes)
        {
            if (!dst || !src || !bytes)
            {
                return;
            }
            record(self, {.op = Cmd::Kind::copy_buffer, .a = dst->va + dst_offset, .b = src->va + src_offset,
                          .size = bytes});
        }

        void AME_WINABI list_copy_resource(CommandListObj* self, ResourceObj* dst, ResourceObj* src)
        {
            if (!dst || !src)
            {
                return;
            }
            if (dst->desc.dimension == kResourceDimensionBuffer || src->desc.dimension == kResourceDimensionBuffer)
            {
                // UMA: the buffer is its memory.
                const uint64_t bytes = std::min(dst->size, src->size);
                record(self, {.op = Cmd::Kind::copy_buffer, .a = dst->va, .b = src->va, .size = bytes});
                return;
            }
            // A texture's contents live in its shadow image once the GPU wrote it, and a copy of guest memory would
            // neither read the source's nor reach the destination's (a cleared texture copied over one the title
            // resets each frame stayed stale). Copy every subresource between the images instead.
            const ResourceDesc& r = dst->desc;
            const uint32_t mips = std::max<uint32_t>(1, r.mip_levels);
            const uint32_t layers =
                r.dimension == kResourceDimensionTexture3D ? 1u : std::max<uint32_t>(1, r.depth_or_array_size);
            const uint32_t planes = (dxgiFormat(r.format).flags & kFormatStencil) ? 2u : 1u;
            const uint32_t count = mips * layers * planes;
            std::vector<TextureCopyPayload> copies(count);
            for (uint32_t i = 0; i < count; ++i)
            {
                TextureCopyPayload& p = copies[i];
                TextureCopyLocation d{};
                d.resource = reinterpret_cast<uint64_t>(dst);
                d.type = kTextureCopySubresourceIndex;
                d.subresource_index = i;
                TextureCopyLocation s = d;
                s.resource = reinterpret_cast<uint64_t>(src);
                p.dst = {dst->va, dst->desc, d};
                p.src = {src->va, src->desc, s};
            }
            std::lock_guard lock(self->record_mutex);
            if (!self->open)
            {
                return;
            }
            for (const TextureCopyPayload& p : copies)
            {
                Cmd c{.op = Cmd::Kind::copy_texture};
                c.data_offset = static_cast<uint32_t>(self->stream->data.size());
                const auto* bytes = reinterpret_cast<const uint8_t*>(&p);
                self->stream->data.insert(self->stream->data.end(), bytes, bytes + sizeof(p));
                recordLocked(self, c);
            }
        }

        void AME_WINABI list_copy_resource_x(CommandListObj* self, ResourceObj* dst, ResourceObj* src,
                                             uint32_t /*flags*/)
        {
            list_copy_resource(self, dst, src);
        }

        void AME_WINABI list_copy_memory_x(CommandListObj* self, GpuVa dst, GpuVa src, uint64_t bytes,
                                           uint32_t /*flags*/)
        {
            if (dst && src && bytes)
            {
                record(self, {.op = Cmd::Kind::copy_buffer, .a = dst, .b = src, .size = bytes});
            }
        }

        uint32_t AME_WINABI listResourceBarrier(CommandListObj* self, uint32_t count, const ResourceBarrier* /*b*/)
        {
            // Every barrier is a full memory barrier: correct for buffers, which is all that exists so far.
            // d3d12_xs.h: ResourceBarrier returns D3D12XBOX_RESOURCE_BARRIER_ACTIONS (0 = none needed).
            if (count)
            {
                std::lock_guard lock(self->record_mutex);
                if (self->open &&
                    (self->stream->commands.empty() || self->stream->commands.back().op != Cmd::Kind::barrier))
                {
                    recordLocked(self, {.op = Cmd::Kind::barrier});
                }
            }
            return 0;
        }

        void AME_WINABI list_resource_barrier_x(CommandListObj* self, uint32_t count, const ResourceBarrier* b,
                                                uint32_t /*flags*/, void* actions)
        {
            listResourceBarrier(self, count, b);
            if (actions)
            {
                // xgs12_pc_xs.dll D3d12GraphicsCommandList6_ResourceBarrierX (0x18004b340) zeroes 56 bytes (C13).
                std::memset(actions, 0, 56u);
            }
        }

        void AME_WINABI list_sync_x(CommandListObj* self, uint32_t /*sync*/, uint32_t /*control*/, GpuVa /*base*/,
                                    size_t /*size*/)
        {
            listResourceBarrier(self, 1, nullptr);
        }

        void AME_WINABI list_set_descriptor_heaps(CommandListObj* self, uint32_t count, void* const* heaps)
        {
            // Tables carry absolute handles; the heap bases are only user data for dynamically indexed resources
            // (FSSM root entries 5 and 6).
            Cmd c{.op = Cmd::Kind::set_descriptor_heaps};
            for (uint32_t i = 0; heaps && i < count; ++i)
            {
                const auto* h = static_cast<const DescriptorHeapObj*>(heaps[i]);
                if (!h)
                {
                    continue;
                }
                if (h->desc.type == kDescriptorHeapTypeCbvSrvUav)
                {
                    c.a = reinterpret_cast<uint64_t>(h->base);
                }
                else if (h->desc.type == kDescriptorHeapTypeSampler || h->desc.type == kDescriptorHeapTypeXboxSamplerUnbounded)
                {
                    c.b = reinterpret_cast<uint64_t>(h->base);
                }
            }
            record(self, c);
        }

        void AME_WINABI list_set_compute_root_signature(CommandListObj* self, RootSignatureObj* rs)
        {
            record(self, {.op = Cmd::Kind::set_root_signature, .a = reinterpret_cast<uint64_t>(rs)});
        }

        void AME_WINABI list_set_compute_root_table(CommandListObj* self, uint32_t index, GpuDescriptorHandle h)
        {
            if (index > kRootParameterMaxIndex)
            {
                return;
            }
            record(self, {.op = Cmd::Kind::set_root_table, .index = index, .a = h.ptr});
        }

        void AME_WINABI list_set_compute_root_constants(CommandListObj* self, uint32_t index, uint32_t count,
                                                        const uint32_t* values, uint32_t offset)
        {
            if (!values || !count || index > kRootParameterMaxIndex || offset >= 64u)
            {
                return;
            }
            count = std::min(count, 64u - offset);
            std::lock_guard lock(self->record_mutex);
            if (!self->open)
            {
                return;
            }
            Cmd c{.op = Cmd::Kind::set_root_constants, .index = index, .count = count};
            c.b = offset;
            c.constants_offset = static_cast<uint32_t>(self->stream->constants.size());
            self->stream->constants.insert(self->stream->constants.end(), values, values + count);
            recordLocked(self, c);
        }

        void AME_WINABI list_set_compute_root_constant(CommandListObj* self, uint32_t index, uint32_t value,
                                                       uint32_t offset)
        {
            list_set_compute_root_constants(self, index, 1, &value, offset);
        }

        void AME_WINABI list_set_compute_root_va(CommandListObj* self, uint32_t index, GpuVa va)
        {
            if (index > kRootParameterMaxIndex)
            {
                return;
            }
            record(self, {.op = Cmd::Kind::set_root_va, .index = index, .a = va});
        }

        void AME_WINABI list_marker(CommandListObj* /*self*/, uint32_t /*meta*/, const void* /*data*/, uint32_t /*size*/)
        {
        }

        void AME_WINABI list_end_event(CommandListObj* /*self*/)
        {
        }

        void AME_WINABI list_set_graphics_root_signature(CommandListObj* self, RootSignatureObj* rs)
        {
            record(self, {.op = Cmd::Kind::set_root_signature, .graphics = true, .a = reinterpret_cast<uint64_t>(rs)});
        }

        void AME_WINABI list_set_graphics_root_table(CommandListObj* self, uint32_t index, GpuDescriptorHandle h)
        {
            if (index > kRootParameterMaxIndex)
            {
                return;
            }
            record(self, {.op = Cmd::Kind::set_root_table, .graphics = true, .index = index, .a = h.ptr});
        }

        void AME_WINABI list_set_graphics_root_constants(CommandListObj* self, uint32_t index, uint32_t count,
                                                         const uint32_t* values, uint32_t offset)
        {
            if (!values || !count || index > kRootParameterMaxIndex || offset >= 64u)
            {
                return;
            }
            count = std::min(count, 64u - offset);
            std::lock_guard lock(self->record_mutex);
            if (!self->open)
            {
                return;
            }
            Cmd c{.op = Cmd::Kind::set_root_constants, .graphics = true, .index = index, .count = count};
            c.b = offset;
            c.constants_offset = static_cast<uint32_t>(self->stream->constants.size());
            self->stream->constants.insert(self->stream->constants.end(), values, values + count);
            recordLocked(self, c);
        }

        void AME_WINABI list_set_graphics_root_constant(CommandListObj* self, uint32_t index, uint32_t value,
                                                        uint32_t offset)
        {
            list_set_graphics_root_constants(self, index, 1, &value, offset);
        }

        void AME_WINABI list_set_graphics_root_va(CommandListObj* self, uint32_t index, GpuVa va)
        {
            if (index > kRootParameterMaxIndex)
            {
                return;
            }
            record(self, {.op = Cmd::Kind::set_root_va, .graphics = true, .index = index, .a = va});
        }

        template <class T>
        void recordData(CommandListObj* self, Cmd c, const T* items, size_t n)
        {
            std::lock_guard lock(self->record_mutex);
            if (!self->open)
            {
                return;
            }
            c.data_offset = static_cast<uint32_t>(self->stream->data.size());
            const auto* p = reinterpret_cast<const uint8_t*>(items);
            self->stream->data.insert(self->stream->data.end(), p, p + n * sizeof(T));
            recordLocked(self, c);
        }

        void AME_WINABI list_ia_set_primitive_topology(CommandListObj* self, uint32_t topology)
        {
            record(self, {.op = Cmd::Kind::set_topology, .index = topology});
        }

        void AME_WINABI list_rs_set_viewports(CommandListObj* self, uint32_t count, const Viewport* vps)
        {
            if (vps && count)
            {
                recordData(self, {.op = Cmd::Kind::set_viewports, .count = std::min<uint32_t>(count, 16)}, vps,
                            std::min<uint32_t>(count, 16));
            }
        }

        void AME_WINABI list_rs_set_scissor_rects(CommandListObj* self, uint32_t count, const Rect* rects)
        {
            if (rects && count)
            {
                recordData(self, {.op = Cmd::Kind::set_scissors, .count = std::min<uint32_t>(count, 16)}, rects,
                            std::min<uint32_t>(count, 16));
            }
        }

        void AME_WINABI list_om_set_blend_factor(CommandListObj* self, const float* rgba)
        {
            const float one[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            recordData(self, {.op = Cmd::Kind::set_blend_factor}, rgba ? rgba : one, 4);
        }

        void AME_WINABI list_om_set_stencil_ref(CommandListObj* self, uint32_t ref)
        {
            record(self, {.op = Cmd::Kind::set_stencil_ref, .index = ref});
        }

        void AME_WINABI list_om_set_depth_bounds_x(CommandListObj* self, float min, float max)
        {
            const float bounds[2] = {min, max};
            recordData(self, {.op = Cmd::Kind::set_depth_bounds}, bounds, 2);
        }

        void AME_WINABI list_ia_set_index_buffer(CommandListObj* self, const IndexBufferView* view)
        {
            const IndexBufferView none{};
            recordData(self, {.op = Cmd::Kind::set_index_buffer}, view ? view : &none, 1);
        }

        void AME_WINABI list_ia_set_vertex_buffers(CommandListObj* self, uint32_t start, uint32_t count,
                                                   const VertexBufferView* views)
        {
            if (start >= 32 || count == 0)
            {
                return;
            }
            count = std::min(count, 32 - start);
            std::vector<VertexBufferView> v(count);
            if (views)
            {
                std::copy(views, views + count, v.begin());
            }
            recordData(self, {.op = Cmd::Kind::set_vertex_buffers, .index = start, .count = count}, v.data(), count);
        }

        TargetViewDescriptor readTargetView(CpuDescriptorHandle h)
        {
            TargetViewDescriptor v{};
            if (h.ptr)
            {
                std::memcpy(&v, reinterpret_cast<const void*>(h.ptr), sizeof(v));
            }
            if (v.magic != kTargetViewMagic)
            {
                v = {};
            }
            return v;
        }

        void AME_WINABI list_om_set_render_targets(CommandListObj* self, uint32_t count,
                                                   const CpuDescriptorHandle* rtvs, uint32_t single_range,
                                                   const CpuDescriptorHandle* dsv)
        {
            count = std::min(count, kMaxRenderTargets);
            std::vector<TargetViewDescriptor> views;
            for (uint32_t i = 0; i < count && rtvs; ++i)
            {
                // A single handle to a range: consecutive descriptors at the RTV increment.
                const CpuDescriptorHandle h = single_range ? CpuDescriptorHandle{rtvs[0].ptr + uint64_t(i) * kRtvDescriptorBytes}
                                                             : rtvs[i];
                views.push_back(readTargetView(h));
            }
            views.push_back(dsv ? readTargetView(*dsv) : TargetViewDescriptor{});
            recordData(self, {.op = Cmd::Kind::set_render_targets, .count = static_cast<uint32_t>(views.size() - 1)},
                        views.data(), views.size());
        }

        struct ClearPayload
        {
            TargetViewDescriptor view;
            float color[4];
        };

        void AME_WINABI list_clear_render_target_view(CommandListObj* self, CpuDescriptorHandle rtv,
                                                      const float* color, uint32_t rect_count, const Rect* rects)
        {
            ClearPayload p{readTargetView(rtv), {0, 0, 0, 0}};
            if (color)
            {
                std::copy(color, color + 4, p.color);
            }
            if (p.view.magic == 0)
            {
                return;
            }
            std::lock_guard lock(self->record_mutex);
            if (!self->open)
            {
                return;
            }
            Cmd c{.op = Cmd::Kind::clear_rtv, .count = rects ? rect_count : 0u};
            c.data_offset = static_cast<uint32_t>(self->stream->data.size());
            const auto* bytes = reinterpret_cast<const uint8_t*>(&p);
            self->stream->data.insert(self->stream->data.end(), bytes, bytes + sizeof(p));
            if (rects && rect_count)
            {
                const auto* rb = reinterpret_cast<const uint8_t*>(rects);
                self->stream->data.insert(self->stream->data.end(), rb, rb + rect_count * sizeof(Rect));
            }
            recordLocked(self, c);
        }

        void AME_WINABI list_clear_depth_stencil_view(CommandListObj* self, CpuDescriptorHandle dsv, uint32_t flags,
                                                      float depth, uint8_t stencil, uint32_t rect_count, const Rect* rects)
        {
            ClearPayload p{readTargetView(dsv), {depth, static_cast<float>(stencil), 0, 0}};
            if (p.view.magic == 0)
            {
                return;
            }
            std::lock_guard lock(self->record_mutex);
            if (!self->open)
            {
                return;
            }
            Cmd c{.op = Cmd::Kind::clear_dsv, .index = flags, .count = rects ? rect_count : 0u};
            c.data_offset = static_cast<uint32_t>(self->stream->data.size());
            const auto* bytes = reinterpret_cast<const uint8_t*>(&p);
            self->stream->data.insert(self->stream->data.end(), bytes, bytes + sizeof(p));
            if (rects && rect_count)
            {
                const auto* rb = reinterpret_cast<const uint8_t*>(rects);
                self->stream->data.insert(self->stream->data.end(), rb, rb + rect_count * sizeof(Rect));
            }
            recordLocked(self, c);
        }

        void recordClearUav(CommandListObj* self, GpuDescriptorHandle gpu_handle, CpuDescriptorHandle cpu_handle,
                            ResourceObj* res, const uint32_t* values, bool is_float, uint32_t rect_count,
                            const Rect* rects)
        {
            if (!res || !values)
            {
                return;
            }
            ClearUavPayload p{};
            const uint64_t desc_addr = cpu_handle.ptr ? cpu_handle.ptr : gpu_handle.ptr;
            if (desc_addr)
            {
                std::memcpy(p.descriptor, reinterpret_cast<const void*>(desc_addr), sizeof(p.descriptor));
            }
            p.resource_va = res->va;
            p.resource_size = res->size;
            p.resource_desc = res->desc;
            std::copy(values, values + 4, p.values);
            p.is_float = is_float ? 1u : 0u;
            std::lock_guard lock(self->record_mutex);
            if (!self->open)
            {
                return;
            }
            Cmd c{.op = Cmd::Kind::clear_uav, .count = rects ? rect_count : 0u};
            c.data_offset = static_cast<uint32_t>(self->stream->data.size());
            const auto* bytes = reinterpret_cast<const uint8_t*>(&p);
            self->stream->data.insert(self->stream->data.end(), bytes, bytes + sizeof(p));
            if (rects && rect_count)
            {
                const auto* rb = reinterpret_cast<const uint8_t*>(rects);
                self->stream->data.insert(self->stream->data.end(), rb, rb + rect_count * sizeof(Rect));
            }
            recordLocked(self, c);
        }

        void AME_WINABI list_clear_uav_uint(CommandListObj* self, GpuDescriptorHandle gpu_handle,
                                            CpuDescriptorHandle cpu_handle, ResourceObj* res, const uint32_t* values,
                                            uint32_t rect_count, const Rect* rects)
        {
            recordClearUav(self, gpu_handle, cpu_handle, res, values, false, rect_count, rects);
        }

        void AME_WINABI list_clear_uav_float(CommandListObj* self, GpuDescriptorHandle gpu_handle,
                                             CpuDescriptorHandle cpu_handle, ResourceObj* res, const float* values,
                                             uint32_t rect_count, const Rect* rects)
        {
            if (!values)
            {
                return;
            }
            uint32_t bits[4]{};
            std::memcpy(bits, values, sizeof(bits));
            recordClearUav(self, gpu_handle, cpu_handle, res, bits, true, rect_count, rects);
        }

        void AME_WINABI list_driver_hint_x(CommandListObj* /*self*/, uint64_t /*feature*/, uint64_t /*value*/)
        {
            // DriverHintX: hardware scheduling / optimization hint.
        }

        void AME_WINABI list_copy_texture_region(CommandListObj* self, const TextureCopyLocation* dst, uint32_t x,
                                                 uint32_t y, uint32_t z, const TextureCopyLocation* src,
                                                 const Box* src_box)
        {
            if (!dst || !src || !dst->resource || !src->resource)
            {
                return;
            }
            TextureCopyPayload p{};
            const auto* d = guestCast<ResourceObj>(reinterpret_cast<void*>(dst->resource));
            const auto* s = guestCast<ResourceObj>(reinterpret_cast<void*>(src->resource));
            p.dst = {d->va, d->desc, *dst};
            p.src = {s->va, s->desc, *src};
            p.dst_xyz[0] = x;
            p.dst_xyz[1] = y;
            p.dst_xyz[2] = z;
            if (src_box)
            {
                p.has_box = 1;
                p.src_box = *src_box;
            }
            recordData(self, {.op = Cmd::Kind::copy_texture}, &p, 1);
        }

        void AME_WINABI listCopyTextureRegionX(CommandListObj* self, const TextureCopyLocation* dst, uint32_t x,
                                                   uint32_t y, uint32_t z, const TextureCopyLocation* src,
                                                   const Box* src_box, uint32_t /*flags*/)
        {
            list_copy_texture_region(self, dst, x, y, z, src, src_box);
        }

        void AME_WINABI list_draw_instanced(CommandListObj* self, uint32_t vertices, uint32_t instances,
                                            uint32_t first_vertex, uint32_t first_instance)
        {
            const DrawArguments a{vertices, instances, first_vertex, first_instance};
            if (vertices && instances)
            {
                recordData(self, {.op = Cmd::Kind::draw}, &a, 1);
            }
        }

        void AME_WINABI list_draw_indexed_instanced(CommandListObj* self, uint32_t indices, uint32_t instances,
                                                    uint32_t first_index, int32_t base_vertex, uint32_t first_instance)
        {
            const DrawIndexedArguments a{indices, instances, first_index, base_vertex, first_instance};
            if (indices && instances)
            {
                recordData(self, {.op = Cmd::Kind::draw_indexed}, &a, 1);
            }
        }

        void AME_WINABI list_dispatch_mesh(CommandListObj* self, uint32_t x, uint32_t y, uint32_t z)
        {
            record(self, {.op = Cmd::Kind::dispatch_mesh, .xyz = {x, y, z}});
        }

        void AME_WINABI list_execute_indirect(CommandListObj* self, CommandSignatureObj* sig, uint32_t max_count,
                                              ResourceObj* args, uint64_t args_offset, ResourceObj* count_buffer,
                                              uint64_t count_offset)
        {
            // xgs12_pc_xs.dll C4: max_count <= 65535 and 4-byte aligned offsets.
            if (!sig || !args || max_count == 0 || max_count > 65535u || (args_offset & 3u) != 0u ||
                (count_buffer && (count_offset & 3u) != 0u))
            {
                return;
            }
            {
                static std::mutex mutex;
                static std::set<std::pair<const void*, uint32_t>> seen;
                std::lock_guard lock(mutex);
                if (seen.emplace(sig, max_count).second)
                {
                    AME_LOG_DEBUG("d3d12_xs", "ExecuteIndirect: signature %p, max %u, args 0x%llX, count 0x%llX",
                                  static_cast<void*>(sig), max_count,
                                  static_cast<unsigned long long>(args->va + args_offset),
                                  static_cast<unsigned long long>(count_buffer ? count_buffer->va + count_offset : 0));
                }
            }
            record(self, {.op = Cmd::Kind::execute_indirect,
                          .count = max_count,
                          .a = reinterpret_cast<uint64_t>(sig),
                          .b = args->va + args_offset,
                          .size = count_buffer ? count_buffer->va + count_offset : 0});
        }

        // D3D12XBOX_WRITE_VALUE_BOP_FLAG_GPU_TIMESTAMP / _SYSTEM_TIMESTAMP, also the Cmd::index encoding.
        constexpr uint32_t kBopTimestampFlags = 0x3;
        // D3D12XBOX_WRITE_VALUE_TOP_FLAG_GPU_TIMESTAMP (0x4) / _SYSTEM_TIMESTAMP (0x8).
        constexpr uint32_t kTopTimestampFlags = 0xC;
        // Undocumented TOP flag the driver accepts (xgs12_pc_xs.dll Write32BitValueTopOfPipeX 0x1800503c0): WRITE_DATA
        // DST_SEL = GDS, so Destination is a GDS offset rather than memory.
        constexpr uint32_t kTopFlagGds = 0x100;
        constexpr uint32_t kShaderStagePixel = 4; // D3D12XBOX_SHADER_STAGE_PIXEL

        // One Write*BitValue*X. `timestamp` is in the BOP encoding and only kept for 64-bit writes: a 32-bit write
        // with a timestamp flag is an API error the driver reports and then writes Value.
        void recordWriteValue(CommandListObj* self, GpuVa dst, uint64_t value, uint32_t bytes, uint32_t timestamp,
                              WriteValuePoint point)
        {
            if (dst == 0 || (dst & (bytes - 1u)) != 0u)
            {
                return;
            }
            record(self, {.op = Cmd::Kind::write_value,
                          .index = bytes == 8 ? (timestamp & kBopTimestampFlags) : 0u,
                          .count = bytes,
                          .xyz = {static_cast<uint32_t>(point), 0, 0},
                          .a = dst,
                          .b = bytes == 8 ? value : static_cast<uint32_t>(value)});
        }

        void AME_WINABI list_write32_bop_x(CommandListObj* self, GpuVa dst, uint32_t value, uint32_t /*flush*/,
                                           uint32_t flags)
        {
            recordWriteValue(self, dst, value, 4, flags, WriteValuePoint::bottom_of_pipe);
        }

        void AME_WINABI list_write64_bop_x(CommandListObj* self, GpuVa dst, uint64_t value, uint32_t /*flush*/,
                                           uint32_t flags)
        {
            recordWriteValue(self, dst, value, 8, flags, WriteValuePoint::bottom_of_pipe);
        }

        // xgs12_pc_xs.dll emits the same RELEASE_MEM as BottomOfPipeX, with SyncFlags/ControlFlags as its GCR cache
        // actions instead of D3D12XBOX_FLUSH. Our writes reach other queues through the ledger's timeline semaphores
        // and the submission's host barrier, which already make preceding writes visible, so the cache actions add
        // nothing.
        void AME_WINABI listWrite32BitValueBottomOfPipe2X(CommandListObj* self, GpuVa dst, uint32_t value,
                                                          uint32_t /*sync_flags*/, uint32_t /*control_flags*/,
                                                          uint32_t write_flags)
        {
            recordWriteValue(self, dst, value, 4, write_flags, WriteValuePoint::bottom_of_pipe);
        }

        void AME_WINABI listWrite64BitValueBottomOfPipe2X(CommandListObj* self, GpuVa dst, uint64_t value,
                                                          uint32_t /*sync_flags*/, uint32_t /*control_flags*/,
                                                          uint32_t write_flags)
        {
            recordWriteValue(self, dst, value, 8, write_flags, WriteValuePoint::bottom_of_pipe);
        }

        bool topWriteTargetsGds(uint32_t flags)
        {
            if ((flags & kTopFlagGds) == 0u)
            {
                return false;
            }
            static std::atomic<bool> logged{false};
            logOnce(logged, "Write*BitValueTopOfPipeX to GDS (flags 0x%X) dropped: GDS is not modelled", flags);
            return true;
        }

        // The engine (ME / PFP / CE), write-confirm and L2 policy flags only change when the command processor's write
        // is issued or how it is cached; the write still happens before preceding work completes.
        void AME_WINABI listWrite32BitValueTopOfPipeX(CommandListObj* self, GpuVa dst, uint32_t value, uint32_t flags)
        {
            if (!topWriteTargetsGds(flags))
            {
                recordWriteValue(self, dst, value, 4, 0, WriteValuePoint::top_of_pipe);
            }
        }

        void AME_WINABI listWrite64BitValueTopOfPipeX(CommandListObj* self, GpuVa dst, uint64_t value, uint32_t flags)
        {
            if (!topWriteTargetsGds(flags))
            {
                recordWriteValue(self, dst, value, 8, (flags & kTopTimestampFlags) >> 2, WriteValuePoint::top_of_pipe);
            }
        }

        // Only PIXEL and COMPUTE are valid; the driver reports the others and emits the CS_DONE event for them.
        void AME_WINABI listWrite32BitValueBottomOfShaderX(CommandListObj* self, GpuVa dst, uint32_t value,
                                                           uint32_t stage)
        {
            recordWriteValue(self, dst, value, 4, 0,
                             stage == kShaderStagePixel ? WriteValuePoint::bottom_of_pixel_shader
                                                        : WriteValuePoint::bottom_of_compute_shader);
        }

        // A GPU wait on a memory word (memory_wait.hpp); flags only pick the CP engine.
        void AME_WINABI listWait32X(CommandListObj* self, GpuVa address, uint32_t func, uint32_t ref, uint32_t mask,
                                      uint32_t /*flags*/)
        {
            if (address != 0 && (address & 3u) == 0u)
            {
                record(self, {.op = Cmd::Kind::wait_value, .index = func, .count = 4, .a = address, .b = ref, .size = mask});
            }
        }

        void AME_WINABI list_wait64_x(CommandListObj* self, GpuVa address, uint32_t func, uint64_t ref,
                                      uint32_t /*flags*/)
        {
            if (address != 0 && (address & 7u) == 0u)
            {
                record(self, {.op = Cmd::Kind::wait_value, .index = func, .count = 8, .a = address, .b = ref,
                              .size = ~uint64_t{0}});
            }
        }

        bool queryMatchesHeap(uint32_t heap_type, uint32_t query_type) noexcept
        {
            switch (heap_type)
            {
            case kQueryHeapTypeOcclusion:
            case kQueryHeapTypeXboxOcclusionNoSync:
                return query_type == kQueryTypeOcclusion || query_type == kQueryTypeBinaryOcclusion;
            case kQueryHeapTypeTimestamp:
            case kQueryHeapTypeCopyQueueTimestamp:
            case kQueryHeapTypeXboxTimestampNoSync: return query_type == kQueryTypeTimestamp;
            case kQueryHeapTypePipelineStatistics: return query_type == kQueryTypePipelineStatistics;
            default: return false;
            }
        }

        void referenceQueryHeap(CommandListObj* self, QueryHeapObj* heap)
        {
            std::lock_guard lock(self->record_mutex);
            if (self->open && heap)
            {
                objectAddRef(heap->refCount());
                self->stream->referenced_queries.push_back(heap);
            }
        }

        void AME_WINABI list_begin_query(CommandListObj* self, QueryHeapObj* heap, uint32_t type, uint32_t index)
        {
            if (heap && index < heap->desc.count && type != kQueryTypeTimestamp &&
                queryMatchesHeap(heap->desc.type, type))
            {
                referenceQueryHeap(self, heap);
                record(self, {.op = Cmd::Kind::begin_query, .index = index, .count = type,
                              .a = reinterpret_cast<uint64_t>(heap)});
            }
        }

        void AME_WINABI list_end_query(CommandListObj* self, QueryHeapObj* heap, uint32_t type, uint32_t index)
        {
            if (heap && index < heap->desc.count && queryMatchesHeap(heap->desc.type, type))
            {
                referenceQueryHeap(self, heap);
                record(self, {.op = Cmd::Kind::end_query, .index = index, .count = type,
                              .a = reinterpret_cast<uint64_t>(heap)});
            }
        }

        void AME_WINABI list_resolve_query_data(CommandListObj* self, QueryHeapObj* heap, uint32_t type,
                                                uint32_t start, uint32_t count, ResourceObj* dst, uint64_t offset)
        {
            if (heap && dst && count && start <= heap->desc.count && count <= heap->desc.count - start &&
                queryMatchesHeap(heap->desc.type, type))
            {
                referenceQueryHeap(self, heap);
                record(self, {.op = Cmd::Kind::resolve_query, .index = start, .count = count, .xyz = {type, 0, 0},
                              .a = reinterpret_cast<uint64_t>(heap), .b = dst->va + offset});
            }
        }

        // xgs12_pc_xs.dll SetPredication emits SET_PREDICATION with the 64-bit predicate's address and the op in bit
        // 40; a null buffer ends predication. Its validation (8-byte alignment, extent) only reports.
        void AME_WINABI list_set_predication(CommandListObj* self, ResourceObj* buffer, uint64_t offset, uint32_t op)
        {
            record(self, {.op = Cmd::Kind::set_predication, .index = op, .a = buffer ? buffer->va + offset : 0});
        }

        void AME_WINABI list_barrier(CommandListObj* self, uint32_t groups, const BarrierGroup* /*g*/)
        {
            // Every image stays in GENERAL; layout transitions reduce to the global memory barrier.
            listResourceBarrier(self, groups, nullptr);
        }

        void AME_WINABI list_ignore_bool(CommandListObj* /*self*/, uint32_t /*value*/)
        {
            // SetPixelShaderDepthForceZOrderX: a hardware ordering hint.
        }

        void AME_WINABI list_set_sample_mask_x(CommandListObj* /*self*/, uint64_t /*quad_mask*/)
        {
            // OMSetSampleMaskX: a per-quad 16-sample mask; the PSO sample mask still applies.
        }

        void AME_WINABI list_set_shader_scratch_space_x(CommandListObj* /*self*/, GpuVa /*addr*/, uint64_t /*size*/,
                                                        uint32_t /*flags*/, uint32_t /*count*/)
        {
            // SetShaderScratchSpaceX: Vulkan manages shader spill/scratch memory internally.
        }

        void AME_WINABI list_set_shading_rate(CommandListObj* /*self*/, uint32_t /*rate*/, const uint32_t* /*combiners*/)
        {
            // Variable-rate shading is an optimisation; full rate is always correct.
        }

        const FunctionTable<slots::ID3D12GraphicsCommandList8>& listTableStorage()
        {
            using L = slots::ID3D12GraphicsCommandList;
            static const FunctionTable<slots::ID3D12GraphicsCommandList8> table = [] {
                FunctionTable<slots::ID3D12GraphicsCommandList8> t;
                addObjectMethods<CommandListObj>(t);
                t.impl<slots::ID3D12CommandList::GetType, &list_get_type>();
                t.impl<slots::ID3D12GraphicsCommandList::Close, &list_close>();
                t.impl<slots::ID3D12GraphicsCommandList::Reset, &list_reset>();
                t.impl<slots::ID3D12GraphicsCommandList::ClearState, &list_clear_state>();
                t.impl<slots::ID3D12GraphicsCommandList::Dispatch, &list_dispatch>();
                t.impl<slots::ID3D12GraphicsCommandList::CopyBufferRegion, &list_copy_buffer_region>();
                t.impl<slots::ID3D12GraphicsCommandList::CopyResource, &list_copy_resource>();
                t.impl<slots::ID3D12GraphicsCommandList::SetPipelineState, &list_set_pipeline_state>();
                t.impl<slots::ID3D12GraphicsCommandList::ResourceBarrier, &listResourceBarrier>();
                t.impl<slots::ID3D12GraphicsCommandList::SetDescriptorHeaps, &list_set_descriptor_heaps>();
                t.impl<slots::ID3D12GraphicsCommandList::SetComputeRootSignature, &list_set_compute_root_signature>();
                t.impl<slots::ID3D12GraphicsCommandList::SetComputeRootDescriptorTable, &list_set_compute_root_table>();
                t.impl<slots::ID3D12GraphicsCommandList::SetComputeRoot32BitConstant, &list_set_compute_root_constant>();
                t.impl<slots::ID3D12GraphicsCommandList::SetComputeRoot32BitConstants, &list_set_compute_root_constants>();
                t.impl<slots::ID3D12GraphicsCommandList::SetComputeRootConstantBufferView, &list_set_compute_root_va>();
                t.impl<slots::ID3D12GraphicsCommandList::SetComputeRootShaderResourceView, &list_set_compute_root_va>();
                t.impl<slots::ID3D12GraphicsCommandList::SetComputeRootUnorderedAccessView, &list_set_compute_root_va>();
                t.stub<slots::ID3D12GraphicsCommandList::SetMarker, &list_marker>();
                t.stub<slots::ID3D12GraphicsCommandList::BeginEvent, &list_marker>();
                t.stub<slots::ID3D12GraphicsCommandList::EndEvent, &list_end_event>();
                t.impl<slots::ID3D12GraphicsCommandList::CopyMemoryToMemoryX, &list_copy_memory_x>();
                t.impl<slots::ID3D12GraphicsCommandList::DispatchX, &list_dispatch_x>();
                t.impl<slots::ID3D12GraphicsCommandList::CopyResourceX, &list_copy_resource_x>();
                t.impl<slots::ID3D12GraphicsCommandList6::SyncTopOfPipeX, &list_sync_x>();
                t.impl<slots::ID3D12GraphicsCommandList6::SyncBottomOfPipeX, &list_sync_x>();
                t.impl<slots::ID3D12GraphicsCommandList6::ResetX, &list_reset_x>();
                t.impl<slots::ID3D12GraphicsCommandList8::AllocateFromCommandAllocatorX,
                       &list_allocate_from_command_allocator_x>();
                t.impl<slots::ID3D12GraphicsCommandList6::ResourceBarrierX, &list_resource_barrier_x>();
                t.impl<slots::ID3D12GraphicsCommandList::SetGraphicsRootSignature, &list_set_graphics_root_signature>();
                t.impl<slots::ID3D12GraphicsCommandList::SetGraphicsRootDescriptorTable, &list_set_graphics_root_table>();
                t.impl<slots::ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstant, &list_set_graphics_root_constant>();
                t.impl<slots::ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstants, &list_set_graphics_root_constants>();
                t.impl<slots::ID3D12GraphicsCommandList::SetGraphicsRootConstantBufferView, &list_set_graphics_root_va>();
                t.impl<slots::ID3D12GraphicsCommandList::SetGraphicsRootShaderResourceView, &list_set_graphics_root_va>();
                t.impl<slots::ID3D12GraphicsCommandList::SetGraphicsRootUnorderedAccessView, &list_set_graphics_root_va>();
                t.impl<slots::ID3D12GraphicsCommandList::IASetPrimitiveTopology, &list_ia_set_primitive_topology>();
                t.impl<slots::ID3D12GraphicsCommandList::RSSetViewports, &list_rs_set_viewports>();
                t.impl<slots::ID3D12GraphicsCommandList::RSSetScissorRects, &list_rs_set_scissor_rects>();
                t.impl<slots::ID3D12GraphicsCommandList::OMSetBlendFactor, &list_om_set_blend_factor>();
                t.impl<slots::ID3D12GraphicsCommandList::OMSetStencilRef, &list_om_set_stencil_ref>();
                t.impl<slots::ID3D12GraphicsCommandList::OMSetDepthBoundsX, &list_om_set_depth_bounds_x>();
                t.impl<slots::ID3D12GraphicsCommandList::IASetIndexBuffer, &list_ia_set_index_buffer>();
                t.impl<slots::ID3D12GraphicsCommandList::IASetVertexBuffers, &list_ia_set_vertex_buffers>();
                t.impl<slots::ID3D12GraphicsCommandList::OMSetRenderTargets, &list_om_set_render_targets>();
                t.impl<slots::ID3D12GraphicsCommandList::ClearRenderTargetView, &list_clear_render_target_view>();
                t.impl<slots::ID3D12GraphicsCommandList::ClearDepthStencilView, &list_clear_depth_stencil_view>();
                t.impl<slots::ID3D12GraphicsCommandList::ClearUnorderedAccessViewUint, &list_clear_uav_uint>();
                t.impl<slots::ID3D12GraphicsCommandList::ClearUnorderedAccessViewFloat, &list_clear_uav_float>();
                t.impl<slots::ID3D12GraphicsCommandList::KickoffX, &list_kickoff_x>();
                t.stub<slots::ID3D12GraphicsCommandList::DriverHintX, &list_driver_hint_x>();
                t.impl<slots::ID3D12GraphicsCommandList::DrawInstanced, &list_draw_instanced>();
                t.impl<slots::ID3D12GraphicsCommandList::DrawIndexedInstanced, &list_draw_indexed_instanced>();
                t.impl<slots::ID3D12GraphicsCommandList::ExecuteIndirect, &list_execute_indirect>();
                t.impl<slots::ID3D12GraphicsCommandList::CopyTextureRegion, &list_copy_texture_region>();
                t.impl<slots::ID3D12GraphicsCommandList::CopyTextureRegionX, &listCopyTextureRegionX>();
                t.impl<slots::ID3D12GraphicsCommandList::Write32BitValueBottomOfPipeX, &list_write32_bop_x>();
                t.impl<slots::ID3D12GraphicsCommandList::Write64BitValueBottomOfPipeX, &list_write64_bop_x>();
                t.impl<slots::ID3D12GraphicsCommandList::Wait32BitValueX, &listWait32X>();
                t.impl<slots::ID3D12GraphicsCommandList::Wait64BitValueX, &list_wait64_x>();
                t.impl<slots::ID3D12GraphicsCommandList::Write32BitValueTopOfPipeX, &listWrite32BitValueTopOfPipeX>();
                t.impl<slots::ID3D12GraphicsCommandList::Write64BitValueTopOfPipeX, &listWrite64BitValueTopOfPipeX>();
                t.impl<slots::ID3D12GraphicsCommandList::Write32BitValueBottomOfShaderX,
                       &listWrite32BitValueBottomOfShaderX>();
                t.impl<slots::ID3D12GraphicsCommandList6::Write32BitValueBottomOfPipe2X,
                       &listWrite32BitValueBottomOfPipe2X>();
                t.impl<slots::ID3D12GraphicsCommandList6::Write64BitValueBottomOfPipe2X,
                       &listWrite64BitValueBottomOfPipe2X>();
                t.stub<slots::ID3D12GraphicsCommandList::SetPixelShaderDepthForceZOrderX, &list_ignore_bool>();
                t.impl<slots::ID3D12GraphicsCommandList::BeginQuery, &list_begin_query>();
                t.impl<slots::ID3D12GraphicsCommandList::EndQuery, &list_end_query>();
                t.impl<slots::ID3D12GraphicsCommandList::ResolveQueryData, &list_resolve_query_data>();
                t.impl<slots::ID3D12GraphicsCommandList::SetPredication, &list_set_predication>();
                t.stub<slots::ID3D12GraphicsCommandList5::RSSetShadingRate, &list_set_shading_rate>();
                t.impl<slots::ID3D12GraphicsCommandList6::DispatchMesh, &list_dispatch_mesh>();
                t.stub<slots::ID3D12GraphicsCommandList6::SetShaderScratchSpaceX, &list_set_shader_scratch_space_x>();
                t.stub<slots::ID3D12GraphicsCommandList6::OMSetSampleMaskX, &list_set_sample_mask_x>();
                t.impl<slots::ID3D12GraphicsCommandList7::Barrier, &list_barrier>();
                static_assert(L::Dispatch == 14);
                return t;
            }();
            return table;
        }

        void AME_WINABI queue_execute_command_lists(CommandQueueObj* self, uint32_t count, CommandListObj* const* lists)
        {
            if (count && lists)
            {
                executeCommandLists(*self, count, lists);
            }
        }

        void AME_WINABI queue_execute_command_lists_2x(CommandQueueObj* self, uint32_t count,
                                                       CommandListObj* const* lists, uint64_t /*token*/,
                                                       uint32_t /*flags*/)
        {
            queue_execute_command_lists(self, count, lists);
        }

        Hresult AME_WINABI queue_signal(CommandQueueObj* self, FenceObj* fence, uint64_t value)
        {
            if (!fence || !fence->value_mirror)
            {
                return kHrInvalidArg;
            }
            const uint64_t mirror_va = reinterpret_cast<uint64_t>(fence->value_mirror);
            const uint64_t entry_id = noteSnapshottedWrite(self->vq_id, mirror_va, value, sizeof(uint64_t));
            objectAddRef(fence->refCount());
            submitOnCommandQueue(*self, [self, fence, value, mirror_va, entry_id] {
                VkBackend& vk = *self->dev->vk;
                VkQueueState& q = *self->queue;
                std::lock_guard lock(q.submit_mutex);
                // Open first: an import retired between the resolve and beginCommands() would take a mark that
                // misses this submission.
                VkCommandBuffer cb = vk.beginCommands(q);
                const auto mirror = cb != VK_NULL_HANDLE ? vk.resolve(mirror_va, sizeof(uint64_t)) : std::nullopt;
                if (!mirror)
                {
                    vk.discardCommands(q, std::exchange(cb, VK_NULL_HANDLE));
                }
                const bool gpu_write = (cb != VK_NULL_HANDLE);
                noteTranslatedWrite(entry_id, mirror_va, gpu_write);
                const uint64_t vq_pt = self->vq_submitted.fetch_add(1, std::memory_order_relaxed) + 1;
                const std::pair<VkSemaphore, uint64_t> sig{self->vq_timeline, vq_pt};
                const std::pair<uint64_t, uint64_t> entry_va{entry_id, mirror_va};
                if (gpu_write)
                {
                    recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                    vkCmdUpdateBuffer(cb, mirror->buffer, mirror->offset, sizeof(value), &value);
                    recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_HOST_BIT,
                                        VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT);
                    vkEndCommandBuffer(cb);
                    vk.submit(q, std::span(&cb, 1), std::exchange(self->waits, {}), std::span(&sig, 1),
                              [&vk, &q, cb, fence] {
                                  vk.freeCommands(q, cb);
                                  objRelease(fence);
                              });
                    promoteWritesToSubmitted(vk, std::span(&entry_va, 1), self->vq_timeline, vq_pt);
                }
                else
                {
                    const uint64_t done = vk.submit(q, {}, std::exchange(self->waits, {}), std::span(&sig, 1), {});
                    promoteWritesToSubmitted(vk, std::span(&entry_va, 1), self->vq_timeline, vq_pt);
                    runAfterSubmission(vk, q, done, [fence, value, entry_id, mirror_va] {
                        std::atomic_ref<uint64_t>(*fence->value_mirror).store(value, std::memory_order_release);
                        noteCpuWriteLanded(entry_id, mirror_va);
                        objRelease(fence);
                    });
                }
            });
            return kHrOk;
        }

        Hresult AME_WINABI queue_signal_x(CommandQueueObj* self, FenceObj* fence, uint64_t value, uint32_t /*flush*/)
        {
            return queue_signal(self, fence, value);
        }

        Hresult AME_WINABI queue_wait(CommandQueueObj* self, FenceObj* fence, uint64_t value)
        {
            if (!fence)
            {
                return kHrInvalidArg;
            }
            enqueueFenceWait(*self, *fence, value);
            return kHrOk;
        }

        // xgs12_pc_xs.dll D3d12GraphicsCommandQueue_Signal2X (0x180020210) is CFence::GpuSignal with the given
        // bottom-of-pipe cache actions followed by a kickoff; pSyncTopOfPipeParams is ignored. The driver itself
        // rejects the coherency flags a signal/wait pair already satisfies, and the rest are cache actions that the
        // timeline semaphore and host barrier of our signal submission cover.
        Hresult AME_WINABI queueSignal2X(CommandQueueObj* self, FenceObj* fence, uint64_t value,
                                           const void* /*bottom_of_pipe_sync*/, const void* /*top_of_pipe_sync*/)
        {
            return queue_signal(self, fence, value);
        }

        // D3d12GraphicsCommandQueue_WaitX (0x1800206a0): CFence::GpuWait (a WAIT_REG_MEM64 >= on the fence word) with
        // top-of-pipe cache actions after it is satisfied; those are covered by the semaphore wait.
        Hresult AME_WINABI queueWaitX(CommandQueueObj* self, FenceObj* fence, uint64_t value,
                                        const void* /*top_of_pipe_sync*/)
        {
            return queue_wait(self, fence, value);
        }

        Hresult AME_WINABI queue_get_timestamp_frequency(CommandQueueObj* self, uint64_t* freq)
        {
            if (!freq)
            {
                return kHrInvalidArg;
            }
            // Timestamps are the Vulkan device's ticks (10 ns on the Radeon, the console's 100 MHz clock).
            const double period = self->dev->vk->timestampPeriodNs();
            *freq = static_cast<uint64_t>(1e9 / (period > 0.0 ? period : 1.0));
            return kHrOk;
        }

        void AME_WINABI queue_get_desc(CommandQueueObj* self, CommandQueueDesc* out)
        {
            if (out)
            {
                *out = self->desc;
            }
        }

        void AME_WINABI queue_marker(CommandQueueObj* /*self*/, uint32_t /*meta*/, const void* /*data*/, uint32_t /*size*/)
        {
        }

        void AME_WINABI queue_end_event(CommandQueueObj* /*self*/)
        {
        }

        Hresult AME_WINABI queue_suspend_x(CommandQueueObj* self, uint32_t /*flags*/)
        {
            self->suspended = true;
            return kHrOk;
        }

        Hresult AME_WINABI queue_resume_x(CommandQueueObj* self)
        {
            self->suspended = false;
            return kHrOk;
        }
    } // namespace

    void CommandListStream::clear()
    {
        commands.clear();
        constants.clear();
        data.clear();
        for (PipelineStateObj* p : referenced_psos)
        {
            objRelease(p);
        }
        referenced_psos.clear();
        for (QueryHeapObj* q : referenced_queries)
        {
            objRelease(q);
        }
        referenced_queries.clear();
    }

    CommandListStream::~CommandListStream()
    {
        clear();
    }

    void CommandListObj::clearRecording()
    {
        if (!stream || stream.use_count() > 1)
        {
            stream = std::make_shared<CommandListStream>();
        }
        else
        {
            stream->clear();
        }
    }

    CommandListObj::~CommandListObj()
    {
        stream.reset();
    }

    const uint64_t* commandListTable() noexcept
    {
        return reinterpret_cast<const uint64_t*>(listTableStorage().address());
    }

    const uint64_t* commandQueueTable() noexcept
    {
        static const FunctionTable<slots::ID3D12CommandQueue> table = [] {
            FunctionTable<slots::ID3D12CommandQueue> t;
            addObjectMethods<CommandQueueObj>(t);
            t.impl<slots::ID3D12CommandQueue::ExecuteCommandLists, &queue_execute_command_lists>();
            t.stub<slots::ID3D12CommandQueue::SetMarker, &queue_marker>();
            t.stub<slots::ID3D12CommandQueue::BeginEvent, &queue_marker>();
            t.stub<slots::ID3D12CommandQueue::EndEvent, &queue_end_event>();
            t.impl<slots::ID3D12CommandQueue::Signal, &queue_signal>();
            t.impl<slots::ID3D12CommandQueue::Wait, &queue_wait>();
            t.impl<slots::ID3D12CommandQueue::GetTimestampFrequency, &queue_get_timestamp_frequency>();
            t.stub<slots::ID3D12CommandQueue::SuspendX, &queue_suspend_x>();
            t.stub<slots::ID3D12CommandQueue::ResumeX, &queue_resume_x>();
            t.impl<slots::ID3D12CommandQueue::SignalX, &queue_signal_x>();
            t.impl<slots::ID3D12CommandQueue::Signal2X, &queueSignal2X>();
            t.impl<slots::ID3D12CommandQueue::WaitX, &queueWaitX>();
            t.impl<slots::ID3D12CommandQueue::GetDesc, &queue_get_desc>();
            t.impl<slots::ID3D12CommandQueue::ExecuteCommandLists2X, &queue_execute_command_lists_2x>();
            t.impl<slots::ID3D12CommandQueue::CopyPageMappingsX, &queueCopyPageMappingsX>();
            t.impl<slots::ID3D12CommandQueue::ClearPageMappingsX, &queueClearPageMappingsX>();
            t.impl<slots::ID3D12CommandQueue::CopyPageMappingsBatchX, &queueCopyPageMappingsBatchX>();
            t.impl<slots::ID3D12CommandQueue::PresentX, &queuePresentX>();
            return t;
        }();
        return reinterpret_cast<const uint64_t*>(table.address());
    }

} // namespace ame::xbox::d3d12
