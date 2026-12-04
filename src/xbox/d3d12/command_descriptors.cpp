// Descriptor arenas, bindless heap sync, root/table/typed/address-table descriptors, and pending image uploads.

#include "xbox/d3d12/command_execute_internal.hpp"
#include "xbox/d3d12/native_rt.hpp"
#include "xbox/d3d12/texture_layout.hpp"
#include "xbox/hle_modules.hpp"

#include <algorithm>
#include <cstring>
#include <mutex>
#include <set>

namespace ame::xbox::d3d12
{
    namespace
    {
        VkImageViewType viewTypeFor(shader::ImageDim d) noexcept
        {
            switch (d)
            {
            case shader::ImageDim::d1: return VK_IMAGE_VIEW_TYPE_1D;
            case shader::ImageDim::d3: return VK_IMAGE_VIEW_TYPE_3D;
            case shader::ImageDim::cube: return VK_IMAGE_VIEW_TYPE_CUBE;
            case shader::ImageDim::d1_array: return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
            case shader::ImageDim::d2_array:
            case shader::ImageDim::d2_msaa_array: return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
            default: return VK_IMAGE_VIEW_TYPE_2D;
            }
        }

        FormatClass classOf(shader::SampledType t) noexcept
        {
            return t == shader::SampledType::u32 ? FormatClass::uint
                   : t == shader::SampledType::i32 ? FormatClass::sint
                                                   : FormatClass::fp;
        }
    } // namespace

    std::pair<uint8_t*, uint64_t> Translation::allocateSpill(uint64_t bytes)
    {
        const uint64_t aligned = (std::max<uint64_t>(bytes, 64u) + 63u) & ~uint64_t{63};
        if (spill_chunks.empty() || spill_chunks.back()->used + aligned > spill_chunks.back()->size)
        {
            auto chunk = dev.acquireSpillChunk(aligned);
            if (!chunk)
            {
                return {nullptr, 0u};
            }
            spill_chunks.push_back(std::move(chunk));
        }
        Device::SpillChunk& c = *spill_chunks.back();
        const uint64_t offset = c.used;
        c.used += aligned;
        uint8_t* ptr = c.base + offset;
        return {ptr, reinterpret_cast<uint64_t>(ptr)};
    }

    void Translation::bindDescriptorBuffers()
    {
        if (!arena)
        {
            return;
        }
        std::array<VkDescriptorBufferBindingInfoEXT, 3> bis{};
        uint32_t n = 0;
        bis[n].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
        bis[n].address = arena->address;
        bis[n].usage =
            VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT | VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
        ++n;
        res_pool_buf_index = 0;
        if (bound_res_pool != 0)
        {
            res_pool_buf_index = n;
            bis[n].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
            bis[n].address = bound_res_pool;
            bis[n].usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT;
            ++n;
        }
        smp_pool_buf_index = 0;
        if (bound_smp_pool != 0)
        {
            smp_pool_buf_index = n;
            bis[n].sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
            bis[n].address = bound_smp_pool;
            bis[n].usage = VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
            ++n;
        }
        vk.vkCmdBindDescriptorBuffersEXT(cb, n, bis.data());
    }

    bool Translation::prepareBindless(const ExecState& st, bool need_res, bool need_smp, bool has_storage_writes,
                                      const VkGuestImage* ds_written)
    {
        if (!dev.bindless)
        {
            return false;
        }
        VkDeviceAddress next_res_pool = bound_res_pool;
        VkDeviceAddress next_smp_pool = bound_smp_pool;
        std::optional<ImageLockPhase> phase{std::in_place, dev.images->mutex(),
                                            GpuProfileCpu::image_phase_bindless_sync};
        if (need_res)
        {
            const auto sr = dev.bindless->syncResourceHeap(st.resource_heap, bindless_sync_token, has_storage_writes,
                                                           pending, written, completions, ds_written, queuePoint());
            if (sr.pool_address == 0)
            {
                return false;
            }
            cur_res_indir_addr = sr.indir_address;
            cur_res_indir_size = sr.indir_size;
            next_res_pool = sr.pool_address;
        }
        if (need_smp)
        {
            const auto sr = dev.bindless->syncSamplerHeap(st.sampler_heap, bindless_sync_token, completions);
            if (sr.pool_address == 0)
            {
                return false;
            }
            cur_smp_indir_addr = sr.indir_address;
            cur_smp_indir_size = sr.indir_size;
            next_smp_pool = sr.pool_address;
        }
        phase.reset();
        // Flush bindless image uploads before allocating per-draw descriptors or spill chunks so large waves
        // can safely cut() across multiple Vulkan submissions without invalidating descriptor offsets.
        if (!pending.empty())
        {
            flushPendingImages(/*allow_cut=*/true);
        }
        bool rebind = false;
        if (need_res && bound_res_pool != next_res_pool)
        {
            bound_res_pool = next_res_pool;
            rebind = true;
        }
        if (need_smp && bound_smp_pool != next_smp_pool)
        {
            bound_smp_pool = next_smp_pool;
            rebind = true;
        }
        if (rebind && arena)
        {
            bindDescriptorBuffers();
        }
        return true;
    }

    // Ensures every set of a draw ({size, layout_size}) fits consecutively in the current descriptor arena so a
    // later stage cannot switch arenas behind an earlier stage's offset.
    bool Translation::reserveDescriptors(std::span<const std::pair<VkDeviceSize, VkDeviceSize>> sets)
    {
        const VkDeviceSize align = vk.descriptorSizes().offset_alignment;
        auto needed_end = [&](VkDeviceSize start) {
            VkDeviceSize pos = start;
            VkDeviceSize end = start;
            for (const auto& [size, layout_size] : sets)
            {
                const VkDeviceSize off = (pos + align - 1) / align * align;
                end = std::max(end, off + std::max(size, layout_size));
                pos = off + size;
            }
            return end;
        };
        if (arena && needed_end(arena->used) <= arena->size)
        {
            return true;
        }
        arena = vk.acquireArena(needed_end(0));
        if (!arena)
        {
            return false;
        }
        arenas.push_back(arena);
        bindDescriptorBuffers();
        return true;
    }

    // `size` bytes are written and taken from the arena; the set's whole layout (`layout_size`) must still
    // lie inside the buffer (VUID-vkCmdSetDescriptorBufferOffsetsEXT-pOffsets-08126), so the bindings a
    // shader never reads may overlap later sets.
    uint8_t* Translation::allocateDescriptors(VkDeviceSize size, VkDeviceSize layout_size, VkDeviceSize& offset)
    {
        const VkDeviceSize align = vk.descriptorSizes().offset_alignment;
        const VkDeviceSize span = std::max(size, layout_size);
        if (arena)
        {
            offset = (arena->used + align - 1) / align * align;
            if (offset + span <= arena->size)
            {
                arena->used = offset + size;
                return arena->mapped + offset;
            }
        }
        arena = vk.acquireArena(span);
        if (!arena)
        {
            return nullptr;
        }
        arenas.push_back(arena);
        bindDescriptorBuffers();
        offset = 0;
        arena->used = size;
        return arena->mapped;
    }

    // Shader-readable per-draw data (storage buffer arenas, released with the descriptor arenas).
    uint8_t* Translation::allocateData(VkDeviceSize size, VkDeviceAddress& address)
    {
        // At least 8: the data holds 64-bit values (addresses, generated command streams, 64-bit query results
        // vkCmdCopyQueryPoolResults must write at a multiple of 8), and RADV's storage buffer alignment is 4.
        const VkDeviceSize align = std::max<VkDeviceSize>(vk.minStorageBufferAlignment(), 8u);
        VkDeviceSize offset = data_arena ? (data_arena->used + align - 1) / align * align : 0;
        if (!data_arena || offset + size > data_arena->size)
        {
            data_arena = vk.acquireArena(size, true);
            if (!data_arena)
            {
                return nullptr;
            }
            arenas.push_back(data_arena);
            offset = 0;
        }
        data_arena->used = offset + size;
        address = data_arena->address + offset;
        return data_arena->mapped + offset;
    }

    size_t Translation::descriptorSize(VkDescriptorType t) const noexcept
    {
        return vk.descriptorSizes().of(t);
    }

    // T# -> a view of the shadow image at its VA, of the class the shader declared.
    VkImageView Translation::imageView(const shader::ResourceBinding& b, const uint32_t* hw)
    {
        TextureDescriptor t{};
        if (!isPlausibleTextureDescriptor(hw, t))
        {
            return VK_NULL_HANDLE;
        }
        const bool storage = b.kind == shader::ResourceKind::storage_image;
        const bool known = dev.isKnownTexture(t.va);
        const VkImageDesc want = dev.imageDescAt(t.va, &t);
        uint64_t span = want.layout && want.layout->size > 0 ? want.layout->size : 0u;
        if (span == 0u)
        {
            const uint32_t block = want.block_compressed ? 4u : 1u;
            const bool volume = want.type == VK_IMAGE_TYPE_3D;
            const uint32_t layers = volume ? 1u : std::max(1u, want.layers);
            const uint64_t bpe = std::max<uint64_t>(1u, want.texel_bytes);
            for (uint32_t m = 0; m < std::max(1u, want.mips); ++m)
            {
                const uint64_t w = (std::max(1u, want.width >> m) + block - 1u) / block;
                const uint64_t h = (std::max(1u, want.height >> m) + block - 1u) / block;
                const uint64_t z = volume ? std::max(1u, want.depth >> m) : 1u;
                const uint64_t mb = w * h * z * layers * bpe;
                span = span > UINT64_MAX - mb ? UINT64_MAX : span + mb;
            }
            span = std::max<uint64_t>(span, 256u);
        }
        const XmemMappingState map_state = xmemRangeMappingState(t.va, span);
        if (!known && map_state != XmemMappingState::full)
        {
            return VK_NULL_HANDLE;
        }
        if (known && map_state == XmemMappingState::unmapped)
        {
            return VK_NULL_HANDLE;
        }
        // writeSet() let go of it: the image lookups and the image's state take it.
        const std::lock_guard il(dev.images->mutex());
        VkGuestImage* img = dev.images->acquire(want, storage ? ImageRole::storage : ImageRole::sampled);
        if (!img)
        {
            return VK_NULL_HANDLE;
        }
        const bool stencil = (img->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 && isStencilTextureView(t);
        if (!storage && b.depth_compare && (img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0)
        {
            // Comparison sampling reads the depth/stencil image itself (no colour format, so no plane, supports
            // it): stores to its planes are copied back to it first.
            if (img->planes_newer != 0)
            {
                if (queueHasGraphics())
                {
                    endRendering();
                    dev.images->resolvePlanes(cb, *img, completions);
                }
                else
                {
                    static std::atomic<bool> logged{false};
                    logOnce(logged, "depth/stencil image 0x%llX compared on a queue without graphics before its "
                                    "planes are copied back: reads the older data",
                            static_cast<unsigned long long>(img->desc.va));
                }
            }
        }
        else
        {
            img = &dev.images->planeFor(*img, stencil, storage);
        }
        if (b.atomic64 && (vkFormatBytes(img->desc.format) != 8u ||
                           VkImageCache::resolvedViewFormat(*img, VK_FORMAT_R64_UINT) != VK_FORMAT_R64_UINT))
        {
            // A 64-bit atomic needs the texel viewed as one R64_UINT, which an image of another 64-bit format can
            // give (the same compatibility class) when it is mutable.
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true))
            {
                AME_LOG_WARN("d3d12_xs", "image 0x%llX (format %d) has no R64_UINT view for 64-bit image atomics: "
                                         "bound null",
                             static_cast<unsigned long long>(img->desc.va), static_cast<int>(img->desc.format));
            }
            return VK_NULL_HANDLE;
        }
        pending.emplace_back(img, !storage || !img->gpu_written);
        if (trace_draws || trace_dispatch)
        {
            traced_images.push_back(img);
        }
        if (storage)
        {
            written.push_back(img);
        }
        VkFormat format = textureViewFormat(t);
        FormatClass view_class = classOf(b.stype);
        if (!b.is_array && b.binding < 64u && ((class_bindings >> b.binding) & 1u) != 0u)
        {
            // An 8/16-bit integer texel only keeps its bits through an integer view, a normalized or 16-bit float one
            // its value only through a float view. The translation declared the class the program uses the texels
            // as; when the format needs the other one, the dispatch or draw binds the shader variant that declares
            // this binding with it.
            const FormatClass declared = view_class;
            view_class = requiredViewClass(format).value_or(declared);
            const uint64_t bit = uint64_t{1} << b.binding;
            const bool other = view_class != declared;
            image_classes.u32 = other && view_class == FormatClass::uint ? image_classes.u32 | bit : image_classes.u32 & ~bit;
            image_classes.i32 = other && view_class == FormatClass::sint ? image_classes.i32 | bit : image_classes.i32 & ~bit;
            image_classes.f32 = other && view_class == FormatClass::fp ? image_classes.f32 | bit : image_classes.f32 & ~bit;
        }
        if (b.atomic64)
        {
            format = VK_FORMAT_R64_UINT;
        }
        else if (b.atomic_image)
        {
            format = b.stype == shader::SampledType::i32 ? VK_FORMAT_R32_SINT : VK_FORMAT_R32_UINT;
        }
        else
        {
            format = numericViewFormat(format, view_class);
        }
        // Mutable views must keep the image's texel size.
        const uint32_t image_bytes = vkFormatBytes(img->desc.format);
        if (format == VK_FORMAT_UNDEFINED || (image_bytes && vkFormatBytes(format) != image_bytes))
        {
            format = numericViewFormat(img->desc.format, view_class);
        }
        const VkComponentMapping identity{};
        const VkComponentMapping comps = storage ? identity : stencil ? stencilViewComponents(t) : textureViewComponents(t);
        const bool stencil_aspect = !storage && stencil && !img->plane_of;
        const bool layered = t.type != kImgType3D;
        const uint32_t mip = t.base_level;
        const uint32_t mips = storage ? 1u : t.last_level - std::min(t.last_level, t.base_level) + 1u;
        const uint32_t layer = layered ? t.base_array : 0u;
        const uint32_t layers = layered ? t.depth - std::min(t.depth, t.base_array) + 1u : 1u;
        return dev.images->view(*img, viewTypeFor(b.dim), format,
                                stencil_aspect ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT, comps, mip,
                                mips, layer, layers);
    }

    // Writes one Vulkan descriptor decoded from an RDNA2 descriptor; null when it cannot be resolved. With
    // `typed_entry` (a typed buffer lowered to a storage buffer, a runtime-stride one or one with an offset entry),
    // the entry gets the V# words (shader::typed_buffer_table_layout); it stays zero when the descriptor does not
    // resolve. For a lowered typed buffer or an offset entry a misaligned V# base is bound from the aligned address
    // below it, and the entry gets that byte offset.
    void Translation::writeDescriptor(uint8_t* dst, const shader::ResourceBinding& b, const uint32_t* hw,
                                      uint32_t* typed_entry)
    {
        const VkDescriptorType type = vkDescriptorType(b.kind);
        const size_t size = descriptorSize(type);
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = type;
        VkDescriptorAddressInfoEXT addr{};
        addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
        VkDescriptorImageInfo image{};
        image.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        VkSampler sampler = VK_NULL_HANDLE;
        bool resolved = false;
        const bool buffer_kind = type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                                 type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER ||
                                 type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        // A buffer binding of a bindless array also covers heap slots that hold image descriptors (T#: word 3
        // TYPE [31:28] is 8 or more), which the shader never reads as buffers. A V#'s TYPE [31:30] is 0
        // (Mesa gfx10-rsrc.json); importing a T# or non-descriptor data read as a V# only costs time.
        BufferDescriptor bd{};
        const std::optional<BufferDrop> drop =
            hw && buffer_kind ? checkBufferDescriptor(hw, bd) : std::optional<BufferDrop>{};
        if (drop && (hw[0] | hw[1] | hw[2] | hw[3]) != 0u)
        {
            noteBufferDrop(*drop, bd.va);
        }
        if (hw && buffer_kind && !drop)
        {
            if (const uint64_t mapped = dev.mappedPrefix(bd.va, bd.bytes); mapped != bd.bytes)
            {
                noteBufferDrop(mapped ? BufferDrop::clamped : BufferDrop::unmapped, bd.va);
                bd.bytes = mapped;
            }
            if (bd.bytes != 0u)
            {
                if (trace_dispatch)
                {
                    traced_buffers.push_back(bd);
                }
                auto r = vk.resolve(bd.va, bd.bytes);
                if (!r)
                {
                    noteBufferDrop(BufferDrop::unresolved, bd.va);
                    static std::mutex m;
                    static std::set<uint64_t> seen;
                    std::lock_guard lock(m);
                    if (seen.insert(reinterpret_cast<uint64_t>(hw)).second && seen.size() < 64)
                    {
                        AME_LOG_WARN("d3d12_xs",
                                     "unresolved V# at %p: %08X %08X %08X %08X (kind %u, user data %u, table "
                                     "offset %u, array stride %u, runtime stride %d, program %016llx)",
                                     static_cast<const void*>(hw), hw[0], hw[1], hw[2], hw[3],
                                     static_cast<unsigned>(b.kind), b.user_data_dword, b.table_offset_bytes,
                                     b.array_stride_bytes, b.runtime_stride ? 1 : 0,
                                     set_program ? static_cast<unsigned long long>(
                                                       shader::programCodeHash(set_program->code))
                                                 : 0ull);
                    }
                }
                if (r)
                {
                    addr.address = r->address;
                    addr.range = bd.bytes;
                    if (typed_entry && type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
                    {
                        // Imports start on a page, so the aligned address is still inside this one. A runtime-stride
                        // binding without an offset entry does not add the offset.
                        const VkDeviceSize delta = b.runtime_stride && !b.offset_entry
                                                       ? 0
                                                       : addr.address % vk.minStorageBufferAlignment();
                        if (delta != 0u && b.offset_entry)
                        {
                            noteBufferDrop(BufferDrop::offset_bound, bd.va);
                        }
                        addr.address -= delta;
                        addr.range += delta;
                        typed_entry[0] = hw[1];
                        typed_entry[1] = boundNumRecords(hw, bd.bytes);
                        typed_entry[2] = hw[3];
                        typed_entry[3] = static_cast<uint32_t>(delta);
                    }
                    addr.format = type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ? VK_FORMAT_UNDEFINED
                                                                             : vkFormatFromGfx10(bd.format);
                    resolved = (addr.address % vk.minStorageBufferAlignment()) == 0 &&
                               (type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER ||
                                vk.texelBufferFormat(addr.format, type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER));
                    if (!resolved)
                    {
                        noteBufferDrop((addr.address % vk.minStorageBufferAlignment()) != 0 ? BufferDrop::misaligned
                                                                                            : BufferDrop::no_texel,
                                       bd.va);
                        if (typed_entry)
                        {
                            std::fill_n(typed_entry, shader::typed_buffer_table_layout::kEntryWords, 0u);
                        }
                    }
                }
            }
        }
        else if (hw && type == VK_DESCRIPTOR_TYPE_SAMPLER)
        {
            if (isPlausibleSamplerDescriptor(hw))
            {
                std::array<uint32_t, 8> key{hw[0], hw[1], hw[2], hw[3] & 0xC0000000u, 0u, 0u, 0u, 0u};
                VkSamplerReductionModeCreateInfo reduction{};
                VkSamplerCustomBorderColorCreateInfoEXT custom_border{};
                std::array<float, 4> border{};
                bool has_custom = false;
                if ((hw[3] >> 30) == 3u && vk.customBorderColor() &&
                    dev.lookupSamplerBorderColor(reinterpret_cast<uint64_t>(hw), hw[3] & 0xFFFu, border))
                {
                    std::memcpy(key.data() + 4, border.data(), sizeof(border));
                    has_custom = true;
                }
                const VkSamplerCreateInfo info = samplerInfoFromDescriptor(
                    key.data(), reduction, has_custom ? &custom_border : nullptr, has_custom ? &border : nullptr);
                {
                    const std::lock_guard il(dev.images->mutex());
                    sampler = dev.images->sampler(key, info);
                }
                resolved = sampler != VK_NULL_HANDLE;
            }
        }
        else if (hw && !buffer_kind)
        {
            image.imageView = imageView(b, hw);
            resolved = image.imageView != VK_NULL_HANDLE;
        }
        if (trace_dispatch && !resolved && !buffer_kind && type != VK_DESCRIPTOR_TYPE_SAMPLER)
        {
            TextureDescriptor t{};
            const bool plausible = hw && isPlausibleTextureDescriptor(hw, t);
            AME_LOG_INFO("d3d12_xs",
                         "trace: unresolved image binding (kind %u, user data %u, table +%u B, hw %p%s) va %011llx "
                         "%ux%u fmt %u known %d words %08X %08X %08X %08X %08X %08X %08X %08X",
                         static_cast<unsigned>(b.kind), b.user_data_dword, b.table_offset_bytes,
                         static_cast<const void*>(hw), plausible ? "" : " implausible",
                         static_cast<unsigned long long>(t.va), t.width, t.height, static_cast<unsigned>(t.format),
                         plausible ? static_cast<int>(dev.isKnownTexture(t.va)) : -1, hw ? hw[0] : 0u, hw ? hw[1] : 0u,
                         hw ? hw[2] : 0u, hw ? hw[3] : 0u, hw ? hw[4] : 0u, hw ? hw[5] : 0u, hw ? hw[6] : 0u,
                         hw ? hw[7] : 0u);
        }
        if (resolved)
        {
            switch (type)
            {
            case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: gi.data.pStorageBuffer = &addr; break;
            case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER: gi.data.pUniformTexelBuffer = &addr; break;
            case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER: gi.data.pStorageTexelBuffer = &addr; break;
            case VK_DESCRIPTOR_TYPE_SAMPLER: gi.data.pSampler = &sampler; break;
            case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE: gi.data.pSampledImage = &image; break;
            default: gi.data.pStorageImage = &image; break;
            }
        }
        else if (!vk.nullDescriptors() || type == VK_DESCRIPTOR_TYPE_SAMPLER)
        {
            std::memset(dst, 0, size);
            return;
        }
        // Unresolved bindings stay null (robustness2 nullDescriptor): reads return 0, writes are dropped.
        vk.vkGetDescriptorEXT(vk.device(), &gi, size, dst);
    }

    bool Translation::tableInHeap(uint64_t at, uint32_t bytes)
    {
        std::lock_guard lock(dev.mutex);
        for (const auto& [base, size] : dev.descriptor_heaps)
        {
            if (at >= base && bytes <= size && at - base <= size - bytes)
            {
                return true;
            }
        }
        static std::atomic<bool> logged{false};
        logOnce(logged, "descriptor table entry 0x%llX is outside every descriptor heap",
                static_cast<unsigned long long>(at));
        return false;
    }

    // The address a table-like root entry (table, resource heap, sampler heap) puts in user data.
    uint64_t Translation::tableBase(const ExecState& st, const RootState& roots, const shader::RootLayoutEntry& rl)
    {
        switch (rl.root_type)
        {
        case shader::root_entry::table:
            return rl.root_slot < roots.params.size() ? roots.params[rl.root_slot].table : 0;
        case shader::root_entry::resource_heap: return st.resource_heap;
        case shader::root_entry::sampler_heap: return st.sampler_heap;
        default: return 0;
        }
    }

    bool Translation::isTableEntry(uint32_t root_type) noexcept
    {
        return root_type == shader::root_entry::table || root_type == shader::root_entry::resource_heap ||
               root_type == shader::root_entry::sampler_heap;
    }

    const uint32_t* Translation::tableDescriptor(const ExecState& st, const RootState& roots,
                                                 const shader::NativeProgram& program, const shader::ResourceBinding& b,
                                                 uint32_t element)
    {
        if (b.has_inline_desc)
        {
            return b.inline_desc.data();
        }
        if (b.is_fallback || b.is_oracle_builtin || b.is_root_descriptor)
        {
            return nullptr;
        }
        for (const auto& rl : program.root_layout)
        {
            if (isTableEntry(rl.root_type) && rl.first_user_data_dword == b.user_data_dword)
            {
                const uint64_t base = tableBase(st, roots, rl);
                if (base == 0)
                {
                    return nullptr;
                }
                uint32_t offset = b.table_offset_bytes;
                if (table_remaps)
                {
                    for (const TableRemap& r : *table_remaps)
                    {
                        if (r.user_data_dword == b.user_data_dword && r.from_bytes == offset)
                        {
                            offset = r.to_bytes;
                            break;
                        }
                    }
                }
                const uint64_t at = base + offset + uint64_t(element) * b.array_stride_bytes;
                const uint32_t desc_bytes = std::clamp<uint32_t>(uint32_t(b.descriptor_dwords) * 4u, 16u, 32u);
                return tableInHeap(at, desc_bytes) ? reinterpret_cast<const uint32_t*>(at) : nullptr;
            }
        }
        return nullptr;
    }

    // Root CBV/SRV/UAV: the VA the root argument holds, plus the binding's constant offset.
    uint64_t Translation::rootDescriptorVa(const RootState& roots, const shader::NativeProgram& program,
                                           const shader::ResourceBinding& b)
    {
        for (const auto& rl : program.root_layout)
        {
            if (rl.root_type == shader::root_entry::descriptor && rl.first_user_data_dword == b.user_data_dword)
            {
                if (rl.root_slot >= roots.params.size() || roots.params[rl.root_slot].va == 0)
                {
                    return 0;
                }
                return roots.params[rl.root_slot].va + b.table_offset_bytes;
            }
        }
        return 0;
    }

    bool Translation::isRootCbv(const RootState& roots, const shader::NativeProgram& program,
                                const shader::ResourceBinding& b) const noexcept
    {
        if (b.kind == shader::ResourceKind::ssbo_rw)
        {
            return false;
        }
        for (const auto& rl : program.root_layout)
        {
            if (rl.root_type == shader::root_entry::descriptor && rl.first_user_data_dword == b.user_data_dword)
            {
                if (roots.root_signature && rl.root_slot < roots.root_signature->layout.parameters.size())
                {
                    return roots.root_signature->layout.parameters[rl.root_slot].type == kRootParameterTypeCbv;
                }
                break;
            }
        }
        for (const auto& u : program.used_resources)
        {
            if (u.root_type == shader::root_entry::descriptor && u.first_user_data_dword == b.user_data_dword)
            {
                return u.resource_type == 1u; // 0 = SRV, 1 = CBV, 3 = UAV
            }
        }
        return false;
    }

    // A storage buffer at a root VA. Root descriptors carry no size in D3D12: CBVs are bounded by 64 KiB,
    // while root SRVs/UAVs (such as mesh vertex/index buffers) can span multi-megabyte allocations. With
    // `typed_entry` (shader::ResourceBinding::offset_entry) a VA off the storage buffer alignment is bound from the
    // aligned address below it, and word 3 of the entry gets the offset; without one such a VA binds null.
    void Translation::writeRootDescriptor(uint8_t* dst, const RootState& roots, const shader::NativeProgram& program,
                                          const shader::ResourceBinding& b, uint64_t va, uint32_t* typed_entry)
    {
        const VkDescriptorType type = vkDescriptorType(b.kind);
        const size_t size = descriptorSize(type);
        VkDescriptorAddressInfoEXT addr{};
        addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
        if (va && type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        {
            constexpr uint64_t kPage = 64 * 1024;
            constexpr uint64_t kMaxRootXmemScan = 64ull << 20;
            constexpr uint64_t kRootBoundaryMargin = 16ull << 20;
            const bool cbv = isRootCbv(roots, program, b);
            const uint64_t limit = cbv ? kPage : static_cast<uint64_t>(vk.maxStorageBufferRange());
            auto try_resolve = [&](uint64_t range) -> bool {
                if (range == 0u)
                {
                    return false;
                }
                range = std::min(range, limit);
                // Avoid probing 64 KiB across an unmapped XMem page boundary when the remaining mapped tail
                // of the current 64 KiB page will be tried immediately next.
                if (range == kPage && xmemRangeMappingState(va, range) == XmemMappingState::partial)
                {
                    return false;
                }
                if (auto r = vk.resolve(va, range))
                {
                    addr.address = r->address;
                    addr.range = range;
                    return true;
                }
                return false;
            };
            bool resolved = false;
            if (uint64_t buf_base = 0, buf_size = 0; dev.bufferRangeAt(va, buf_base, buf_size))
            {
                // The buffer is imported whole, as the address-table pass imports it: root descriptors at different
                // offsets of one buffer then share that import. Importing each tail [va, end) made a page list per
                // offset over scattered pages (150+ MiB pinned each, evicted and pinned again).
                (void)vk.resolve(buf_base, buf_size);
                resolved = try_resolve(buf_base + buf_size - va);
            }
            if (!resolved && !cbv)
            {
                if (const uint64_t imp_tail = vk.importedTailAt(va); imp_tail != 0u)
                {
                    resolved = try_resolve(imp_tail);
                }
            }
            if (!resolved && !cbv)
            {
                // Pre-import on a 64 MiB aligned grid cell so root SRVs/UAVs at different offsets inside the same
                // XMem pool share one disjoint import instead of creating sliding overlapping 64 MiB windows.
                const uint64_t fwd_cap = std::min(limit, kMaxRootXmemScan);
                const uint64_t xmem_span = xmemMappedSpan(va, fwd_cap);
                if (xmem_span > kPage)
                {
                    const uint64_t cell_base = va & ~(kMaxRootXmemScan - 1u);
                    const uint64_t cell_end = cell_base + kMaxRootXmemScan;
                    const bool near_end =
                        cell_end > va && (cell_end - va) < kRootBoundaryMargin && va + xmem_span > cell_end;
                    const uint64_t want_cell_size = near_end ? (kMaxRootXmemScan * 2u) : kMaxRootXmemScan;
                    if (const uint64_t cell_span = xmemMappedSpan(cell_base, want_cell_size);
                        cell_base + cell_span >= va + std::min(xmem_span, kPage))
                    {
                        if (vk.resolve(cell_base, cell_span))
                        {
                            const uint64_t range = std::min(cell_base + cell_span - va, limit);
                            resolved = try_resolve(range);
                        }
                    }
                    if (!resolved)
                    {
                        resolved = try_resolve(xmem_span);
                    }
                }
            }
            if (!resolved)
            {
                resolved = try_resolve(kPage) || try_resolve(kPage - (va % kPage)) || try_resolve(4u);
            }
            if (resolved)
            {
                // Pointers stored in or next to what a root descriptor names (a pool, a heap of placed buffers,
                // scratch carved out of one) lead to the rest of its allocation, so address tables cover the
                // allocation, at most kMaxRegionBytes of it around va.
                uint64_t region = va;
                uint64_t region_size = addr.range;
                if (uint64_t base = 0, size = 0; xmemAllocationRegion(va, base, size))
                {
                    const uint64_t half = raw_cells::kMaxRegionBytes / 2u;
                    const uint64_t cell = raw_cells::cellOf(va);
                    region = std::max(base, cell > half ? cell - half : 0u);
                    region_size = std::min(base + size, region + raw_cells::kMaxRegionBytes) - region;
                }
                dev.raw_cells.note(region, region_size);
            }
        }
        if (root_ranges)
        {
            root_ranges->push_back({b.user_data_dword, va, addr.address != 0 ? addr.range : 0u});
        }
        if (const VkDeviceSize delta = addr.address % vk.minStorageBufferAlignment();
            typed_entry && addr.address != 0 && delta != 0)
        {
            // Imports start on a page, so the aligned address is still inside this one.
            noteBufferDrop(BufferDrop::offset_bound, va);
            addr.address -= delta;
            addr.range = std::min<VkDeviceSize>(addr.range + delta, vk.maxStorageBufferRange());
            typed_entry[3] = static_cast<uint32_t>(delta);
        }
        if (addr.address == 0 || addr.address % vk.minStorageBufferAlignment() != 0)
        {
            if (addr.address != 0)
            {
                static std::atomic<bool> logged{false};
                logOnce(logged, "root descriptor VA 0x%llX is misaligned for a storage buffer",
                        static_cast<unsigned long long>(va));
                noteBufferDrop(BufferDrop::misaligned, va);
            }
            writeDescriptor(dst, b, nullptr);
            return;
        }
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = type;
        gi.data.pStorageBuffer = &addr;
        vk.vkGetDescriptorEXT(vk.device(), &gi, size, dst);
    }

    // The guest VA -> device address table over every live buffer resource, imported first (each resolve after
    // the first is a lookup): raw global addresses of programs and generated command streams can reach any.
    std::optional<VkGpuRange> Translation::guestAddressTable(VkDeviceSize& bytes)
    {
        std::vector<std::pair<uint64_t, uint64_t>> ranges;
        std::vector<std::pair<uint64_t, uint64_t>> heaps;
        const uint64_t backend_generation = vk.importRetireGeneration();
        uint64_t memory_generation = 0;
        bool import = false;
        {
            std::lock_guard lock(dev.mutex);
            memory_generation = dev.memory_generation;
            import = memory_generation != dev.imported_memory_generation ||
                     backend_generation != dev.imported_backend_generation ||
                     dev.raw_cells.generation() != dev.imported_raw_cells_generation;
        }
        if (import)
        {
            std::lock_guard lock(dev.mutex);
            for (const auto& [va, r] : dev.buffers)
            {
                if (!r.import_failed)
                {
                    ranges.emplace_back(va, r.size);
                }
            }
            // Programs also read descriptor words as data through the table (a V# base turned into a BVH
            // T#, s_load from a table address plus a dynamic offset). Only shader-visible heaps can be
            // reached, and those are the ones allocated below 4 GiB.
            for (const auto& h : dev.descriptor_heaps)
            {
                if (h.first + h.second <= (uint64_t{1} << 32))
                {
                    heaps.push_back(h);
                }
            }
        }
        // One coverage pass at a time: a table written while another thread still covers the ranges it took would
        // miss them.
        std::unique_lock cover_lock(dev.raw_cover_mutex, std::defer_lock);
        std::vector<raw_cells::Range> raw_ranges;
        uint64_t cells_generation = 0;
        if (import)
        {
            cover_lock.lock();
            cells_generation = dev.raw_cells.generation();
            raw_ranges = dev.raw_cells.takeDirty();
        }
        // Cluster strictly overlapping buffer ranges before resolving so placed/aliased buffers in the same heap
        // produce one import instead of overlapping imports that immediately retire each other. Fall back per-buffer
        // if a merged cluster fails to import.
        std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first < b.first : a.second > b.second;
        });
        std::vector<uint64_t> failed;
        constexpr uint64_t kMaxClusterBytes = 256ull << 20;
        for (size_t i = 0; i < ranges.size();)
        {
            const uint64_t cluster_start = ranges[i].first;
            uint64_t max_member = ranges[i].second;
            uint64_t cluster_end =
                ranges[i].second > UINT64_MAX - cluster_start ? UINT64_MAX : cluster_start + ranges[i].second;
            size_t j = i + 1;
            while (j < ranges.size() && ranges[j].first < cluster_end)
            {
                const uint64_t cand_end =
                    ranges[j].second > UINT64_MAX - ranges[j].first ? UINT64_MAX : ranges[j].first + ranges[j].second;
                const uint64_t next_end = std::max(cluster_end, cand_end);
                const uint64_t next_max = std::max(max_member, ranges[j].second);
                if (next_end - cluster_start > std::max(kMaxClusterBytes, next_max))
                {
                    break;
                }
                cluster_end = next_end;
                max_member = next_max;
                ++j;
            }
            if (j == i + 1)
            {
                if (!vk.resolve(ranges[i].first, ranges[i].second))
                {
                    failed.push_back(ranges[i].first);
                }
            }
            else if (!vk.resolve(cluster_start, cluster_end - cluster_start))
            {
                for (size_t k = i; k < j; ++k)
                {
                    if (!vk.resolve(ranges[k].first, ranges[k].second))
                    {
                        failed.push_back(ranges[k].first);
                    }
                }
            }
            i = j;
        }
        for (const auto& [va, size] : heaps)
        {
            vk.resolve(va, size);
        }
        std::vector<raw_cells::Range> uncovered;
        for (const auto& [va, size] : raw_ranges)
        {
            const auto missed = vk.cover(va, size);
            uncovered.insert(uncovered.end(), missed.begin(), missed.end());
        }
        if (!uncovered.empty())
        {
            dev.raw_cells.retryLater(uncovered);
        }
        if (!raw_ranges.empty())
        {
            static std::mutex stats_mutex;
            static uint64_t passes = 0, ranges = 0, bytes = 0, failed = 0;
            static raw_cells::Range failed_sample{};
            static auto logged = std::chrono::steady_clock::now();
            std::lock_guard lock(stats_mutex);
            ++passes;
            ranges += raw_ranges.size();
            failed += uncovered.size();
            if (!uncovered.empty())
            {
                failed_sample = uncovered.front();
            }
            for (const auto& r : raw_ranges)
            {
                bytes += r.second;
            }
            if (const auto now = std::chrono::steady_clock::now(); now - logged >= std::chrono::seconds(30))
            {
                char at[48] = "";
                if (failed != 0)
                {
                    std::snprintf(at, sizeof(at), " (last 0x%llX+0x%llX: ",
                                  static_cast<unsigned long long>(failed_sample.first),
                                  static_cast<unsigned long long>(failed_sample.second));
                }
                const std::string sample = failed != 0 ? at + xmemDescribe(failed_sample.first) + ")" : std::string{};
                AME_LOG_INFO("d3d12_xs",
                             "raw address coverage, last %lld s: %llu passes over %llu ranges (%.1f MiB), %llu failed%s",
                             static_cast<long long>(std::chrono::duration_cast<std::chrono::seconds>(now - logged).count()),
                             static_cast<unsigned long long>(passes), static_cast<unsigned long long>(ranges),
                             static_cast<double>(bytes) / (1024.0 * 1024.0), static_cast<unsigned long long>(failed),
                             sample.c_str());
                logged = now;
                passes = ranges = bytes = failed = 0;
            }
        }
        if (import)
        {
            std::lock_guard lock(dev.mutex);
            dev.imported_memory_generation = memory_generation;
            dev.imported_backend_generation = backend_generation;
            dev.imported_raw_cells_generation = cells_generation;
        }
        if (!failed.empty())
        {
            std::lock_guard lock(dev.mutex);
            for (const uint64_t va : failed)
            {
                if (auto it = dev.buffers.find(va); it != dev.buffers.end())
                {
                    it->second.import_failed = true;
                }
            }
        }
        return vk.addressTable(&bytes);
    }

    // The guest VA -> device address table of a program with raw global addresses.
    void Translation::writeAddressTable(uint8_t* dst, const shader::ResourceBinding& b)
    {
        VkDeviceSize bytes = 0;
        const auto table = guestAddressTable(bytes);
        if (!table)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "the guest address table (%s) could not be built; raw global addresses read 0",
                    vk.deviceName().c_str());
            writeDescriptor(dst, b, nullptr);
            return;
        }
        VkDescriptorAddressInfoEXT addr{};
        addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
        addr.address = table->address;
        addr.range = bytes;
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        gi.data.pStorageBuffer = &addr;
        vk.vkGetDescriptorEXT(vk.device(), &gi, descriptorSize(gi.type), dst);
    }

    void Translation::writeStorageBufferAt(uint8_t* dst, VkDeviceAddress address, VkDeviceSize range)
    {
        const size_t size = descriptorSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        VkDescriptorAddressInfoEXT addr{};
        addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
        if (address != 0 && range != 0)
        {
            addr.address = address;
            addr.range = range;
            gi.data.pStorageBuffer = &addr;
        }
        else if (!vk.nullDescriptors())
        {
            std::memset(dst, 0, size);
            return;
        }
        vk.vkGetDescriptorEXT(vk.device(), &gi, size, dst);
    }

    // Fills a descriptor set for `plan` and returns its offset in the bound arena (false when out of memory).
    bool Translation::writeSet(const ExecState& st, const RootState& roots, const shader::NativeProgram& program,
                               const shader::ResourcePlan& plan, VkDeviceSize extent, VkDeviceSize layout_size,
                               const std::vector<VkDeviceSize>& offsets, const std::vector<uint32_t>& counts,
                               VkDeviceSize& set_offset)
    {
        const ImageLockPhase phase(dev.images->mutex(), GpuProfileCpu::image_phase_tables);
        // Decoding the tables, resolving their buffers and writing descriptors use no image cache state: only the
        // image and sampler lookups take the lock (imageView, writeDescriptor). The images they take stay alive
        // until this translation's submission, as between commands (retired ones go after the next frame's marks).
        struct Relock
        {
            ImageCacheMutex& mutex;
            ~Relock() { mutex.lock(); }
        };
        ImageCacheMutex& images_mutex = dev.images->mutex();
        images_mutex.assertHeld();
        images_mutex.unlock();
        const Relock relock{images_mutex};
        set_program = &program;
        if (programs.empty() || programs.back() != &program)
        {
            programs.push_back(&program);
        }
        uint8_t* set = allocateDescriptors(std::max<VkDeviceSize>(extent, 1), layout_size, set_offset);
        if (!set)
        {
            return false;
        }
        using namespace shader::typed_buffer_table_layout;
        std::vector<uint32_t> typed_table(size_t{std::max(plan.typedTableEntries(), 1u)} * kEntryWords, 0u);
        size_t table_index = plan.bindings.size();
        size_t address_table_index = plan.bindings.size();
        for (size_t i = 0; i < plan.bindings.size(); ++i)
        {
            const auto& b = plan.bindings[i];
            if (b.is_array)
            {
                continue;
            }
            if (b.is_bindless_resource_indir)
            {
                writeStorageBufferAt(set + offsets[i], cur_res_indir_addr, cur_res_indir_size);
                continue;
            }
            if (b.is_bindless_sampler_indir)
            {
                writeStorageBufferAt(set + offsets[i], cur_smp_indir_addr, cur_smp_indir_size);
                continue;
            }
            const size_t stride = descriptorSize(vkDescriptorType(b.kind));
            if (b.is_address_table)
            {
                address_table_index = i;
                continue;
            }
            if (b.is_as_table)
            {
                writeTypedBufferTable(set + offsets[i], native_rt::asTableWords(dev));
                continue;
            }
            if (b.is_typed_buffer_table)
            {
                table_index = i;
                continue;
            }
            if (b.is_root_descriptor)
            {
                uint32_t* entry = b.offset_entry && b.typed_table_slot != UINT32_MAX
                                      ? &typed_table[size_t{b.typed_table_slot} * kEntryWords]
                                      : nullptr;
                writeRootDescriptor(set + offsets[i], roots, program, b, rootDescriptorVa(roots, program, b), entry);
                continue;
            }
            if (b.words_table_slot != UINT32_MAX)
            {
                if (const uint32_t* words = tableDescriptor(st, roots, program, b, 0))
                {
                    std::copy_n(words, b.descriptor_dwords, &typed_table[size_t{b.words_table_slot} * kEntryWords]);
                }
            }
            for (uint32_t e = 0; e < counts[i]; ++e)
            {
                uint32_t* entry = b.typed_table_slot != UINT32_MAX
                                      ? &typed_table[size_t{b.typed_table_slot + e} * kEntryWords]
                                      : nullptr;
                writeDescriptor(set + offsets[i] + e * stride, b, tableDescriptor(st, roots, program, b, e), entry);
            }
        }
        if (table_index < plan.bindings.size())
        {
            writeTypedBufferTable(set + offsets[table_index], typed_table);
        }
        // Last: the root descriptors above note the memory around them, which this dispatch's raw pointers may
        // already reach.
        if (address_table_index < plan.bindings.size())
        {
            writeAddressTable(set + offsets[address_table_index], plan.bindings[address_table_index]);
        }
        return true;
    }

    // The V# words of the typed buffers lowered to storage buffers, as a read-only storage buffer.
    void Translation::writeTypedBufferTable(uint8_t* dst, const std::vector<uint32_t>& words)
    {
        const VkDeviceSize bytes = words.size() * sizeof(uint32_t);
        VkDescriptorAddressInfoEXT addr{};
        addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
        uint8_t* data = allocateData(bytes, addr.address);
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        if (!data)
        {
            // Null: every typed access then reads 0 and drops stores.
            if (!vk.nullDescriptors())
            {
                std::memset(dst, 0, descriptorSize(gi.type));
                return;
            }
        }
        else
        {
            std::memcpy(data, words.data(), bytes);
            addr.range = bytes;
            gi.data.pStorageBuffer = &addr;
        }
        vk.vkGetDescriptorEXT(vk.device(), &gi, descriptorSize(gi.type), dst);
    }

    // User data as the console's driver loads it from the root arguments, indexed by FSSM user-data dword.
    // The translated code reads the root constants among it (ResourcePlan::userData); tables, heaps and
    // root descriptors are bound as descriptors instead, their addresses are kept for completeness.
    void Translation::userData(const ExecState& st, const RootState& roots, const shader::NativeProgram& program,
                               uint32_t* out, uint32_t dwords)
    {
        for (const auto& rl : program.root_layout)
        {
            const uint32_t d = rl.first_user_data_dword;
            if (d >= dwords)
            {
                continue;
            }
            const RootParamState* p = rl.root_slot < roots.params.size() ? &roots.params[rl.root_slot] : nullptr;
            switch (rl.root_type)
            {
            case shader::root_entry::constants:
                for (uint32_t k = 0; p && k < rl.user_sgprs && d + k < dwords && k < p->constants.size(); ++k)
                {
                    out[d + k] = p->constants[k];
                }
                break;
            case shader::root_entry::descriptor:
                if (p)
                {
                    out[d] = static_cast<uint32_t>(p->va);
                    if (d + 1 < dwords)
                    {
                        out[d + 1] = static_cast<uint32_t>(p->va >> 32);
                    }
                }
                break;
            case shader::root_entry::table:
            case shader::root_entry::resource_heap:
            case shader::root_entry::sampler_heap:
                // Shader-visible heaps live below 4 GiB, so the 32-bit table address is exact.
                out[d] = static_cast<uint32_t>(tableBase(st, roots, rl));
                break;
            default: // static samplers have no user data
                break;
            }
        }
    }

    // Uploads/initialises images collected while writing descriptors (needs to be outside rendering).
    void Translation::flushPendingImages(bool allow_cut)
    {
        const ImageLockPhase phase(dev.images->mutex(), allow_cut ? GpuProfileCpu::image_phase_bindless_upload
                                                                  : GpuProfileCpu::image_phase_table_upload);
        bool any = false;
        for (auto& [img, load] : pending)
        {
            any = any || dev.images->needsPrepare(*img, load, queuePoint());
        }
        if (any)
        {
            endRendering();
            // An upload overwrites an image earlier work in this submission may still sample or write (a
            // CPU-written image uploaded again), and the detile pass reads guest memory earlier copies and
            // dispatches may have written.
            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
            VkImageCache::PrepareSplit split{};
            split.allow_cpu_detile = !copies_written;
            split.before_submission = &before_submission;
            // Draws and dispatches hold the lock once. Descriptors written before of the images let go meanwhile
            // stay valid: those images may leave the cache, but are destroyed only after the next frame's marks.
            split.unlock_to_stage = &dev.images->mutex();
            const VkImageCache::PrepareSplit* split_ptr = split.allow_cpu_detile ? &split : nullptr;

            if (allow_cut && split_queue)
            {
                if (split.allow_cpu_detile)
                {
                    split.max_tasks_per_chunk = 4096u;
                    split.max_bytes_per_chunk = 32ull << 20;
                }
                else if (split_draws != 0)
                {
                    split.max_tasks_per_chunk = 512u;
                    split.max_bytes_per_chunk = 32ull << 20;
                }
                else
                {
                    split.max_tasks_per_chunk = 1024u;
                    split.max_bytes_per_chunk = 64ull << 20;
                }
                split.split_cb = [this]() -> VkCommandBuffer {
                    ++piece_work;
                    return cut() ? cb : VK_NULL_HANDLE;
                };
                split_ptr = &split;
            }
            dev.images->prepareBatch(cb, pending, &completions, split_ptr, queuePoint());
            ++piece_work;
            if (profile)
            {
                gpuProfileMark(*profile, cb, {.op = kGpuProfileUpload});
            }
            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        }
        pending.clear();
    }

    void Translation::flushPending()
    {
        flushPendingImages(/*allow_cut=*/false);
        for (VkGuestImage* img : written)
        {
            if (log_draws)
            {
                AME_LOG_INFO("d3d12_xs", "draw log: storage image %011llx %ux%u f%d",
                             static_cast<unsigned long long>(img->desc.va), img->desc.width, img->desc.height,
                             static_cast<int>(img->desc.format));
            }
            dev.images->stored(*img);
            touched.push_back(img);
        }
        written.clear();
    }
} // namespace ame::xbox::d3d12
