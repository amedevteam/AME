// Descriptor arenas, bindless heap sync, root/table/typed/address-table descriptors, and pending image uploads.

#include "xbox/d3d12/command_execute_internal.hpp"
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

    bool Translation::prepareBindless(const ExecState& st, bool need_res, bool need_smp, bool has_storage_writes)
    {
        if (!dev.bindless)
        {
            return false;
        }
        VkDeviceAddress next_res_pool = bound_res_pool;
        VkDeviceAddress next_smp_pool = bound_smp_pool;
        if (need_res)
        {
            const auto sr = dev.bindless->syncResourceHeap(st.resource_heap, bindless_sync_token, has_storage_writes,
                                                           pending, written, completions);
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
        const VkDeviceSize align = vk.minStorageBufferAlignment();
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
        VkGuestImage* img = dev.images->acquire(want, storage ? ImageRole::storage : ImageRole::sampled);
        if (!img)
        {
            return VK_NULL_HANDLE;
        }
        pending.emplace_back(img, !storage || !img->gpu_written);
        if (trace_draws)
        {
            traced_images.push_back(img);
        }
        if (storage)
        {
            written.push_back(img);
        }
        VkFormat format = textureViewFormat(t);
        if (b.atomic_image)
        {
            format = b.stype == shader::SampledType::i32 ? VK_FORMAT_R32_SINT : VK_FORMAT_R32_UINT;
        }
        else
        {
            format = numericViewFormat(format, classOf(b.stype));
        }
        // Mutable views must keep the image's texel size.
        const uint32_t image_bytes = vkFormatBytes(img->desc.format);
        if (format == VK_FORMAT_UNDEFINED || (image_bytes && vkFormatBytes(format) != image_bytes))
        {
            format = numericViewFormat(img->desc.format, classOf(b.stype));
        }
        const VkComponentMapping identity{};
        const VkComponentMapping comps = storage ? identity : textureViewComponents(t);
        const bool layered = t.type != kImgType3D;
        const uint32_t mip = t.base_level;
        const uint32_t mips = storage ? 1u : t.last_level - std::min(t.last_level, t.base_level) + 1u;
        const uint32_t layer = layered ? t.base_array : 0u;
        const uint32_t layers = layered ? t.depth - std::min(t.depth, t.base_array) + 1u : 1u;
        return dev.images->view(*img, viewTypeFor(b.dim), format, VK_IMAGE_ASPECT_COLOR_BIT, comps, mip, mips, layer,
                                layers);
    }

    // Writes one Vulkan descriptor decoded from an RDNA2 descriptor; null when it cannot be resolved. With
    // `typed_entry` (a typed buffer lowered to a storage buffer, or a runtime-stride one), the entry gets the
    // V# words (shader::typed_buffer_table_layout); it stays zero when the descriptor does not resolve. For a
    // lowered typed buffer a misaligned V# base is bound from the aligned address below it, and the entry
    // gets that byte offset.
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
        if (hw && buffer_kind && isPlausibleBufferDescriptor(hw, bd))
        {
            if (bd.va && bd.bytes && dev.isGpuAddressMapped(bd.va, bd.bytes))
            {
                auto r = vk.resolve(bd.va, bd.bytes);
                if (!r)
                {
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
                        // Imports start on a page, so the aligned address is still inside this one.
                        const VkDeviceSize delta =
                            b.runtime_stride ? 0 : addr.address % vk.minStorageBufferAlignment();
                        addr.address -= delta;
                        addr.range += delta;
                        typed_entry[0] = hw[1];
                        typed_entry[1] = hw[2];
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
                        static std::atomic<bool> logged{false};
                        logOnce(logged, "buffer descriptor 0x%llX unusable (misaligned or no texel buffer)",
                                static_cast<unsigned long long>(bd.va));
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
                sampler = dev.images->sampler(key, info);
                resolved = sampler != VK_NULL_HANDLE;
            }
        }
        else if (hw && !buffer_kind)
        {
            image.imageView = imageView(b, hw);
            resolved = image.imageView != VK_NULL_HANDLE;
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
    // while root SRVs/UAVs (such as mesh vertex/index buffers) can span multi-megabyte allocations.
    void Translation::writeRootDescriptor(uint8_t* dst, const RootState& roots, const shader::NativeProgram& program,
                                          const shader::ResourceBinding& b, uint64_t va)
    {
        const VkDescriptorType type = vkDescriptorType(b.kind);
        const size_t size = descriptorSize(type);
        VkDescriptorAddressInfoEXT addr{};
        addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
        if (va && type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
        {
            constexpr uint64_t kPage = 64 * 1024;
            constexpr uint64_t kMaxRootXmemScan = 64ull << 20;
            const bool cbv = isRootCbv(roots, program, b);
            const uint64_t limit = cbv ? kPage : static_cast<uint64_t>(vk.maxStorageBufferRange());
            std::array<uint64_t, 6> candidates{};
            size_t n_cand = 0;
            auto add_candidate = [&](uint64_t r) {
                if (r == 0u)
                {
                    return;
                }
                r = std::min(r, limit);
                for (size_t i = 0; i < n_cand; ++i)
                {
                    if (candidates[i] == r)
                    {
                        return;
                    }
                }
                if (n_cand < candidates.size())
                {
                    candidates[n_cand++] = r;
                }
            };
            if (const uint64_t buf_tail = dev.bufferTailAt(va); buf_tail != 0u)
            {
                add_candidate(buf_tail);
            }
            if (!cbv)
            {
                if (const uint64_t imp_tail = vk.importedTailAt(va); imp_tail != 0u)
                {
                    add_candidate(imp_tail);
                }
                if (const uint64_t xmem_span = xmemMappedSpan(va, std::min(limit, kMaxRootXmemScan)); xmem_span > kPage)
                {
                    add_candidate(xmem_span);
                }
            }
            add_candidate(kPage);
            add_candidate(kPage - (va % kPage));
            add_candidate(4u);
            for (size_t i = 0; i < n_cand; ++i)
            {
                const uint64_t range = candidates[i];
                // Avoid probing 64 KiB across an unmapped XMem page boundary when the remaining mapped tail
                // of the current 64 KiB page will be tried immediately next.
                if (range == kPage && xmemRangeMappingState(va, range) == XmemMappingState::partial)
                {
                    continue;
                }
                if (auto r = vk.resolve(va, range))
                {
                    addr.address = r->address;
                    addr.range = range;
                    break;
                }
            }
        }
        if (addr.address == 0 || addr.address % vk.minStorageBufferAlignment() != 0)
        {
            if (addr.address != 0)
            {
                static std::atomic<bool> logged{false};
                logOnce(logged, "root descriptor VA 0x%llX is misaligned for a storage buffer",
                        static_cast<unsigned long long>(va));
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

    // The guest VA -> device address table of a program with raw global addresses. Those addresses can reach
    // any buffer resource, so every live one is imported first (each resolve after the first is a lookup).
    void Translation::writeAddressTable(uint8_t* dst, const shader::ResourceBinding& b)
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
                     backend_generation != dev.imported_backend_generation;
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
        std::vector<uint64_t> failed;
        for (const auto& [va, size] : ranges)
        {
            if (!vk.resolve(va, size))
            {
                failed.push_back(va);
            }
        }
        for (const auto& [va, size] : heaps)
        {
            vk.resolve(va, size);
        }
        if (import)
        {
            std::lock_guard lock(dev.mutex);
            dev.imported_memory_generation = memory_generation;
            dev.imported_backend_generation = backend_generation;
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
        VkDeviceSize bytes = 0;
        const auto table = vk.addressTable(&bytes);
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
                writeAddressTable(set + offsets[i], b);
                continue;
            }
            if (b.is_typed_buffer_table)
            {
                table_index = i;
                continue;
            }
            if (b.is_root_descriptor)
            {
                writeRootDescriptor(set + offsets[i], roots, program, b, rootDescriptorVa(roots, program, b));
                continue;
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
        bool any = false;
        for (auto& [img, load] : pending)
        {
            any = any || dev.images->needsPrepare(*img, load);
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
            const VkImageCache::PrepareSplit* split_ptr = nullptr;
            if (allow_cut && split_queue && open_queries == 0)
            {
                split.max_tasks_per_chunk = split_draws != 0 ? 512u : 1024u;
                split.max_bytes_per_chunk = split_draws != 0 ? (32ull << 20) : (64ull << 20);
                split.split_cb = [this]() -> VkCommandBuffer {
                    ++piece_work;
                    return cut() ? cb : VK_NULL_HANDLE;
                };
                split_ptr = &split;
            }
            dev.images->prepareBatch(cb, pending, &completions, split_ptr);
            ++piece_work;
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
            img->loaded = true;
            img->gpu_written = true;
            touched.push_back(img);
        }
        written.clear();
    }
} // namespace ame::xbox::d3d12
