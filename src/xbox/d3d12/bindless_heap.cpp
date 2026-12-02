#include "xbox/d3d12/bindless_heap.hpp"

#include "common/log.hpp"
#include "shader/resource_tracker.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/gpu_profile.hpp"
#include "xbox/d3d12/vk_images.hpp"
#include "xbox/hle_modules.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>

namespace ame::xbox::d3d12
{
    namespace
    {
        constexpr uint32_t kChunkBytes = 256u * 1024u; // 8,192 resource slots or 16,384 sampler slots per watch

        uint32_t findHostVisibleMemory(VkPhysicalDevice phys, uint32_t type_bits) noexcept
        {
            VkPhysicalDeviceMemoryProperties mp{};
            vkGetPhysicalDeviceMemoryProperties(phys, &mp);
            const VkMemoryPropertyFlags want =
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            // Prefer host-local (non-device-local) memory so descriptor mirrors do not consume discrete VRAM.
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            {
                if (((type_bits >> i) & 1u) && (mp.memoryTypes[i].propertyFlags & want) == want &&
                    !(mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
                {
                    return i;
                }
            }
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            {
                if (((type_bits >> i) & 1u) && (mp.memoryTypes[i].propertyFlags & want) == want)
                {
                    return i;
                }
            }
            return UINT32_MAX;
        }

        VkImageViewType viewTypeFromTsharp(const TextureDescriptor& t, VkImageType img_type, uint32_t layers,
                                           bool storage) noexcept
        {
            VkImageViewType vt = VK_IMAGE_VIEW_TYPE_2D;
            switch (t.type)
            {
            case kImgType1D: vt = VK_IMAGE_VIEW_TYPE_1D; break;
            case kImgType1DArray: vt = VK_IMAGE_VIEW_TYPE_1D_ARRAY; break;
            case kImgType3D: vt = VK_IMAGE_VIEW_TYPE_3D; break;
            case kImgTypeCube:
                vt = storage ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                             : (layers > 6u ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE);
                break;
            case kImgType2DArray:
            case kImgType2DMsaaArray: vt = VK_IMAGE_VIEW_TYPE_2D_ARRAY; break;
            default: vt = VK_IMAGE_VIEW_TYPE_2D; break;
            }
            if (img_type == VK_IMAGE_TYPE_1D && vt != VK_IMAGE_VIEW_TYPE_1D && vt != VK_IMAGE_VIEW_TYPE_1D_ARRAY)
            {
                return layers > 1u ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
            }
            if (img_type == VK_IMAGE_TYPE_2D &&
                (vt == VK_IMAGE_VIEW_TYPE_1D || vt == VK_IMAGE_VIEW_TYPE_1D_ARRAY || vt == VK_IMAGE_VIEW_TYPE_3D))
            {
                return layers > 1u ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
            }
            if (img_type == VK_IMAGE_TYPE_3D && vt != VK_IMAGE_VIEW_TYPE_3D && vt != VK_IMAGE_VIEW_TYPE_2D &&
                vt != VK_IMAGE_VIEW_TYPE_2D_ARRAY)
            {
                return VK_IMAGE_VIEW_TYPE_3D;
            }
            return vt;
        }

        uint32_t vkFormatBytesLocal(VkFormat f) noexcept
        {
            switch (f)
            {
            case VK_FORMAT_R8_UNORM:
            case VK_FORMAT_R8_SNORM:
            case VK_FORMAT_R8_UINT:
            case VK_FORMAT_R8_SINT:
            case VK_FORMAT_R8_SRGB: return 1;
            case VK_FORMAT_R8G8_UNORM:
            case VK_FORMAT_R8G8_SNORM:
            case VK_FORMAT_R8G8_UINT:
            case VK_FORMAT_R8G8_SINT:
            case VK_FORMAT_R8G8_SRGB:
            case VK_FORMAT_R16_UNORM:
            case VK_FORMAT_R16_SNORM:
            case VK_FORMAT_R16_UINT:
            case VK_FORMAT_R16_SINT:
            case VK_FORMAT_R16_SFLOAT:
            case VK_FORMAT_D16_UNORM: return 2;
            case VK_FORMAT_R8G8B8A8_UNORM:
            case VK_FORMAT_R8G8B8A8_SNORM:
            case VK_FORMAT_R8G8B8A8_UINT:
            case VK_FORMAT_R8G8B8A8_SINT:
            case VK_FORMAT_R8G8B8A8_SRGB:
            case VK_FORMAT_B8G8R8A8_UNORM:
            case VK_FORMAT_B8G8R8A8_SRGB:
            case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            case VK_FORMAT_A2B10G10R10_UINT_PACK32:
            case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
            case VK_FORMAT_R16G16_UNORM:
            case VK_FORMAT_R16G16_SNORM:
            case VK_FORMAT_R16G16_UINT:
            case VK_FORMAT_R16G16_SINT:
            case VK_FORMAT_R16G16_SFLOAT:
            case VK_FORMAT_R32_UINT:
            case VK_FORMAT_R32_SINT:
            case VK_FORMAT_R32_SFLOAT:
            case VK_FORMAT_D32_SFLOAT: return 4;
            case VK_FORMAT_R16G16B16A16_UNORM:
            case VK_FORMAT_R16G16B16A16_SNORM:
            case VK_FORMAT_R16G16B16A16_UINT:
            case VK_FORMAT_R16G16B16A16_SINT:
            case VK_FORMAT_R16G16B16A16_SFLOAT:
            case VK_FORMAT_R32G32_UINT:
            case VK_FORMAT_R32G32_SINT:
            case VK_FORMAT_R32G32_SFLOAT: return 8;
            case VK_FORMAT_R32G32B32A32_UINT:
            case VK_FORMAT_R32G32B32A32_SINT:
            case VK_FORMAT_R32G32B32A32_SFLOAT: return 16;
            default: return 0;
            }
        }

        uint64_t estimateImageGuestSpan(const VkImageDesc& d) noexcept
        {
            if (d.layout && d.layout->size > 0)
            {
                return d.layout->size;
            }
            const uint32_t block = d.block_compressed ? 4u : 1u;
            const bool volume = d.type == VK_IMAGE_TYPE_3D;
            const uint32_t layers = volume ? 1u : std::max(1u, d.layers);
            const uint32_t mips = std::max(1u, d.mips);
            const uint64_t bpe = std::max<uint64_t>(1u, d.texel_bytes);
            uint64_t total = 0;
            for (uint32_t m = 0; m < mips; ++m)
            {
                const uint64_t w = (std::max(1u, d.width >> m) + block - 1u) / block;
                const uint64_t h = (std::max(1u, d.height >> m) + block - 1u) / block;
                const uint64_t z = volume ? std::max(1u, d.depth >> m) : 1u;
                const uint64_t mip_bytes = w * h * z * layers * bpe;
                if (total > UINT64_MAX - mip_bytes)
                {
                    return UINT64_MAX;
                }
                total += mip_bytes;
            }
            return std::max<uint64_t>(total, 256u);
        }

        bool slotInRanges(const std::vector<std::pair<uint32_t, uint32_t>>& ranges, uint32_t slot) noexcept
        {
            for (const auto& [lo, hi] : ranges)
            {
                if (slot < lo)
                {
                    return false;
                }
                if (slot < hi)
                {
                    return true;
                }
            }
            return false;
        }

        bool chunkFullyInRanges(const std::vector<std::pair<uint32_t, uint32_t>>& ranges, uint32_t first,
                                uint32_t count) noexcept
        {
            const uint32_t end = first + count;
            for (const auto& [lo, hi] : ranges)
            {
                if (first < lo)
                {
                    return false;
                }
                if (end <= hi)
                {
                    return true;
                }
            }
            return false;
        }
    } // namespace

    size_t BindlessHeapSystem::ResourceKeyHash::operator()(const ResourceKey& k) const noexcept
    {
        uint64_t h = 0xcbf29ce484222325ull ^ k.kind;
        for (uint32_t w : k.words)
        {
            h = (h ^ w) * 0x100000001b3ull;
        }
        return static_cast<size_t>(h);
    }

    size_t BindlessHeapSystem::SamplerKeyHash::operator()(const SamplerKey& k) const noexcept
    {
        uint64_t h = 0xcbf29ce484222325ull;
        for (uint32_t w : k.words)
        {
            h = (h ^ w) * 0x100000001b3ull;
        }
        return static_cast<size_t>(h);
    }

    BindlessHeapSystem::BindlessHeapSystem(Device& dev) : dev_(dev)
    {
        VkBackend& vk = *dev_.vk;
        texel_buffers_ = vk.shaderFeatures().texel_buffers;
        vk.setFaultScanSource([this](const VkBackend::FaultScanVisitor& visit) {
            const std::string name = "bindless resource pool (bindings at 0x" + [&] {
                std::string offsets;
                char hex[32];
                for (const VkDeviceSize o : res_binding_offsets_)
                {
                    std::snprintf(hex, sizeof(hex), "%llX ", static_cast<unsigned long long>(o));
                    offsets += hex;
                }
                return offsets;
            }() + ")";
            visit(name.c_str(), res_desc_buf_.mapped, static_cast<size_t>(res_desc_buf_.size));
        });
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(vk.physicalDevice(), &props);
        const auto& lim = props.limits;
        const uint32_t max_res =
            std::min({lim.maxDescriptorSetSampledImages, lim.maxDescriptorSetStorageImages,
                      lim.maxDescriptorSetStorageBuffers, lim.maxPerStageDescriptorSampledImages,
                      lim.maxPerStageDescriptorStorageImages, lim.maxPerStageDescriptorStorageBuffers});
        const uint32_t max_smp = std::min(lim.maxDescriptorSetSamplers, lim.maxPerStageDescriptorSamplers);
        res_pool_slots_ = std::max(2u, std::min(shader::bindless_layout::kDefaultResourcePoolSlots, max_res));
        smp_pool_slots_ = std::max(2u, std::min(shader::bindless_layout::kDefaultSamplerPoolSlots, max_smp));
        max_storage_buffer_range_ = std::max<VkDeviceSize>(lim.maxStorageBufferRange, 128u << 20);
        for (uint32_t f = 1; f < storage_image_formats_.size(); ++f)
        {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(vk.physicalDevice(), static_cast<VkFormat>(f), &fp);
            storage_image_formats_[f] = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) ? 1u : 0u;
        }
    }

    BindlessHeapSystem::~BindlessHeapSystem()
    {
        std::lock_guard lock(mutex_);
        for (auto& [va, m] : heaps_)
        {
            destroyHeapMirrorLocked(*m);
        }
        heaps_.clear();
        freeHostBuffer(res_desc_buf_);
        freeHostBuffer(res_typed_table_buf_);
        freeHostBuffer(smp_desc_buf_);
        freeHostBuffer(null_indir_buf_);
        if (dev_.vk && dev_.vk->device() != VK_NULL_HANDLE)
        {
            if (res_set_layout_ != VK_NULL_HANDLE)
            {
                vkDestroyDescriptorSetLayout(dev_.vk->device(), res_set_layout_, nullptr);
            }
            if (smp_set_layout_ != VK_NULL_HANDLE)
            {
                vkDestroyDescriptorSetLayout(dev_.vk->device(), smp_set_layout_, nullptr);
            }
        }
    }

    uint64_t BindlessHeapSystem::nextSyncToken() noexcept
    {
        return next_sync_token_.fetch_add(1u, std::memory_order_relaxed);
    }

    bool BindlessHeapSystem::allocHostBuffer(VkDeviceSize bytes, VkBufferUsageFlags usage, BindlessHostBuffer& out)
    {
        VkBackend& vk = *dev_.vk;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = std::max<VkDeviceSize>(bytes, 16);
        bi.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(vk.device(), &bi, nullptr, &out.buffer) != VK_SUCCESS)
        {
            return false;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(vk.device(), out.buffer, &req);
        const uint32_t mem_type = findHostVisibleMemory(vk.physicalDevice(), req.memoryTypeBits);
        if (mem_type == UINT32_MAX)
        {
            freeHostBuffer(out);
            return false;
        }
        VkMemoryAllocateFlagsInfo flags{};
        flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.pNext = &flags;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = mem_type;
        if (vkAllocateMemory(vk.device(), &ai, nullptr, &out.memory) != VK_SUCCESS)
        {
            freeHostBuffer(out);
            return false;
        }
        if (vkBindBufferMemory(vk.device(), out.buffer, out.memory, 0) != VK_SUCCESS)
        {
            freeHostBuffer(out);
            return false;
        }
        void* p = nullptr;
        if (vkMapMemory(vk.device(), out.memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS || !p)
        {
            freeHostBuffer(out);
            return false;
        }
        VkBufferDeviceAddressInfo addr{};
        addr.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        addr.buffer = out.buffer;
        out.address = vkGetBufferDeviceAddress(vk.device(), &addr);
        out.mapped = static_cast<uint8_t*>(p);
        out.size = bi.size;
        return true;
    }

    void BindlessHeapSystem::freeHostBuffer(BindlessHostBuffer& buf) noexcept
    {
        if (!dev_.vk || dev_.vk->device() == VK_NULL_HANDLE)
        {
            buf = {};
            return;
        }
        if (buf.buffer != VK_NULL_HANDLE)
        {
            vkDestroyBuffer(dev_.vk->device(), buf.buffer, nullptr);
        }
        if (buf.memory != VK_NULL_HANDLE)
        {
            vkFreeMemory(dev_.vk->device(), buf.memory, nullptr);
        }
        buf = {};
    }

    void BindlessHeapSystem::ensureLayoutsLocked()
    {
        if (res_set_layout_ != VK_NULL_HANDLE)
        {
            return;
        }
        VkBackend& vk = *dev_.vk;
        const VkShaderStageFlags stages = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT |
                                          (vk.meshShaders() ? VK_SHADER_STAGE_MESH_BIT_EXT : 0u);
        using namespace shader::bindless_layout;
        const uint32_t tb_count = texel_buffers_ ? res_pool_slots_ : 1u;
        const std::array<VkDescriptorSetLayoutBinding, 6> res_bindings{{
            {kBindingSampledImage, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, res_pool_slots_, stages, nullptr},
            {kBindingStorageImage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, res_pool_slots_, stages, nullptr},
            {kBindingStorageBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, res_pool_slots_, stages, nullptr},
            {kBindingUniformTexelBuffer, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, tb_count, stages, nullptr},
            {kBindingStorageTexelBuffer, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, tb_count, stages, nullptr},
            {kBindingTypedTable, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, stages, nullptr},
        }};
        VkDescriptorSetLayoutCreateInfo dl{};
        dl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        dl.bindingCount = static_cast<uint32_t>(res_bindings.size());
        dl.pBindings = res_bindings.data();
        if (vkCreateDescriptorSetLayout(vk.device(), &dl, nullptr, &res_set_layout_) == VK_SUCCESS)
        {
            vk.vkGetDescriptorSetLayoutSizeEXT(vk.device(), res_set_layout_, &res_layout_size_);
            for (uint32_t i = 0; i < res_bindings.size(); ++i)
            {
                vk.vkGetDescriptorSetLayoutBindingOffsetEXT(vk.device(), res_set_layout_, i, &res_binding_offsets_[i]);
            }
        }
        const VkDescriptorSetLayoutBinding smp_binding{kBindingSampler, VK_DESCRIPTOR_TYPE_SAMPLER, smp_pool_slots_,
                                                       stages, nullptr};
        dl.bindingCount = 1u;
        dl.pBindings = &smp_binding;
        if (vkCreateDescriptorSetLayout(vk.device(), &dl, nullptr, &smp_set_layout_) == VK_SUCCESS)
        {
            vk.vkGetDescriptorSetLayoutSizeEXT(vk.device(), smp_set_layout_, &smp_layout_size_);
            vk.vkGetDescriptorSetLayoutBindingOffsetEXT(vk.device(), smp_set_layout_, kBindingSampler,
                                                        &smp_binding_offset_);
        }
    }

    VkDescriptorSetLayout BindlessHeapSystem::resourceSetLayout()
    {
        std::lock_guard lock(mutex_);
        ensureLayoutsLocked();
        return res_set_layout_;
    }

    VkDescriptorSetLayout BindlessHeapSystem::samplerSetLayout()
    {
        std::lock_guard lock(mutex_);
        ensureLayoutsLocked();
        return smp_set_layout_;
    }

    bool BindlessHeapSystem::ensureNullIndirLocked()
    {
        if (null_indir_buf_.buffer != VK_NULL_HANDLE)
        {
            return true;
        }
        if (!allocHostBuffer(shader::bindless_layout::kIndirHeaderWords * sizeof(uint32_t),
                             VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, null_indir_buf_))
        {
            return false;
        }
        std::memset(null_indir_buf_.mapped, 0, null_indir_buf_.size);
        return true;
    }

    bool BindlessHeapSystem::ensureResourcePoolLocked()
    {
        if (res_desc_buf_.buffer != VK_NULL_HANDLE)
        {
            return true;
        }
        ensureLayoutsLocked();
        if (res_set_layout_ == VK_NULL_HANDLE)
        {
            return false;
        }
        const VkDeviceSize typed_bytes =
            VkDeviceSize(res_pool_slots_) * shader::typed_buffer_table_layout::kEntryWords * sizeof(uint32_t);
        if (!allocHostBuffer(res_layout_size_, VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT, res_desc_buf_) ||
            !allocHostBuffer(typed_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, res_typed_table_buf_))
        {
            freeHostBuffer(res_desc_buf_);
            freeHostBuffer(res_typed_table_buf_);
            return false;
        }
        std::memset(res_typed_table_buf_.mapped, 0, res_typed_table_buf_.size);

        VkBackend& vk = *dev_.vk;
        const auto& ds = vk.descriptorSizes();
        auto make_null = [&](VkDescriptorType type, std::vector<uint8_t>& out) {
            out.assign(ds.of(type), 0u);
            if (vk.nullDescriptors())
            {
                VkDescriptorGetInfoEXT gi{};
                gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                gi.type = type;
                vk.vkGetDescriptorEXT(vk.device(), &gi, out.size(), out.data());
            }
        };
        make_null(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, null_sampled_image_);
        make_null(VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, null_storage_image_);
        make_null(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, null_storage_buffer_);
        make_null(VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, null_uniform_texel_);
        make_null(VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, null_storage_texel_);

        auto fill_binding = [&](uint32_t binding, uint32_t count, const std::vector<uint8_t>& tmpl) {
            uint8_t* dst = res_desc_buf_.mapped + res_binding_offsets_[binding];
            const size_t stride = tmpl.size();
            for (uint32_t i = 0; i < count; ++i)
            {
                std::memcpy(dst + size_t(i) * stride, tmpl.data(), stride);
            }
        };
        using namespace shader::bindless_layout;
        const uint32_t tb_count = texel_buffers_ ? res_pool_slots_ : 1u;
        fill_binding(kBindingSampledImage, res_pool_slots_, null_sampled_image_);
        fill_binding(kBindingStorageImage, res_pool_slots_, null_storage_image_);
        fill_binding(kBindingStorageBuffer, res_pool_slots_, null_storage_buffer_);
        fill_binding(kBindingUniformTexelBuffer, tb_count, null_uniform_texel_);
        fill_binding(kBindingStorageTexelBuffer, tb_count, null_storage_texel_);

        // Binding 5: permanent pointer to res_typed_table_buf_.
        VkDescriptorAddressInfoEXT addr{};
        addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
        addr.address = res_typed_table_buf_.address;
        addr.range = res_typed_table_buf_.size;
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        gi.data.pStorageBuffer = &addr;
        vk.vkGetDescriptorEXT(vk.device(), &gi, ds.storage_buffer,
                              res_desc_buf_.mapped + res_binding_offsets_[kBindingTypedTable]);

        res_slots_.assign(res_pool_slots_, {});
        next_res_slot_ = 1u;
        last_pool_import_gen_ = vk.importRetireGeneration();
        AME_LOG_INFO("d3d12_xs",
                     "bindless resource pool: %u interned slots (%.1f MiB descriptors, %.1f MiB typed table)",
                     res_pool_slots_, static_cast<double>(res_desc_buf_.size) / (1024.0 * 1024.0),
                     static_cast<double>(res_typed_table_buf_.size) / (1024.0 * 1024.0));
        return true;
    }

    bool BindlessHeapSystem::ensureSamplerPoolLocked()
    {
        if (smp_desc_buf_.buffer != VK_NULL_HANDLE)
        {
            return true;
        }
        ensureLayoutsLocked();
        if (smp_set_layout_ == VK_NULL_HANDLE)
        {
            return false;
        }
        if (!allocHostBuffer(smp_layout_size_, VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT, smp_desc_buf_))
        {
            return false;
        }
        VkBackend& vk = *dev_.vk;
        const std::array<uint32_t, 4> zero_key{0u, 0u, 0u, 0u};
        VkSamplerReductionModeCreateInfo reduction{};
        const VkSamplerCreateInfo info = samplerInfoFromDescriptor(zero_key.data(), reduction);
        default_sampler_ = dev_.images->sampler(zero_key, info);
        default_sampler_desc_.assign(vk.descriptorSizes().sampler, 0u);
        if (default_sampler_ != VK_NULL_HANDLE)
        {
            VkDescriptorGetInfoEXT gi{};
            gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            gi.type = VK_DESCRIPTOR_TYPE_SAMPLER;
            gi.data.pSampler = &default_sampler_;
            vk.vkGetDescriptorEXT(vk.device(), &gi, default_sampler_desc_.size(), default_sampler_desc_.data());
        }
        uint8_t* dst = smp_desc_buf_.mapped + smp_binding_offset_;
        const size_t stride = default_sampler_desc_.size();
        for (uint32_t i = 0; i < smp_pool_slots_; ++i)
        {
            std::memcpy(dst + size_t(i) * stride, default_sampler_desc_.data(), stride);
        }
        smp_slots_.assign(smp_pool_slots_, {});
        next_smp_slot_ = 1u;
        return true;
    }

    void BindlessHeapSystem::writeNullResourceSlotLocked(uint32_t pool_slot)
    {
        using namespace shader::bindless_layout;
        std::memcpy(res_desc_buf_.mapped + res_binding_offsets_[kBindingSampledImage] +
                        size_t(pool_slot) * null_sampled_image_.size(),
                    null_sampled_image_.data(), null_sampled_image_.size());
        std::memcpy(res_desc_buf_.mapped + res_binding_offsets_[kBindingStorageImage] +
                        size_t(pool_slot) * null_storage_image_.size(),
                    null_storage_image_.data(), null_storage_image_.size());
        std::memcpy(res_desc_buf_.mapped + res_binding_offsets_[kBindingStorageBuffer] +
                        size_t(pool_slot) * null_storage_buffer_.size(),
                    null_storage_buffer_.data(), null_storage_buffer_.size());
        if (texel_buffers_)
        {
            std::memcpy(res_desc_buf_.mapped + res_binding_offsets_[kBindingUniformTexelBuffer] +
                            size_t(pool_slot) * null_uniform_texel_.size(),
                        null_uniform_texel_.data(), null_uniform_texel_.size());
            std::memcpy(res_desc_buf_.mapped + res_binding_offsets_[kBindingStorageTexelBuffer] +
                            size_t(pool_slot) * null_storage_texel_.size(),
                        null_storage_texel_.data(), null_storage_texel_.size());
        }
        std::memset(res_typed_table_buf_.mapped +
                        size_t(pool_slot) * shader::typed_buffer_table_layout::kEntryWords * sizeof(uint32_t),
                    0, shader::typed_buffer_table_layout::kEntryWords * sizeof(uint32_t));
    }

    void BindlessHeapSystem::writeNullSamplerSlotLocked(uint32_t pool_slot)
    {
        std::memcpy(smp_desc_buf_.mapped + smp_binding_offset_ + size_t(pool_slot) * default_sampler_desc_.size(),
                    default_sampler_desc_.data(), default_sampler_desc_.size());
    }

    void BindlessHeapSystem::addActiveImageSlotLocked(uint32_t pool_slot, VkImage handle, bool allow_uav)
    {
        if (active_image_slots_.insert(pool_slot).second && handle != VK_NULL_HANDLE)
        {
            ++active_image_handle_refs_[handle];
        }
        unready_image_slots_.insert(pool_slot);
        if (allow_uav)
        {
            active_uav_image_slots_.insert(pool_slot);
        }
    }

    void BindlessHeapSystem::removeActiveImageSlotLocked(uint32_t pool_slot)
    {
        if (active_image_slots_.erase(pool_slot) != 0)
        {
            const VkImage handle = res_slots_[pool_slot].image_handle;
            if (handle != VK_NULL_HANDLE)
            {
                if (auto it = active_image_handle_refs_.find(handle); it != active_image_handle_refs_.end())
                {
                    if (--it->second == 0u)
                    {
                        active_image_handle_refs_.erase(it);
                    }
                }
            }
        }
        unready_image_slots_.erase(pool_slot);
        unwatched_image_slots_.erase(pool_slot);
        active_uav_image_slots_.erase(pool_slot);
    }

    void BindlessHeapSystem::unindexResourceSlotVaLocked(uint32_t pool_slot)
    {
        ResourcePoolSlot& slot = res_slots_[pool_slot];
        if (slot.resource_va == 0u)
        {
            return;
        }
        const uint64_t span = slot.resource_end > slot.resource_va ? slot.resource_end - slot.resource_va : 0u;
        if (span > kLargeSlotSpan)
        {
            large_res_slots_.erase(pool_slot);
        }
        else
        {
            auto [first, last] = res_slots_by_va_.equal_range(slot.resource_va);
            for (auto it = first; it != last; ++it)
            {
                if (it->second == pool_slot)
                {
                    res_slots_by_va_.erase(it);
                    break;
                }
            }
        }
        slot.resource_va = 0;
        slot.resource_end = 0;
    }

    void BindlessHeapSystem::indexResourceSlotVaLocked(uint32_t pool_slot, uint64_t va, uint64_t end)
    {
        unindexResourceSlotVaLocked(pool_slot);
        if (va == 0u || end <= va)
        {
            return;
        }
        ResourcePoolSlot& slot = res_slots_[pool_slot];
        slot.resource_va = va;
        slot.resource_end = end;
        const uint64_t span = end - va;
        if (span > kLargeSlotSpan)
        {
            large_res_slots_.insert(pool_slot);
        }
        else
        {
            res_slots_by_va_.emplace(va, pool_slot);
            max_res_slot_span_ = std::max(max_res_slot_span_, span);
        }
    }

    bool BindlessHeapSystem::populateResourceSlotLocked(uint32_t pool_slot, const ResourceKey& key)
    {
        using namespace shader::bindless_layout;
        VkBackend& vk = *dev_.vk;
        ResourcePoolSlot& slot = res_slots_[pool_slot];
        removeActiveImageSlotLocked(pool_slot);
        unindexResourceSlotVaLocked(pool_slot);
        active_buffer_slots_.erase(pool_slot);
        stale_res_slots_.erase(pool_slot);
        slot.buffer_address = 0;
        slot.image_va = 0;
        slot.image_width = 0;
        slot.image_height = 0;
        slot.image_handle = VK_NULL_HANDLE;
        slot.allow_uav = false;
        slot.stale = false;
        slot.destroyed = false;
        writeNullResourceSlotLocked(pool_slot);

        const uint32_t* hw = key.words.data();
        if (key.kind == 1u)
        {
            // Buffer V#. Verify RDNA2 V# invariants and that the target range lies inside mapped GPU-visible guest
            // memory before calling vk.resolve(), so non-descriptor data (floats, free-list pointers, uninitialized
            // slots) in a shader-visible descriptor heap never triggers bogus host-memory imports.
            BufferDescriptor bd{};
            if (!isPlausibleBufferDescriptor(hw, bd) || !dev_.isGpuAddressMapped(bd.va, bd.bytes))
            {
                return false;
            }
            auto r = vk.resolve(bd.va, bd.bytes);
            if (!r)
            {
                return false;
            }
            indexResourceSlotVaLocked(pool_slot, bd.va, bd.va > UINT64_MAX - bd.bytes ? UINT64_MAX : bd.va + bd.bytes);
            slot.buffer_address = r->address;
            active_buffer_slots_.insert(pool_slot);

            // Storage buffer descriptor (aligned down for lowered typed buffer table).
            const VkDeviceSize align = vk.minStorageBufferAlignment();
            const VkDeviceSize delta = r->address % align;
            VkDescriptorAddressInfoEXT addr{};
            addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
            addr.address = r->address - delta;
            addr.range = std::min<VkDeviceSize>(bd.bytes + delta, max_storage_buffer_range_);
            VkDescriptorGetInfoEXT gi{};
            gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            gi.data.pStorageBuffer = &addr;
            vk.vkGetDescriptorEXT(vk.device(), &gi, null_storage_buffer_.size(),
                                  res_desc_buf_.mapped + res_binding_offsets_[kBindingStorageBuffer] +
                                      size_t(pool_slot) * null_storage_buffer_.size());

            auto* typed_entry = reinterpret_cast<uint32_t*>(
                res_typed_table_buf_.mapped +
                size_t(pool_slot) * shader::typed_buffer_table_layout::kEntryWords * sizeof(uint32_t));
            typed_entry[0] = hw[1];
            typed_entry[1] = hw[2];
            typed_entry[2] = hw[3];
            typed_entry[3] = static_cast<uint32_t>(delta);

            if (texel_buffers_ && (r->address % align) == 0)
            {
                const VkFormat fmt = vkFormatFromGfx10(bd.format);
                VkDescriptorAddressInfoEXT tb_addr{};
                tb_addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                tb_addr.address = r->address;
                tb_addr.range = bd.bytes;
                tb_addr.format = fmt;
                if (vk.texelBufferFormat(fmt, false))
                {
                    VkDescriptorGetInfoEXT tgi{};
                    tgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                    tgi.type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
                    tgi.data.pUniformTexelBuffer = &tb_addr;
                    vk.vkGetDescriptorEXT(vk.device(), &tgi, null_uniform_texel_.size(),
                                          res_desc_buf_.mapped + res_binding_offsets_[kBindingUniformTexelBuffer] +
                                              size_t(pool_slot) * null_uniform_texel_.size());
                }
                if (vk.texelBufferFormat(fmt, true))
                {
                    VkDescriptorGetInfoEXT tgi{};
                    tgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                    tgi.type = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
                    tgi.data.pStorageTexelBuffer = &tb_addr;
                    vk.vkGetDescriptorEXT(vk.device(), &tgi, null_storage_texel_.size(),
                                          res_desc_buf_.mapped + res_binding_offsets_[kBindingStorageTexelBuffer] +
                                              size_t(pool_slot) * null_storage_texel_.size());
                }
            }
            return true;
        }
        if (key.kind == 2u)
        {
            // Image T#. Verify RDNA2 T# invariants and guest mapping coverage before creating a Vulkan image.
            // Known placed virtual textures whose pages are not mapped yet stay deferred as null slots (0 VRAM)
            // until CopyPageMappingsX / XMemMapPhysicalPages maps pages into their VA range. Unknown-VA T#s must
            // have their entire layout footprint mapped (R1).
            TextureDescriptor t{};
            if (!isPlausibleTextureDescriptor(hw, t))
            {
                return false;
            }
            bool known = false;
            bool allow_uav = false;
            const VkImageDesc want = dev_.lookupTextureForBindless(t.va, t, known, allow_uav);
            const uint64_t span = estimateImageGuestSpan(want);
            const XmemMappingState map_state = xmemRangeMappingState(t.va, span);
            if (!known)
            {
                if (map_state != XmemMappingState::full)
                {
                    return false;
                }
            }
            else if (map_state == XmemMappingState::unmapped)
            {
                // Keep the slot interned (null descriptor) so onMappingChanged() wakes it once pages are mapped.
                indexResourceSlotVaLocked(pool_slot, t.va, t.va > UINT64_MAX - span ? UINT64_MAX : t.va + span);
                return true;
            }
            // An RGB9E5 resource created with ALLOW_UNORDERED_ACCESS is written through this heap: it needs the image
            // that holds B10G11R11 where the device cannot write RGB9E5 (VkImageCache::substituteRgb9e5Locked).
            const ImageRole role = allow_uav && want.format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 ? ImageRole::storage
                                                                                            : ImageRole::sampled;
            VkGuestImage* img = dev_.images->acquire(want, role);
            if (!img)
            {
                if (known)
                {
                    // Keep the slot anchored to its guest range so a later mapping change can retry it.
                    indexResourceSlotVaLocked(pool_slot, t.va, t.va > UINT64_MAX - span ? UINT64_MAX : t.va + span);
                }
                return false;
            }
            VkFormat fmt = textureViewFormat(t);
            const uint32_t img_bytes = vkFormatBytesLocal(img->desc.format);
            if (fmt == VK_FORMAT_UNDEFINED || (img_bytes && vkFormatBytesLocal(fmt) != img_bytes))
            {
                fmt = img->desc.format;
            }
            const bool layered = t.type != kImgType3D;
            const uint32_t mip = t.base_level;
            const uint32_t mips = t.last_level - std::min(t.last_level, t.base_level) + 1u;
            const uint32_t layer = layered ? t.base_array : 0u;
            const uint32_t layers = layered ? t.depth - std::min(t.depth, t.base_array) + 1u : 1u;

            const VkImageView sampled_view =
                dev_.images->view(*img, viewTypeFromTsharp(t, img->desc.type, layers, false), fmt, 0u,
                                  textureViewComponents(t), mip, mips, layer, layers);
            if (sampled_view == VK_NULL_HANDLE)
            {
                return false;
            }
            VkDescriptorImageInfo di{};
            di.imageView = sampled_view;
            di.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorGetInfoEXT gi{};
            gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            gi.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            gi.data.pSampledImage = &di;
            vk.vkGetDescriptorEXT(vk.device(), &gi, null_sampled_image_.size(),
                                  res_desc_buf_.mapped + res_binding_offsets_[kBindingSampledImage] +
                                      size_t(pool_slot) * null_sampled_image_.size());

            const auto fmt_idx = static_cast<size_t>(VkImageCache::viewFormat(*img, fmt));
            const bool can_storage = (img->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0 &&
                                     fmt_idx < storage_image_formats_.size() && storage_image_formats_[fmt_idx] != 0;
            if (can_storage)
            {
                const VkImageView storage_view =
                    dev_.images->view(*img, viewTypeFromTsharp(t, img->desc.type, layers, true), fmt,
                                      VK_IMAGE_ASPECT_COLOR_BIT, VkComponentMapping{}, mip, 1u, layer, layers);
                if (storage_view != VK_NULL_HANDLE)
                {
                    di.imageView = storage_view;
                    gi.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                    gi.data.pStorageImage = &di;
                    vk.vkGetDescriptorEXT(vk.device(), &gi, null_storage_image_.size(),
                                          res_desc_buf_.mapped + res_binding_offsets_[kBindingStorageImage] +
                                              size_t(pool_slot) * null_storage_image_.size());
                }
            }

            // Use the guest footprint `span`, not Vulkan's larger allocation size `img->memory_bytes` (P2).
            const uint64_t end_span = std::max<uint64_t>(span, 1u);
            indexResourceSlotVaLocked(pool_slot, img->desc.va,
                                      img->desc.va > UINT64_MAX - end_span ? UINT64_MAX : img->desc.va + end_span);
            slot.image_va = img->desc.va;
            slot.image_width = img->desc.width;
            slot.image_height = img->desc.height;
            slot.image_handle = img->image;
            slot.allow_uav = allow_uav;
            addActiveImageSlotLocked(pool_slot, img->image, allow_uav);
            return true;
        }
        return false;
    }

    bool BindlessHeapSystem::populateSamplerSlotLocked(uint32_t pool_slot, const SamplerKey& key)
    {
        VkBackend& vk = *dev_.vk;
        VkSamplerReductionModeCreateInfo reduction{};
        VkSamplerCustomBorderColorCreateInfoEXT custom_border{};
        std::array<float, 4> border{};
        const bool has_custom = (key.words[3] >> 30) == 3u && vk.customBorderColor();
        if (has_custom)
        {
            std::memcpy(border.data(), key.words.data() + 4, sizeof(border));
        }
        const VkSamplerCreateInfo info = samplerInfoFromDescriptor(
            key.words.data(), reduction, has_custom ? &custom_border : nullptr, has_custom ? &border : nullptr);
        VkSampler smp = dev_.images->sampler(key.words, info);
        if (smp == VK_NULL_HANDLE)
        {
            writeNullSamplerSlotLocked(pool_slot);
            return false;
        }
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = VK_DESCRIPTOR_TYPE_SAMPLER;
        gi.data.pSampler = &smp;
        vk.vkGetDescriptorEXT(vk.device(), &gi, default_sampler_desc_.size(),
                              smp_desc_buf_.mapped + smp_binding_offset_ +
                                  size_t(pool_slot) * default_sampler_desc_.size());
        return true;
    }

    uint32_t BindlessHeapSystem::acquireResourceSlotLocked(const uint32_t* hw)
    {
        if (!hw)
        {
            return 0u;
        }
        ResourceKey key{};
        const uint32_t type4 = hw[3] >> 28;
        if (type4 >= kImgType1D)
        {
            TextureDescriptor t{};
            if (!isPlausibleTextureDescriptor(hw, t))
            {
                return 0u;
            }
            key.kind = 2u;
            std::copy_n(hw, 8u, key.words.begin());
        }
        else if ((hw[3] >> 30) == 0u)
        {
            BufferDescriptor bd{};
            if (!isPlausibleBufferDescriptor(hw, bd))
            {
                return 0u;
            }
            key.kind = 1u;
            std::copy_n(hw, 4u, key.words.begin());
        }
        else
        {
            return 0u;
        }

        if (auto it = res_by_key_.find(key); it != res_by_key_.end())
        {
            const uint32_t slot = it->second;
            ++res_slots_[slot].refcount;
            if (res_slots_[slot].stale)
            {
                populateResourceSlotLocked(slot, key);
            }
            return slot;
        }

        uint32_t pool_slot = 0u;
        if (next_res_slot_ < res_pool_slots_)
        {
            pool_slot = next_res_slot_++;
        }
        else if (!res_free_.empty())
        {
            pool_slot = res_free_.back();
            res_free_.pop_back();
        }
        else
        {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true))
            {
                AME_LOG_WARN("d3d12_xs", "bindless resource pool full (%u slots); extra descriptors map to null",
                             res_pool_slots_);
            }
            return 0u;
        }

        if (!populateResourceSlotLocked(pool_slot, key))
        {
            unindexResourceSlotVaLocked(pool_slot);
            active_buffer_slots_.erase(pool_slot);
            stale_res_slots_.erase(pool_slot);
            res_free_.push_back(pool_slot);
            return 0u;
        }
        res_slots_[pool_slot].refcount = 1u;
        res_slots_[pool_slot].key = key;
        res_by_key_.emplace(key, pool_slot);
        return pool_slot;
    }

    void BindlessHeapSystem::releaseResourceSlotLocked(uint32_t pool_slot, std::vector<uint32_t>& retired)
    {
        if (pool_slot == 0u || pool_slot >= res_slots_.size())
        {
            return;
        }
        ResourcePoolSlot& s = res_slots_[pool_slot];
        if (s.refcount == 0u || --s.refcount != 0u)
        {
            return;
        }
        if (!s.destroyed)
        {
            res_by_key_.erase(s.key);
        }
        removeActiveImageSlotLocked(pool_slot);
        unindexResourceSlotVaLocked(pool_slot);
        active_buffer_slots_.erase(pool_slot);
        stale_res_slots_.erase(pool_slot);
        s.image_va = 0;
        s.image_width = 0;
        s.image_height = 0;
        s.image_handle = VK_NULL_HANDLE;
        s.allow_uav = false;
        s.stale = false;
        s.destroyed = false;
        // Delay recycling until after this submission retires so in-flight GPU work never reads an overwritten slot.
        retired.push_back(pool_slot);
    }

    uint32_t BindlessHeapSystem::acquireSamplerSlotLocked(const uint32_t* hw, uint64_t slot_va)
    {
        if (!isPlausibleSamplerDescriptor(hw))
        {
            return 0u;
        }
        SamplerKey key{{hw[0], hw[1], hw[2], hw[3] & 0xC0000000u, 0u, 0u, 0u, 0u}};
        if ((hw[3] >> 30) == 3u && dev_.vk->customBorderColor())
        {
            std::array<float, 4> border{};
            if (dev_.lookupSamplerBorderColor(slot_va, hw[3] & 0xFFFu, border))
            {
                std::memcpy(key.words.data() + 4, border.data(), sizeof(border));
            }
            else
            {
                key.words[3] &= 0x3FFFFFFFu;
            }
        }
        if (key.words[0] == 0u && key.words[1] == 0u && key.words[2] == 0u && key.words[3] == 0u)
        {
            return 0u;
        }
        if (auto it = smp_by_key_.find(key); it != smp_by_key_.end())
        {
            const uint32_t slot = it->second;
            ++smp_slots_[slot].refcount;
            return slot;
        }
        uint32_t pool_slot = 0u;
        if (next_smp_slot_ < smp_pool_slots_)
        {
            pool_slot = next_smp_slot_++;
        }
        else if (!smp_free_.empty())
        {
            pool_slot = smp_free_.back();
            smp_free_.pop_back();
        }
        else
        {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true))
            {
                AME_LOG_WARN("d3d12_xs", "bindless sampler pool full (%u slots); extra samplers map to default",
                             smp_pool_slots_);
            }
            return 0u;
        }
        if (!populateSamplerSlotLocked(pool_slot, key))
        {
            smp_free_.push_back(pool_slot);
            return 0u;
        }
        smp_slots_[pool_slot].refcount = 1u;
        smp_slots_[pool_slot].key = key;
        smp_by_key_.emplace(key, pool_slot);
        return pool_slot;
    }

    void BindlessHeapSystem::releaseSamplerSlotLocked(uint32_t pool_slot, std::vector<uint32_t>& retired)
    {
        if (pool_slot == 0u || pool_slot >= smp_slots_.size())
        {
            return;
        }
        SamplerPoolSlot& s = smp_slots_[pool_slot];
        if (s.refcount == 0u || --s.refcount != 0u)
        {
            return;
        }
        smp_by_key_.erase(s.key);
        retired.push_back(pool_slot);
    }

    void BindlessHeapSystem::setDirtyBitLocked(HeapMirror& m, uint32_t slot) noexcept
    {
        if (slot < m.count)
        {
            const uint32_t word = slot >> 6;
            m.dirty_bits[word] |= uint64_t{1} << (slot & 63u);
            m.dirty_word_lo = std::min(m.dirty_word_lo, word);
            m.dirty_word_hi = std::max(m.dirty_word_hi, word + 1u);
        }
    }

    void BindlessHeapSystem::registerHeap(DescriptorHeapObj& heap)
    {
        if ((heap.desc.flags & kDescriptorHeapFlagShaderVisible) == 0 ||
            (heap.desc.type != 0u && heap.desc.type != 1u && heap.desc.type != kDescriptorHeapTypeXboxSamplerUnbounded))
        {
            return;
        }
        std::lock_guard lock(mutex_);
        auto m = std::make_unique<HeapMirror>();
        m->heap = &heap;
        m->base_va = reinterpret_cast<uint64_t>(heap.base);
        m->bytes = heap.bytes;
        m->count = heap.desc.num_descriptors;
        m->increment = heap.increment;
        m->is_sampler = (heap.desc.type == 1u || heap.desc.type == kDescriptorHeapTypeXboxSamplerUnbounded);
        m->slot_pool.assign(m->count, 0u);
        m->shadow.assign(size_t(m->count) * (m->increment / 4u), 0u);
        m->dirty_bits.assign((m->count + 63u) / 64u, 0u);

        const uint32_t slots_per_chunk = std::max(1u, kChunkBytes / m->increment);
        for (uint32_t s = 0; s < m->count; s += slots_per_chunk)
        {
            HeapChunk ch{};
            ch.first_slot = s;
            ch.slot_count = std::min(slots_per_chunk, m->count - s);
            m->chunks.push_back(ch);
        }

        const VkDeviceSize indir_bytes =
            (VkDeviceSize(shader::bindless_layout::kIndirHeaderWords) + m->count) * sizeof(uint32_t);
        if (allocHostBuffer(indir_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, m->indir_buf))
        {
            std::memset(m->indir_buf.mapped, 0, m->indir_buf.size);
            auto* hdr = reinterpret_cast<uint32_t*>(m->indir_buf.mapped);
            hdr[0] = static_cast<uint32_t>(m->base_va);
            hdr[1] = m->count;
            hdr[2] = (m->is_sampler ? smp_pool_slots_ : res_pool_slots_) - 1u;
            hdr[3] = 0u;
        }
        heaps_.emplace(m->base_va, std::move(m));
    }

    void BindlessHeapSystem::destroyHeapMirrorLocked(HeapMirror& m)
    {
        for (auto& ch : m.chunks)
        {
            if (ch.watch != 0)
            {
                platform::WriteTracker::instance().unwatch(ch.watch);
                ch.watch = 0;
            }
        }
        for (uint32_t s : m.uav_slots)
        {
            uav_cpu_handles_.erase(m.base_va + uint64_t(s) * m.increment);
        }
        m.uav_slots.clear();
        std::vector<uint32_t> retired;
        for (uint32_t p : m.slot_pool)
        {
            if (p != 0u)
            {
                if (m.is_sampler)
                {
                    releaseSamplerSlotLocked(p, retired);
                }
                else
                {
                    releaseResourceSlotLocked(p, retired);
                }
            }
        }
        if (m.is_sampler)
        {
            smp_free_.insert(smp_free_.end(), retired.begin(), retired.end());
        }
        else
        {
            res_free_.insert(res_free_.end(), retired.begin(), retired.end());
        }
        freeHostBuffer(m.indir_buf);
    }

    void BindlessHeapSystem::unregisterHeap(DescriptorHeapObj& heap)
    {
        if (!heap.base)
        {
            return;
        }
        std::lock_guard lock(mutex_);
        const uint64_t va = reinterpret_cast<uint64_t>(heap.base);
        if (auto it = heaps_.find(va); it != heaps_.end() && it->second->heap == &heap)
        {
            destroyHeapMirrorLocked(*it->second);
            heaps_.erase(it);
        }
    }

    void BindlessHeapSystem::markDirtyLocked(uint64_t cpu_va, uint32_t count, bool is_uav)
    {
        if (!cpu_va || count == 0u)
        {
            return;
        }
        auto it = heaps_.upper_bound(cpu_va);
        if (it == heaps_.begin())
        {
            return;
        }
        --it;
        HeapMirror& m = *it->second;
        if (cpu_va < m.base_va || cpu_va >= m.base_va + m.bytes)
        {
            return;
        }
        const uint32_t first = static_cast<uint32_t>((cpu_va - m.base_va) / m.increment);
        const uint32_t end = std::min(m.count, first + count);
        for (uint32_t s = first; s < end; ++s)
        {
            setDirtyBitLocked(m, s);
            if (!m.is_sampler)
            {
                if (is_uav)
                {
                    m.uav_slots.insert(s);
                }
                else
                {
                    m.uav_slots.erase(s);
                }
            }
        }
    }

    void BindlessHeapSystem::markDirty(uint64_t cpu_va, uint32_t count, bool is_uav)
    {
        if (!cpu_va || count == 0u)
        {
            return;
        }
        std::lock_guard lock(mutex_);
        for (uint32_t i = 0; i < count; ++i)
        {
            const uint64_t addr = cpu_va + uint64_t(i) * kSrvUavCbvDescriptorBytes;
            if (is_uav)
            {
                uav_cpu_handles_.insert(addr);
            }
            else
            {
                uav_cpu_handles_.erase(addr);
            }
        }
        markDirtyLocked(cpu_va, count, is_uav);
    }

    void BindlessHeapSystem::noteCopy(uint64_t dst_va, uint64_t src_va, uint32_t count, uint32_t increment)
    {
        if (!dst_va || !src_va || count == 0u || increment == 0u)
        {
            return;
        }
        std::lock_guard lock(mutex_);
        if (increment == kSrvUavCbvDescriptorBytes)
        {
            for (uint32_t i = 0; i < count; ++i)
            {
                const uint64_t s_addr = src_va + uint64_t(i) * increment;
                const uint64_t d_addr = dst_va + uint64_t(i) * increment;
                const bool is_uav = uav_cpu_handles_.count(s_addr) != 0;
                if (is_uav)
                {
                    uav_cpu_handles_.insert(d_addr);
                }
                else
                {
                    uav_cpu_handles_.erase(d_addr);
                }
                markDirtyLocked(d_addr, 1u, is_uav);
            }
        }
        else
        {
            markDirtyLocked(dst_va, count, false);
        }
    }

    void BindlessHeapSystem::onResourceDestroyed(uint64_t va, uint64_t size)
    {
        if (!va || !size)
        {
            return;
        }
        const uint64_t end = va > UINT64_MAX - size ? UINT64_MAX : va + size;
        std::lock_guard lock(mutex_);
        auto invalidate = [&](uint32_t p) {
            ResourcePoolSlot& s = res_slots_[p];
            if (s.refcount == 0u || s.resource_va == 0u || s.resource_va >= end || s.resource_end <= va)
            {
                return;
            }
            // Drop stale Vulkan handles and write null descriptors immediately (R7), but mark the slot `stale`
            // rather than permanently poisoning it (P1) so overlapping live resources or recreated UI textures
            // at the same VA cleanly re-materialize if their guest memory is still mapped.
            removeActiveImageSlotLocked(p);
            active_buffer_slots_.erase(p);
            s.buffer_address = 0;
            s.image_va = 0;
            s.image_width = 0;
            s.image_height = 0;
            s.image_handle = VK_NULL_HANDLE;
            s.allow_uav = false;
            s.stale = true;
            stale_res_slots_.insert(p);
            if (res_desc_buf_.mapped)
            {
                writeNullResourceSlotLocked(p);
            }
        };
        const uint64_t from = va > max_res_slot_span_ ? va - max_res_slot_span_ : 0;
        for (auto it = res_slots_by_va_.lower_bound(from); it != res_slots_by_va_.end() && it->first < end; ++it)
        {
            invalidate(it->second);
        }
        for (const uint32_t p : large_res_slots_)
        {
            invalidate(p);
        }
    }

    void BindlessHeapSystem::onMappingChanged(uint64_t va, uint64_t size)
    {
        if (!va || !size)
        {
            return;
        }
        const uint64_t end = va > UINT64_MAX - size ? UINT64_MAX : va + size;
        std::lock_guard lock(mutex_);
        auto mark_stale = [&](uint32_t p) {
            ResourcePoolSlot& s = res_slots_[p];
            if (s.refcount == 0u || s.destroyed || s.resource_va == 0u || s.resource_va >= end || s.resource_end <= va)
            {
                return;
            }
            removeActiveImageSlotLocked(p);
            s.image_handle = VK_NULL_HANDLE;
            s.stale = true;
            stale_res_slots_.insert(p);
        };
        const uint64_t from = va > max_res_slot_span_ ? va - max_res_slot_span_ : 0;
        for (auto it = res_slots_by_va_.lower_bound(from); it != res_slots_by_va_.end() && it->first < end; ++it)
        {
            mark_stale(it->second);
        }
        for (const uint32_t p : large_res_slots_)
        {
            mark_stale(p);
        }
    }

    void BindlessHeapSystem::onHostPointerImported(uint64_t va, uint64_t size)
    {
        if (va == 0 || size == 0)
        {
            return;
        }
        std::lock_guard lock(host_imports_mutex_);
        pending_host_imports_.push_back({va, size});
        host_imports_pending_.store(true, std::memory_order_release);
    }

    void BindlessHeapSystem::applyHostPointerImportsLocked()
    {
        if (!host_imports_pending_.load(std::memory_order_acquire))
        {
            return;
        }

        std::vector<platform::WriteRange> host_imports;
        {
            std::lock_guard lock(host_imports_mutex_);
            host_imports.swap(pending_host_imports_);
            host_imports_pending_.store(false, std::memory_order_relaxed);
        }
        if (host_imports.empty())
        {
            return;
        }

        platform::WriteTracker& tracker = platform::WriteTracker::instance();
        std::vector<platform::WriteTracker::WatchId> overlapping;
        tracker.watchesOverlapping(host_imports, overlapping);
        if (!overlapping.empty())
        {
            std::unordered_set<platform::WriteTracker::WatchId> hit(overlapping.begin(), overlapping.end());
            for (auto& [base_va, mirror_ptr] : heaps_)
            {
                HeapMirror& m = *mirror_ptr;
                for (HeapChunk& ch : m.chunks)
                {
                    if (ch.watch != 0 && hit.contains(ch.watch))
                    {
                        tracker.unwatch(ch.watch);
                        ch.watch = 0;
                    }
                }
            }
        }

        for (const platform::WriteRange& hi : host_imports)
        {
            tracker.excludeBridgedRange(hi.addr, hi.size);
        }
    }

    void BindlessHeapSystem::refreshExcludedRangesLocked(HeapMirror& m, std::vector<uint32_t>& retired)
    {
        if (m.is_sampler || m.increment == 0u)
        {
            return;
        }
        if (dev_.memoryGeneration() == m.excluded_mem_gen)
        {
            return;
        }
        std::vector<std::pair<uint64_t, uint64_t>> byte_ranges;
        m.excluded_mem_gen = dev_.bufferSubrangesOverlapping(m.base_va, m.bytes, byte_ranges);

        std::vector<std::pair<uint32_t, uint32_t>> next_excluded;
        next_excluded.reserve(byte_ranges.size());
        for (const auto& [b_lo, b_hi] : byte_ranges)
        {
            const uint32_t s_lo = static_cast<uint32_t>((b_lo - m.base_va) / m.increment);
            const uint32_t s_hi =
                std::min(m.count, static_cast<uint32_t>((b_hi - m.base_va + m.increment - 1u) / m.increment));
            if (s_lo >= s_hi)
            {
                continue;
            }
            if (!next_excluded.empty() && s_lo <= next_excluded.back().second)
            {
                next_excluded.back().second = std::max(next_excluded.back().second, s_hi);
            }
            else
            {
                next_excluded.emplace_back(s_lo, s_hi);
            }
        }
        if (next_excluded == m.excluded_slot_ranges)
        {
            return;
        }

        const bool had_excluded = !m.excluded_slot_ranges.empty();
        m.excluded_slot_ranges = std::move(next_excluded);
        auto& tracker = platform::WriteTracker::instance();
        for (auto& ch : m.chunks)
        {
            if (chunkFullyInRanges(m.excluded_slot_ranges, ch.first_slot, ch.slot_count))
            {
                if (ch.watch != 0)
                {
                    tracker.unwatch(ch.watch);
                    ch.watch = 0;
                }
                ch.initialized = false;
            }
            else if (had_excluded && !ch.initialized)
            {
                // Chunk is no longer excluded; next scan will initialize and watch it.
            }
        }

        // Release any pool slots inside newly excluded buffer sub-ranges (D1).
        auto* indir = m.indir_buf.mapped
                          ? reinterpret_cast<uint32_t*>(m.indir_buf.mapped) + shader::bindless_layout::kIndirHeaderWords
                          : nullptr;
        for (const auto& [lo, hi] : m.excluded_slot_ranges)
        {
            for (uint32_t s = lo; s < hi; ++s)
            {
                if (const uint32_t old_pool = m.slot_pool[s]; old_pool != 0u)
                {
                    releaseResourceSlotLocked(old_pool, retired);
                    m.slot_pool[s] = 0u;
                    if (indir)
                    {
                        indir[s] = 0u;
                    }
                }
                m.uav_slots.erase(s);
                m.dirty_bits[s >> 6] &= ~(uint64_t{1} << (s & 63u));
            }
        }
    }

    void BindlessHeapSystem::scanHeapWritesLocked(HeapMirror& m, bool use_harvested)
    {
        const uint32_t dwords = m.increment / 4u;
        const auto* guest = reinterpret_cast<const uint32_t*>(m.base_va);
        auto& tracker = platform::WriteTracker::instance();
        const auto mode = tracker.mode();
        const bool immediate_watch = mode == platform::WriteTracking::uffd_wp ||
                                     mode == platform::WriteTracking::write_watch ||
                                     mode == platform::WriteTracking::guard_pages;
        const bool use_watch = immediate_watch || (mode == platform::WriteTracking::soft_dirty && m.bytes >= (4ull << 20));
        for (auto& ch : m.chunks)
        {
            if (!m.excluded_slot_ranges.empty() &&
                chunkFullyInRanges(m.excluded_slot_ranges, ch.first_slot, ch.slot_count))
            {
                continue;
            }
            const uint64_t chunk_addr = m.base_va + uint64_t(ch.first_slot) * m.increment;
            const uint64_t chunk_bytes = uint64_t(ch.slot_count) * m.increment;
            bool need_scan = false;
            if (!ch.initialized)
            {
                ch.initialized = true;
                need_scan = true;
                // Never arm uffd_wp on a RADV amdgpu userptr range (e.g. default-allocated shader-visible descriptor
                // heaps): PAGEMAP_SCAN(PM_SCAN_WP_MATCHING) invokes amdgpu_mn_invalidate_node() and synchronously
                // blocks the CPU on every in-flight GPU frame referencing the heap. Shadow memcmp is <0.5 ms.
                if (use_watch && !dev_.vk->usesHostPointerForRange(chunk_addr, chunk_bytes))
                {
                    std::vector<platform::WriteRange> ranges{{chunk_addr, chunk_bytes}};
                    std::vector<XmemRange> aliases;
                    xmemPageAliases(chunk_addr, chunk_bytes, aliases);
                    for (const XmemRange& a : aliases)
                    {
                        if (!dev_.vk->usesHostPointerForRange(a.va, a.size))
                        {
                            ranges.push_back({a.va, a.size});
                        }
                    }
                    ch.watch = tracker.watch(ranges);
                }
            }
            else if (ch.watch != 0)
            {
                need_scan = use_harvested ? tracker.takePending(ch.watch) : tracker.takeWritten(ch.watch);
            }
            else
            {
                need_scan = std::memcmp(guest + size_t(ch.first_slot) * dwords,
                                        m.shadow.data() + size_t(ch.first_slot) * dwords, chunk_bytes) != 0;
            }
            if (!need_scan)
            {
                continue;
            }
            const uint32_t end = ch.first_slot + ch.slot_count;
            for (uint32_t s = ch.first_slot; s < end; ++s)
            {
                if (!m.excluded_slot_ranges.empty() && slotInRanges(m.excluded_slot_ranges, s))
                {
                    continue;
                }
                const uint32_t* src = guest + size_t(s) * dwords;
                const uint32_t* sh = m.shadow.data() + size_t(s) * dwords;
                if (std::memcmp(src, sh, m.increment) != 0)
                {
                    setDirtyBitLocked(m, s);
                }
            }
        }
    }

    void BindlessHeapSystem::refreshStaleResourceSlotsLocked(std::vector<uint32_t>& touched_image_slots,
                                                             uint32_t* refreshed_buffers_out)
    {
        const uint64_t peek_gen = dev_.vk->importRetireGeneration();
        const bool imports_retired = (peek_gen != last_pool_import_gen_);
        if (stale_res_slots_.empty() && !imports_retired)
        {
            return;
        }
        if (!stale_res_slots_.empty())
        {
            std::vector<uint32_t> stale_list(stale_res_slots_.begin(), stale_res_slots_.end());
            stale_res_slots_.clear();
            for (const uint32_t p : stale_list)
            {
                ResourcePoolSlot& s = res_slots_[p];
                if (s.refcount == 0u || s.destroyed || !s.stale)
                {
                    continue;
                }
                populateResourceSlotLocked(p, s.key);
                if (s.image_handle != VK_NULL_HANDLE)
                {
                    touched_image_slots.push_back(p);
                }
            }
        }
        if (imports_retired)
        {
            std::vector<std::pair<uint64_t, uint64_t>> retired_ranges;
            uint64_t cur_gen = last_pool_import_gen_;
            const bool ring_ok = dev_.vk->retiredImportRangesSince(last_pool_import_gen_, cur_gen, retired_ranges);
            last_pool_import_gen_ = cur_gen;
            if (!active_buffer_slots_.empty())
            {
                std::vector<uint32_t> to_refresh;
                auto check_buf_slot = [&](uint32_t p) {
                    const ResourcePoolSlot& s = res_slots_[p];
                    if (s.refcount == 0u || s.destroyed || s.key.kind != 1u || s.resource_va == 0u ||
                        s.resource_end <= s.resource_va || s.buffer_address == 0u)
                    {
                        return;
                    }
                    if (auto addr = dev_.vk->lookupImportedAddress(s.resource_va, s.resource_end - s.resource_va);
                        addr && *addr == s.buffer_address)
                    {
                        return;
                    }
                    to_refresh.push_back(p);
                };
                if (ring_ok)
                {
                    std::unordered_set<uint32_t> seen;
                    for (const auto& [r_base, r_size] : retired_ranges)
                    {
                        if (r_size == 0u)
                        {
                            continue;
                        }
                        const uint64_t r_end = r_base > UINT64_MAX - r_size ? UINT64_MAX : r_base + r_size;
                        const uint64_t from = r_base > max_res_slot_span_ ? r_base - max_res_slot_span_ : 0;
                        for (auto it = res_slots_by_va_.lower_bound(from);
                             it != res_slots_by_va_.end() && it->first < r_end; ++it)
                        {
                            const uint32_t p = it->second;
                            const ResourcePoolSlot& s = res_slots_[p];
                            if (s.key.kind == 1u && s.resource_end > r_base && seen.insert(p).second)
                            {
                                check_buf_slot(p);
                            }
                        }
                        for (const uint32_t p : large_res_slots_)
                        {
                            const ResourcePoolSlot& s = res_slots_[p];
                            if (s.key.kind == 1u && s.resource_va < r_end && s.resource_end > r_base &&
                                seen.insert(p).second)
                            {
                                check_buf_slot(p);
                            }
                        }
                    }
                }
                else
                {
                    for (const uint32_t p : active_buffer_slots_)
                    {
                        check_buf_slot(p);
                    }
                }
                if (refreshed_buffers_out)
                {
                    *refreshed_buffers_out = static_cast<uint32_t>(to_refresh.size());
                }
                for (const uint32_t p : to_refresh)
                {
                    ResourcePoolSlot& s = res_slots_[p];
                    if (s.refcount != 0u && !s.destroyed)
                    {
                        populateResourceSlotLocked(p, s.key);
                    }
                }
            }
        }
    }

    BindlessHeapSystem::SyncResult BindlessHeapSystem::syncResourceHeap(
        uint64_t heap_base_va, uint64_t sync_token, bool has_storage_writes,
        std::vector<std::pair<VkGuestImage*, bool>>& pending_images, std::vector<VkGuestImage*>& uav_images,
        std::vector<std::function<void()>>& completions)
    {
        std::lock_guard lock(mutex_);
        if (!ensureNullIndirLocked() || !ensureResourcePoolLocked())
        {
            return {};
        }
        SyncResult res{null_indir_buf_.address, null_indir_buf_.size, res_desc_buf_.address};
        auto it = heaps_.find(heap_base_va);
        if (it == heaps_.end() || it->second->is_sampler || it->second->indir_buf.buffer == VK_NULL_HANDLE)
        {
            return res;
        }
        const auto t_start = std::chrono::steady_clock::now();
        const size_t pending_before = pending_images.size();
        uint32_t dirty_slots_synced = 0;
        HeapMirror& m = *it->second;
        applyHostPointerImportsLocked();
        std::vector<uint32_t> retired;
        refreshExcludedRangesLocked(m, retired);
        const auto t_excl = std::chrono::steady_clock::now();
        std::vector<VkGuestImage*> harvested_dirty;
        platform::WriteTracker::HarvestStats harvest_stats{};
        last_harvest_ok_ = dev_.images->harvestGuestWrites(harvested_dirty, &harvest_stats);
        const auto t_harvest = std::chrono::steady_clock::now();
        if (m.last_scanned_token != sync_token)
        {
            m.last_scanned_token = sync_token;
            scanHeapWritesLocked(m, last_harvest_ok_);
        }
        const auto t_scan = std::chrono::steady_clock::now();
        std::vector<uint32_t> touched_image_slots;
        uint32_t refreshed_bufs = 0;
        refreshStaleResourceSlotsLocked(touched_image_slots, &refreshed_bufs);
        const auto t_stale = std::chrono::steady_clock::now();

        if (m.dirty_word_lo < m.dirty_word_hi)
        {
            const uint32_t dwords = m.increment / 4u;
            const auto* guest = reinterpret_cast<const uint32_t*>(m.base_va);
            auto* indir = reinterpret_cast<uint32_t*>(m.indir_buf.mapped) + shader::bindless_layout::kIndirHeaderWords;
            const uint32_t lo = m.dirty_word_lo;
            const uint32_t hi = std::min<uint32_t>(m.dirty_word_hi, static_cast<uint32_t>(m.dirty_bits.size()));
            m.dirty_word_lo = UINT32_MAX;
            m.dirty_word_hi = 0u;
            for (uint32_t wi = lo; wi < hi; ++wi)
            {
                uint64_t word = m.dirty_bits[wi];
                if (!word)
                {
                    continue;
                }
                m.dirty_bits[wi] = 0u;
                while (word)
                {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(word));
                    word &= word - 1u;
                    const uint32_t s = wi * 64u + bit;
                    if (s >= m.count)
                    {
                        break;
                    }
                    ++dirty_slots_synced;
                    if (!m.excluded_slot_ranges.empty() && slotInRanges(m.excluded_slot_ranges, s))
                    {
                        if (const uint32_t old_pool = m.slot_pool[s]; old_pool != 0u)
                        {
                            releaseResourceSlotLocked(old_pool, retired);
                            m.slot_pool[s] = 0u;
                            indir[s] = 0u;
                        }
                        continue;
                    }
                    const uint32_t* src = guest + size_t(s) * dwords;
                    uint32_t* sh = m.shadow.data() + size_t(s) * dwords;
                    std::memcpy(sh, src, m.increment);
                    const uint32_t old_pool = m.slot_pool[s];
                    // Decode from the shadow copy `sh` so concurrent guest writes cannot cause a torn double-read (D4).
                    const uint32_t new_pool = acquireResourceSlotLocked(sh);
                    if (new_pool != old_pool)
                    {
                        releaseResourceSlotLocked(old_pool, retired);
                        m.slot_pool[s] = new_pool;
                        indir[s] = new_pool;
                    }
                    else if (new_pool != 0u)
                    {
                        // Drop the extra refcount added by acquireResourceSlotLocked on an unchanged key hit (D2).
                        releaseResourceSlotLocked(new_pool, retired);
                    }
                    if (new_pool != 0u && res_slots_[new_pool].image_handle != VK_NULL_HANDLE)
                    {
                        touched_image_slots.push_back(new_pool);
                    }
                }
            }
        }
        const auto t_dirty = std::chrono::steady_clock::now();
        if (!retired.empty())
        {
            completions.push_back([this, slots = std::move(retired)]() {
                std::lock_guard l(mutex_);
                res_free_.insert(res_free_.end(), slots.begin(), slots.end());
            });
        }

        // Verify live images against VkImageCache (handles acquire() replacement without storing raw pointers) and
        // collect any images needing upload/transition or UAV write marking. When coalesced uffd_wp harvesting is
        // active and VkImageCache did not replace/retire any entry, inspect only harvested dirty images, unready
        // slots, newly touched slots, and (once per frame) any unwatched fingerprinted slots.
        bool did_full_sweep = false;
        size_t checked_slots = 0;
        if (!active_image_slots_.empty())
        {
            uint64_t cur_img_gen = dev_.images->replaceGeneration();
            const uint64_t cur_frame = dev_.images->currentFrame();
            std::vector<std::pair<uint64_t, uint64_t>> retired_img_ranges;
            bool img_ring_ok = true;
            if (last_image_cache_gen_ != cur_img_gen)
            {
                img_ring_ok =
                    dev_.images->retiredImageRangesSince(last_image_cache_gen_, cur_img_gen, retired_img_ranges);
            }
            const bool full_sweep =
                !img_ring_ok || (!last_harvest_ok_ && last_prepared_token_ != sync_token);
            did_full_sweep = full_sweep;
            std::unordered_set<VkGuestImage*> seen_pending;
            std::vector<uint32_t> check_slots;
            if (full_sweep)
            {
                check_slots.assign(active_image_slots_.begin(), active_image_slots_.end());
            }
            else
            {
                for (VkGuestImage* img : harvested_dirty)
                {
                    if (img && active_image_handle_refs_.count(img->image) != 0 && seen_pending.insert(img).second)
                    {
                        pending_images.emplace_back(img, !img->gpu_written);
                    }
                }
                if (!retired_img_ranges.empty())
                {
                    std::unordered_set<uint32_t> seen_ret;
                    for (const auto& [r_va, r_span] : retired_img_ranges)
                    {
                        const uint64_t r_end = r_va > UINT64_MAX - r_span ? UINT64_MAX : r_va + r_span;
                        const uint64_t start_va = r_va > max_res_slot_span_ ? r_va - max_res_slot_span_ : 0u;
                        for (auto rit = res_slots_by_va_.lower_bound(start_va);
                             rit != res_slots_by_va_.end() && rit->first < r_end; ++rit)
                        {
                            const uint32_t p = rit->second;
                            const ResourcePoolSlot& s = res_slots_[p];
                            if (s.key.kind == 2u && s.refcount != 0u && !s.destroyed && s.resource_end > r_va &&
                                seen_ret.insert(p).second)
                            {
                                check_slots.push_back(p);
                            }
                        }
                        for (const uint32_t p : large_res_slots_)
                        {
                            const ResourcePoolSlot& s = res_slots_[p];
                            if (s.key.kind == 2u && s.refcount != 0u && !s.destroyed && s.resource_va < r_end &&
                                s.resource_end > r_va && seen_ret.insert(p).second)
                            {
                                check_slots.push_back(p);
                            }
                        }
                    }
                }
                if (!unready_image_slots_.empty())
                {
                    check_slots.insert(check_slots.end(), unready_image_slots_.begin(), unready_image_slots_.end());
                }
                if (!touched_image_slots.empty())
                {
                    check_slots.insert(check_slots.end(), touched_image_slots.begin(), touched_image_slots.end());
                }
                if (!unwatched_image_slots_.empty() && last_unwatched_frame_ != cur_frame)
                {
                    check_slots.insert(check_slots.end(), unwatched_image_slots_.begin(), unwatched_image_slots_.end());
                    last_unwatched_frame_ = cur_frame;
                }
            }
            checked_slots = check_slots.size();
            for (uint32_t p : check_slots)
            {
                ResourcePoolSlot& s = res_slots_[p];
                if (s.refcount == 0u || s.destroyed || s.image_va == 0u)
                {
                    unready_image_slots_.erase(p);
                    unwatched_image_slots_.erase(p);
                    continue;
                }
                VkGuestImage* img = dev_.images->find(s.image_va, s.image_width, s.image_height);
                if (!img || img->image != s.image_handle)
                {
                    if (!populateResourceSlotLocked(p, s.key) || s.image_handle == VK_NULL_HANDLE)
                    {
                        continue;
                    }
                    img = dev_.images->find(s.image_va, s.image_width, s.image_height);
                    if (!img)
                    {
                        continue;
                    }
                }
                if (dev_.images->needsPrepare(*img, !img->gpu_written))
                {
                    if (seen_pending.insert(img).second)
                    {
                        pending_images.emplace_back(img, !img->gpu_written);
                    }
                    unready_image_slots_.insert(p);
                }
                else
                {
                    unready_image_slots_.erase(p);
                    if (!img->zero_copy && !img->gpu_written && !img->watch && !img->partial_upload && img->upload_bytes)
                    {
                        unwatched_image_slots_.insert(p);
                    }
                    else
                    {
                        unwatched_image_slots_.erase(p);
                    }
                }
            }
            last_prepared_token_ = sync_token;
            last_image_cache_gen_ = cur_img_gen;
            if (full_sweep)
            {
                last_unwatched_frame_ = cur_frame;
            }
            if (has_storage_writes && (!active_uav_image_slots_.empty() || !m.uav_slots.empty()))
            {
                std::unordered_set<VkGuestImage*> seen_uav;
                for (uint32_t p : active_uav_image_slots_)
                {
                    const ResourcePoolSlot& slot = res_slots_[p];
                    if (slot.refcount == 0u || slot.destroyed || slot.image_va == 0u)
                    {
                        continue;
                    }
                    if (VkGuestImage* img = dev_.images->find(slot.image_va, slot.image_width, slot.image_height))
                    {
                        if (seen_uav.insert(img).second)
                        {
                            uav_images.push_back(img);
                        }
                    }
                }
                for (uint32_t s_idx : m.uav_slots)
                {
                    const uint32_t p = s_idx < m.slot_pool.size() ? m.slot_pool[s_idx] : 0u;
                    if (p == 0u || p >= res_slots_.size())
                    {
                        continue;
                    }
                    const ResourcePoolSlot& slot = res_slots_[p];
                    if (slot.destroyed || slot.image_va == 0u)
                    {
                        continue;
                    }
                    if (VkGuestImage* img = dev_.images->find(slot.image_va, slot.image_width, slot.image_height))
                    {
                        if (seen_uav.insert(img).second)
                        {
                            uav_images.push_back(img);
                        }
                    }
                }
            }
        }
        const auto t_end = std::chrono::steady_clock::now();
        if (gpuProfileEnabled())
        {
            gpuProfileAddCpu(GpuProfileCpu::bindless_sync, t_end - t_start);
        }
        const auto ms_of = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const double elapsed_ms = ms_of(t_start, t_end);
        const size_t pending_added = pending_images.size() - pending_before;
        if (dirty_slots_synced >= 64u || pending_added >= 32u || elapsed_ms >= 100.0)
        {
            const uint32_t pool_slots = next_res_slot_ > 0 ? next_res_slot_ - 1u : 0u;
            if (elapsed_ms >= 100.0)
            {
                AME_LOG_INFO("d3d12_xs",
                             "bindless sync: %u dirty slots, %zu active images (%s, checked %zu, spans %zu), %zu "
                             "pending uploads, %u pool slots in %.1f ms [excl=%.1f harvest=%.1f(fb=%u/%u,det=%u,"
                             "runs=%u,unw=%u,lk=%.1f,io=%.1f) scan=%.1f stale=%.1f(bufs=%u) dirty=%.1f img=%.1f]",
                             dirty_slots_synced, active_image_slots_.size(),
                             did_full_sweep ? "full sweep" : "incremental", checked_slots,
                             platform::WriteTracker::instance().coalescedSpanCount(), pending_added, pool_slots,
                             elapsed_ms, ms_of(t_start, t_excl), ms_of(t_excl, t_harvest),
                             harvest_stats.span_fallbacks, harvest_stats.fallback_watches, harvest_stats.dead_detached,
                             harvest_stats.dirty_runs, harvest_stats.unwatched_runs, harvest_stats.lock_wait_ms,
                             harvest_stats.scan_ms, ms_of(t_harvest, t_scan), ms_of(t_scan, t_stale), refreshed_bufs,
                             ms_of(t_stale, t_dirty), ms_of(t_dirty, t_end));
            }
            else
            {
                AME_LOG_INFO("d3d12_xs",
                             "bindless sync: %u dirty slots, %zu active images (%s, checked %zu, spans %zu), %zu "
                             "pending uploads, %u pool slots in %.1f ms",
                             dirty_slots_synced, active_image_slots_.size(),
                             did_full_sweep ? "full sweep" : "incremental", checked_slots,
                             platform::WriteTracker::instance().coalescedSpanCount(), pending_added, pool_slots,
                             elapsed_ms);
            }
        }
        res.indir_address = m.indir_buf.address;
        res.indir_size = m.indir_buf.size;
        return res;
    }

    BindlessHeapSystem::SyncResult BindlessHeapSystem::syncSamplerHeap(
        uint64_t heap_base_va, uint64_t sync_token, std::vector<std::function<void()>>& completions)
    {
        std::lock_guard lock(mutex_);
        if (!ensureNullIndirLocked() || !ensureSamplerPoolLocked())
        {
            return {};
        }
        SyncResult res{null_indir_buf_.address, null_indir_buf_.size, smp_desc_buf_.address};
        auto it = heaps_.find(heap_base_va);
        if (it == heaps_.end() || !it->second->is_sampler || it->second->indir_buf.buffer == VK_NULL_HANDLE)
        {
            return res;
        }
        HeapMirror& m = *it->second;
        applyHostPointerImportsLocked();
        if (m.last_scanned_token != sync_token)
        {
            m.last_scanned_token = sync_token;
            scanHeapWritesLocked(m, dev_.images->harvestLocked());
        }

        if (m.dirty_word_lo < m.dirty_word_hi)
        {
            const uint32_t dwords = m.increment / 4u;
            const auto* guest = reinterpret_cast<const uint32_t*>(m.base_va);
            auto* indir = reinterpret_cast<uint32_t*>(m.indir_buf.mapped) + shader::bindless_layout::kIndirHeaderWords;
            const uint32_t lo = m.dirty_word_lo;
            const uint32_t hi = std::min<uint32_t>(m.dirty_word_hi, static_cast<uint32_t>(m.dirty_bits.size()));
            m.dirty_word_lo = UINT32_MAX;
            m.dirty_word_hi = 0u;
            std::vector<uint32_t> retired;
            for (uint32_t wi = lo; wi < hi; ++wi)
            {
                uint64_t word = m.dirty_bits[wi];
                if (!word)
                {
                    continue;
                }
                m.dirty_bits[wi] = 0u;
                while (word)
                {
                    const uint32_t bit = static_cast<uint32_t>(std::countr_zero(word));
                    word &= word - 1u;
                    const uint32_t s = wi * 64u + bit;
                    if (s >= m.count)
                    {
                        break;
                    }
                    const uint32_t* src = guest + size_t(s) * dwords;
                    uint32_t* sh = m.shadow.data() + size_t(s) * dwords;
                    std::memcpy(sh, src, m.increment);
                    const uint32_t old_pool = m.slot_pool[s];
                    // Decode from the shadow copy `sh` (D4).
                    const uint32_t new_pool = acquireSamplerSlotLocked(sh, m.base_va + uint64_t(s) * m.increment);
                    if (new_pool != old_pool)
                    {
                        releaseSamplerSlotLocked(old_pool, retired);
                        m.slot_pool[s] = new_pool;
                        indir[s] = new_pool;
                    }
                    else if (new_pool != 0u)
                    {
                        // Drop the extra refcount on an unchanged key hit (D2).
                        releaseSamplerSlotLocked(new_pool, retired);
                    }
                }
            }
            if (!retired.empty())
            {
                completions.push_back([this, slots = std::move(retired)]() {
                    std::lock_guard l(mutex_);
                    smp_free_.insert(smp_free_.end(), slots.begin(), slots.end());
                });
            }
        }
        res.indir_address = m.indir_buf.address;
        res.indir_size = m.indir_buf.size;
        return res;
    }
} // namespace ame::xbox::d3d12
