#include "xbox/d3d12/bindless_heap.hpp"

#include "common/config.hpp"
#include "common/hash.hpp"
#include "common/log.hpp"
#include "common/nvtx.hpp"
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
#include <mutex>
#include <thread>
#include <unordered_set>
#include <utility>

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

        // The pool's slot count, fixed for the device's life by the binding counts of the layout every pipeline is
        // made with (the shaders index runtime arrays: no count in their SPIR-V). GTA6 fills 131,072 slots with live
        // ones alone in the open world (~36k images, ~95k other slots), and slots moved during loads retire behind
        // the queues, keeping as many again. Bounded by the descriptor limits a pipeline layout must meet (texel
        // buffers count as sampled and storage images; the per-stage sets of the same layout take some), and by a
        // memory budget for the pool and its typed table (each also has a cached shadow of the same size).
        uint32_t resourcePoolSlotsFor(const VkPhysicalDeviceLimits& lim, const VkDescriptorSizes& ds,
                                      bool texel_buffers) noexcept
        {
            if (const uint32_t forced = ame::config().vk.bindless_pool_slots; forced != 0u)
            {
                return std::max(2u, forced);
            }
            constexpr uint32_t kMaxSlots = 1u << 20;
            constexpr uint32_t kPerStageSets = 16384;
            constexpr uint64_t kBudgetBytes = 64ull << 20;
            const uint32_t per_kind = texel_buffers ? 2u : 1u;
            const uint32_t images = std::min({lim.maxDescriptorSetSampledImages, lim.maxDescriptorSetStorageImages,
                                              lim.maxPerStageDescriptorSampledImages,
                                              lim.maxPerStageDescriptorStorageImages}) /
                                    per_kind;
            const uint32_t buffers =
                std::min(lim.maxDescriptorSetStorageBuffers, lim.maxPerStageDescriptorStorageBuffers);
            uint32_t slots = std::min({kMaxSlots, images, buffers});
            slots = slots > 2u * kPerStageSets ? slots - kPerStageSets : slots / 2u;
            const uint64_t slot_bytes =
                ds.sampled_image + ds.storage_image + ds.storage_buffer +
                (texel_buffers ? ds.uniform_texel_buffer + ds.storage_texel_buffer : 0u) +
                shader::typed_buffer_table_layout::kEntryWords * sizeof(uint32_t);
            slots = static_cast<uint32_t>(std::min<uint64_t>(slots, kBudgetBytes / std::max<uint64_t>(slot_bytes, 1u)));
            slots = slots > 4096u ? slots & ~4095u : slots;
            return std::max(2u, slots);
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
        // NVIDIA: a 4-byte index of a texture header the driver writes when it makes a view and gives to a later view
        // once the first is destroyed. Work already running keeps the headers it cached (scratch probe, RTX 4070: a
        // shader started before the view was made read the image of the destroyed view whose index the new one got;
        // rt5 lost the device reading a 76 s old image so). An image descriptor that carries the image itself (RADV:
        // 64 bytes) has no such state.
        image_descriptors_indexed_ = vk.descriptorSizes().sampled_image < 16u;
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
        vk.setFaultImageSource([this](uint64_t image_id, uint64_t guest_va) { reportFaultImage(image_id, guest_va); });
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(vk.physicalDevice(), &props);
        const auto& lim = props.limits;
        const uint32_t max_smp = std::min(lim.maxDescriptorSetSamplers, lim.maxPerStageDescriptorSamplers);
        res_pool_slots_ = resourcePoolSlotsFor(lim, vk.descriptorSizes(), texel_buffers_);
        smp_pool_slots_ = std::max(2u, std::min(shader::bindless_layout::kDefaultSamplerPoolSlots, max_smp));
        max_storage_buffer_range_ = std::max<VkDeviceSize>(lim.maxStorageBufferRange, 128u << 20);
        for (uint32_t f = 1; f < storage_image_formats_.size(); ++f)
        {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(vk.physicalDevice(), static_cast<VkFormat>(f), &fp);
            storage_image_formats_[f] = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) ? 1u : 0u;
        }
        if (dev_.images)
        {
            // Images in live slots are read by shaders without the cache seeing it: never evicted. The cache asks
            // under its lock, also while a sync holds this system's (an image made for a slot can evict others).
            std::lock_guard il(dev_.images->mutex());
            dev_.images->setReferencedQuery([this](std::span<const uint64_t> ids, std::vector<uint8_t>& referenced) {
                std::lock_guard lock(image_refs_mutex_);
                for (size_t i = 0; i < ids.size(); ++i)
                {
                    referenced[i] =
                        active_image_refs_.contains(ids[i]) || held_image_refs_.contains(ids[i]) ? 1u : 0u;
                }
            });
        }
    }

    BindlessHeapSystem::~BindlessHeapSystem()
    {
        if (dev_.vk)
        {
            dev_.vk->setFaultScanSource({});
            dev_.vk->setFaultImageSource({});
        }
        if (dev_.images)
        {
            std::lock_guard il(dev_.images->mutex());
            dev_.images->setReferencedQuery({});
        }
        std::lock_guard lock(mutex_);
        for (auto& [va, m] : heaps_)
        {
            destroyHeapMirrorLocked(*m);
        }
        heaps_.clear();
        if (DescriptorAudit* audit = dev_.vk ? dev_.vk->descriptorAudit() : nullptr; audit && !res_desc_shadow_.empty())
        {
            audit->regionRemoved(res_desc_shadow_.data());
        }
        freeHostBuffer(res_desc_buf_);
        freeHostBuffer(res_typed_table_buf_);
        freeHostBuffer(smp_desc_buf_);
        freeHostBuffer(null_indir_buf_);
        for (FrozenIndir& f : frozen_indir_)
        {
            freeHostBuffer(f.buf);
        }
        for (BindlessHostBuffer& b : spare_indir_)
        {
            freeHostBuffer(b);
        }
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
        if (vk.allocateDeviceMemory(ai, &out.memory, "a bindless heap buffer") != VK_SUCCESS)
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
            dev_.vk->freeMemory(buf.memory);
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

        res_desc_shadow_.assign(res_layout_size_, 0u);
        res_typed_shadow_.assign(
            size_t(res_pool_slots_) * shader::typed_buffer_table_layout::kEntryWords * sizeof(uint32_t), 0u);
        auto fill_binding = [&](uint32_t binding, uint32_t count, const std::vector<uint8_t>& tmpl) {
            uint8_t* dst = res_desc_shadow_.data() + res_binding_offsets_[binding];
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

        const VkDeviceSize typed_bytes = res_typed_shadow_.size();
        if (!allocHostBuffer(res_layout_size_, VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT, res_desc_buf_) ||
            !allocHostBuffer(typed_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, res_typed_table_buf_))
        {
            freeHostBuffer(res_desc_buf_);
            freeHostBuffer(res_typed_table_buf_);
            res_desc_shadow_.clear();
            res_typed_shadow_.clear();
            return false;
        }
        std::memcpy(res_desc_buf_.mapped, res_desc_shadow_.data(), res_desc_shadow_.size());
        if (DescriptorAudit* audit = vk.descriptorAudit())
        {
            // The pool's commits copy the shadow: what it names is what the GPU reads once committed.
            audit->regionReset(res_desc_shadow_.data(), res_desc_shadow_.size(), "bindless pool shadow");
        }
        std::memcpy(res_typed_table_buf_.mapped, res_typed_shadow_.data(), res_typed_shadow_.size());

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

        // Bookkeeping grows with the slots handed out (takeFreeResourceSlotLocked), within this capacity: pages past
        // the high-water mark are never touched, and references to slots stay valid as it grows.
        res_slots_.clear();
        res_slots_.reserve(res_pool_slots_);
        res_slots_.emplace_back();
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
        uint8_t* const d = res_desc_shadow_.data();
        uint8_t* const sampled =
            d + res_binding_offsets_[kBindingSampledImage] + size_t(pool_slot) * null_sampled_image_.size();
        uint8_t* const storage =
            d + res_binding_offsets_[kBindingStorageImage] + size_t(pool_slot) * null_storage_image_.size();
        std::memcpy(sampled, null_sampled_image_.data(), null_sampled_image_.size());
        std::memcpy(storage, null_storage_image_.data(), null_storage_image_.size());
        if (DescriptorAudit* audit = dev_.vk->descriptorAudit())
        {
            audit->descriptorsCleared(sampled, null_sampled_image_.size());
            audit->descriptorsCleared(storage, null_storage_image_.size());
        }
        std::memcpy(d + res_binding_offsets_[kBindingStorageBuffer] + size_t(pool_slot) * null_storage_buffer_.size(),
                    null_storage_buffer_.data(), null_storage_buffer_.size());
        if (texel_buffers_)
        {
            std::memcpy(d + res_binding_offsets_[kBindingUniformTexelBuffer] +
                            size_t(pool_slot) * null_uniform_texel_.size(),
                        null_uniform_texel_.data(), null_uniform_texel_.size());
            std::memcpy(d + res_binding_offsets_[kBindingStorageTexelBuffer] +
                            size_t(pool_slot) * null_storage_texel_.size(),
                        null_storage_texel_.data(), null_storage_texel_.size());
        }
        std::memset(res_typed_shadow_.data() +
                        size_t(pool_slot) * shader::typed_buffer_table_layout::kEntryWords * sizeof(uint32_t),
                    0, shader::typed_buffer_table_layout::kEntryWords * sizeof(uint32_t));
    }

    void BindlessHeapSystem::commitResourceSlotLocked(uint32_t pool_slot)
    {
        using namespace shader::bindless_layout;
        auto copy = [&](uint32_t binding, size_t stride) {
            const size_t off = res_binding_offsets_[binding] + size_t(pool_slot) * stride;
            std::memcpy(res_desc_buf_.mapped + off, res_desc_shadow_.data() + off, stride);
        };
        copy(kBindingSampledImage, null_sampled_image_.size());
        copy(kBindingStorageImage, null_storage_image_.size());
        copy(kBindingStorageBuffer, null_storage_buffer_.size());
        if (texel_buffers_)
        {
            copy(kBindingUniformTexelBuffer, null_uniform_texel_.size());
            copy(kBindingStorageTexelBuffer, null_storage_texel_.size());
        }
        constexpr size_t kTypedBytes = shader::typed_buffer_table_layout::kEntryWords * sizeof(uint32_t);
        std::memcpy(res_typed_table_buf_.mapped + size_t(pool_slot) * kTypedBytes,
                    res_typed_shadow_.data() + size_t(pool_slot) * kTypedBytes, kTypedBytes);
        if (DescriptorAudit* audit = dev_.vk->descriptorAudit())
        {
            audit->checkWrite("bindless pool commit", VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                              res_desc_buf_.mapped + res_binding_offsets_[kBindingSampledImage] +
                                  size_t(pool_slot) * null_sampled_image_.size(),
                              null_sampled_image_.size());
            audit->checkWrite("bindless pool commit", VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                              res_desc_buf_.mapped + res_binding_offsets_[kBindingStorageImage] +
                                  size_t(pool_slot) * null_storage_image_.size(),
                              null_storage_image_.size());
        }
        ResourcePoolSlot& slot = res_slots_[pool_slot];
        if (!slot.publish_queued)
        {
            slot.publish_queued = true;
            unpublished_res_slots_.push_back(pool_slot);
        }
    }

    void BindlessHeapSystem::releaseHeldImageLocked(uint64_t image_id)
    {
        std::lock_guard refs(image_refs_mutex_);
        if (auto it = held_image_refs_.find(image_id); it != held_image_refs_.end() && --it->second == 0u)
        {
            held_image_refs_.erase(it);
        }
    }

    void BindlessHeapSystem::releaseStaleImageLocked(ResourcePoolSlot& slot)
    {
        if (slot.stale_image_id != 0u)
        {
            releaseHeldImageLocked(std::exchange(slot.stale_image_id, 0u));
        }
    }

    void BindlessHeapSystem::setEntrySlotLocked(HeapMirror& m, uint32_t entry, uint32_t pool_slot)
    {
        if (const uint32_t old = m.slot_pool[entry]; old != 0u)
        {
            std::vector<EntryRef>& from = res_slots_[old].entries;
            const uint32_t at = m.entry_pos[entry];
            from[at] = from.back();
            from[at].heap->entry_pos[from[at].entry] = at;
            from.pop_back();
            --m.live_entries;
        }
        if (pool_slot != 0u)
        {
            std::vector<EntryRef>& to = res_slots_[pool_slot].entries;
            m.entry_pos[entry] = static_cast<uint32_t>(to.size());
            to.push_back({&m, entry});
            ++m.live_entries;
        }
        m.slot_pool[entry] = pool_slot;
        if (pool_slot != 0u && image_descriptors_indexed_ && viewsNewerThanReadersLocked(m, pool_slot))
        {
            freezeIndirLocked(m);
        }
        storeIndirLocked(m, entry, pool_slot);
    }

    void BindlessHeapSystem::noteViewsMadeLocked(uint32_t pool_slot)
    {
        res_slots_[pool_slot].views_made = ++view_serial_;
        dev_.vk->submittedMarks(marks_scratch_);
        if (!views_made_.empty() && views_made_.back().marks == marks_scratch_)
        {
            views_made_.back().serial = view_serial_;
        }
        else
        {
            views_made_.push_back({view_serial_, marks_scratch_});
        }
    }

    bool BindlessHeapSystem::viewsNewerThanReadersLocked(const HeapMirror& m, uint32_t pool_slot)
    {
        if (!m.indir_handed)
        {
            return false;
        }
        const ResourcePoolSlot& s = res_slots_[pool_slot];
        // Not published, its views may still be made (makeDeferredLocked) and written in place. Otherwise, work
        // handed the indirection after the views were made was submitted after them, and sees their headers.
        if (s.published || s.key.kind != 2u)
        {
            if (s.views_made <= views_settled_ || s.views_made <= m.indir_handed_serial)
            {
                return false;
            }
            while (!views_made_.empty() && dev_.vk->marksPassed(views_made_.front().marks))
            {
                views_settled_ = views_made_.front().serial;
                views_made_.pop_front();
            }
            if (s.views_made <= views_settled_)
            {
                return false;
            }
        }
        // Only work submitted since the handout can read it: is any of that not done?
        dev_.vk->submittedMarks(marks_scratch_);
        bool since = false;
        for (size_t i = 0; i < marks_scratch_.size(); ++i)
        {
            if (i < m.indir_handed_marks.size() && marks_scratch_[i] <= m.indir_handed_marks[i])
            {
                marks_scratch_[i] = 0u;
            }
            else
            {
                since = true;
            }
        }
        return since && !dev_.vk->marksPassed(marks_scratch_);
    }

    void BindlessHeapSystem::freezeIndirLocked(HeapMirror& m)
    {
        BindlessHostBuffer next{};
        for (auto it = spare_indir_.begin(); it != spare_indir_.end(); ++it)
        {
            if (it->size == m.indir_buf.size)
            {
                next = *it;
                spare_indir_.erase(it);
                break;
            }
        }
        if (next.buffer == VK_NULL_HANDLE &&
            !allocHostBuffer(m.indir_buf.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, next))
        {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true))
            {
                AME_LOG_ERROR("d3d12_xs",
                              "bindless resource heap 0x%llX: no memory for a copy of its indirection; work in flight "
                              "may be led to views made after it started",
                              static_cast<unsigned long long>(m.base_va));
            }
            return;
        }
        std::memcpy(next.mapped, m.indir_buf.mapped, static_cast<size_t>(m.indir_buf.size));
        // Command buffers being recorded may have been handed the address too (queueMarks counts them).
        FrozenIndir f{};
        f.marks = dev_.vk->queueMarks();
        f.buf = std::exchange(m.indir_buf, next);
        frozen_indir_.push_back(std::move(f));
        noteFrozenMarksLocked(frozen_indir_.back().marks);
        m.indir_handed = false;
        ++indir_freezes_;
    }

    void BindlessHeapSystem::reapFrozenIndirLocked()
    {
        bool reaped = false;
        while (!frozen_indir_.empty() && dev_.vk->marksPassed(frozen_indir_.front().marks))
        {
            BindlessHostBuffer buf = frozen_indir_.front().buf;
            frozen_indir_.pop_front();
            reaped = true;
            if (spare_indir_.size() < 4u)
            {
                spare_indir_.push_back(buf);
            }
            else
            {
                freeHostBuffer(buf);
            }
        }
        if (reaped)
        {
            frozen_marks_.clear();
            for (const FrozenIndir& f : frozen_indir_)
            {
                noteFrozenMarksLocked(f.marks);
            }
        }
    }

    void BindlessHeapSystem::noteFrozenMarksLocked(const std::vector<uint64_t>& marks)
    {
        // The queues' part only: a command buffer that was handed a frozen indirection is recording or submitted
        // (VkQueueState::recording), whatever its D3D12 queue does meanwhile.
        dev_.vk->submittedMarks(marks_scratch_);
        const size_t queues = std::min(marks.size(), marks_scratch_.size());
        frozen_marks_.resize(std::max(frozen_marks_.size(), queues), 0u);
        for (size_t i = 0; i < queues; ++i)
        {
            frozen_marks_[i] = std::max(frozen_marks_[i], marks[i]);
        }
    }

    void BindlessHeapSystem::handOutIndirLocked(HeapMirror& m, SyncResult& res)
    {
        if (!m.indir_handed)
        {
            m.indir_handed = true;
            m.indir_handed_serial = view_serial_;
            dev_.vk->submittedMarks(m.indir_handed_marks);
        }
        res.indir_address = m.indir_buf.address;
        res.indir_size = m.indir_buf.size;
    }

    void BindlessHeapSystem::storeIndirLocked(HeapMirror& m, uint32_t entry, uint32_t pool_slot)
    {
        if (!m.indir_buf.mapped || entry >= m.count)
        {
            return;
        }
        // Shaders index the pool with the word as is: one past its end reads whatever memory follows the
        // descriptor buffer.
        const uint32_t slots = m.is_sampler ? smp_pool_slots_ : res_pool_slots_;
        if (pool_slot >= slots)
        {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true))
            {
                AME_LOG_ERROR("d3d12_xs",
                              "bindless %s heap 0x%llX entry %u: pool slot %u is past the pool (%u slots); it leads "
                              "to null",
                              m.is_sampler ? "sampler" : "resource", static_cast<unsigned long long>(m.base_va), entry,
                              pool_slot, slots);
            }
            pool_slot = 0u;
        }
        reinterpret_cast<uint32_t*>(m.indir_buf.mapped)[shader::bindless_layout::kIndirHeaderWords + entry] = pool_slot;
    }

    uint32_t BindlessHeapSystem::takeFreeResourceSlotLocked()
    {
        if (next_res_slot_ < res_pool_slots_)
        {
            res_slots_.emplace_back();
            return next_res_slot_++;
        }
        if (res_free_.empty())
        {
            reapRetiredResourceSlotsLocked();
        }
        if (res_free_.empty())
        {
            return 0u;
        }
        const uint32_t pool_slot = res_free_.back();
        res_free_.pop_back();
        return pool_slot;
    }

    uint32_t BindlessHeapSystem::moveResourceSlotLocked(uint32_t pool_slot)
    {
        const uint32_t to = takeFreeResourceSlotLocked();
        if (to == 0u)
        {
            return 0u;
        }
        ResourcePoolSlot& o = res_slots_[pool_slot];
        ResourcePoolSlot& n = res_slots_[to];
        n.key = o.key;
        n.refcount = std::exchange(o.refcount, 0u);
        n.entries = std::move(o.entries);
        o.entries.clear();
        // The indirection keeps leading to the old slot until the new one is published.
        for (const EntryRef& e : n.entries)
        {
            e.heap->slot_pool[e.entry] = to;
        }
        n.replaces = pool_slot;
        if (!o.destroyed)
        {
            res_by_key_[o.key] = to;
        }
        n.destroyed = o.destroyed;
        n.stale = o.stale;
        if (n.stale)
        {
            stale_res_slots_.insert(to);
        }
        // The image the old slot's descriptors view stays held until it is done retiring.
        o.retire_hold = active_image_slots_.contains(pool_slot) ? o.image_id : std::exchange(o.stale_image_id, 0u);
        if (o.retire_hold != 0u && active_image_slots_.contains(pool_slot))
        {
            std::lock_guard refs(image_refs_mutex_);
            ++held_image_refs_[o.retire_hold];
        }
        releaseStaleImageLocked(o);
        removeActiveImageSlotLocked(pool_slot);
        unindexResourceSlotVaLocked(pool_slot);
        active_buffer_slots_.erase(pool_slot);
        stale_res_slots_.erase(pool_slot);
        o.stale = false;
        o.destroyed = false;
        ++res_slot_moves_;
        ++res_slot_moves_total_;
        return to;
    }

    void BindlessHeapSystem::detachResourceSlotLocked(uint32_t pool_slot)
    {
        ResourcePoolSlot& s = res_slots_[pool_slot];
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true))
        {
            AME_LOG_WARN("d3d12_xs",
                         "bindless resource pool full (%u slots, %zu retiring): a slot that must be written again "
                         "while work may read it leads to null until its heap entries are synced again",
                         res_pool_slots_, retired_res_slot_count_);
        }
        ++res_slots_detached_;
        ++res_slots_detached_total_;
        if (!s.destroyed)
        {
            res_by_key_.erase(s.key);
        }
        while (!s.entries.empty())
        {
            const EntryRef e = s.entries.back();
            setEntrySlotLocked(*e.heap, e.entry, 0u);
            setDirtyBitLocked(*e.heap, e.entry);
        }
        s.refcount = 1u;
        releaseResourceSlotLocked(pool_slot);
    }

    void BindlessHeapSystem::retireResourceSlotLocked(uint32_t pool_slot)
    {
        ResourcePoolSlot& s = res_slots_[pool_slot];
        if (const uint32_t replaced = std::exchange(s.replaces, 0u); replaced != 0u)
        {
            // Taken over but never published: the indirection may have led to either (the entries were pointed
            // elsewhere since).
            queueRetiredResourceSlotLocked(replaced);
        }
        if (s.retire_hold == 0u)
        {
            s.retire_hold = active_image_slots_.contains(pool_slot) ? s.image_id : std::exchange(s.stale_image_id, 0u);
            if (s.retire_hold != 0u && active_image_slots_.contains(pool_slot))
            {
                std::lock_guard refs(image_refs_mutex_);
                ++held_image_refs_[s.retire_hold];
            }
        }
        releaseStaleImageLocked(s);
        removeActiveImageSlotLocked(pool_slot);
        unindexResourceSlotVaLocked(pool_slot);
        active_buffer_slots_.erase(pool_slot);
        stale_res_slots_.erase(pool_slot);
        queueRetiredResourceSlotLocked(pool_slot);
    }

    void BindlessHeapSystem::queueRetiredResourceSlotLocked(uint32_t pool_slot)
    {
        // Work reads a slot only through the indirection, when it runs: what is recorded, parked or submitted after
        // this reads what the indirection leads to then. Marks of work recorded but not submitted yet (or of CPU
        // queues) would keep a slot for as long as the caller's own translation runs, or the title holds its queue
        // parked, and slots retired early in a sync could not be reused later in it.
        dev_.vk->submittedMarks(retire_marks_);
        // A frozen indirection (freezeIndirLocked) may still lead its work here.
        for (size_t i = 0; i < frozen_marks_.size() && i < retire_marks_.size(); ++i)
        {
            retire_marks_[i] = std::max(retire_marks_[i], frozen_marks_[i]);
        }
        if (retired_res_slots_.empty() || retired_res_slots_.back().marks != retire_marks_)
        {
            retired_res_slots_.emplace_back().marks = retire_marks_;
        }
        retired_res_slots_.back().slots.push_back(pool_slot);
        ++retired_res_slot_count_;
        // Never published: the indirection may still lead to the slot it took over.
        if (const uint32_t replaced = std::exchange(res_slots_[pool_slot].replaces, 0u); replaced != 0u)
        {
            queueRetiredResourceSlotLocked(replaced);
        }
    }

    void BindlessHeapSystem::publishResourceSlotsLocked()
    {
        if (!deferred_publish_.empty())
        {
            publishDeferredResourceSlotsLocked();
        }
        enum class Defer
        {
            unknown,
            no, // nothing submitted is incomplete
            yes,
        } defer = Defer::unknown;
        for (const uint32_t p : unpublished_res_slots_)
        {
            ResourcePoolSlot& s = res_slots_[p];
            s.publish_queued = false;
            if (s.refcount == 0u)
            {
                continue;
            }
            s.published = true;
            if (s.replaces != 0u && image_descriptors_indexed_ && active_image_slots_.contains(p))
            {
                // Work running now may have cached the header its view's index named before the view was made
                // (that of a view destroyed long ago, whose image memory may be gone): it keeps reading the slot it
                // replaces, which views an image held until then. Later work reads this one.
                if (defer == Defer::unknown)
                {
                    dev_.vk->submittedMarks(retire_marks_);
                    defer = dev_.vk->marksPassed(retire_marks_) ? Defer::no : Defer::yes;
                    if (defer == Defer::yes &&
                        (deferred_publish_.empty() || deferred_publish_.back().marks != retire_marks_))
                    {
                        deferred_publish_.emplace_back().marks = retire_marks_;
                    }
                }
                if (defer == Defer::yes)
                {
                    deferred_publish_.back().slots.push_back({p, s.replaces, s.populate_seq});
                    continue;
                }
            }
            if (const uint32_t replaced = std::exchange(s.replaces, 0u); replaced != 0u)
            {
                for (const EntryRef& e : s.entries)
                {
                    storeIndirLocked(*e.heap, e.entry, p);
                }
                // Marks taken once the indirection no longer leads to it: they cover all work that may read it.
                queueRetiredResourceSlotLocked(replaced);
            }
        }
        unpublished_res_slots_.clear();
    }

    void BindlessHeapSystem::publishDeferredResourceSlotsLocked()
    {
        while (!deferred_publish_.empty() && dev_.vk->marksPassed(deferred_publish_.front().marks))
        {
            const DeferredPublish d = std::move(deferred_publish_.front());
            deferred_publish_.pop_front();
            for (const DeferredPublish::Slot& e : d.slots)
            {
                ResourcePoolSlot& s = res_slots_[e.pool_slot];
                // Moved again, retired (which retired what it replaced) or reused since: nothing left to do here.
                if (s.refcount == 0u || s.replaces != e.replaces || s.populate_seq != e.populate_seq)
                {
                    continue;
                }
                s.replaces = 0u;
                for (const EntryRef& r : s.entries)
                {
                    storeIndirLocked(*r.heap, r.entry, e.pool_slot);
                }
                queueRetiredResourceSlotLocked(e.replaces);
            }
        }
    }

    bool BindlessHeapSystem::replacesLocked(uint32_t pool_slot, uint32_t old) const noexcept
    {
        for (uint32_t p = pool_slot, hops = 0; p != 0u && p < res_slots_.size() && hops < 64u; ++hops)
        {
            p = res_slots_[p].replaces;
            if (p == old)
            {
                return true;
            }
        }
        return false;
    }

    void BindlessHeapSystem::reapRetiredResourceSlotsLocked()
    {
        while (!retired_res_slots_.empty() && dev_.vk->marksPassed(retired_res_slots_.front().marks))
        {
            const RetiredSlots r = std::move(retired_res_slots_.front());
            retired_res_slots_.pop_front();
            retired_res_slot_count_ -= r.slots.size();
            for (const uint32_t p : r.slots)
            {
                ResourcePoolSlot& s = res_slots_[p];
                if (const uint64_t held = std::exchange(s.retire_hold, 0u); held != 0u)
                {
                    releaseHeldImageLocked(held);
                }
                s.image_va = 0;
                s.image_width = 0;
                s.image_height = 0;
                s.image_id = 0;
                s.buffer_address = 0;
                s.buffer_bytes = 0;
                s.allow_uav = false;
                s.plane = kNoPlane;
                s.published = false;
                // Free slots hold null descriptors: nothing keeps the image they viewed alive any more.
                writeNullResourceSlotLocked(p);
                commitResourceSlotLocked(p);
                res_free_.push_back(p);
            }
        }
    }

    bool BindlessHeapSystem::waitRetiredResourceSlotsLocked(std::unique_lock<std::mutex>& lock)
    {
        // Below this many free slots a sync waits for retiring ones rather than detach slots it must write again (one
        // sync can need thousands: every buffer slot of a retired import moves); not with few retiring (a pool full of
        // live slots would make every sync wait for the GPU).
        const size_t low_free = std::max<size_t>(1024u, res_pool_slots_ / 16u);
        constexpr size_t kWorthWaiting = 256;
        const auto free_now = [&] {
            return size_t(res_pool_slots_ - std::min(next_res_slot_, res_pool_slots_)) + res_free_.size();
        };
        const size_t free_slots = free_now();
        if (free_slots >= low_free || retired_res_slot_count_ < kWorthWaiting)
        {
            return false;
        }
        // The oldest batches that bring the free slots up to twice the threshold (all of them when they do not).
        const std::vector<uint64_t>* marks = nullptr;
        size_t freed = 0;
        for (const RetiredSlots& r : retired_res_slots_)
        {
            marks = &r.marks;
            freed += r.slots.size();
            if (free_slots + freed >= 2u * low_free)
            {
                break;
            }
        }
        const std::vector<uint64_t> wait_marks = *marks;
        const size_t retiring = retired_res_slot_count_;
        // Work parked on a virtual queue may need this lock to finish.
        VkImageCache& images = *dev_.images;
        images.pin();
        lock.unlock();
        images.mutex().unlock();
        const auto t0 = std::chrono::steady_clock::now();
        bool passed = false;
        while (!(passed = dev_.vk->marksPassed(wait_marks)) &&
               std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2))
        {
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        const double waited_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        images.mutex().lock();
        lock.lock();
        images.unpin();
        reapRetiredResourceSlotsLocked();
        ++res_pool_waits_;
        // At most one line a second (a pool kept nearly full waits on many syncs), and every timeout.
        const auto now = std::chrono::steady_clock::now();
        if (!passed || now - res_pool_wait_logged_ >= std::chrono::seconds(1))
        {
            res_pool_wait_logged_ = now;
            AME_LOG_WARN("d3d12_xs",
                         "bindless resource pool nearly full (%zu free, %zu retiring): waited %.1f ms for the work "
                         "submitted before %zu of them%s; %zu free, %zu retiring now (%llu waits)",
                         free_slots, retiring, waited_ms, freed, passed ? "" : " (timed out)", free_now(),
                         retired_res_slot_count_, static_cast<unsigned long long>(res_pool_waits_));
        }
        return true;
    }

    void BindlessHeapSystem::writeNullSamplerSlotLocked(uint32_t pool_slot)
    {
        std::memcpy(smp_desc_buf_.mapped + smp_binding_offset_ + size_t(pool_slot) * default_sampler_desc_.size(),
                    default_sampler_desc_.data(), default_sampler_desc_.size());
    }

    uint64_t BindlessHeapSystem::sampledDescriptorHash(uint32_t pool_slot) const noexcept
    {
        const size_t size = null_sampled_image_.size();
        const uint8_t* d = res_desc_shadow_.data() +
                           res_binding_offsets_[shader::bindless_layout::kBindingSampledImage] + size_t(pool_slot) * size;
        return fnv1a(d, size);
    }

    BindlessHeapSystem::EntrySlot BindlessHeapSystem::entrySlot(uint64_t heap_base_va, uint32_t entry)
    {
        std::lock_guard lock(mutex_);
        const auto it = heaps_.find(heap_base_va);
        if (it == heaps_.end() || it->second->is_sampler || entry >= it->second->count)
        {
            return {};
        }
        const HeapMirror& m = *it->second;
        const uint32_t p = m.slot_pool[entry];
        const auto* indir_words = reinterpret_cast<const uint32_t*>(m.indir_buf.mapped);
        const uint32_t indir = indir_words ? indir_words[shader::bindless_layout::kIndirHeaderWords + entry] : 0u;
        return {p, p < res_slots_.size() ? res_slots_[p].image_id : 0u, indir};
    }

    uint32_t BindlessHeapSystem::indirectionWord(VkDeviceAddress indir_address, uint32_t entry)
    {
        std::lock_guard lock(mutex_);
        const auto word = [&](const BindlessHostBuffer& b) {
            const size_t at = (size_t(shader::bindless_layout::kIndirHeaderWords) + entry) * sizeof(uint32_t);
            return at + sizeof(uint32_t) <= b.size ? reinterpret_cast<const uint32_t*>(b.mapped + at)[0] : UINT32_MAX;
        };
        for (const auto& [va, m] : heaps_)
        {
            if (m->indir_buf.address == indir_address)
            {
                return word(m->indir_buf);
            }
        }
        for (const FrozenIndir& f : frozen_indir_)
        {
            if (f.buf.address == indir_address)
            {
                return word(f.buf);
            }
        }
        return UINT32_MAX;
    }

    uint64_t BindlessHeapSystem::indirectionFreezes()
    {
        std::lock_guard lock(mutex_);
        return indir_freezes_;
    }

    std::vector<uint8_t> BindlessHeapSystem::sampledDescriptor(uint32_t pool_slot)
    {
        std::lock_guard lock(mutex_);
        if (!res_desc_buf_.mapped || pool_slot >= res_pool_slots_)
        {
            return {};
        }
        const size_t size = null_sampled_image_.size();
        const uint8_t* d = res_desc_buf_.mapped + res_binding_offsets_[shader::bindless_layout::kBindingSampledImage] +
                           size_t(pool_slot) * size;
        return {d, d + size};
    }

    BindlessHeapSystem::SlotState BindlessHeapSystem::resourceSlotState(uint32_t pool_slot)
    {
        std::lock_guard lock(mutex_);
        if (std::find(res_free_.begin(), res_free_.end(), pool_slot) != res_free_.end() ||
            pool_slot >= next_res_slot_)
        {
            return SlotState::free;
        }
        const bool retiring =
            std::any_of(retired_res_slots_.begin(), retired_res_slots_.end(), [&](const RetiredSlots& r) {
                return std::find(r.slots.begin(), r.slots.end(), pool_slot) != r.slots.end();
            });
        return retiring ? SlotState::retiring : SlotState::live;
    }

    BindlessHeapSystem::ResourcePoolStats BindlessHeapSystem::resourcePoolStats()
    {
        std::lock_guard lock(mutex_);
        return {size_t(res_pool_slots_ - std::min(next_res_slot_, res_pool_slots_)) + res_free_.size(),
                retired_res_slot_count_, res_slot_moves_total_, res_slots_detached_total_, res_pool_slots_};
    }

    void BindlessHeapSystem::reportFaultImage(uint64_t image_id, uint64_t guest_va)
    {
        // The report runs on whichever thread saw the device lost, possibly while a sync holds the lock (and waits
        // for the GPU): give up instead of waiting for it.
        std::unique_lock lock(mutex_, std::defer_lock);
        for (int i = 0; i < 50 && !lock.try_lock(); ++i)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!lock.owns_lock())
        {
            AME_LOG_ERROR("d3d12_xs", "      (bindless heaps busy: their slots for image id %llu not checked)",
                          static_cast<unsigned long long>(image_id));
            return;
        }
        if (!res_desc_buf_.mapped)
        {
            return;
        }
        const std::unordered_set<uint32_t> free_slots(res_free_.begin(), res_free_.end());
        auto describe = [&](uint32_t p, const char* what, const char* descriptor) {
            const ResourcePoolSlot& s = res_slots_[p];
            TextureDescriptor t{};
            const uint64_t key_va = s.key.kind == 2u && isPlausibleTextureDescriptor(s.key.words.data(), t) ? t.va : 0u;
            AME_LOG_ERROR("d3d12_xs",
                          "      bindless pool slot %u %s: descriptor %s, refcount %u, %s%s%s, now image id %llu, T# "
                          "0x%llX, populated %llu times",
                          p, what, descriptor, s.refcount, active_image_slots_.contains(p) ? "active" : "not active",
                          s.stale ? ", stale" : "", free_slots.contains(p) ? ", on the free list" : "",
                          static_cast<unsigned long long>(s.image_id), static_cast<unsigned long long>(key_va),
                          static_cast<unsigned long long>(s.populate_seq));
            for (const auto& [va, m] : heaps_)
            {
                if (m->is_sampler)
                {
                    continue;
                }
                const auto* indir = m->indir_buf.mapped ? reinterpret_cast<const uint32_t*>(m->indir_buf.mapped) +
                                                              shader::bindless_layout::kIndirHeaderWords
                                                        : nullptr;
                for (uint32_t e = 0; e < m->count && indir; ++e)
                {
                    if (m->slot_pool[e] == p || indir[e] == p)
                    {
                        AME_LOG_ERROR("d3d12_xs", "        heap 0x%llX entry %u: mirror holds pool slot %u, indirection %u",
                                      static_cast<unsigned long long>(va), e, m->slot_pool[e], indir[e]);
                    }
                }
            }
        };
        size_t shown = 0;
        size_t matches = 0;
        for (uint32_t p = 1; p < next_res_slot_ && p < res_slots_.size(); ++p)
        {
            const ResourcePoolSlot& s = res_slots_[p];
            if (s.last_image_id != image_id && (s.key.kind != 2u || s.resource_va != guest_va))
            {
                continue;
            }
            ++matches;
            if (shown++ >= 16u)
            {
                continue;
            }
            const bool holds = s.last_image_id == image_id && sampledDescriptorHash(p) == s.last_sampled_hash;
            describe(p, s.last_image_id == image_id ? "viewed it" : "is indexed at its address",
                     holds ? "STILL VIEWS IT" : "not its view now");
        }
        if (matches == 0)
        {
            AME_LOG_ERROR("d3d12_xs", "      no bindless pool slot viewed image id %llu or is indexed at 0x%llX",
                          static_cast<unsigned long long>(image_id), static_cast<unsigned long long>(guest_va));
        }
        // The descriptors of its destroyed views, wherever a slot holds them now (AME_VK_ADDRESS_REPORT notes them).
        const std::vector<VkBackend::DestroyedView> views = dev_.vk->destroyedViews(image_id);
        size_t held = 0;
        {
            // What the GPU reads, not the shadow.
            const uint8_t* const pool = res_desc_buf_.mapped;
            for (uint32_t p = 1; p < next_res_slot_ && p < res_slots_.size() && !views.empty(); ++p)
            {
                for (const VkBackend::DestroyedView& v : views)
                {
                    using namespace shader::bindless_layout;
                    const bool storage = v.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                    const size_t stride = storage ? null_storage_image_.size() : null_sampled_image_.size();
                    if (v.size != stride)
                    {
                        continue;
                    }
                    const uint8_t* d = pool +
                                       res_binding_offsets_[storage ? kBindingStorageImage : kBindingSampledImage] +
                                       size_t(p) * stride;
                    if (std::memcmp(d, v.bytes.data(), v.size) != 0)
                    {
                        continue;
                    }
                    if (held++ < 16u)
                    {
                        // A descriptor of a few bytes (NVIDIA: a texture header index) is given to the next view the
                        // driver makes: bytes written for the slot's image since are that view's, not a stale one.
                        const ResourcePoolSlot& s = res_slots_[p];
                        const bool rewritten =
                            !storage && s.last_image_id != image_id && sampledDescriptorHash(p) == s.last_sampled_hash;
                        char where[128];
                        std::snprintf(where, sizeof(where), "of the %s binding%s", storage ? "storage" : "sampled",
                                      rewritten ? " as written for its image since (a reused descriptor)" : "");
                        describe(p, "holds a destroyed view of it", where);
                    }
                    break;
                }
            }
        }
        if (!views.empty() && held == 0)
        {
            AME_LOG_ERROR("d3d12_xs", "      no bindless pool slot holds any of the %zu destroyed views of image id %llu",
                          views.size(), static_cast<unsigned long long>(image_id));
        }
        // Whatever the image: an indirection entry the GPU reads must lead to the slot the mirror holds, and that
        // slot must be held.
        size_t mismatched = 0;
        size_t unheld = 0;
        for (const auto& [va, m] : heaps_)
        {
            if (m->is_sampler || !m->indir_buf.mapped)
            {
                continue;
            }
            const auto* indir =
                reinterpret_cast<const uint32_t*>(m->indir_buf.mapped) + shader::bindless_layout::kIndirHeaderWords;
            for (uint32_t e = 0; e < m->count; ++e)
            {
                const uint32_t p = indir[e];
                // A moved slot not published yet leaves the indirection at the one it took over.
                const bool moving = p != m->slot_pool[e] && replacesLocked(m->slot_pool[e], p);
                const bool bad_map = p != m->slot_pool[e] && !moving;
                const bool bad_ref = p != 0u && p < res_slots_.size() && res_slots_[p].refcount == 0u && !moving;
                if ((bad_map || bad_ref) && mismatched + unheld < 8u)
                {
                    AME_LOG_ERROR("d3d12_xs", "      heap 0x%llX entry %u: indirection %u, mirror %u, refcount %u",
                                  static_cast<unsigned long long>(va), e, p, m->slot_pool[e],
                                  p < res_slots_.size() ? res_slots_[p].refcount : 0u);
                }
                mismatched += bad_map ? 1u : 0u;
                unheld += bad_ref ? 1u : 0u;
            }
        }
        AME_LOG_ERROR("d3d12_xs", "      bindless indirection entries off their mirror: %zu, leading to unheld slots: %zu",
                      mismatched, unheld);
        if (dev_.vk->descriptorAudit())
        {
            const size_t stale = auditResourcePoolLocked();
            AME_LOG_ERROR("d3d12_xs", "      descriptor audit: %zu stale descriptors in the bindless pool", stale);
        }
    }

    size_t BindlessHeapSystem::auditResourcePool()
    {
        std::lock_guard lock(mutex_);
        return auditResourcePoolLocked();
    }

    size_t BindlessHeapSystem::auditResourcePoolLocked()
    {
        DescriptorAudit* audit = dev_.vk->descriptorAudit();
        if (!audit || !res_desc_buf_.mapped)
        {
            return 0;
        }
        using namespace shader::bindless_layout;
        const std::unordered_set<uint32_t> free_slots(res_free_.begin(), res_free_.end());
        std::unordered_set<uint32_t> retiring;
        for (const RetiredSlots& r : retired_res_slots_)
        {
            retiring.insert(r.slots.begin(), r.slots.end());
        }
        size_t stale = 0;
        size_t off_shadow = 0;
        for (uint32_t p = 1; p < next_res_slot_ && p < res_slots_.size(); ++p)
        {
            for (const auto& [binding, type, size] :
                 {std::tuple{kBindingSampledImage, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, null_sampled_image_.size()},
                  std::tuple{kBindingStorageImage, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, null_storage_image_.size()}})
            {
                const size_t off = res_binding_offsets_[binding] + size_t(p) * size;
                const uint8_t* gpu = res_desc_buf_.mapped + off;
                if (std::memcmp(gpu, res_desc_shadow_.data() + off, size) != 0 && off_shadow++ < 8u)
                {
                    AME_LOG_ERROR("d3d12_xs", "descriptor audit: bindless pool slot %u %s descriptor differs from its "
                                              "shadow",
                                  p, type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ? "storage" : "sampled");
                }
                DescriptorAudit::StaleHit hit{};
                if (!audit->stale(gpu, size, type, hit))
                {
                    continue;
                }
                if (stale++ >= 16u)
                {
                    continue;
                }
                const ResourcePoolSlot& s = res_slots_[p];
                AME_LOG_ERROR(
                    "d3d12_xs",
                    "descriptor audit: bindless pool slot %u (%s, refcount %u, %zu heap entries, %s) holds the %s "
                    "descriptor of a view of image id %llu destroyed %.3f s ago; slot image id %llu, last %llu, "
                    "retire hold %llu, stale hold %llu, populated %llu times",
                    p,
                    free_slots.contains(p) ? "free"
                    : retiring.contains(p) ? "retiring"
                                           : "live",
                    s.refcount, s.entries.size(), s.published ? "published" : "unpublished",
                    type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ? "storage" : "sampled",
                    static_cast<unsigned long long>(hit.image_id), hit.age_s,
                    static_cast<unsigned long long>(s.image_id), static_cast<unsigned long long>(s.last_image_id),
                    static_cast<unsigned long long>(s.retire_hold), static_cast<unsigned long long>(s.stale_image_id),
                    static_cast<unsigned long long>(s.populate_seq));
            }
        }
        return stale;
    }

    void BindlessHeapSystem::addActiveImageSlotLocked(uint32_t pool_slot, uint64_t image_id, bool allow_uav)
    {
        if (active_image_slots_.insert(pool_slot).second && image_id != 0u)
        {
            std::lock_guard refs(image_refs_mutex_);
            ++active_image_refs_[image_id];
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
            const uint64_t image_id = res_slots_[pool_slot].image_id;
            if (image_id != 0u)
            {
                std::lock_guard refs(image_refs_mutex_);
                if (auto it = active_image_refs_.find(image_id); it != active_image_refs_.end())
                {
                    if (--it->second == 0u)
                    {
                        active_image_refs_.erase(it);
                    }
                }
            }
        }
        unready_image_slots_.erase(pool_slot);
        unwatched_image_slots_.erase(pool_slot);
        active_uav_image_slots_.erase(pool_slot);
        plane_image_slots_.erase(pool_slot);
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

    bool BindlessHeapSystem::populateResourceSlotLocked(uint32_t& pool_slot, const ResourceKey& key)
    {
        if (res_slots_[pool_slot].published && res_slots_[pool_slot].refcount != 0u)
        {
            const uint32_t to = moveResourceSlotLocked(pool_slot);
            if (to == 0u)
            {
                detachResourceSlotLocked(std::exchange(pool_slot, 0u));
                return false;
            }
            pool_slot = to;
        }
        releaseStaleImageLocked(res_slots_[pool_slot]);
        const bool populated = populateResourceSlotBytesLocked(pool_slot, key);
        commitResourceSlotLocked(pool_slot);
        return populated;
    }

    bool BindlessHeapSystem::populateResourceSlotBytesLocked(uint32_t pool_slot, const ResourceKey& key)
    {
        using namespace shader::bindless_layout;
        VkBackend& vk = *dev_.vk;
        ResourcePoolSlot& slot = res_slots_[pool_slot];
        ++slot.populate_seq;
        removeActiveImageSlotLocked(pool_slot);
        unindexResourceSlotVaLocked(pool_slot);
        active_buffer_slots_.erase(pool_slot);
        stale_res_slots_.erase(pool_slot);
        slot.buffer_address = 0;
        slot.buffer_bytes = 0;
        slot.image_va = 0;
        slot.image_width = 0;
        slot.image_height = 0;
        slot.image_id = 0;
        slot.views_made = 0;
        slot.allow_uav = false;
        slot.plane = kNoPlane;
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
            if (const auto drop = checkBufferDescriptor(hw, bd))
            {
                noteBufferDrop(*drop, bd.va);
                return false;
            }
            const uint64_t declared = bd.bytes;
            if (const uint64_t mapped = dev_.mappedPrefix(bd.va, bd.bytes); mapped != bd.bytes)
            {
                noteBufferDrop(mapped ? BufferDrop::clamped : BufferDrop::unmapped, bd.va);
                bd.bytes = mapped;
            }
            // Watched before anything can fail: the mapped prefix only grows when the page at its end is mapped, so
            // watching one byte past it lets that mapping mark a slot bound short of its V# (or bound null: interned
            // slots keep their key) stale, to be bound again. The descriptor itself is not written again.
            const uint64_t watched = std::min(declared, bd.bytes + 1u);
            indexResourceSlotVaLocked(pool_slot, bd.va, bd.va > UINT64_MAX - watched ? UINT64_MAX : bd.va + watched);
            if (bd.bytes == 0u)
            {
                return false;
            }
            auto r = vk.resolve(bd.va, bd.bytes);
            if (!r)
            {
                noteBufferDrop(BufferDrop::unresolved, bd.va);
                return false;
            }
            slot.buffer_address = r->address;
            slot.buffer_bytes = bd.bytes;
            active_buffer_slots_.insert(pool_slot);

            // Storage buffer descriptor from the aligned address at or below the base; word 3 of the slot's typed
            // table entry holds the difference (lowered typed buffers and offset entries add it).
            const VkDeviceSize align = vk.minStorageBufferAlignment();
            const VkDeviceSize delta = r->address % align;
            if (delta != 0u)
            {
                noteBufferDrop(BufferDrop::offset_bound, bd.va);
            }
            VkDescriptorAddressInfoEXT addr{};
            addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
            addr.address = r->address - delta;
            addr.range = std::min<VkDeviceSize>(bd.bytes + delta, max_storage_buffer_range_);
            VkDescriptorGetInfoEXT gi{};
            gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            gi.data.pStorageBuffer = &addr;
            vk.vkGetDescriptorEXT(vk.device(), &gi, null_storage_buffer_.size(),
                                  res_desc_shadow_.data() + res_binding_offsets_[kBindingStorageBuffer] +
                                      size_t(pool_slot) * null_storage_buffer_.size());

            auto* typed_entry = reinterpret_cast<uint32_t*>(
                res_typed_shadow_.data() +
                size_t(pool_slot) * shader::typed_buffer_table_layout::kEntryWords * sizeof(uint32_t));
            typed_entry[0] = hw[1];
            typed_entry[1] = boundNumRecords(hw, bd.bytes);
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
                                          res_desc_shadow_.data() + res_binding_offsets_[kBindingUniformTexelBuffer] +
                                              size_t(pool_slot) * null_uniform_texel_.size());
                }
                if (vk.texelBufferFormat(fmt, true))
                {
                    VkDescriptorGetInfoEXT tgi{};
                    tgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                    tgi.type = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
                    tgi.data.pStorageTexelBuffer = &tb_addr;
                    vk.vkGetDescriptorEXT(vk.device(), &tgi, null_storage_texel_.size(),
                                          res_desc_shadow_.data() + res_binding_offsets_[kBindingStorageTexelBuffer] +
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
            const auto t_begin = std::chrono::steady_clock::now();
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
            const auto t_lookup = std::chrono::steady_clock::now();
            const uint64_t image_generation = dev_.images->generation();
            VkImageCache& images = *dev_.images;
            std::optional<VkImageCache::ImageBuild> build;
            VkGuestImage* img = images.acquireOrPlan(want, role, build);
            // A depth/stencil image that can be stored to is made now: its descriptors view one of its planes, which
            // needs the image.
            if (build && (deferred_ == nullptr || (want.writable && VkImageCache::depthFormat(build->want.format))))
            {
                images.createImage(*build);
                images.reserveMemoryLocked(*build);
                images.bindImage(*build);
                img = images.publishLocked(*build);
                build.reset();
            }
            const auto t_acquire = std::chrono::steady_clock::now();
            if (!img && !build)
            {
                if (known)
                {
                    // Keep the slot anchored to its guest range so a later mapping change can retry it.
                    indexResourceSlotVaLocked(pool_slot, t.va, t.va > UINT64_MAX - span ? UINT64_MAX : t.va + span);
                }
                return false;
            }
            const bool stencil = img && (img->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0 && isStencilTextureView(t);
            // UAVs of a depth/stencil image store to a plane, and the SRVs of one that can be stored to read it: the
            // descriptors are written once, so they view the plane, which every sync keeps filled. Comparison sampling
            // through such a slot is not supported (no colour format has it); descriptor tables view the image then.
            VkGuestImage& target = img ? images.planeFor(*img, stencil, allow_uav) : *build->img;
            const bool on_plane = img && &target != img;
            VkFormat fmt = textureViewFormat(t);
            if (narrowIntegerClass(fmt) != FormatClass::fp)
            {
                // Heap arrays are declared float and the view keeps the integer format, which Vulkan leaves
                // undefined; the RTX and RADV keep the texel bits that way (d3d12_int_images, heap cases), unlike a
                // float view of an integer texel (an 8_UINT store of 1 lands as 0). Each image is named once, so a
                // log tells which ones a frame reaches this way.
                static std::mutex logged_mutex;
                static std::unordered_set<uint64_t> logged;
                std::lock_guard lock(logged_mutex);
                if (logged.size() < 256u && logged.insert(t.va ^ (uint64_t{static_cast<uint32_t>(fmt)} << 48)).second)
                {
                    AME_LOG_INFO("d3d12_xs",
                                 "bindless heap slot %u holds an integer image (VkFormat %d at 0x%llX, %zu so far); "
                                 "shaders reach it through float-declared arrays",
                                 pool_slot, static_cast<int>(fmt), static_cast<unsigned long long>(t.va),
                                 logged.size());
                }
            }
            const uint32_t img_bytes = vkFormatBytes(target.desc.format);
            if (fmt == VK_FORMAT_UNDEFINED || (img_bytes && vkFormatBytes(fmt) != img_bytes))
            {
                fmt = target.desc.format;
            }
            const bool layered = t.type != kImgType3D;
            const uint32_t mip = t.base_level;
            const uint32_t mips = t.last_level - std::min(t.last_level, t.base_level) + 1u;
            const uint32_t layer = layered ? t.base_array : 0u;
            const uint32_t layers = layered ? t.depth - std::min(t.depth, t.base_array) + 1u : 1u;

            const std::optional<VkImageCache::ViewRequest> sampled = images.viewRequestLocked(
                target, viewTypeFromTsharp(t, target.desc.type, layers, false), fmt,
                stencil && !on_plane ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u,
                stencil ? stencilViewComponents(t) : textureViewComponents(t), mip, mips, layer, layers);
            if (!sampled)
            {
                if (build)
                {
                    build->failed = true;
                    images.publishLocked(*build);
                }
                return false;
            }
            const auto fmt_idx = static_cast<size_t>(VkImageCache::viewFormat(target, fmt));
            const bool can_storage = (target.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0 &&
                                     fmt_idx < storage_image_formats_.size() && storage_image_formats_[fmt_idx] != 0;
            std::optional<VkImageCache::ViewRequest> storage;
            if (can_storage)
            {
                storage = images.viewRequestLocked(target, viewTypeFromTsharp(t, target.desc.type, layers, true), fmt,
                                                   VK_IMAGE_ASPECT_COLOR_BIT, VkComponentMapping{}, mip, 1u, layer,
                                                   layers);
            }
            if (!on_plane && (build || sampled->view == VK_NULL_HANDLE || (storage && storage->view == VK_NULL_HANDLE)))
            {
                if (deferred_ != nullptr)
                {
                    // vkCreateImageView and vkAllocateMemory can wait for GPU progress for hundreds of ms on
                    // NVIDIA: the sync makes them once it let go of the locks (makeDeferredLocked).
                    DeferredSlot& d = deferred_->emplace_back();
                    d.pool_slot = pool_slot;
                    d.seq = slot.populate_seq;
                    d.existing = img;
                    d.image = img ? img->image : VK_NULL_HANDLE;
                    d.build = std::move(build);
                    for (const auto& r : {sampled, storage})
                    {
                        if (r && r->view == VK_NULL_HANDLE)
                        {
                            d.views.push_back(*r);
                        }
                    }
                    // Anchored meanwhile, so that invalidations of the range find it.
                    indexResourceSlotVaLocked(pool_slot, t.va, t.va > UINT64_MAX - span ? UINT64_MAX : t.va + span);
                    return true;
                }
            }
            auto existing_view = [&](const VkImageCache::ViewRequest& r) {
                if (r.view != VK_NULL_HANDLE)
                {
                    return r.view;
                }
                const VkImageView made = images.createView(target.image, r, true);
                return made != VK_NULL_HANDLE ? images.publishViewLocked(target, r, made) : VK_NULL_HANDLE;
            };
            const VkImageView sampled_view = existing_view(*sampled);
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
                                  res_desc_shadow_.data() + res_binding_offsets_[kBindingSampledImage] +
                                      size_t(pool_slot) * null_sampled_image_.size());

            if (storage)
            {
                const VkImageView storage_view = existing_view(*storage);
                if (storage_view != VK_NULL_HANDLE)
                {
                    di.imageView = storage_view;
                    gi.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                    gi.data.pStorageImage = &di;
                    vk.vkGetDescriptorEXT(vk.device(), &gi, null_storage_image_.size(),
                                          res_desc_shadow_.data() + res_binding_offsets_[kBindingStorageImage] +
                                              size_t(pool_slot) * null_storage_image_.size());
                }
            }

            {
                const auto t_end = std::chrono::steady_clock::now();
                const auto ms_of = [](auto a, auto b) {
                    return std::chrono::duration<double, std::milli>(b - a).count();
                };
                if (ms_of(t_begin, t_end) >= 2.0)
                {
                    AME_LOG_INFO("d3d12_xs",
                                 "slow bindless image populate 0x%llX %ux%u fmt %d mips %u: %.2f ms (lookup+map %.2f, "
                                 "acquire %.2f%s, views+desc %.2f)",
                                 static_cast<unsigned long long>(t.va), img->desc.width, img->desc.height,
                                 img->desc.format, img->desc.mips, ms_of(t_begin, t_end), ms_of(t_begin, t_lookup),
                                 ms_of(t_lookup, t_acquire),
                                 image_generation != dev_.images->generation() ? " new" : "",
                                 ms_of(t_acquire, t_end));
                }
            }
            // Use the guest footprint `span`, not Vulkan's larger allocation size `img->memory_bytes` (P2).
            const uint64_t end_span = std::max<uint64_t>(span, 1u);
            indexResourceSlotVaLocked(pool_slot, img->desc.va,
                                      img->desc.va > UINT64_MAX - end_span ? UINT64_MAX : img->desc.va + end_span);
            slot.image_va = img->desc.va;
            slot.image_width = img->desc.width;
            slot.image_height = img->desc.height;
            slot.image_id = img->id;
            slot.last_image_id = img->id;
            if (image_descriptors_indexed_)
            {
                noteViewsMadeLocked(pool_slot);
            }
            slot.last_sampled_hash = sampledDescriptorHash(pool_slot);
            slot.allow_uav = allow_uav;
            addActiveImageSlotLocked(pool_slot, img->id, allow_uav);
            if (on_plane)
            {
                slot.plane = target.plane_index;
                plane_image_slots_.insert(pool_slot);
            }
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
            if (const auto drop = checkBufferDescriptor(hw, bd))
            {
                // An all-zero slot is an empty heap entry, not a dropped descriptor.
                if ((hw[0] | hw[1] | hw[2] | hw[3]) != 0u)
                {
                    noteBufferDrop(*drop, bd.va);
                }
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
            uint32_t slot = it->second;
            if (res_slots_[slot].stale)
            {
                populateResourceSlotLocked(slot, key);
            }
            if (slot != 0u)
            {
                ++res_slots_[slot].refcount;
            }
            return slot;
        }

        const uint32_t pool_slot = takeFreeResourceSlotLocked();
        if (pool_slot == 0u)
        {
            res_pool_short_ = true;
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true))
            {
                AME_LOG_WARN("d3d12_xs",
                             "bindless resource pool full (%u slots); extra descriptors map to null until slots are "
                             "free",
                             res_pool_slots_);
            }
            return 0u;
        }

        // Never published: written in place.
        if (uint32_t fresh = pool_slot; !populateResourceSlotLocked(fresh, key))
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

    void BindlessHeapSystem::releaseResourceSlotLocked(uint32_t pool_slot)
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
        s.stale = false;
        s.destroyed = false;
        retireResourceSlotLocked(pool_slot);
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
        if (!m->is_sampler)
        {
            m->entry_pos.assign(m->count, 0u);
        }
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
        AME_LOG_INFO("d3d12_xs", "bindless %s heap 0x%llX: %u entries of %u bytes",
                     m->is_sampler ? "sampler" : "resource", static_cast<unsigned long long>(m->base_va), m->count,
                     m->increment);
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
        if (m.is_sampler)
        {
            std::vector<uint32_t> retired;
            for (uint32_t p : m.slot_pool)
            {
                if (p != 0u)
                {
                    releaseSamplerSlotLocked(p, retired);
                }
            }
            smp_free_.insert(smp_free_.end(), retired.begin(), retired.end());
        }
        else
        {
            for (uint32_t e = 0; e < m.count; ++e)
            {
                if (const uint32_t p = m.slot_pool[e]; p != 0u)
                {
                    setEntrySlotLocked(m, e, 0u);
                    releaseResourceSlotLocked(p);
                }
            }
            publishResourceSlotsLocked();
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
        std::vector<uint32_t> hit;
        auto invalidate = [&](uint32_t p) {
            const ResourcePoolSlot& s = res_slots_[p];
            if (s.refcount == 0u || s.resource_va == 0u || s.resource_va >= end || s.resource_end <= va)
            {
                return;
            }
            hit.push_back(p);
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
        // Not while walking the index: a move takes the slot out of it.
        for (uint32_t p : hit)
        {
            if (res_slots_[p].published)
            {
                // Its entries lead to the new slot once the next sync publishes it; until then the old one keeps
                // its descriptors, and the image they view stays held.
                if (const uint32_t to = moveResourceSlotLocked(p); to != 0u)
                {
                    p = to;
                }
                else
                {
                    detachResourceSlotLocked(p);
                    continue;
                }
            }
            ResourcePoolSlot& s = res_slots_[p];
            // Drop stale Vulkan handles and write null descriptors (R7), but mark the slot `stale`
            // rather than permanently poisoning it (P1) so overlapping live resources or recreated UI textures
            // at the same VA cleanly re-materialize if their guest memory is still mapped.
            removeActiveImageSlotLocked(p);
            releaseStaleImageLocked(s);
            active_buffer_slots_.erase(p);
            s.buffer_address = 0;
            s.buffer_bytes = 0;
            s.image_va = 0;
            s.image_width = 0;
            s.image_height = 0;
            s.image_id = 0;
            s.allow_uav = false;
            s.stale = true;
            stale_res_slots_.insert(p);
            if (res_desc_buf_.mapped)
            {
                writeNullResourceSlotLocked(p);
                commitResourceSlotLocked(p);
            }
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
            // An image stays the same image over remapped pages (VkImageCache reloads what changed, and retires
            // zero-copy ones, which retiredImageRangesSince() reports) while its range stays mapped.
            if (s.key.kind == 2u && s.image_id != 0u &&
                xmemRangeMappingState(s.resource_va, s.resource_end - s.resource_va) == XmemMappingState::full)
            {
                return;
            }
            // The descriptors view the image until the refresh writes them again: it is not evicted until then.
            if (s.image_id != 0u && s.stale_image_id == 0u)
            {
                s.stale_image_id = s.image_id;
                std::lock_guard refs(image_refs_mutex_);
                ++held_image_refs_[s.image_id];
            }
            removeActiveImageSlotLocked(p);
            s.image_id = 0;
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

    void BindlessHeapSystem::refreshExcludedRangesLocked(HeapMirror& m)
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
        for (const auto& [lo, hi] : m.excluded_slot_ranges)
        {
            for (uint32_t s = lo; s < hi; ++s)
            {
                if (const uint32_t old_pool = m.slot_pool[s]; old_pool != 0u)
                {
                    setEntrySlotLocked(m, s, 0u);
                    releaseResourceSlotLocked(old_pool);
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
            for (uint32_t p : stale_list)
            {
                const ResourcePoolSlot& s = res_slots_[p];
                if (s.refcount == 0u || s.destroyed || !s.stale)
                {
                    continue;
                }
                const ResourceKey key = s.key;
                populateResourceSlotLocked(p, key);
                if (p != 0u && res_slots_[p].image_id != 0u)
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
                        s.buffer_bytes == 0u || s.buffer_address == 0u)
                    {
                        return;
                    }
                    if (auto addr = dev_.vk->lookupImportedAddress(s.resource_va, s.buffer_bytes);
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
                for (uint32_t p : to_refresh)
                {
                    const ResourcePoolSlot& s = res_slots_[p];
                    if (s.refcount != 0u && !s.destroyed)
                    {
                        const ResourceKey key = s.key;
                        populateResourceSlotLocked(p, key);
                    }
                }
            }
        }
    }

    void BindlessHeapSystem::makeDeferredLocked(std::unique_lock<std::mutex>& lock, std::vector<DeferredSlot>& work,
                                                std::vector<uint32_t>& populated)
    {
        AME_NVTX_RANGE("bindless deferred");
        VkImageCache& images = *dev_.images;
        // Images taken before stay alive (not destroyed, though they may leave the cache) while unlocked.
        images.pin();
        uint64_t window = 0;
        {
            std::lock_guard w(deferred_mutex_);
            window = ++deferred_opened_;
            deferred_open_.push_back(window);
        }
        lock.unlock();
        images.mutex().unlock();
        const auto t_unlocked = std::chrono::steady_clock::now();
        bool builds = false;
        for (DeferredSlot& d : work)
        {
            if (d.build)
            {
                d.build->unlocked = true;
                images.createImage(*d.build);
                builds = true;
            }
        }
        if (builds)
        {
            std::lock_guard il(images.mutex());
            for (DeferredSlot& d : work)
            {
                if (d.build)
                {
                    images.reserveMemoryLocked(*d.build);
                }
            }
        }
        for (DeferredSlot& d : work)
        {
            if (d.build)
            {
                images.bindImage(*d.build);
                d.image = d.build->failed ? VK_NULL_HANDLE : d.build->img->image;
            }
            d.made.assign(d.views.size(), VK_NULL_HANDLE);
            for (size_t i = 0; i < d.views.size() && d.image != VK_NULL_HANDLE; ++i)
            {
                d.made[i] = images.createView(d.image, d.views[i]);
            }
        }
        if (gpuProfileEnabled())
        {
            gpuProfileAddCpu(GpuProfileCpu::bindless_make, std::chrono::steady_clock::now() - t_unlocked);
        }
        images.mutex().lock();
        lock.lock();
        images.unpin();
        {
            std::lock_guard w(deferred_mutex_);
            std::erase(deferred_open_, window);
        }
        deferred_cv_.notify_all();
        for (DeferredSlot& d : work)
        {
            if (d.build)
            {
                for (size_t i = 0; i < d.made.size(); ++i)
                {
                    if (d.made[i] != VK_NULL_HANDLE)
                    {
                        d.build->img->views.emplace(d.views[i].key, d.made[i]);
                    }
                }
                images.publishLocked(*d.build);
            }
            else
            {
                // Retired meanwhile or not, the image is not destroyed before the next reap.
                for (size_t i = 0; i < d.made.size(); ++i)
                {
                    if (d.made[i] != VK_NULL_HANDLE)
                    {
                        images.publishViewLocked(*d.existing, d.views[i], d.made[i]);
                    }
                }
            }
        }
        // Now finds them (or, when another thread replaced the image meanwhile, makes its own under the locks).
        std::vector<DeferredSlot>* const saved = std::exchange(deferred_, nullptr);
        for (const DeferredSlot& d : work)
        {
            const ResourcePoolSlot& s = res_slots_[d.pool_slot];
            if (s.refcount == 0u || s.populate_seq != d.seq)
            {
                continue;
            }
            const ResourceKey key = s.key;
            if (uint32_t p = d.pool_slot; populateResourceSlotLocked(p, key) && res_slots_[p].image_id != 0u)
            {
                populated.push_back(p);
            }
        }
        deferred_ = saved;
        work.clear();
    }

    bool BindlessHeapSystem::waitForDeferredLocked(std::unique_lock<std::mutex>& lock)
    {
        uint64_t seen = 0;
        auto done = [&] {
            return std::none_of(deferred_open_.begin(), deferred_open_.end(), [&](uint64_t w) { return w <= seen; });
        };
        {
            std::lock_guard w(deferred_mutex_);
            seen = deferred_opened_;
            if (done())
            {
                return false;
            }
        }
        VkImageCache& images = *dev_.images;
        images.pin();
        lock.unlock();
        images.mutex().unlock();
        const auto t_wait = std::chrono::steady_clock::now();
        {
            std::unique_lock w(deferred_mutex_);
            deferred_cv_.wait(w, done);
        }
        if (gpuProfileEnabled())
        {
            gpuProfileAddCpu(GpuProfileCpu::bindless_wait, std::chrono::steady_clock::now() - t_wait);
        }
        images.mutex().lock();
        lock.lock();
        images.unpin();
        return true;
    }

    GpuProfileCount BindlessHeapSystem::resourceSyncBusyLocked(const HeapMirror& m, uint64_t sync_token,
                                                               const QueuePoint& at)
    {
        // Each check mirrors a step of syncResourceHeap() that does nothing when it holds.
        using Busy = GpuProfileCount;
        if (m.last_scanned_token != sync_token)
        {
            return Busy::bindless_busy_scan;
        }
        if (m.dirty_word_lo < m.dirty_word_hi)
        {
            return Busy::bindless_busy_dirty;
        }
        if (host_imports_pending_.load(std::memory_order_acquire) ||
            dev_.vk->importRetireGeneration() != last_pool_import_gen_)
        {
            return Busy::bindless_busy_imports;
        }
        if (!stale_res_slots_.empty())
        {
            return Busy::bindless_busy_stale;
        }
        if (m.increment != 0u && dev_.memoryGeneration() != m.excluded_mem_gen)
        {
            return Busy::bindless_busy_memory;
        }
        if (!dev_.images->guestWritesTakenLocked())
        {
            return Busy::bindless_busy_writes;
        }
        if (!m.starved_entries.empty() && (next_res_slot_ < res_pool_slots_ || !res_free_.empty()))
        {
            return Busy::bindless_busy_starved;
        }
        if (!active_image_slots_.empty())
        {
            if (!unready_image_slots_.empty())
            {
                return Busy::bindless_busy_unready;
            }
            if (dev_.images->replaceGeneration() != last_image_cache_gen_)
            {
                return Busy::bindless_busy_replaced;
            }
            if (!last_harvest_ok_ && last_prepared_token_ != sync_token)
            {
                return Busy::bindless_busy_unharvested;
            }
            if (!plane_image_slots_.empty())
            {
                const auto seen = plane_checks_.find(at.vq);
                if (seen == plane_checks_.end() || seen->second != std::pair(VkImageCache::planesEpoch(), at.interval))
                {
                    return Busy::bindless_busy_planes;
                }
            }
            if (!unwatched_image_slots_.empty() && last_unwatched_frame_ != dev_.images->currentFrame())
            {
                return Busy::bindless_busy_unwatched;
            }
        }
        // Another sync's images and views may be what this heap's slots lead to: those wait for them.
        std::lock_guard w(deferred_mutex_);
        return deferred_open_.empty() ? Busy::count : Busy::bindless_busy_making;
    }

    void BindlessHeapSystem::storedImagesLocked(const HeapMirror& m, const VkGuestImage* ds_written,
                                                std::vector<VkGuestImage*>& uav_images)
    {
        if (active_uav_image_slots_.empty() && m.uav_slots.empty())
        {
            return;
        }
        std::unordered_set<VkGuestImage*> seen_uav;
        // The image a UAV slot stores to: the plane it views, so that the store marks that plane newer.
        auto storedImage = [&](const ResourcePoolSlot& slot) -> VkGuestImage* {
            VkGuestImage* img = dev_.images->findById(slot.image_va, slot.image_id);
            if (!img || slot.plane == kNoPlane)
            {
                return img;
            }
            return img != ds_written ? dev_.images->plane(*img, slot.plane) : nullptr;
        };
        for (uint32_t p : active_uav_image_slots_)
        {
            const ResourcePoolSlot& slot = res_slots_[p];
            if (slot.refcount == 0u || slot.destroyed || slot.image_va == 0u)
            {
                continue;
            }
            if (VkGuestImage* img = storedImage(slot))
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
            if (VkGuestImage* img = storedImage(slot))
            {
                if (seen_uav.insert(img).second)
                {
                    uav_images.push_back(img);
                }
            }
        }
    }

    BindlessHeapSystem::SyncResult BindlessHeapSystem::syncResourceHeap(
        uint64_t heap_base_va, uint64_t sync_token, bool has_storage_writes,
        std::vector<std::pair<VkGuestImage*, bool>>& pending_images, std::vector<VkGuestImage*>& uav_images,
        std::vector<std::function<void()>>& completions, const VkGuestImage* ds_written, const QueuePoint& at)
    {
        dev_.images->mutex().assertHeld();
        std::unique_lock lock(mutex_);
        if (!ensureNullIndirLocked() || !ensureResourcePoolLocked())
        {
            return {};
        }
        const SyncResult res_null{null_indir_buf_.address, null_indir_buf_.size, res_desc_buf_.address};
        const auto t_start = std::chrono::steady_clock::now();
        if (!frozen_indir_.empty())
        {
            reapFrozenIndirLocked();
        }
        if (!retired_res_slots_.empty())
        {
            reapRetiredResourceSlotsLocked();
            if (waitRetiredResourceSlotsLocked(lock) && gpuProfileEnabled())
            {
                gpuProfileAddCpu(GpuProfileCpu::bindless_wait, std::chrono::steady_clock::now() - t_start);
            }
        }
        auto it = heaps_.find(heap_base_va);
        if (it == heaps_.end() || it->second->is_sampler || it->second->indir_buf.buffer == VK_NULL_HANDLE)
        {
            return res_null;
        }
        SyncResult res = res_null;
        HeapMirror& m = *it->second;
        const GpuProfileCount busy = resourceSyncBusyLocked(m, sync_token, at);
        if (busy == GpuProfileCount::count)
        {
            if (has_storage_writes && !active_image_slots_.empty())
            {
                storedImagesLocked(m, ds_written, uav_images);
            }
            publishResourceSlotsLocked();
            handOutIndirLocked(m, res);
            const auto t_end = std::chrono::steady_clock::now();
            m.last_synced = t_end;
            if (gpuProfileEnabled())
            {
                gpuProfileAddCpu(GpuProfileCpu::bindless_sync, t_end - t_start);
                gpuProfileAddCpu(GpuProfileCpu::bindless_idle, t_end - t_start);
            }
            return res;
        }
        AME_NVTX_RANGE("bindless sync");
        const bool profiled = gpuProfileEnabled();
        if (profiled)
        {
            gpuProfileCount(busy);
        }
        const auto t_busy = std::chrono::steady_clock::now();
        const size_t pending_before = pending_images.size();
        uint32_t dirty_slots_synced = 0;
        applyHostPointerImportsLocked();
        refreshExcludedRangesLocked(m);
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
        uint32_t new_keys = 0;
        double new_keys_ms = 0.0;
        uint32_t repopulated = 0;
        size_t unwatched_checked = 0;
        std::vector<DeferredSlot> deferred;
        deferred_ = &deferred;
        refreshStaleResourceSlotsLocked(touched_image_slots, &refreshed_bufs);
        const auto t_stale = std::chrono::steady_clock::now();
        // Entries the pool had no slot for are tried again once it has some: the title may never write them again
        // (a texture's SRV written once at load), and they would stay null for good.
        // As many as there are free slots (the rest would only fail again).
        if (!m.starved_entries.empty())
        {
            size_t budget = size_t(res_pool_slots_ - std::min(next_res_slot_, res_pool_slots_)) + res_free_.size();
            for (auto e = m.starved_entries.begin(); e != m.starved_entries.end() && budget != 0u; --budget)
            {
                setDirtyBitLocked(m, *e);
                e = m.starved_entries.erase(e);
            }
        }

        if (m.dirty_word_lo < m.dirty_word_hi)
        {
            const uint32_t dwords = m.increment / 4u;
            const auto* guest = reinterpret_cast<const uint32_t*>(m.base_va);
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
                            setEntrySlotLocked(m, s, 0u);
                            releaseResourceSlotLocked(old_pool);
                        }
                        continue;
                    }
                    const uint32_t* src = guest + size_t(s) * dwords;
                    uint32_t* sh = m.shadow.data() + size_t(s) * dwords;
                    std::memcpy(sh, src, m.increment);
                    // Decode from the shadow copy `sh` so concurrent guest writes cannot cause a torn double-read (D4).
                    const auto t_acquire = std::chrono::steady_clock::now();
                    res_pool_short_ = false;
                    const uint32_t new_pool = acquireResourceSlotLocked(sh);
                    if (res_pool_short_)
                    {
                        m.starved_entries.insert(s);
                    }
                    // Read after: refreshing a stale slot can move it, entries and all.
                    const uint32_t old_pool = m.slot_pool[s];
                    if (new_pool != old_pool)
                    {
                        ++new_keys;
                        new_keys_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                                  t_acquire)
                                           .count();
                        setEntrySlotLocked(m, s, new_pool);
                        releaseResourceSlotLocked(old_pool);
                    }
                    else if (new_pool != 0u)
                    {
                        // Drop the extra refcount added by acquireResourceSlotLocked on an unchanged key hit (D2).
                        releaseResourceSlotLocked(new_pool);
                    }
                    if (new_pool != 0u && res_slots_[new_pool].image_id != 0u)
                    {
                        touched_image_slots.push_back(new_pool);
                    }
                }
            }
        }
        deferred_ = nullptr;
        const auto t_entries = std::chrono::steady_clock::now();
        // After the locks were let go: the heap may be gone, and the images taken before may have left the cache.
        HeapMirror* live = &m;
        auto relocked = [&]() {
            const auto hit = heaps_.find(heap_base_va);
            live = hit != heaps_.end() ? hit->second.get() : nullptr;
            std::erase_if(pending_images, [&](const std::pair<VkGuestImage*, bool>& e) {
                // A plane is not in the cache's index: it stays while its image does and still has it.
                const VkGuestImage* img = e.first->plane_of ? e.first->plane_of : e.first;
                return dev_.images->findById(img->desc.va, img->id) != img ||
                       (img != e.first && img->planes[e.first->plane_index].get() != e.first);
            });
            std::erase_if(harvested_dirty,
                          [&](VkGuestImage* img) { return dev_.images->findById(img->desc.va, img->id) != img; });
            return live != nullptr;
        };
        if (!deferred.empty())
        {
            makeDeferredLocked(lock, deferred, touched_image_slots);
            if (!relocked())
            {
                publishResourceSlotsLocked();
                return {};
            }
        }
        if (waitForDeferredLocked(lock) && !relocked())
        {
            publishResourceSlotsLocked();
            return {};
        }
        const auto t_dirty = std::chrono::steady_clock::now();
        // The images and views made, and the waits, in the checks: reported apart (bindless_make, bindless_wait).
        std::chrono::steady_clock::duration checks_apart{};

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
            // Read before the checks: a plane emptied while they run moves it again for the next sync.
            const uint64_t planes_epoch = VkImageCache::planesEpoch();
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
                    if (img && active_image_refs_.count(img->id) != 0 && seen_pending.insert(img).second)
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
                if (const auto seen = plane_checks_.find(at.vq);
                    !plane_image_slots_.empty() &&
                    (seen == plane_checks_.end() || seen->second != std::pair(planes_epoch, at.interval)))
                {
                    check_slots.insert(check_slots.end(), plane_image_slots_.begin(), plane_image_slots_.end());
                }
                if (!unwatched_image_slots_.empty() && last_unwatched_frame_ != cur_frame)
                {
                    check_slots.insert(check_slots.end(), unwatched_image_slots_.begin(), unwatched_image_slots_.end());
                    unwatched_checked = unwatched_image_slots_.size();
                    last_unwatched_frame_ = cur_frame;
                }
            }
            checked_slots = check_slots.size();
            auto check_slot = [&](uint32_t p) {
                const ResourcePoolSlot& s = res_slots_[p];
                if (s.refcount == 0u || s.destroyed || s.image_va == 0u)
                {
                    unready_image_slots_.erase(p);
                    unwatched_image_slots_.erase(p);
                    return;
                }
                // By id, not Vulkan handle: a driver can give the next image it creates the handle of one destroyed
                // before, which would leave this slot's descriptor on the destroyed image's view.
                VkGuestImage* img = dev_.images->findById(s.image_va, s.image_id);
                if (!img)
                {
                    ++repopulated;
                    // Made again in a new slot when work may read this one (the image is held until it is done).
                    const ResourceKey key = s.key;
                    if (!populateResourceSlotLocked(p, key) || res_slots_[p].image_id == 0u)
                    {
                        return;
                    }
                    img = dev_.images->findById(res_slots_[p].image_va, res_slots_[p].image_id);
                    if (!img)
                    {
                        return;
                    }
                }
                const uint8_t plane_of = res_slots_[p].plane;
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
                // The plane the slot views holds the image's aspect before the work reads or stores to it (filled
                // after the image in prepareBatch). A plane left unfilled (it needed filling, or the work writes its
                // image) keeps the slot unready, so the next sync checks it again.
                if (plane_of != kNoPlane)
                {
                    if (img == ds_written)
                    {
                        unready_image_slots_.insert(p);
                    }
                    else if (VkGuestImage* plane = dev_.images->plane(*img, plane_of);
                             plane && dev_.images->needsPrepare(*plane, false, at))
                    {
                        if (seen_pending.insert(plane).second)
                        {
                            pending_images.emplace_back(plane, false);
                        }
                        unready_image_slots_.insert(p);
                    }
                }
            };
            deferred_ = &deferred;
            for (uint32_t p : check_slots)
            {
                check_slot(p);
            }
            deferred_ = nullptr;
            if (!deferred.empty())
            {
                std::vector<uint32_t> populated;
                const auto t_make = std::chrono::steady_clock::now();
                makeDeferredLocked(lock, deferred, populated);
                checks_apart += std::chrono::steady_clock::now() - t_make;
                if (!relocked())
                {
                    publishResourceSlotsLocked();
                    return {};
                }
                seen_pending.clear();
                for (const auto& e : pending_images)
                {
                    seen_pending.insert(e.first);
                }
                for (uint32_t p : populated)
                {
                    check_slot(p);
                }
            }
            const auto t_wait = std::chrono::steady_clock::now();
            const bool waited = waitForDeferredLocked(lock);
            checks_apart += std::chrono::steady_clock::now() - t_wait;
            if (waited && !relocked())
            {
                publishResourceSlotsLocked();
                return {};
            }
            last_prepared_token_ = sync_token;
            last_image_cache_gen_ = cur_img_gen;
            plane_checks_[at.vq] = {planes_epoch, at.interval};
            if (full_sweep)
            {
                last_unwatched_frame_ = cur_frame;
            }
            if (has_storage_writes)
            {
                storedImagesLocked(*live, ds_written, uav_images);
            }
        }
        const auto t_end = std::chrono::steady_clock::now();
        if (profiled)
        {
            gpuProfileAddCpu(GpuProfileCpu::bindless_sync, t_end - t_start);
            gpuProfileAddCpu(GpuProfileCpu::bindless_scan, t_scan - t_busy);
            gpuProfileAddCpu(GpuProfileCpu::bindless_stale, t_stale - t_scan);
            gpuProfileAddCpu(GpuProfileCpu::bindless_entries, t_entries - t_stale);
            gpuProfileAddCpu(GpuProfileCpu::bindless_check, t_end - t_dirty - checks_apart);
            gpuProfileCount(GpuProfileCount::bindless_entries, dirty_slots_synced);
            gpuProfileCount(GpuProfileCount::bindless_new_keys, new_keys);
        }
        const auto ms_of = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        const double elapsed_ms = ms_of(t_start, t_end);
        const size_t pending_added = pending_images.size() - std::min(pending_before, pending_images.size());
        // The work this sync prepares reads the indirection as it is now: the slots written for it are published, and
        // those it no longer leads to retire behind the queues as they are now.
        publishResourceSlotsLocked();
        handOutIndirLocked(*live, res);
        live->last_synced = t_end;
        std::string pool_line;
        if (t_end - res_pool_logged_ >= std::chrono::seconds(10))
        {
            res_pool_logged_ = t_end;
            pool_line = resourcePoolLineLocked(t_end);
        }
        if (dirty_slots_synced >= 64u || pending_added >= 32u || elapsed_ms >= 10.0)
        {
            const uint32_t pool_slots = next_res_slot_ > 0 ? next_res_slot_ - 1u : 0u;
            const size_t active_images = active_image_slots_.size();
            const uint32_t moved = std::exchange(res_slot_moves_, 0u);
            const uint32_t detached = std::exchange(res_slots_detached_, 0u);
            const size_t retiring = retired_res_slot_count_;
            // Without the lock: a log line can take milliseconds (an unbuffered write to a busy disk).
            lock.unlock();
            if (elapsed_ms >= 10.0)
            {
                AME_LOG_INFO("d3d12_xs",
                             "bindless sync: %u dirty slots, %zu active images (%s, checked %zu, spans %zu), %zu "
                             "pending uploads, %u pool slots in %.1f ms [excl=%.1f harvest=%.1f(touched=%u/%u,"
                             "%.2fMiB,fb=%u/%u,det=%u,runs=%u,unw=%u,lk=%.1f,io=%.1f) scan=%.1f stale=%.1f(bufs=%u) "
                             "dirty=%.1f(new=%u,%.1f) img=%.1f(repop=%u,unw=%zu) slots(moved=%u,detached=%u,"
                             "retiring=%zu)]",
                             dirty_slots_synced, active_images,
                             did_full_sweep ? "full sweep" : "incremental", checked_slots,
                             platform::WriteTracker::instance().coalescedSpanCount(), pending_added, pool_slots,
                             elapsed_ms, ms_of(t_start, t_excl), ms_of(t_excl, t_harvest), harvest_stats.spans_touched,
                             harvest_stats.spans_scanned, double(harvest_stats.dirty_bytes) / 1048576.0,
                             harvest_stats.span_fallbacks, harvest_stats.fallback_watches, harvest_stats.dead_detached,
                             harvest_stats.dirty_runs, harvest_stats.unwatched_runs, harvest_stats.lock_wait_ms,
                             harvest_stats.scan_ms, ms_of(t_harvest, t_scan), ms_of(t_scan, t_stale), refreshed_bufs,
                             ms_of(t_stale, t_dirty), new_keys, new_keys_ms, ms_of(t_dirty, t_end), repopulated,
                             unwatched_checked, moved, detached, retiring);
            }
            else
            {
                AME_LOG_INFO("d3d12_xs",
                             "bindless sync: %u dirty slots, %zu active images (%s, checked %zu, spans %zu), %zu "
                             "pending uploads, %u pool slots in %.1f ms",
                             dirty_slots_synced, active_images,
                             did_full_sweep ? "full sweep" : "incremental", checked_slots,
                             platform::WriteTracker::instance().coalescedSpanCount(), pending_added, pool_slots,
                             elapsed_ms);
            }
        }
        if (!pool_line.empty())
        {
            AME_LOG_INFO("d3d12_xs", "%s", pool_line.c_str());
        }
        return res;
    }

    std::string BindlessHeapSystem::resourcePoolLineLocked(std::chrono::steady_clock::time_point now)
    {
        const uint32_t used = next_res_slot_ > 0u ? next_res_slot_ - 1u : 0u;
        const size_t idle = res_free_.size() + retired_res_slot_count_;
        const size_t live = used > idle ? used - idle : 0u;
        const size_t images = active_image_slots_.size();
        const size_t buffers = active_buffer_slots_.size();
        uint32_t heaps = 0;
        uint64_t heap_entries = 0;
        uint64_t live_entries = 0;
        uint32_t idle_heaps = 0;
        uint64_t idle_entries = 0;
        for (const auto& [va, m] : heaps_)
        {
            if (m->is_sampler)
            {
                continue;
            }
            ++heaps;
            heap_entries += m->count;
            live_entries += m->live_entries;
            if (now - m->last_synced >= std::chrono::seconds(10) && m->live_entries != 0u)
            {
                ++idle_heaps;
                idle_entries += m->live_entries;
            }
        }
        char line[512];
        std::snprintf(line, sizeof(line),
                      "bindless resource pool: %zu live slots (%zu images, %zu buffers, %zu null or stale; %zu keys), "
                      "%zu retiring, %zu free, %u of %u ever used; %llu heap entries lead to them, in %u heaps of "
                      "%llu entries (%u heaps not synced for 10 s hold %llu); %llu moved, %llu detached since start",
                      live, images, buffers, live - std::min(live, images + buffers), res_by_key_.size(),
                      retired_res_slot_count_,
                      size_t(res_pool_slots_ - std::min(next_res_slot_, res_pool_slots_)) + res_free_.size(), used,
                      res_pool_slots_ - 1u, static_cast<unsigned long long>(live_entries), heaps,
                      static_cast<unsigned long long>(heap_entries), idle_heaps,
                      static_cast<unsigned long long>(idle_entries),
                      static_cast<unsigned long long>(res_slot_moves_total_),
                      static_cast<unsigned long long>(res_slots_detached_total_));
        return line;
    }

    BindlessHeapSystem::SyncResult BindlessHeapSystem::syncSamplerHeap(
        uint64_t heap_base_va, uint64_t sync_token, std::vector<std::function<void()>>& completions)
    {
        struct Timed
        {
            const bool on = gpuProfileEnabled();
            const std::chrono::steady_clock::time_point start = on ? std::chrono::steady_clock::now()
                                                                   : std::chrono::steady_clock::time_point{};
            ~Timed()
            {
                if (on)
                {
                    gpuProfileAddCpu(GpuProfileCpu::bindless_sampler, std::chrono::steady_clock::now() - start);
                }
            }
        } timed;
        if (dev_.images)
        {
            dev_.images->mutex().assertHeld();
        }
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
                        storeIndirLocked(m, s, new_pool);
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
