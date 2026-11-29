#include "xbox/d3d12/vk_images.hpp"

#include "common/log.hpp"
#include "common/mem_stats.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <set>
#include <tuple>

namespace ame::xbox::d3d12
{
    namespace
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
        alignas(4) constexpr uint8_t kDetileSpirv[] = {
#embed "detile.spv"
        };
#pragma clang diagnostic pop

        // detile.comp's push constants.
        struct DetileParams
        {
            uint64_t src;
            uint64_t dst;
            uint32_t src_slice_bytes;
            uint32_t dst_row_bytes;
            uint32_t dst_depth_bytes;
            uint32_t dst_slice_bytes;
            uint32_t width;
            uint32_t height;
            uint32_t depth;
            uint32_t layers;
            uint32_t pitch_blocks;
            uint32_t origin;
            uint32_t shape;
            std::array<uint32_t, 3 * SwizzlePattern::kAxisBits / 2> offsets; // x, y, z: two 16-bit values per word
        };
        static_assert(sizeof(DetileParams) == 160);
        static_assert(offsetof(DetileParams, src_slice_bytes) == 16);
        static_assert(offsetof(DetileParams, shape) == 56);
        static_assert(offsetof(DetileParams, offsets) == 60);

        constexpr uint32_t kDetileGroup = 8;                        // detile.comp local_size_x/y
        constexpr VkDeviceSize kStagingPoolBytes = 64ull << 20;     // free staging kept for reuse
        constexpr VkDeviceSize kStagingGranule = 256ull << 10;      // 256 KiB staging allocation granule
        constexpr VkDeviceSize kBatchScratchTarget = 32ull << 20;   // bounded scratch buffer reused across waves
        constexpr VkDeviceSize kMaxSingleImageBytes = 2ull << 30;   // console texture ceiling (R1)
        constexpr uint64_t kResidencyUpdateFrames = 30;
        constexpr uint64_t kColdImageFrames = 60;

        float priorityFor(ImageRole role) noexcept
        {
            switch (role)
            {
            case ImageRole::target: return memory_priority::kTarget;
            case ImageRole::storage: return memory_priority::kStorage;
            case ImageRole::sampled: return memory_priority::kSampled;
            }
            return memory_priority::kSampled;
        }

        bool deviceBudgetTight(const VkBackend& vk, VkDeviceSize extra = 0)
        {
            const VkMemoryBudget b = vk.queryMemoryBudget(false);
            if (b.device_budget == 0)
            {
                return false;
            }
            const VkDeviceSize headroom = std::min<VkDeviceSize>(256ull << 20, b.device_budget / 8);
            return b.device_usage + extra + headroom > b.device_budget;
        }

        constexpr uint64_t alignUp(uint64_t v, uint64_t a) noexcept
        {
            return (v + a - 1) / a * a;
        }

        constexpr uint64_t alignDown(uint64_t v, uint64_t a) noexcept
        {
            return v & ~(a - 1);
        }

        // AMD DRM format modifiers matching Xbox Series / GFX10 pipe-independent swizzle modes (drm_fourcc.h):
        //   vendor = AMD (0x02 << 56), tile_version = GFX9 (1) for pipe-independent 64KB_S (9) and 64KB_D (10).
        constexpr uint64_t kDrmModLinear = 0ull;
        constexpr uint64_t kDrmModAmd64kS = 0x0200000000000901ull;
        constexpr uint64_t kDrmModAmd64kD = 0x0200000000000A01ull;

        bool isDepth(VkFormat f) noexcept
        {
            switch (f)
            {
            case VK_FORMAT_D16_UNORM:
            case VK_FORMAT_D32_SFLOAT:
            case VK_FORMAT_D24_UNORM_S8_UINT:
            case VK_FORMAT_D32_SFLOAT_S8_UINT:
            case VK_FORMAT_X8_D24_UNORM_PACK32:
            case VK_FORMAT_D16_UNORM_S8_UINT: return true;
            default: return false;
            }
        }

        bool hasStencil(VkFormat f) noexcept
        {
            return f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D16_UNORM_S8_UINT;
        }
    } // namespace

    bool VkGuestImage::ViewKey::operator<(const ViewKey& o) const noexcept
    {
        auto tie = [](const ViewKey& k) {
            return std::tie(k.type, k.format, k.aspects, k.components.r, k.components.g, k.components.b, k.components.a,
                            k.mip, k.mips, k.layer, k.layers);
        };
        return tie(*this) < tie(o);
    }

    VkImageCache::VkImageCache(VkBackend& vk) : vk_(vk)
    {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(vk_.physicalDevice(), &props);
        max_sampler_anisotropy_ = std::max(1.0f, props.limits.maxSamplerAnisotropy);
        max_sampler_lod_bias_ = std::max(0.0f, props.limits.maxSamplerLodBias);
        const char* zc_env = std::getenv("AME_ZERO_COPY_IMAGES");
        const bool zc_off = zc_env && (zc_env[0] == '0' || std::strcmp(zc_env, "off") == 0);
        zero_copy_enabled_ = !zc_off && vk_.isIntegratedGpu() && vk_.isRadv() && vk_.imageDrmFormatModifier();
        if (zero_copy_enabled_)
        {
            AME_LOG_INFO("d3d12_xs",
                         "zero-copy UMA images enabled (VK_EXT_image_drm_format_modifier: LINEAR, 64KB_S, 64KB_D)");
        }
    }

    VkImageCache::~VkImageCache()
    {
        for (auto& [va, img] : images_)
        {
            destroy(*img);
        }
        for (auto& r : retired_)
        {
            for (auto& img : r.images)
            {
                destroy(*img);
            }
        }
        for (auto& [key, s] : samplers_)
        {
            vkDestroySampler(vk_.device(), s, nullptr);
        }
        for (const StagingBuffer& s : staging_free_)
        {
            destroyStaging(s);
        }
        if (detile_shader_ != VK_NULL_HANDLE)
        {
            vk_.destroyShader(detile_shader_);
        }
        if (detile_layout_ != VK_NULL_HANDLE)
        {
            vkDestroyPipelineLayout(vk_.device(), detile_layout_, nullptr);
        }
    }

    bool VkImageCache::detileReady()
    {
        if (detile_tried_)
        {
            return detile_shader_ != VK_NULL_HANDLE;
        }
        detile_tried_ = true;
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(vk_.physicalDevice(), &props);
        if (props.limits.maxPushConstantsSize < sizeof(DetileParams))
        {
            AME_LOG_WARN("d3d12_xs", "detile pass unavailable (%u bytes of push constants); tiled textures upload as rows",
                         props.limits.maxPushConstantsSize);
            return false;
        }
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DetileParams)};
        VkPipelineLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        li.pushConstantRangeCount = 1;
        li.pPushConstantRanges = &range;
        if (vkCreatePipelineLayout(vk_.device(), &li, nullptr, &detile_layout_) != VK_SUCCESS)
        {
            detile_layout_ = VK_NULL_HANDLE;
            AME_LOG_WARN("d3d12_xs", "detile pass unavailable (pipeline layout); tiled textures upload as rows");
            return false;
        }
        VkShaderCreateInfoEXT si{};
        si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
        si.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
        si.codeSize = sizeof(kDetileSpirv);
        si.pCode = kDetileSpirv;
        si.pName = "main";
        si.pushConstantRangeCount = 1;
        si.pPushConstantRanges = &range;
        if (VkResult r = vk_.createShader(si, 0, &detile_shader_); r != VK_SUCCESS)
        {
            detile_shader_ = VK_NULL_HANDLE;
            AME_LOG_WARN("d3d12_xs", "detile pass unavailable (shader object: %d); tiled textures upload as rows", r);
            return false;
        }
        return true;
    }

    std::optional<VkImageCache::StagingBuffer> VkImageCache::acquireStaging(VkDeviceSize size)
    {
        {
            std::lock_guard lock(staging_mutex_);
            auto best = staging_free_.end();
            for (auto it = staging_free_.begin(); it != staging_free_.end(); ++it)
            {
                if (it->size >= size && (best == staging_free_.end() || it->size < best->size))
                {
                    best = it;
                }
            }
            if (best != staging_free_.end())
            {
                const StagingBuffer s = *best;
                staging_free_.erase(best);
                staging_free_bytes_ -= s.size;
                return s;
            }
        }
        StagingBuffer s{};
        s.size = alignUp(size, kStagingGranule);
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = s.size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkDevice dev = vk_.device();
        if (vkCreateBuffer(dev, &bci, nullptr, &s.buffer) != VK_SUCCESS)
        {
            return std::nullopt;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, s.buffer, &req);
        VkMemoryAllocateFlagsInfo flags{};
        flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
        VkMemoryAllocRequest alloc_req{};
        alloc_req.requirements = req;
        alloc_req.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        alloc_req.priority = memory_priority::kStaging;
        alloc_req.allow_host_overflow = true;
        alloc_req.next = &flags;
        const VkMemoryAllocation alloc = vk_.allocateMemory(alloc_req);
        s.memory = alloc.memory;
        s.device_local = alloc.device_local;
        if (s.memory == VK_NULL_HANDLE || vkBindBufferMemory(dev, s.buffer, s.memory, 0) != VK_SUCCESS)
        {
            AME_LOG_WARN("d3d12_xs", "detile staging: out of device and host memory (%llu bytes)",
                         static_cast<unsigned long long>(s.size));
            destroyStaging(s);
            return std::nullopt;
        }
        VkBufferDeviceAddressInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        ai.buffer = s.buffer;
        s.address = vkGetBufferDeviceAddress(dev, &ai);
        mem_stats::add(mem_stats::Category::vk_images, static_cast<int64_t>(s.size));
        return s;
    }

    void VkImageCache::releaseStaging(const StagingBuffer& s)
    {
        if (!s.device_local || !deviceBudgetTight(vk_))
        {
            std::lock_guard lock(staging_mutex_);
            if (staging_free_bytes_ + s.size <= kStagingPoolBytes)
            {
                staging_free_.push_back(s);
                staging_free_bytes_ += s.size;
                return;
            }
        }
        destroyStaging(s);
    }

    void VkImageCache::trimDeviceLocalStaging()
    {
        std::vector<StagingBuffer> drop;
        {
            std::lock_guard lock(staging_mutex_);
            for (auto it = staging_free_.begin(); it != staging_free_.end();)
            {
                if (it->device_local)
                {
                    staging_free_bytes_ -= it->size;
                    drop.push_back(*it);
                    it = staging_free_.erase(it);
                }
                else
                {
                    ++it;
                }
            }
        }
        for (const StagingBuffer& s : drop)
        {
            destroyStaging(s);
        }
    }

    void VkImageCache::destroyStaging(const StagingBuffer& s) noexcept
    {
        VkDevice dev = vk_.device();
        if (s.buffer != VK_NULL_HANDLE)
        {
            vkDestroyBuffer(dev, s.buffer, nullptr);
        }
        if (s.memory != VK_NULL_HANDLE)
        {
            vkFreeMemory(dev, s.memory, nullptr);
            mem_stats::sub(mem_stats::Category::vk_images, static_cast<int64_t>(s.size));
        }
    }

    void VkImageCache::destroy(VkGuestImage& img) noexcept
    {
        VkDevice d = vk_.device();
        for (auto& [key, v] : img.views)
        {
            vkDestroyImageView(d, v, nullptr);
        }
        img.views.clear();
        if (img.image != VK_NULL_HANDLE)
        {
            if (img.memory_address != 0)
            {
                vk_.noteBinding(img.memory_address, img.memory_bytes, VK_OBJECT_TYPE_IMAGE,
                                 reinterpret_cast<uint64_t>(img.image), false);
            }
            vkDestroyImage(d, img.image, nullptr);
        }
        if (img.memory != VK_NULL_HANDLE)
        {
            vkFreeMemory(d, img.memory, nullptr);
            if (img.memory_bytes != 0)
            {
                mem_stats::sub(mem_stats::Category::vk_images, static_cast<int64_t>(img.memory_bytes));
            }
        }
        img.image = VK_NULL_HANDLE;
        img.memory = VK_NULL_HANDLE;
        detachImageLocked(img);
    }

    void VkImageCache::unwatchLocked(VkGuestImage& img) noexcept
    {
        if (img.watch)
        {
            by_watch_.erase(img.watch);
            platform::WriteTracker::instance().unwatch(img.watch);
            img.watch = 0;
        }
    }

    void VkImageCache::detachImageLocked(VkGuestImage& img) noexcept
    {
        unwatchLocked(img);
        dirty_images_.erase(&img);
    }

    void VkImageCache::reapLocked()
    {
        if (pins_.load(std::memory_order_acquire) != 0)
        {
            return; // a frame dump is reading images outside the lock
        }
        std::erase_if(retired_, [&](Retired& r) {
            if (!vk_.marksPassed(r.marks))
            {
                return false;
            }
            for (auto& img : r.images)
            {
                destroy(*img);
            }
            return true;
        });
    }

    VkGuestImage* VkImageCache::find(uint64_t va, uint32_t width, uint32_t height)
    {
        applyMappingChangesLocked();
        auto [lo, hi] = images_.equal_range(va);
        for (auto it = lo; it != hi; ++it)
        {
            if (it->second->desc.width == width && it->second->desc.height == height)
            {
                return it->second.get();
            }
        }
        return nullptr;
    }

    std::unique_ptr<VkGuestImage> VkImageCache::tryCreateZeroCopy(const VkImageDesc& sanitized,
                                                                  ImageRole effective_role, uint64_t cur_frame)
    {
        if (!zero_copy_enabled_ || sanitized.type != VK_IMAGE_TYPE_2D ||
            sanitized.samples != VK_SAMPLE_COUNT_1_BIT || isDepth(sanitized.format) || sanitized.block_compressed)
        {
            return nullptr;
        }
        const TextureLayout* l = sanitized.layout;
        if (!l || l->mips < sanitized.mips || l->size == 0)
        {
            return nullptr;
        }
        if (mapping_query_ && mapping_query_(sanitized.va, l->size) != RangeMapping::full)
        {
            return nullptr;
        }

        const uint32_t m0_sw = l->mip_levels[0].swizzle_mode;
        uint64_t mod = 0;
        bool explicit_linear = false;
        if (m0_sw == xg::kSwizzleLinear)
        {
            if (sanitized.mips != 1u || l->mip_levels[0].pitch_bytes == 0u)
            {
                return nullptr;
            }
            if (sanitized.layers > 1u &&
                l->array_slice_bytes != uint64_t{l->mip_levels[0].pitch_bytes} * sanitized.height)
            {
                return nullptr;
            }
            mod = kDrmModLinear;
            explicit_linear = true;
        }
        else if (m0_sw == 9u || m0_sw == 10u)
        {
            if (l->mip_levels[0].offset != 0u || l->mip_levels[0].pitch_bytes == 0u)
            {
                return nullptr;
            }
            for (uint32_t m = 0; m < sanitized.mips; ++m)
            {
                if (l->mip_levels[m].swizzle_mode != m0_sw)
                {
                    return nullptr;
                }
            }
            mod = (m0_sw == 9u) ? kDrmModAmd64kS : kDrmModAmd64kD;
        }
        else
        {
            return nullptr;
        }

        VkExternalMemoryHandleTypeFlagBits handle_type{};
        VkDeviceSize granule = 0;
        if (!vk_.chooseImageImportHandle(sanitized.va, l->size, handle_type, granule) || granule == 0)
        {
            return nullptr;
        }
        const uint64_t base_va = alignDown(sanitized.va, granule);
        const uint64_t base_offset = sanitized.va - base_va;
        if (!explicit_linear && base_offset != 0)
        {
            return nullptr;
        }
        const uint64_t plane_offset = base_offset + l->mip_levels[0].offset;
        if (explicit_linear && (plane_offset % 256u) != 0)
        {
            return nullptr;
        }

        // Verify the physical device advertises this DRM modifier as single-plane with the required tiling features.
        VkDrmFormatModifierPropertiesListEXT mod_list{};
        mod_list.sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT;
        VkFormatProperties2 fp2{};
        fp2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
        fp2.pNext = &mod_list;
        vkGetPhysicalDeviceFormatProperties2(vk_.physicalDevice(), sanitized.format, &fp2);
        if (mod_list.drmFormatModifierCount == 0)
        {
            return nullptr;
        }
        std::vector<VkDrmFormatModifierPropertiesEXT> mod_props(mod_list.drmFormatModifierCount);
        mod_list.pDrmFormatModifierProperties = mod_props.data();
        vkGetPhysicalDeviceFormatProperties2(vk_.physicalDevice(), sanitized.format, &fp2);
        VkFormatFeatureFlags required_feats = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if (effective_role == ImageRole::target)
        {
            required_feats |= VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
        }
        if (effective_role == ImageRole::storage)
        {
            required_feats |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
        }
        bool mod_ok = false;
        for (const auto& mp : mod_props)
        {
            if (mp.drmFormatModifier == mod && mp.drmFormatModifierPlaneCount == 1u &&
                (mp.drmFormatModifierTilingFeatures & required_feats) == required_feats)
            {
                mod_ok = true;
                break;
            }
        }
        if (!mod_ok)
        {
            return nullptr;
        }

        // Compatible mutable view formats for VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT (VUID-02313/02353 require a
        // non-empty VkImageFormatListCreateInfo when VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT is set).
        std::vector<VkFormat> view_formats;
        auto add_fmt = [&](VkFormat f) {
            if (std::find(view_formats.begin(), view_formats.end(), f) == view_formats.end())
            {
                view_formats.push_back(f);
            }
        };
        add_fmt(sanitized.format);
        switch (sanitized.format)
        {
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R8G8B8A8_SNORM:
            add_fmt(VK_FORMAT_R8G8B8A8_UNORM);
            add_fmt(VK_FORMAT_R8G8B8A8_SRGB);
            add_fmt(VK_FORMAT_R8G8B8A8_UINT);
            add_fmt(VK_FORMAT_R8G8B8A8_SINT);
            add_fmt(VK_FORMAT_R8G8B8A8_SNORM);
            break;
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB:
            add_fmt(VK_FORMAT_B8G8R8A8_UNORM);
            add_fmt(VK_FORMAT_B8G8R8A8_SRGB);
            break;
        case VK_FORMAT_R8_UNORM:
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8_SNORM:
            add_fmt(VK_FORMAT_R8_UNORM);
            add_fmt(VK_FORMAT_R8_UINT);
            add_fmt(VK_FORMAT_R8_SINT);
            add_fmt(VK_FORMAT_R8_SNORM);
            break;
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16_SNORM:
        case VK_FORMAT_R16_SFLOAT:
            add_fmt(VK_FORMAT_R16_UNORM);
            add_fmt(VK_FORMAT_R16_UINT);
            add_fmt(VK_FORMAT_R16_SINT);
            add_fmt(VK_FORMAT_R16_SNORM);
            add_fmt(VK_FORMAT_R16_SFLOAT);
            break;
        case VK_FORMAT_R8G8_UNORM:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8_SNORM:
            add_fmt(VK_FORMAT_R8G8_UNORM);
            add_fmt(VK_FORMAT_R8G8_UINT);
            add_fmt(VK_FORMAT_R8G8_SINT);
            add_fmt(VK_FORMAT_R8G8_SNORM);
            break;
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32_SFLOAT:
            add_fmt(VK_FORMAT_R32_UINT);
            add_fmt(VK_FORMAT_R32_SINT);
            add_fmt(VK_FORMAT_R32_SFLOAT);
            break;
        case VK_FORMAT_R16G16_UNORM:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16_SNORM:
        case VK_FORMAT_R16G16_SFLOAT:
            add_fmt(VK_FORMAT_R16G16_UNORM);
            add_fmt(VK_FORMAT_R16G16_UINT);
            add_fmt(VK_FORMAT_R16G16_SINT);
            add_fmt(VK_FORMAT_R16G16_SNORM);
            add_fmt(VK_FORMAT_R16G16_SFLOAT);
            break;
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_SFLOAT:
            add_fmt(VK_FORMAT_R16G16B16A16_UNORM);
            add_fmt(VK_FORMAT_R16G16B16A16_UINT);
            add_fmt(VK_FORMAT_R16G16B16A16_SINT);
            add_fmt(VK_FORMAT_R16G16B16A16_SNORM);
            add_fmt(VK_FORMAT_R16G16B16A16_SFLOAT);
            break;
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32_SFLOAT:
            add_fmt(VK_FORMAT_R32G32_UINT);
            add_fmt(VK_FORMAT_R32G32_SINT);
            add_fmt(VK_FORMAT_R32G32_SFLOAT);
            break;
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
            add_fmt(VK_FORMAT_R32G32B32A32_UINT);
            add_fmt(VK_FORMAT_R32G32B32A32_SINT);
            add_fmt(VK_FORMAT_R32G32B32A32_SFLOAT);
            break;
        default:
            break;
        }
        VkImageFormatListCreateInfo fmt_list{};
        fmt_list.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO;
        fmt_list.viewFormatCount = static_cast<uint32_t>(view_formats.size());
        fmt_list.pViewFormats = view_formats.data();

        VkSharingMode sharing_mode = VK_SHARING_MODE_EXCLUSIVE;
        uint32_t qf_count = 0;
        const uint32_t* qf_indices = nullptr;
        vk_.setSharing(sharing_mode, qf_count, qf_indices);

        auto probe_ext = [&](VkImageUsageFlags usage, VkImageCreateFlags flags, VkImageFormatProperties& out_ifp) {
            VkImageFormatListCreateInfo fl = fmt_list;
            fl.pNext = nullptr;
            VkPhysicalDeviceImageDrmFormatModifierInfoEXT mi{};
            mi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT;
            mi.pNext = (flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) ? &fl : nullptr;
            mi.drmFormatModifier = mod;
            mi.sharingMode = sharing_mode;
            mi.queueFamilyIndexCount = qf_count;
            mi.pQueueFamilyIndices = qf_indices;
            VkPhysicalDeviceExternalImageFormatInfo efi{};
            efi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO;
            efi.pNext = &mi;
            efi.handleType = handle_type;
            VkPhysicalDeviceImageFormatInfo2 ifi{};
            ifi.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
            ifi.pNext = &efi;
            ifi.format = sanitized.format;
            ifi.type = VK_IMAGE_TYPE_2D;
            ifi.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
            ifi.usage = usage;
            ifi.flags = flags;
            VkExternalImageFormatProperties efp{};
            efp.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
            VkImageFormatProperties2 ifp2{};
            ifp2.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
            ifp2.pNext = &efp;
            if (vkGetPhysicalDeviceImageFormatProperties2(vk_.physicalDevice(), &ifi, &ifp2) != VK_SUCCESS)
            {
                return false;
            }
            if ((efp.externalMemoryProperties.externalMemoryFeatures &
                 VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) == 0)
            {
                return false;
            }
            out_ifp = ifp2.imageFormatProperties;
            return sanitized.width <= out_ifp.maxExtent.width && sanitized.height <= out_ifp.maxExtent.height &&
                   sanitized.mips <= out_ifp.maxMipLevels && sanitized.layers <= out_ifp.maxArrayLayers &&
                   (out_ifp.sampleCounts & VK_SAMPLE_COUNT_1_BIT) != 0;
        };

        VkImageCreateFlags flags = view_formats.size() > 1u
                                       ? (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)
                                       : VkImageCreateFlags{0};
        if (sanitized.layers >= 6u && sanitized.width == sanitized.height)
        {
            flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        }
        VkImageUsageFlags usage =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (effective_role == ImageRole::target)
        {
            usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        }
        if (effective_role == ImageRole::storage)
        {
            usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        }
        VkImageFormatProperties base_ifp{};
        if (!probe_ext(usage, flags, base_ifp))
        {
            bool ok = false;
            const VkImageCreateFlags droppable[] = {
                VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
                VK_IMAGE_CREATE_EXTENDED_USAGE_BIT,
                VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
            };
            for (VkImageCreateFlags f : droppable)
            {
                if ((flags & f) == 0)
                {
                    continue;
                }
                flags &= ~f;
                if (probe_ext(usage, flags, base_ifp))
                {
                    ok = true;
                    break;
                }
            }
            if (!ok)
            {
                return nullptr;
            }
        }
        for (VkImageUsageFlags opt : {VkImageUsageFlags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
                                      VkImageUsageFlags(VK_IMAGE_USAGE_STORAGE_BIT)})
        {
            if ((usage & opt) != 0)
            {
                continue;
            }
            VkImageFormatProperties ifp{};
            if (probe_ext(usage | opt, flags, ifp))
            {
                usage |= opt;
            }
        }

        VkExternalMemoryImageCreateInfo emi{};
        emi.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
        emi.pNext = (flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) ? &fmt_list : nullptr;
        emi.handleTypes = handle_type;

        VkSubresourceLayout explicit_plane{};
        explicit_plane.offset = plane_offset;
        explicit_plane.size = 0;
        explicit_plane.rowPitch = l->mip_levels[0].pitch_bytes;
        explicit_plane.arrayPitch = sanitized.layers > 1u ? l->array_slice_bytes : 0u;
        explicit_plane.depthPitch = 0;

        VkImageDrmFormatModifierExplicitCreateInfoEXT exp_info{};
        exp_info.sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT;
        exp_info.pNext = &emi;
        exp_info.drmFormatModifier = mod;
        exp_info.drmFormatModifierPlaneCount = 1;
        exp_info.pPlaneLayouts = &explicit_plane;

        VkImageDrmFormatModifierListCreateInfoEXT list_info{};
        list_info.sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT;
        list_info.pNext = &emi;
        list_info.drmFormatModifierCount = 1;
        list_info.pDrmFormatModifiers = &mod;

        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.pNext = explicit_linear ? static_cast<void*>(&exp_info) : static_cast<void*>(&list_info);
        ci.flags = flags;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = sanitized.format;
        ci.extent = {sanitized.width, sanitized.height, 1};
        ci.mipLevels = sanitized.mips;
        ci.arrayLayers = sanitized.layers;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
        ci.usage = usage;
        ci.sharingMode = sharing_mode;
        ci.queueFamilyIndexCount = qf_count;
        ci.pQueueFamilyIndices = qf_indices;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        auto img = std::make_unique<VkGuestImage>();
        img->desc = sanitized;
        img->aspects = VK_IMAGE_ASPECT_COLOR_BIT;
        img->cube_compatible = (flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0;
        img->usage = usage;

        VkDevice dev = vk_.device();
        if (vkCreateImage(dev, &ci, nullptr, &img->image) != VK_SUCCESS)
        {
            img->image = VK_NULL_HANDLE;
            return nullptr;
        }

        VkImageMemoryRequirementsInfo2 mri{};
        mri.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2;
        mri.image = img->image;
        VkMemoryDedicatedRequirements ded_req{};
        ded_req.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
        VkMemoryRequirements2 mr2{};
        mr2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        mr2.pNext = &ded_req;
        vkGetImageMemoryRequirements2(dev, &mri, &mr2);
        const VkMemoryRequirements& req = mr2.memoryRequirements;
        if (ded_req.requiresDedicatedAllocation &&
            handle_type == VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT)
        {
            // VUID-VkMemoryAllocateInfo-pNext-02806 forbids VkMemoryDedicatedAllocateInfo on host-pointer imports,
            // while VUID-vkBindImageMemory-image-01445 requires it when requiresDedicatedAllocation is set.
            destroy(*img);
            return nullptr;
        }

        VkImageSubresource plane_sub{VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT, 0, 0};
        VkSubresourceLayout plane_lay{};
        vkGetImageSubresourceLayout(dev, img->image, &plane_sub, &plane_lay);

        // Require exact layout agreement with xg_xs before binding guest memory directly.
        const uint64_t guest_span_from_base = base_offset + l->size;
        const bool layout_matches =
            req.size > 0 && (req.alignment == 0 || (base_va % req.alignment) == 0) &&
            plane_lay.rowPitch == l->mip_levels[0].pitch_bytes &&
            (explicit_linear ? (req.size <= guest_span_from_base && plane_lay.offset == plane_offset)
                             : (req.size == l->size && plane_lay.offset == 0));
        if (!layout_matches)
        {
            destroy(*img);
            return nullptr;
        }

        const VkDeviceSize alloc_size = alignUp(req.size, granule);
        if (alloc_size > alignUp(guest_span_from_base, granule))
        {
            destroy(*img);
            return nullptr;
        }

        VkDeviceMemory mem = vk_.importImageMemory(base_va, alloc_size, req.memoryTypeBits, img->image, handle_type);
        if (mem == VK_NULL_HANDLE)
        {
            destroy(*img);
            return nullptr;
        }
        img->memory = mem;
        if (vkBindImageMemory(dev, img->image, img->memory, 0) != VK_SUCCESS)
        {
            destroy(*img);
            return nullptr;
        }
        img->memory_bytes = 0; // guest pages are not duplicated; avoid double-counting in vk_images stats
        img->device_local = false;
        img->role = effective_role;
        img->memory_priority = memory_priority::kSampled;
        img->last_used_frame = cur_frame;
        img->zero_copy = true;
        img->loaded = true;
        img->layout_ready = false;
        img->guest_span = l->size;
        zero_copy_images_.fetch_add(1, std::memory_order_relaxed);
        return img;
    }

    VkGuestImage* VkImageCache::acquire(const VkImageDesc& want, ImageRole role)
    {
        applyMappingChangesLocked();
        if (want.va == 0 || want.format == VK_FORMAT_UNDEFINED || want.width == 0 || want.height == 0 ||
            want.depth == 0 || want.layers == 0 || want.mips == 0)
        {
            return nullptr;
        }
        if (want.type == VK_IMAGE_TYPE_1D && (want.height > 1u || want.block_compressed))
        {
            return nullptr;
        }
        if (want.samples != VK_SAMPLE_COUNT_1_BIT &&
            (!std::has_single_bit(static_cast<uint32_t>(want.samples)) || want.type != VK_IMAGE_TYPE_2D ||
             want.mips > 1u))
        {
            return nullptr;
        }
        VkImageDesc sanitized = want;
        const uint32_t extent_d = sanitized.type == VK_IMAGE_TYPE_3D ? sanitized.depth : 1u;
        const uint32_t max_mips =
            32u - static_cast<uint32_t>(std::countl_zero(std::max({sanitized.width, sanitized.height, extent_d, 1u})));
        sanitized.mips = sanitized.samples != VK_SAMPLE_COUNT_1_BIT ? 1u : std::min(sanitized.mips, max_mips);
        const uint64_t cur_frame = frame_.load(std::memory_order_relaxed);
        const ImageRole effective_role = isDepth(sanitized.format) ? ImageRole::target : role;
        auto touch = [&](VkGuestImage& img) {
            img.last_used_frame = cur_frame;
            if (static_cast<uint8_t>(effective_role) > static_cast<uint8_t>(img.role))
            {
                img.role = effective_role;
                const float prio = priorityFor(img.role);
                if (img.device_local && prio > img.memory_priority)
                {
                    img.memory_priority = prio;
                    vk_.setMemoryPriority(img.memory, prio);
                }
            }
            else if (img.device_local && img.role == ImageRole::sampled && img.memory_priority < memory_priority::kSampled)
            {
                img.memory_priority = memory_priority::kSampled;
                vk_.setMemoryPriority(img.memory, memory_priority::kSampled);
            }
        };
        auto [lo, hi] = images_.equal_range(sanitized.va);
        for (auto it = lo; it != hi; ++it)
        {
            VkGuestImage& img = *it->second;
            const VkImageDesc& d = img.desc;
            if (d.width != sanitized.width || d.height != sanitized.height || d.type != sanitized.type)
            {
                continue;
            }
            const bool same_class = isDepth(d.format) == isDepth(sanitized.format) &&
                                    d.texel_bytes == sanitized.texel_bytes &&
                                    d.block_compressed == sanitized.block_compressed;
            const bool role_ok =
                !img.zero_copy ||
                ((effective_role != ImageRole::target ||
                  (img.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) != 0) &&
                 (effective_role != ImageRole::storage || (img.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0));
            if (same_class && role_ok && d.mips >= sanitized.mips && d.layers >= sanitized.layers &&
                d.depth >= sanitized.depth && d.samples == sanitized.samples)
            {
                touch(img);
                return &img;
            }
            if (same_class || isDepth(d.format))
            {
                // A larger view of the same memory (or a depth buffer read as colour, which views handle): replace a
                // too-small image, keep a depth image for its colour aliases.
                if (!same_class)
                {
                    touch(img);
                    return &img;
                }
                Retired r{};
                r.marks = vk_.queueMarks();
                detachImageLocked(*it->second);
                r.images.push_back(std::move(it->second));
                images_.erase(it);
                generation_.fetch_add(1, std::memory_order_relaxed);
                replace_generation_.fetch_add(1, std::memory_order_release);
                retired_.push_back(std::move(r));
                break;
            }
        }
        reapLocked();

        if (auto zc = tryCreateZeroCopy(sanitized, effective_role, cur_frame))
        {
            max_guest_span_ = std::max(max_guest_span_, zc->guest_span);
            auto* out = zc.get();
            images_.emplace(want.va, std::move(zc));
            generation_.fetch_add(1, std::memory_order_relaxed);
            return out;
        }

        auto img = std::make_unique<VkGuestImage>();
        img->desc = sanitized;
        const bool depth = isDepth(sanitized.format);
        img->aspects = depth ? (VK_IMAGE_ASPECT_DEPTH_BIT | (hasStencil(sanitized.format) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u))
                             : VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = sanitized.type;
        ci.format = sanitized.format;
        ci.extent = {sanitized.width, sanitized.height, extent_d};
        ci.mipLevels = sanitized.mips;
        ci.arrayLayers = sanitized.type == VK_IMAGE_TYPE_3D ? 1u : sanitized.layers;
        ci.samples = sanitized.samples;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        // GENERAL layout + memory barriers. Graphics and compute queues use the same images without ownership
        // transfers, which leaves an exclusive image's contents undefined on the other family (compression).
        vk_.setSharing(ci.sharingMode, ci.queueFamilyIndexCount, ci.pQueueFamilyIndices);
        if (!depth && !sanitized.block_compressed)
        {
            ci.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        }
        if (sanitized.type == VK_IMAGE_TYPE_2D && sanitized.layers >= 6 && sanitized.width == sanitized.height &&
            sanitized.samples == VK_SAMPLE_COUNT_1_BIT)
        {
            ci.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        }
        if (sanitized.type == VK_IMAGE_TYPE_3D && !sanitized.block_compressed)
        {
            ci.flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
        }
        // Validate base parameters against the physical device before calling vkCreateImage; invalid combinations
        // (unsupported sample counts, dimensions, or format flags) can crash or corrupt drivers.
        const VkImageUsageFlags base = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.usage = base;
        auto probe = [&](VkImageUsageFlags usage, VkImageCreateFlags flags, VkImageFormatProperties& out_ifp) {
            if (vkGetPhysicalDeviceImageFormatProperties(vk_.physicalDevice(), ci.format, ci.imageType, ci.tiling,
                                                         usage, flags, &out_ifp) != VK_SUCCESS)
            {
                return false;
            }
            return ci.extent.width <= out_ifp.maxExtent.width && ci.extent.height <= out_ifp.maxExtent.height &&
                   ci.extent.depth <= out_ifp.maxExtent.depth && ci.mipLevels <= out_ifp.maxMipLevels &&
                   ci.arrayLayers <= out_ifp.maxArrayLayers && (out_ifp.sampleCounts & ci.samples) != 0;
        };
        VkImageFormatProperties base_ifp{};
        if (!probe(ci.usage, ci.flags, base_ifp))
        {
            if (ci.format == VK_FORMAT_D16_UNORM_S8_UINT || ci.format == VK_FORMAT_D24_UNORM_S8_UINT)
            {
                // NVIDIA lacks D16_UNORM_S8_UINT and RADV lacks D24_UNORM_S8_UINT; both support D32_SFLOAT_S8_UINT.
                ci.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
                img->desc.format = ci.format;
                sanitized.format = ci.format;
            }
            bool ok = probe(ci.usage, ci.flags, base_ifp);
            const VkImageCreateFlags droppable[] = {
                VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT,
                VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT,
                VK_IMAGE_CREATE_EXTENDED_USAGE_BIT,
                VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT,
            };
            for (VkImageCreateFlags f : droppable)
            {
                if (ok || (ci.flags & f) == 0)
                {
                    continue;
                }
                ci.flags &= ~f;
                if (probe(ci.usage, ci.flags, base_ifp))
                {
                    ok = true;
                    break;
                }
            }
            if (!ok)
            {
                return nullptr;
            }
        }
        img->cube_compatible = (ci.flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) != 0;
        // Drop the usages the format cannot have (storage on sRGB colour is reached through mutable views).
        const VkImageUsageFlags optional[] = {
            depth ? VkImageUsageFlags(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) : VkImageUsageFlags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
            depth || sanitized.block_compressed ? VkImageUsageFlags(0) : VkImageUsageFlags(VK_IMAGE_USAGE_STORAGE_BIT)};
        for (VkImageUsageFlags u : optional)
        {
            if (!u)
            {
                continue;
            }
            VkImageFormatProperties ifp{};
            if (probe(ci.usage | u, ci.flags, ifp))
            {
                ci.usage |= u;
            }
        }
        if (sanitized.block_compressed)
        {
            ci.usage &= ~VkImageUsageFlags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        }
        img->usage = ci.usage;
        VkDevice dev = vk_.device();
        if (VkResult r = vkCreateImage(dev, &ci, nullptr, &img->image); r != VK_SUCCESS)
        {
            AME_LOG_WARN("d3d12_xs", "image %ux%u format %d at 0x%llX: vkCreateImage failed (%d)", want.width, want.height,
                         want.format, static_cast<unsigned long long>(want.va), r);
            img->image = VK_NULL_HANDLE;
            return nullptr;
        }
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, img->image, &req);
        const VkDeviceSize size_limit =
            base_ifp.maxResourceSize ? std::min<VkDeviceSize>(base_ifp.maxResourceSize, kMaxSingleImageBytes)
                                     : kMaxSingleImageBytes;
        if (req.size == 0 || req.size > size_limit)
        {
            AME_LOG_WARN("d3d12_xs",
                         "image %ux%ux%u layers %u format %d at 0x%llX: required size %llu exceeds limit %llu",
                         ci.extent.width, ci.extent.height, ci.extent.depth, ci.arrayLayers, ci.format,
                         static_cast<unsigned long long>(want.va), static_cast<unsigned long long>(req.size),
                         static_cast<unsigned long long>(size_limit));
            destroy(*img);
            return nullptr;
        }
        if (effective_role == ImageRole::target && deviceBudgetTight(vk_, req.size))
        {
            trimDeviceLocalStaging();
        }
        VkMemoryDedicatedAllocateInfo dedicated{};
        dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dedicated.image = img->image;
        VkMemoryAllocateFlagsInfo replay{};
        replay.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        replay.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT | VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        if (vk_.recordsImageAddresses())
        {
            dedicated.pNext = &replay;
        }
        const float prio = priorityFor(effective_role);
        VkMemoryAllocRequest alloc_req{};
        alloc_req.requirements = req;
        alloc_req.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        alloc_req.priority = prio;
        alloc_req.allow_host_overflow = true;
        alloc_req.next = &dedicated;
        const VkMemoryAllocation alloc = vk_.allocateMemory(alloc_req);
        img->memory = alloc.memory;
        img->device_local = alloc.device_local;
        img->role = effective_role;
        img->memory_priority = alloc.device_local ? prio : std::min(prio, memory_priority::kStaging);
        img->last_used_frame = cur_frame;
        if (img->memory == VK_NULL_HANDLE)
        {
            AME_LOG_WARN("d3d12_xs", "image %ux%u at 0x%llX: out of device and host memory (%llu bytes)", want.width,
                         want.height, static_cast<unsigned long long>(want.va), static_cast<unsigned long long>(req.size));
            destroy(*img);
            return nullptr;
        }
        vkBindImageMemory(dev, img->image, img->memory, 0);
        img->memory_bytes = req.size;
        if (vk_.recordsImageAddresses())
        {
            VkDeviceMemoryOpaqueCaptureAddressInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO;
            ai.memory = img->memory;
            img->memory_address = vkGetDeviceMemoryOpaqueCaptureAddress(dev, &ai);
            vk_.noteBinding(img->memory_address, req.size, VK_OBJECT_TYPE_IMAGE,
                             reinterpret_cast<uint64_t>(img->image), true);
        }
        mem_stats::add(mem_stats::Category::vk_images, static_cast<int64_t>(req.size));
        img->guest_span = sanitized.layout ? sanitized.layout->size : req.size;
        max_guest_span_ = std::max(max_guest_span_, img->guest_span);
        auto* out = img.get();
        images_.emplace(want.va, std::move(img));
        generation_.fetch_add(1, std::memory_order_relaxed);
        return out;
    }

    VkImageView VkImageCache::view(VkGuestImage& img, VkImageViewType type, VkFormat format,
                                     VkImageAspectFlags aspects, VkComponentMapping components, uint32_t mip,
                                     uint32_t mips, uint32_t layer, uint32_t layers)
    {
        mip = std::min(mip, img.desc.mips - 1);
        mips = std::clamp<uint32_t>(mips, 1, img.desc.mips - mip);
        const uint32_t total_layers = img.desc.type == VK_IMAGE_TYPE_3D ? 1u : img.desc.layers;
        layer = std::min(layer, total_layers - 1);
        layers = std::clamp<uint32_t>(layers, 1, total_layers - layer);
        if (isDepth(img.desc.format))
        {
            // Depth images are only viewed in their own format; colour aliases read the depth aspect.
            format = img.desc.format;
            if (!(aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)))
            {
                aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
            }
        }
        else if (img.desc.block_compressed)
        {
            format = img.desc.format == format ? format : img.desc.format;
        }
        aspects &= img.aspects;
        if (aspects == 0)
        {
            aspects = img.aspects & ~VkImageAspectFlags(VK_IMAGE_ASPECT_STENCIL_BIT);
        }
        if (img.desc.type == VK_IMAGE_TYPE_1D && type != VK_IMAGE_VIEW_TYPE_1D && type != VK_IMAGE_VIEW_TYPE_1D_ARRAY)
        {
            type = layers > 1u ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
        }
        else if (img.desc.type == VK_IMAGE_TYPE_2D &&
                 (type == VK_IMAGE_VIEW_TYPE_1D || type == VK_IMAGE_VIEW_TYPE_1D_ARRAY ||
                  type == VK_IMAGE_VIEW_TYPE_3D))
        {
            type = layers > 1u ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        }
        else if (img.desc.type == VK_IMAGE_TYPE_3D && type != VK_IMAGE_VIEW_TYPE_3D &&
                 type != VK_IMAGE_VIEW_TYPE_2D && type != VK_IMAGE_VIEW_TYPE_2D_ARRAY)
        {
            type = VK_IMAGE_VIEW_TYPE_3D;
        }
        if ((type == VK_IMAGE_VIEW_TYPE_CUBE || type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) &&
            (!img.cube_compatible || layers < 6))
        {
            type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        }
        if (type == VK_IMAGE_VIEW_TYPE_CUBE)
        {
            layers = 6;
        }
        if (type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)
        {
            layers -= layers % 6;
        }
        const VkGuestImage::ViewKey key{type, format, aspects, components, mip, mips, layer, layers};
        if (auto it = img.views.find(key); it != img.views.end())
        {
            return it->second;
        }
        VkImageViewUsageCreateInfo usage{};
        usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        usage.usage = img.usage;
        // A view format without storage/attachment support (e.g. sRGB) must not claim those usages.
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(vk_.physicalDevice(), format, &fp);
        if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))
        {
            usage.usage &= ~VkImageUsageFlags(VK_IMAGE_USAGE_SAMPLED_BIT);
        }
        if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT))
        {
            usage.usage &= ~VkImageUsageFlags(VK_IMAGE_USAGE_STORAGE_BIT);
        }
        if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT))
        {
            usage.usage &= ~VkImageUsageFlags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        }
        if (usage.usage == 0)
        {
            return VK_NULL_HANDLE;
        }
        VkImageViewCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ci.pNext = &usage;
        ci.image = img.image;
        ci.viewType = type;
        ci.format = format;
        ci.components = components;
        ci.subresourceRange = {aspects, mip, mips, layer, layers};
        VkImageView v = VK_NULL_HANDLE;
        if (VkResult r = vkCreateImageView(vk_.device(), &ci, nullptr, &v); r != VK_SUCCESS)
        {
            AME_LOG_WARN("d3d12_xs", "image view (format %d, type %d) failed (%d)", format, type, r);
            return VK_NULL_HANDLE;
        }
        img.views.emplace(key, v);
        return v;
    }

    namespace
    {
        // Whole ranges up to this size are hashed; larger ones by a slice of every 4 KiB page, which catches the
        // whole-page rewrites of streamed mips and video frames at a fraction of the cost. UI glyph atlases (several
        // MiB) gain glyphs a few hundred bytes at a time, which page slices miss: the text then lacks letters.
        constexpr uint64_t kFullHashBytes = 32ull << 20;
        constexpr uint64_t kPageBytes = 4096;
        constexpr uint64_t kPageSampleBytes = 256;

        // Bytes fingerprintOf reads for a range.
        uint64_t fingerprintBytes(uint64_t size) noexcept
        {
            return size <= kFullHashBytes ? size : (size + kPageBytes - 1) / kPageBytes * kPageSampleBytes;
        }

        uint64_t fingerprintOf(uint64_t va, uint64_t size) noexcept
        {
            uint64_t h = 0x9E3779B97F4A7C15ull ^ size;
            auto mix = [&h](const uint8_t* p, uint64_t n) {
                for (uint64_t i = 0; i + 8 <= n; i += 8)
                {
                    uint64_t w;
                    std::memcpy(&w, p + i, 8);
                    h = std::rotl((h ^ w) * 0xBF58476D1CE4E5B9ull, 31);
                }
            };
            const auto* base = reinterpret_cast<const uint8_t*>(va);
            if (size <= kFullHashBytes)
            {
                mix(base, size);
                return h;
            }
            for (uint64_t off = 0; off < size; off += kPageBytes)
            {
                mix(base + off, std::min(kPageSampleBytes, size - off));
            }
            return h;
        }

        // AME_TEXTURE_LOG=1: every distinct texture uploaded from guest memory, with how each level was read, to
        // find textures whose console layout the upload gets wrong.
        void logUpload(const VkImageDesc& d, size_t detiled, size_t row_regions)
        {
            static const bool enabled = [] {
                const char* v = std::getenv("AME_TEXTURE_LOG");
                return v && v[0] == '1';
            }();
            if (!enabled)
            {
                return;
            }
            static std::mutex m;
            static std::set<std::array<uint64_t, 4>> seen;
            {
                std::lock_guard lock(m);
                if (!seen.insert({d.va, (uint64_t{d.width} << 32) | d.height, uint64_t(d.format), d.mips}).second)
                {
                    return;
                }
            }
            char modes[96] = "";
            size_t n = 0;
            if (const TextureLayout* l = d.layout)
            {
                for (uint32_t i = 0; i < l->mips && n + 8 < sizeof(modes); ++i)
                {
                    const TextureLayout::Mip& lm = l->mip_levels[i];
                    n += static_cast<size_t>(std::snprintf(modes + n, sizeof(modes) - n, "%s%u%s%s/p%u", i ? "," : "",
                                                           lm.swizzle_mode, lm.mip_tail ? "t" : "",
                                                           lm.swizzle_mode && !lm.swizzle ? "?" : "", lm.pitch_elements));
                }
            }
            AME_LOG_INFO("d3d12_xs",
                         "texture upload 0x%llX: type %d %ux%ux%u layers %u mips %u vk format %d, %u B/element%s, "
                         "DXGI %u layout 0x%X, T# sw_mode %u, layout %s [%s], %zu levels detiled, %zu row copies",
                         static_cast<unsigned long long>(d.va), static_cast<int>(d.type), d.width, d.height, d.depth,
                         d.layers, d.mips, static_cast<int>(d.format), d.texel_bytes, d.block_compressed ? " (BC)" : "",
                         d.resource_format, d.resource_layout, d.tsharp_sw_mode, d.layout ? "xg" : "none (packed rows)",
                         modes, detiled, row_regions);
        }
    } // namespace

    void VkImageCache::nextFrame()
    {
        const uint64_t cur_frame = frame_.fetch_add(1, std::memory_order_relaxed) + 1;
        platform::WriteTracker::instance().nextEpoch();
        if (cur_frame % kResidencyUpdateFrames != 0)
        {
            return;
        }
        {
            std::lock_guard lock(mutex_);
            reapLocked();
            if (vk_.pageableDeviceLocalMemory())
            {
                for (auto& [va, img] : images_)
                {
                    if (img->device_local && img->role == ImageRole::sampled && !img->gpu_written &&
                        img->memory_priority > memory_priority::kCold &&
                        cur_frame > img->last_used_frame + kColdImageFrames)
                    {
                        img->memory_priority = memory_priority::kCold;
                        vk_.setMemoryPriority(img->memory, memory_priority::kCold);
                    }
                }
            }
        }
        if (deviceBudgetTight(vk_))
        {
            trimDeviceLocalStaging();
        }
    }

    VkImageCache::WriteStats VkImageCache::takeWriteStats() noexcept
    {
        return {reuploads_.exchange(0, std::memory_order_relaxed), hashed_bytes_.exchange(0, std::memory_order_relaxed),
                watch_checks_.exchange(0, std::memory_order_relaxed)};
    }

    void VkImageCache::mappingChanged(uint64_t va, uint64_t size)
    {
        std::lock_guard lock(changes_mutex_);
        mapping_changes_.push_back({va, size});
        mapping_changes_pending_.store(true, std::memory_order_release);
    }

    void VkImageCache::applyMappingChangesLocked()
    {
        if (!mapping_changes_pending_.load(std::memory_order_acquire))
        {
            return;
        }
        std::vector<platform::WriteRange> changes;
        {
            std::lock_guard lock(changes_mutex_);
            changes.swap(mapping_changes_);
            mapping_changes_pending_.store(false, std::memory_order_relaxed);
        }
        Retired r{};
        for (const platform::WriteRange& c : changes)
        {
            const uint64_t from = c.addr > max_guest_span_ ? c.addr - max_guest_span_ : 0;
            for (auto it = images_.lower_bound(from); it != images_.end() && it->first < c.addr + c.size;)
            {
                VkGuestImage& img = *it->second;
                const uint64_t span = std::max(img.upload_bytes, img.guest_span);
                if (span > 0 && img.desc.va + span > c.addr)
                {
                    if (img.zero_copy)
                    {
                        // Zero-copy images bind directly to the old physical pages: retire so the next acquire
                        // imports the newly mapped pages.
                        detachImageLocked(*it->second);
                        r.images.push_back(std::move(it->second));
                        it = images_.erase(it);
                        continue;
                    }
                    img.mapping_dirty = true;
                    dirty_images_.insert(&img);
                    if (img.watch)
                    {
                        img.watch_stale = true;
                    }
                }
                ++it;
            }
        }
        if (!r.images.empty())
        {
            generation_.fetch_add(1, std::memory_order_relaxed);
            replace_generation_.fetch_add(1, std::memory_order_release);
            r.marks = vk_.queueMarks();
            retired_.push_back(std::move(r));
        }
    }

    void VkImageCache::trackGuestWrites(VkGuestImage& img, bool watchable)
    {
        img.partial_upload = false;
        img.guest_span = std::max(img.guest_span, img.upload_bytes);
        max_guest_span_ = std::max(max_guest_span_, img.guest_span);
        platform::WriteTracker& tracker = platform::WriteTracker::instance();
        if (img.watch && img.watch_stale)
        {
            unwatchLocked(img);
        }
        if (img.watch && !watchable)
        {
            unwatchLocked(img);
        }
        if (!img.watch && watchable && tracker.mode() != platform::WriteTracking::none)
        {
            std::vector<platform::WriteRange> ranges{{img.desc.va, img.upload_bytes}};
            if (alias_source_)
            {
                alias_source_(img.desc.va, img.upload_bytes, ranges);
            }
            img.watch = tracker.watch(ranges);
            if (img.watch)
            {
                by_watch_[img.watch] = &img;
            }
            img.watch_stale = false;
        }
        img.checked_submission = submission_.load(std::memory_order_relaxed);
        if (!img.watch)
        {
            img.fingerprint = fingerprintOf(img.desc.va, img.upload_bytes);
            img.checked_frame = frame_.load(std::memory_order_relaxed);
        }
    }

    void VkImageCache::trackPartialGuestWrites(VkGuestImage& img, std::span<const platform::WriteRange> mapped_ranges,
                                               bool watchable)
    {
        img.partial_upload = true;
        img.upload_bytes = 0;
        max_guest_span_ = std::max(max_guest_span_, img.guest_span);
        platform::WriteTracker& tracker = platform::WriteTracker::instance();
        if (img.watch)
        {
            unwatchLocked(img);
        }
        img.watch_stale = false;
        if (!mapped_ranges.empty() && watchable && tracker.mode() != platform::WriteTracking::none)
        {
            std::vector<platform::WriteRange> ranges(mapped_ranges.begin(), mapped_ranges.end());
            if (alias_source_)
            {
                for (const platform::WriteRange& r : mapped_ranges)
                {
                    alias_source_(r.addr, r.size, ranges);
                }
            }
            img.watch = tracker.watch(ranges);
            if (img.watch)
            {
                by_watch_[img.watch] = &img;
            }
        }
        img.checked_submission = submission_.load(std::memory_order_relaxed);
        img.checked_frame = frame_.load(std::memory_order_relaxed);
    }

    bool VkImageCache::harvestGuestWrites(std::vector<VkGuestImage*>& dirty_out)
    {
        applyMappingChangesLocked();
        auto& tracker = platform::WriteTracker::instance();
        std::vector<platform::WriteTracker::WatchId> pending;
        if (!tracker.harvest(pending))
        {
            return false;
        }
        const uint64_t submission = submission_.load(std::memory_order_relaxed);
        harvested_submission_ = submission;
        for (const platform::WriteTracker::WatchId wid : pending)
        {
            const auto it = by_watch_.find(wid);
            if (it == by_watch_.end())
            {
                continue;
            }
            VkGuestImage* img = it->second;
            tracker.takePending(wid);
            img->checked_submission = submission;
            if (!img->zero_copy && !img->gpu_written && img->loaded)
            {
                img->loaded = false;
                reuploads_.fetch_add(1, std::memory_order_relaxed);
                dirty_images_.insert(img);
            }
        }
        for (VkGuestImage* img : dirty_images_)
        {
            if (img->mapping_dirty)
            {
                img->mapping_dirty = false;
                if (!img->zero_copy && !img->gpu_written && img->loaded)
                {
                    img->loaded = false;
                    reuploads_.fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (!img->layout_ready || (!img->gpu_written && !img->loaded))
            {
                dirty_out.push_back(img);
            }
        }
        dirty_images_.clear();
        return true;
    }

    void VkImageCache::checkGuestWrites(VkGuestImage& img) noexcept
    {
        if (img.zero_copy || !img.loaded || img.gpu_written)
        {
            return;
        }
        applyMappingChangesLocked();
        if (img.mapping_dirty)
        {
            img.mapping_dirty = false;
            dirty_images_.erase(&img);
            img.loaded = false;
            reuploads_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (!img.upload_bytes && !img.watch)
        {
            return;
        }
        bool changed = false;
        if (img.watch)
        {
            const uint64_t submission = submission_.load(std::memory_order_relaxed);
            if (img.checked_submission == submission)
            {
                return;
            }
            img.checked_submission = submission;
            watch_checks_.fetch_add(1, std::memory_order_relaxed);
            auto& tracker = platform::WriteTracker::instance();
            changed = img.watch_stale ||
                      (harvested_submission_ == submission ? tracker.takePending(img.watch)
                                                           : tracker.takeWritten(img.watch));
        }
        else if (!img.partial_upload && img.upload_bytes)
        {
            const uint64_t frame = frame_.load(std::memory_order_relaxed);
            if (img.checked_frame == frame)
            {
                return;
            }
            img.checked_frame = frame;
            hashed_bytes_.fetch_add(fingerprintBytes(img.upload_bytes), std::memory_order_relaxed);
            changed = fingerprintOf(img.desc.va, img.upload_bytes) != img.fingerprint;
        }
        if (changed)
        {
            img.loaded = false;
            reuploads_.fetch_add(1, std::memory_order_relaxed);
            AME_LOG_DEBUG("d3d12_xs", "CPU-written image 0x%llX (%ux%u format %d, %llu bytes) changed; uploading again",
                          static_cast<unsigned long long>(img.desc.va), img.desc.width, img.desc.height,
                          img.desc.format, static_cast<unsigned long long>(img.upload_bytes));
        }
    }

    bool VkImageCache::needsPrepare(VkGuestImage& img, bool load) noexcept
    {
        if (load)
        {
            checkGuestWrites(img);
        }
        return !img.layout_ready || (load && !img.loaded);
    }

    void VkImageCache::prepare(VkCommandBuffer cb, VkGuestImage& img, bool load,
                               std::vector<std::function<void()>>* after_submission)
    {
        const std::pair<VkGuestImage*, bool> one{&img, load};
        prepareBatch(cb, std::span{&one, 1}, after_submission);
    }

    void VkImageCache::prepareBatch(VkCommandBuffer cb, std::span<const std::pair<VkGuestImage*, bool>> items,
                                    std::vector<std::function<void()>>* after_submission,
                                    const PrepareSplit* split)
    {
        if (items.empty())
        {
            return;
        }
        const auto t_start = std::chrono::steady_clock::now();
        const bool can_split = split && static_cast<bool>(split->split_cb);
        uint32_t chunks_submitted = 1;

        // Deduplicate items within the batch, combining load flags (load = load_a || load_b).
        std::vector<std::pair<VkGuestImage*, bool>> unique_items;
        unique_items.reserve(items.size());
        if (items.size() == 1)
        {
            if (items[0].first)
            {
                unique_items.push_back(items[0]);
            }
        }
        else
        {
            std::map<VkGuestImage*, size_t> index_by_img;
            for (const auto& [img, load] : items)
            {
                if (!img)
                {
                    continue;
                }
                auto [it, inserted] = index_by_img.emplace(img, unique_items.size());
                if (inserted)
                {
                    unique_items.emplace_back(img, load);
                }
                else if (load)
                {
                    unique_items[it->second].second = true;
                }
            }
        }
        if (unique_items.empty())
        {
            return;
        }

        // Phase 1: Batch all one-time UNDEFINED -> GENERAL image transitions into a single pipeline barrier.
        std::vector<VkImageMemoryBarrier2> layout_barriers;
        for (const auto& [img, load] : unique_items)
        {
            if (!img->layout_ready)
            {
                VkImageMemoryBarrier2 b{};
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                b.srcStageMask = img->zero_copy ? (VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
                                                : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                b.srcAccessMask = img->zero_copy ? (VK_ACCESS_2_HOST_WRITE_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT) : 0u;
                b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = img->image;
                b.subresourceRange = {img->aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
                layout_barriers.push_back(b);
                img->layout_ready = true;
                if (img->aspects != VK_IMAGE_ASPECT_COLOR_BIT)
                {
                    // Depth buffers are never filled from guest memory (HTILE-compressed on the console).
                    img->loaded = true;
                }
            }
        }
        if (!layout_barriers.empty())
        {
            VkDependencyInfo di{};
            di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            di.imageMemoryBarrierCount = static_cast<uint32_t>(layout_barriers.size());
            di.pImageMemoryBarriers = layout_barriers.data();
            vkCmdPipelineBarrier2(cb, &di);
        }

        // Phase 2: Collect linear copies and detile tasks across all images needing upload.
        struct DetileTask
        {
            VkImage image{VK_NULL_HANDLE};
            DetileParams params{};
            uint32_t groups[3]{};
            VkBufferImageCopy copy{};
            VkDeviceSize dst_bytes{0};
        };
        std::vector<DetileTask> detile_tasks;
        VkDeviceSize total_detile_bytes = 0;
        VkDeviceSize max_single_task_bytes = 0;
        uint32_t uploaded_images = 0;
        uint32_t bc_images = 0;
        uint32_t mode_linear = 0;
        uint32_t mode_4k_s = 0;
        uint32_t mode_64k_s = 0;
        uint32_t mode_64k_d = 0;
        uint32_t mode_x = 0;
        uint32_t mode_other = 0;
        uint32_t linear_copies_total = 0;
        uint32_t chunk_linear_copies = 0;
        VkDeviceSize chunk_linear_bytes = 0;
        VkDeviceSize total_linear_bytes = 0;

        auto maybe_split_linear = [&] {
            if (!can_split || chunk_linear_copies == 0)
            {
                return;
            }
            const bool over_tasks = split->max_tasks_per_chunk != 0 && chunk_linear_copies >= split->max_tasks_per_chunk;
            const bool over_bytes = split->max_bytes_per_chunk != 0 && chunk_linear_bytes >= split->max_bytes_per_chunk;
            if (over_tasks || over_bytes)
            {
                if (VkCommandBuffer next = split->split_cb(); next != VK_NULL_HANDLE)
                {
                    cb = next;
                    chunk_linear_copies = 0;
                    chunk_linear_bytes = 0;
                    ++chunks_submitted;
                }
            }
        };

        for (const auto& [img, load] : unique_items)
        {
            if (load)
            {
                checkGuestWrites(*img);
            }
            if (!load || img->loaded)
            {
                continue;
            }
            img->loaded = true;
            ++uploaded_images;
            const VkImageDesc& d = img->desc;
            if (d.block_compressed)
            {
                ++bc_images;
            }
            if (d.samples != VK_SAMPLE_COUNT_1_BIT || isDepth(d.format))
            {
                continue; // MSAA and depth/stencil targets are GPU-written, not uploaded from tiled guest memory
            }
            const uint32_t m0_sw = (d.layout && d.layout->mips > 0) ? d.layout->mip_levels[0].swizzle_mode : 0u;
            if (m0_sw == 0u) ++mode_linear;
            else if (m0_sw == 5u) ++mode_4k_s;
            else if (m0_sw == 9u) ++mode_64k_s;
            else if (m0_sw == 10u) ++mode_64k_d;
            else if (m0_sw >= 20u) ++mode_x;
            else ++mode_other;

            const uint32_t block = d.block_compressed ? 4u : 1u;
            const bool volume = d.type == VK_IMAGE_TYPE_3D;
            const uint32_t layers = volume ? 1u : d.layers;
            const TextureLayout* l = (d.layout && d.layout->mips >= d.mips) ? d.layout : nullptr;

            // Compute total guest footprint so unmapped/partial mapping queries and mappingChanged() cover every mip.
            uint64_t total_guest_bytes = 0;
            if (l)
            {
                total_guest_bytes = l->size;
            }
            else
            {
                for (uint32_t m = 0; m < d.mips; ++m)
                {
                    const uint32_t w = std::max(1u, d.width >> m);
                    const uint32_t h = std::max(1u, d.height >> m);
                    const uint32_t z = volume ? std::max(1u, d.depth >> m) : 1u;
                    const uint64_t row = uint64_t((w + block - 1) / block) * d.texel_bytes;
                    total_guest_bytes += row * ((h + block - 1) / block) * z * layers;
                }
            }
            if (total_guest_bytes == 0)
            {
                continue;
            }
            img->guest_span = std::max(img->guest_span, total_guest_bytes);
            max_guest_span_ = std::max(max_guest_span_, img->guest_span);

            const RangeMapping map_state =
                mapping_query_ ? mapping_query_(d.va, total_guest_bytes) : RangeMapping::full;
            if (map_state == RangeMapping::unmapped)
            {
                // Unmapped virtual texture: skip resolving/uploading until pages are mapped (mappingChanged reloads).
                unwatchLocked(*img);
                img->upload_bytes = 0;
                img->partial_upload = true;
                continue;
            }

            std::vector<VkBufferImageCopy> full_regions; // straight from guest memory when map_state == full
            struct PlannedDetile
            {
                DetileTask task{};
                uint64_t src_offset{0}; // from resource base (full path) or already resolved in task.params.src
                uint64_t src_end{0};
            };
            std::vector<PlannedDetile> img_detiled;
            std::vector<platform::WriteRange> partial_watch_ranges;
            bool partial_any_gpu_writes = false;
            size_t partial_row_copies = 0;
            VkDeviceSize img_linear_bytes = 0;

            auto build_detile_task = [&](uint32_t m, const TextureLayout::Mip& lm, const SwizzlePattern& sp,
                                         const VkExtent3D& extent, uint32_t w_blocks, uint32_t h_blocks,
                                         uint64_t last) -> PlannedDetile {
                PlannedDetile pd{};
                pd.task.image = img->image;
                DetileParams& p = pd.task.params;
                const uint32_t bpe_log2 = static_cast<uint32_t>(std::countr_zero(d.texel_bytes));
                p.src_slice_bytes = static_cast<uint32_t>(l->array_slice_bytes);
                p.dst_row_bytes = static_cast<uint32_t>(alignUp(uint64_t{w_blocks} * d.texel_bytes, 4));
                p.dst_depth_bytes = p.dst_row_bytes * h_blocks;
                p.dst_slice_bytes = p.dst_depth_bytes * extent.depth;
                p.width = w_blocks;
                p.height = h_blocks;
                p.depth = extent.depth;
                p.layers = layers;
                p.pitch_blocks = lm.pitch_elements >> sp.x_bits;
                p.origin = lm.tail_x | (lm.tail_y << 11) | (lm.tail_z << 22);
                p.shape = bpe_log2 | (sp.block_bits << 4) | (sp.x_bits << 9) | (sp.y_bits << 14) | (sp.z_bits << 19);
                for (uint32_t b = 0; b < SwizzlePattern::kAxisBits; ++b)
                {
                    const uint32_t shift = b % 2 * 16;
                    p.offsets[b / 2] |= uint32_t{sp.x_offset[b]} << shift;
                    p.offsets[8 + b / 2] |= uint32_t{sp.y_offset[b]} << shift;
                    p.offsets[16 + b / 2] |= uint32_t{sp.z_offset[b]} << shift;
                }
                pd.src_offset = l->blockBase(m);
                pd.src_end = alignUp(last + 1, uint64_t{1} << sp.block_bits);
                const uint32_t row_words = bpe_log2 >= 2 ? w_blocks : (p.dst_row_bytes / 4);
                pd.task.groups[0] = (row_words + kDetileGroup - 1) / kDetileGroup;
                pd.task.groups[1] = (h_blocks + kDetileGroup - 1) / kDetileGroup;
                pd.task.groups[2] = extent.depth * layers;
                pd.task.copy.bufferRowLength = p.dst_row_bytes / d.texel_bytes * block;
                pd.task.copy.bufferImageHeight = h_blocks * block;
                pd.task.copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, layers};
                pd.task.copy.imageExtent = extent;
                pd.task.dst_bytes = uint64_t{p.dst_slice_bytes} * layers;
                return pd;
            };

            if (l)
            {
                const bool can_detile = after_submission && l->bytes_per_element == d.texel_bytes &&
                                        std::has_single_bit(d.texel_bytes) && d.texel_bytes <= 16;
                for (uint32_t m = 0; m < d.mips; ++m)
                {
                    const TextureLayout::Mip& lm = l->mip_levels[m];
                    const VkExtent3D extent{std::max(1u, d.width >> m), std::max(1u, d.height >> m),
                                            volume ? std::max(1u, d.depth >> m) : 1u};
                    const uint32_t w_blocks = (extent.width + block - 1) / block;
                    const uint32_t h_blocks = (extent.height + block - 1) / block;
                    if (lm.swizzle_mode != xg::kSwizzleLinear)
                    {
                        const SwizzlePattern* sp = lm.swizzle;
                        // The block holding the far corner bounds every texel of the level.
                        const uint64_t last = sp ? l->elementOffset(m, w_blocks - 1, h_blocks - 1,
                                                                     volume ? extent.depth - 1 : layers - 1)
                                                 : 0;
                        if (can_detile && sp && sp->s_bits == 0 &&
                            alignUp(last + 1, uint64_t{1} << sp->block_bits) <= l->size)
                        {
                            PlannedDetile pd = build_detile_task(m, lm, *sp, extent, w_blocks, h_blocks, last);
                            if (map_state == RangeMapping::partial)
                            {
                                const uint64_t mip_va = d.va + pd.src_offset;
                                const uint64_t mip_bytes = pd.src_end - pd.src_offset;
                                if (mip_bytes == 0 ||
                                    mapping_query_(mip_va, mip_bytes) != RangeMapping::full)
                                {
                                    continue; // unmapped mip of a streamed virtual texture
                                }
                                auto mr = vk_.resolve(mip_va, mip_bytes);
                                if (!mr)
                                {
                                    continue;
                                }
                                pd.task.params.src = mr->address;
                                partial_any_gpu_writes = partial_any_gpu_writes || mr->gpu_use_writes_pages;
                                partial_watch_ranges.push_back({mip_va, mip_bytes});
                            }
                            img_detiled.push_back(pd);
                            continue;
                        }
                        undetiled_levels_.fetch_add(1, std::memory_order_relaxed);
                        static std::atomic<bool> logged{false};
                        if (!logged.exchange(true))
                        {
                            AME_LOG_WARN("d3d12_xs",
                                         "image at 0x%llX mip %u: swizzle mode %u is not detiled (%s, bpe=%u/%u, "
                                         "DXGI %u vk %d); uploading rows",
                                         static_cast<unsigned long long>(d.va), m, lm.swizzle_mode,
                                         !sp ? "no pattern from xg_xs" : "no staging context or unsupported element",
                                         l->bytes_per_element, d.texel_bytes, d.resource_format,
                                         static_cast<int>(d.format));
                        }
                    }
                    // Rows at the console's mip offsets, pitches and array slice stride (exact for LINEAR levels).
                    VkBufferImageCopy c{};
                    c.bufferRowLength = lm.pitch_elements * block;
                    c.bufferImageHeight =
                        lm.pitch_bytes ? static_cast<uint32_t>(lm.slice_2d_bytes / lm.pitch_bytes) * block : 0;
                    c.imageExtent = extent;
                    if (c.bufferRowLength < c.imageExtent.width || c.bufferImageHeight < c.imageExtent.height)
                    {
                        continue; // a mip-tail entry whose rows do not describe its own extent
                    }
                    const uint64_t span = ((c.imageExtent.depth - 1) * (c.bufferImageHeight / block) + h_blocks - 1) *
                                              lm.pitch_bytes +
                                          uint64_t{w_blocks} * d.texel_bytes;
                    for (uint32_t layer = 0; layer < layers; ++layer)
                    {
                        c.bufferOffset = lm.offset + layer * l->array_slice_bytes;
                        if (c.bufferOffset % d.texel_bytes != 0 || c.bufferOffset + span > l->size)
                        {
                            continue;
                        }
                        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, layer, 1};
                        if (map_state == RangeMapping::partial)
                        {
                            const uint64_t slice_va = d.va + c.bufferOffset;
                            if (mapping_query_(slice_va, span) != RangeMapping::full)
                            {
                                continue;
                            }
                            if (auto mr = vk_.resolve(slice_va, span))
                            {
                                VkBufferImageCopy mc = c;
                                mc.bufferOffset = mr->offset;
                                vkCmdCopyBufferToImage(cb, mr->buffer, img->image, VK_IMAGE_LAYOUT_GENERAL, 1, &mc);
                                ++partial_row_copies;
                                img_linear_bytes += span;
                                partial_any_gpu_writes = partial_any_gpu_writes || mr->gpu_use_writes_pages;
                                partial_watch_ranges.push_back({slice_va, span});
                            }
                        }
                        else
                        {
                            full_regions.push_back(c);
                            img_linear_bytes += span;
                        }
                    }
                }
            }
            else
            {
                // No layout: linear rows per mip, packed one after another.
                uint64_t offset = 0;
                for (uint32_t m = 0; m < d.mips; ++m)
                {
                    const uint32_t w = std::max(1u, d.width >> m);
                    const uint32_t h = std::max(1u, d.height >> m);
                    const uint32_t z = volume ? std::max(1u, d.depth >> m) : 1u;
                    const uint64_t row = uint64_t((w + block - 1) / block) * d.texel_bytes;
                    const uint64_t bytes = row * ((h + block - 1) / block) * z * layers;
                    VkBufferImageCopy c{};
                    c.bufferOffset = offset;
                    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, layers};
                    c.imageExtent = {w, h, z};
                    if (map_state == RangeMapping::partial)
                    {
                        const uint64_t mip_va = d.va + offset;
                        if (bytes > 0 && mapping_query_(mip_va, bytes) == RangeMapping::full)
                        {
                            if (auto mr = vk_.resolve(mip_va, bytes))
                            {
                                c.bufferOffset = mr->offset;
                                vkCmdCopyBufferToImage(cb, mr->buffer, img->image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
                                ++partial_row_copies;
                                img_linear_bytes += bytes;
                                partial_any_gpu_writes = partial_any_gpu_writes || mr->gpu_use_writes_pages;
                                partial_watch_ranges.push_back({mip_va, bytes});
                            }
                        }
                    }
                    else
                    {
                        full_regions.push_back(c);
                        img_linear_bytes += bytes;
                    }
                    offset += bytes;
                }
            }

            if (map_state == RangeMapping::partial)
            {
                logUpload(d, img_detiled.size(), partial_row_copies);
                trackPartialGuestWrites(*img, partial_watch_ranges, !partial_any_gpu_writes);
                if (partial_row_copies > 0)
                {
                    linear_copies_total += static_cast<uint32_t>(partial_row_copies);
                    chunk_linear_copies += static_cast<uint32_t>(partial_row_copies);
                    chunk_linear_bytes += img_linear_bytes;
                    total_linear_bytes += img_linear_bytes;
                    maybe_split_linear();
                }
                for (const PlannedDetile& pd : img_detiled)
                {
                    const VkDeviceSize need = alignUp(pd.task.dst_bytes, 16);
                    total_detile_bytes += need;
                    max_single_task_bytes = std::max(max_single_task_bytes, need);
                    detile_tasks.push_back(pd.task);
                }
            }
            else
            {
                logUpload(d, img_detiled.size(), full_regions.size());
                auto range = vk_.resolve(d.va, total_guest_bytes);
                if (!range)
                {
                    continue;
                }
                img->upload_bytes = total_guest_bytes;
                trackGuestWrites(*img, !range->gpu_use_writes_pages);
                if (!full_regions.empty())
                {
                    for (auto& c : full_regions)
                    {
                        c.bufferOffset += range->offset;
                    }
                    vkCmdCopyBufferToImage(cb, range->buffer, img->image, VK_IMAGE_LAYOUT_GENERAL,
                                           static_cast<uint32_t>(full_regions.size()), full_regions.data());
                    linear_copies_total += static_cast<uint32_t>(full_regions.size());
                    chunk_linear_copies += static_cast<uint32_t>(full_regions.size());
                    chunk_linear_bytes += img_linear_bytes;
                    total_linear_bytes += img_linear_bytes;
                    maybe_split_linear();
                }
                for (PlannedDetile& pd : img_detiled)
                {
                    pd.task.params.src = range->address + pd.src_offset;
                    const VkDeviceSize need = alignUp(pd.task.dst_bytes, 16);
                    total_detile_bytes += need;
                    max_single_task_bytes = std::max(max_single_task_bytes, need);
                    detile_tasks.push_back(pd.task);
                }
            }
        }

        auto log_large_batch = [&] {
            if (uploaded_images >= 32u || (total_detile_bytes + total_linear_bytes) >= (16ull << 20) ||
                chunks_submitted > 1u)
            {
                const double elapsed_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                AME_LOG_INFO("d3d12_xs",
                             "image prepareBatch: %u uploaded (%zu unique, %u BC, %llu zero-copy total), modes[lin=%u "
                             "4kS=%u 64kS=%u 64kD=%u X=%u oth=%u], %zu detile tasks (%.1f MiB), %u linear copies "
                             "(%.1f MiB), %u chunk(s) in %.1f ms",
                             uploaded_images, unique_items.size(), bc_images,
                             static_cast<unsigned long long>(zero_copy_images_.load(std::memory_order_relaxed)),
                             mode_linear, mode_4k_s, mode_64k_s, mode_64k_d, mode_x, mode_other, detile_tasks.size(),
                             static_cast<double>(total_detile_bytes) / (1024.0 * 1024.0), linear_copies_total,
                             static_cast<double>(total_linear_bytes) / (1024.0 * 1024.0), chunks_submitted, elapsed_ms);
            }
        };

        // Phase 3: Detile all queued tiled mips through a single bounded reusable scratch buffer in waves.
        if (detile_tasks.empty())
        {
            log_large_batch();
            return;
        }
        const VkDeviceSize scratch_cap =
            (can_split && split->max_bytes_per_chunk != 0) ? std::min(kBatchScratchTarget, split->max_bytes_per_chunk)
                                                           : kBatchScratchTarget;
        const VkDeviceSize scratch_target =
            std::min(total_detile_bytes, std::max(scratch_cap, max_single_task_bytes));
        std::optional<StagingBuffer> staging = detileReady() ? acquireStaging(scratch_target) : std::nullopt;
        if (!staging)
        {
            undetiled_levels_.fetch_add(detile_tasks.size(), std::memory_order_relaxed);
            log_large_batch();
            return;
        }
        auto bind_detile = [&] {
            const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
            vk_.vkCmdBindShadersEXT(cb, 1, &stage, &detile_shader_);
        };
        bind_detile();

        struct QueuedCopy
        {
            VkImage image{VK_NULL_HANDLE};
            VkBufferImageCopy copy{};
        };
        std::vector<QueuedCopy> wave_copies;
        std::vector<VkBufferImageCopy> merged_copies;
        VkDeviceSize cursor = 0;

        auto flush_wave = [&](bool more_waves) {
            if (wave_copies.empty())
            {
                return;
            }
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            VkDependencyInfo di{};
            di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            di.memoryBarrierCount = 1;
            di.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cb, &di);

            size_t i = 0;
            while (i < wave_copies.size())
            {
                const VkImage target = wave_copies[i].image;
                merged_copies.clear();
                while (i < wave_copies.size() && wave_copies[i].image == target)
                {
                    merged_copies.push_back(wave_copies[i].copy);
                    ++i;
                }
                vkCmdCopyBufferToImage(cb, staging->buffer, target, VK_IMAGE_LAYOUT_GENERAL,
                                       static_cast<uint32_t>(merged_copies.size()), merged_copies.data());
            }
            wave_copies.clear();
            cursor = 0;

            if (more_waves)
            {
                VkMemoryBarrier2 reuse{};
                reuse.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                reuse.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                reuse.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                reuse.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                reuse.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                VkDependencyInfo rdi{};
                rdi.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                rdi.memoryBarrierCount = 1;
                rdi.pMemoryBarriers = &reuse;
                vkCmdPipelineBarrier2(cb, &rdi);
            }
        };

        uint32_t chunk_tasks = chunk_linear_copies;
        VkDeviceSize chunk_bytes = chunk_linear_bytes;
        for (DetileTask& t : detile_tasks)
        {
            const VkDeviceSize need = alignUp(t.dst_bytes, 16);
            const bool scratch_full = cursor > 0 && cursor + need > staging->size;
            const bool chunk_full =
                can_split && chunk_tasks > 0 &&
                ((split->max_tasks_per_chunk != 0 && chunk_tasks >= split->max_tasks_per_chunk) ||
                 (split->max_bytes_per_chunk != 0 && chunk_bytes + need > split->max_bytes_per_chunk));
            if (scratch_full || chunk_full)
            {
                if (can_split)
                {
                    // Submit the finished copies in this wave and open a fresh CB on the same queue. The ALL_COMMANDS
                    // barrier at the start of the new CB orders prior COPY reads before the next wave's COMPUTE writes
                    // into the reused staging buffer, which is released only after the final chunk completes.
                    flush_wave(false);
                    if (VkCommandBuffer next = split->split_cb(); next != VK_NULL_HANDLE)
                    {
                        cb = next;
                        bind_detile();
                        chunk_tasks = 0;
                        chunk_bytes = 0;
                        ++chunks_submitted;
                    }
                    else
                    {
                        if (vk_.deviceLost())
                        {
                            break;
                        }
                        VkMemoryBarrier2 reuse{};
                        reuse.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                        reuse.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                        reuse.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                        reuse.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                        reuse.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                        VkDependencyInfo rdi{};
                        rdi.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                        rdi.memoryBarrierCount = 1;
                        rdi.pMemoryBarriers = &reuse;
                        vkCmdPipelineBarrier2(cb, &rdi);
                    }
                }
                else
                {
                    flush_wave(true);
                }
            }
            t.params.dst = staging->address + cursor;
            vkCmdPushConstants(cb, detile_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DetileParams), &t.params);
            vkCmdDispatch(cb, t.groups[0], t.groups[1], t.groups[2]);
            t.copy.bufferOffset = cursor;
            wave_copies.push_back({t.image, t.copy});
            cursor += need;
            ++chunk_tasks;
            chunk_bytes += need;
        }
        flush_wave(false);

        detiled_levels_.fetch_add(detile_tasks.size(), std::memory_order_relaxed);
        after_submission->push_back([this, s = *staging] { releaseStaging(s); });
        log_large_batch();
    }

    void VkImageCache::forget(uint64_t va, uint64_t size)
    {
        if (size == 0)
        {
            return;
        }
        const uint64_t end = va > UINT64_MAX - size ? UINT64_MAX : va + size;
        const uint64_t from = va > max_guest_span_ ? va - max_guest_span_ : 0;
        Retired r{};
        for (auto it = images_.lower_bound(from); it != images_.end() && it->first < end;)
        {
            const VkGuestImage& img = *it->second;
            // Use the guest footprint, not Vulkan's rounded-up allocation size `memory_bytes` (P2).
            const uint64_t span = std::max<uint64_t>({img.upload_bytes, img.guest_span, 1u});
            const uint64_t img_end = img.desc.va > UINT64_MAX - span ? UINT64_MAX : img.desc.va + span;
            if (img_end > va)
            {
                detachImageLocked(*it->second);
                r.images.push_back(std::move(it->second));
                it = images_.erase(it);
            }
            else
            {
                ++it;
            }
        }
        if (!r.images.empty())
        {
            generation_.fetch_add(1, std::memory_order_relaxed);
            replace_generation_.fetch_add(1, std::memory_order_release);
            r.marks = vk_.queueMarks();
            retired_.push_back(std::move(r));
        }
    }

    VkSampler VkImageCache::sampler(const std::array<uint32_t, 8>& key, const VkSamplerCreateInfo& info)
    {
        if (auto it = samplers_.find(key); it != samplers_.end())
        {
            return it->second;
        }
        VkSamplerCreateInfo ci = info;
        ci.maxLod = std::max(ci.maxLod, ci.minLod);
        ci.mipLodBias = std::clamp(ci.mipLodBias, -max_sampler_lod_bias_, max_sampler_lod_bias_);
        if (ci.anisotropyEnable)
        {
            ci.maxAnisotropy = std::clamp(ci.maxAnisotropy, 1.0f, max_sampler_anisotropy_);
        }
        VkSampler s = VK_NULL_HANDLE;
        if (vkCreateSampler(vk_.device(), &ci, nullptr, &s) != VK_SUCCESS)
        {
            return VK_NULL_HANDLE;
        }
        samplers_.emplace(key, s);
        return s;
    }
} // namespace ame::xbox::d3d12
