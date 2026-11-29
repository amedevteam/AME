#include "xbox/d3d12/vk_images.hpp"

#include "common/log.hpp"
#include "common/mem_stats.hpp"

#include <algorithm>
#include <bit>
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

        constexpr uint32_t kDetileGroup = 8;                     // detile.comp local_size_x/y
        constexpr VkDeviceSize kStagingPoolBytes = 256ull << 20; // free staging kept for reuse
        constexpr VkDeviceSize kStagingGranule = 1ull << 20;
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
            mem_stats::sub(mem_stats::Category::vk_images, static_cast<int64_t>(img.memory_bytes));
        }
        img.image = VK_NULL_HANDLE;
        img.memory = VK_NULL_HANDLE;
        if (img.watch)
        {
            platform::WriteTracker::instance().unwatch(img.watch);
            img.watch = 0;
        }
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

    VkGuestImage* VkImageCache::acquire(const VkImageDesc& want, ImageRole role)
    {
        if (want.va == 0 || want.format == VK_FORMAT_UNDEFINED)
        {
            return nullptr;
        }
        const uint64_t cur_frame = frame_.load(std::memory_order_relaxed);
        const ImageRole effective_role = isDepth(want.format) ? ImageRole::target : role;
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
        auto [lo, hi] = images_.equal_range(want.va);
        for (auto it = lo; it != hi; ++it)
        {
            VkGuestImage& img = *it->second;
            const VkImageDesc& d = img.desc;
            if (d.width != want.width || d.height != want.height || d.type != want.type)
            {
                continue;
            }
            const bool same_class = isDepth(d.format) == isDepth(want.format) && d.texel_bytes == want.texel_bytes &&
                                    d.block_compressed == want.block_compressed;
            if (same_class && d.mips >= want.mips && d.layers >= want.layers && d.depth >= want.depth &&
                d.samples == want.samples)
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
                r.images.push_back(std::move(it->second));
                images_.erase(it);
                retired_.push_back(std::move(r));
                break;
            }
        }
        reapLocked();

        auto img = std::make_unique<VkGuestImage>();
        img->desc = want;
        const bool depth = isDepth(want.format);
        img->aspects = depth ? (VK_IMAGE_ASPECT_DEPTH_BIT | (hasStencil(want.format) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u))
                             : VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = want.type;
        ci.format = want.format;
        ci.extent = {want.width, want.height, want.type == VK_IMAGE_TYPE_3D ? want.depth : 1u};
        ci.mipLevels = want.mips;
        ci.arrayLayers = want.type == VK_IMAGE_TYPE_3D ? 1u : want.layers;
        ci.samples = want.samples;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        // GENERAL layout + memory barriers. Graphics and compute queues use the same images without ownership
        // transfers, which leaves an exclusive image's contents undefined on the other family (compression).
        vk_.setSharing(ci.sharingMode, ci.queueFamilyIndexCount, ci.pQueueFamilyIndices);
        if (!depth && !want.block_compressed)
        {
            ci.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        }
        if (want.type == VK_IMAGE_TYPE_2D && want.layers >= 6 && want.width == want.height &&
            want.samples == VK_SAMPLE_COUNT_1_BIT)
        {
            ci.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        }
        if (want.type == VK_IMAGE_TYPE_3D)
        {
            ci.flags |= VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT;
        }
        // Drop the usages the format cannot have (storage on sRGB colour is reached through mutable views).
        const VkImageUsageFlags base = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        const VkImageUsageFlags optional[] = {
            depth ? VkImageUsageFlags(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) : VkImageUsageFlags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT),
            depth || want.block_compressed ? VkImageUsageFlags(0) : VkImageUsageFlags(VK_IMAGE_USAGE_STORAGE_BIT)};
        ci.usage = base;
        for (VkImageUsageFlags u : optional)
        {
            if (!u)
            {
                continue;
            }
            VkImageFormatProperties ifp{};
            if (vkGetPhysicalDeviceImageFormatProperties(vk_.physicalDevice(), ci.format, ci.imageType, ci.tiling,
                                                         ci.usage | u, ci.flags, &ifp) == VK_SUCCESS)
            {
                ci.usage |= u;
            }
        }
        if (want.block_compressed)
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
        auto* out = img.get();
        images_.emplace(want.va, std::move(img));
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
        if ((type == VK_IMAGE_VIEW_TYPE_CUBE || type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) && layers < 6)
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
        if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT))
        {
            usage.usage &= ~VkImageUsageFlags(VK_IMAGE_USAGE_STORAGE_BIT);
        }
        if (!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT))
        {
            usage.usage &= ~VkImageUsageFlags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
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
        for (const platform::WriteRange& c : changes)
        {
            const uint64_t from = c.addr > max_upload_bytes_ ? c.addr - max_upload_bytes_ : 0;
            for (auto it = images_.lower_bound(from); it != images_.end() && it->first < c.addr + c.size; ++it)
            {
                VkGuestImage& img = *it->second;
                if (img.watch && img.desc.va + img.upload_bytes > c.addr)
                {
                    img.watch_stale = true;
                }
            }
        }
    }

    void VkImageCache::trackGuestWrites(VkGuestImage& img, bool watchable)
    {
        max_upload_bytes_ = std::max(max_upload_bytes_, img.upload_bytes);
        platform::WriteTracker& tracker = platform::WriteTracker::instance();
        if (img.watch && img.watch_stale)
        {
            tracker.unwatch(img.watch);
            img.watch = 0;
        }
        if (img.watch && !watchable)
        {
            tracker.unwatch(img.watch);
            img.watch = 0;
        }
        if (!img.watch && watchable && tracker.mode() != platform::WriteTracking::none)
        {
            std::vector<platform::WriteRange> ranges{{img.desc.va, img.upload_bytes}};
            if (alias_source_)
            {
                alias_source_(img.desc.va, img.upload_bytes, ranges);
            }
            img.watch = tracker.watch(ranges);
            img.watch_stale = false;
        }
        img.checked_submission = submission_.load(std::memory_order_relaxed);
        if (!img.watch)
        {
            img.fingerprint = fingerprintOf(img.desc.va, img.upload_bytes);
            img.checked_frame = frame_.load(std::memory_order_relaxed);
        }
    }

    void VkImageCache::checkGuestWrites(VkGuestImage& img) noexcept
    {
        if (!img.loaded || img.gpu_written || !img.upload_bytes)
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
            applyMappingChangesLocked();
            watch_checks_.fetch_add(1, std::memory_order_relaxed);
            changed = img.watch_stale || platform::WriteTracker::instance().takeWritten(img.watch);
        }
        else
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
        const VkImageSubresourceRange all{img.aspects, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
        if (!img.layout_ready)
        {
            VkImageMemoryBarrier2 b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img.image;
            b.subresourceRange = all;
            VkDependencyInfo di{};
            di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            di.imageMemoryBarrierCount = 1;
            di.pImageMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cb, &di);
            img.layout_ready = true;
            if (img.aspects != VK_IMAGE_ASPECT_COLOR_BIT)
            {
                // Depth buffers are never filled from guest memory (HTILE-compressed on the console).
                img.loaded = true;
            }
        }
        if (load)
        {
            checkGuestWrites(img);
        }
        if (!load || img.loaded)
        {
            return;
        }
        img.loaded = true;
        const VkImageDesc& d = img.desc;
        if (d.samples != VK_SAMPLE_COUNT_1_BIT)
        {
            return; // render targets only; buffer-to-image copies cannot fill multisampled images
        }
        std::vector<VkBufferImageCopy> regions; // straight from guest memory
        struct DetileLevel
        {
            DetileParams params{};
            uint64_t src_offset{0}; // from the resource base
            VkDeviceSize dst_offset{0};
            uint32_t groups[3]{};
            VkBufferImageCopy copy{};
        };
        std::vector<DetileLevel> detiled;
        VkDeviceSize staging_bytes = 0;
        uint64_t offset = 0;
        const uint32_t block = d.block_compressed ? 4u : 1u;
        const bool volume = d.type == VK_IMAGE_TYPE_3D;
        const uint32_t layers = volume ? 1u : d.layers;
        if (const TextureLayout* l = d.layout; l && l->mips >= d.mips)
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
                        DetileLevel t{};
                        DetileParams& p = t.params;
                        const uint32_t bpe_log2 = static_cast<uint32_t>(std::countr_zero(d.texel_bytes));
                        p.src_slice_bytes = static_cast<uint32_t>(l->array_slice_bytes);
                        p.dst_row_bytes = static_cast<uint32_t>(alignUp(uint64_t{w_blocks} * d.texel_bytes, 4));
                        p.dst_depth_bytes = p.dst_row_bytes * h_blocks;
                        p.dst_slice_bytes = p.dst_depth_bytes * extent.depth;
                        p.width = w_blocks;
                        p.height = h_blocks;
                        p.depth = extent.depth;
                        p.layers = layers;
                        p.pitch_blocks = lm.pitch_elements >> sp->x_bits;
                        p.origin = lm.tail_x | (lm.tail_y << 11) | (lm.tail_z << 22);
                        p.shape = bpe_log2 | (sp->block_bits << 4) | (sp->x_bits << 9) | (sp->y_bits << 14) |
                                  (sp->z_bits << 19);
                        for (uint32_t b = 0; b < SwizzlePattern::kAxisBits; ++b)
                        {
                            const uint32_t shift = b % 2 * 16;
                            p.offsets[b / 2] |= uint32_t{sp->x_offset[b]} << shift;
                            p.offsets[8 + b / 2] |= uint32_t{sp->y_offset[b]} << shift;
                            p.offsets[16 + b / 2] |= uint32_t{sp->z_offset[b]} << shift;
                        }
                        t.src_offset = l->blockBase(m);
                        t.dst_offset = staging_bytes;
                        const uint32_t row_words = bpe_log2 >= 2 ? w_blocks : (p.dst_row_bytes / 4);
                        t.groups[0] = (row_words + kDetileGroup - 1) / kDetileGroup;
                        t.groups[1] = (h_blocks + kDetileGroup - 1) / kDetileGroup;
                        t.groups[2] = extent.depth * layers;
                        t.copy.bufferRowLength = p.dst_row_bytes / d.texel_bytes * block;
                        t.copy.bufferImageHeight = h_blocks * block;
                        t.copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, layers};
                        t.copy.imageExtent = extent;
                        staging_bytes = alignUp(staging_bytes + uint64_t{p.dst_slice_bytes} * layers, 16);
                        detiled.push_back(t);
                        continue;
                    }
                    undetiled_levels_.fetch_add(1, std::memory_order_relaxed);
                    static std::atomic<bool> logged{false};
                    if (!logged.exchange(true))
                    {
                        AME_LOG_WARN("d3d12_xs",
                                     "image at 0x%llX mip %u: swizzle mode %u is not detiled (%s); uploading rows",
                                     static_cast<unsigned long long>(d.va), m, lm.swizzle_mode,
                                     !sp ? "no pattern from xg_xs" : "no staging context or unsupported element");
                    }
                }
                // Rows at the console's mip offsets, pitches and array slice stride (exact for LINEAR levels).
                VkBufferImageCopy c{};
                c.bufferRowLength = lm.pitch_elements * block;
                c.bufferImageHeight = lm.pitch_bytes ? static_cast<uint32_t>(lm.slice_2d_bytes / lm.pitch_bytes) * block : 0;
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
                    regions.push_back(c);
                }
            }
            offset = l->size;
        }
        else
        {
            // No layout: linear rows per mip, packed one after another.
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
                regions.push_back(c);
                offset += bytes;
            }
        }
        logUpload(d, detiled.size(), regions.size());
        auto range = vk_.resolve(d.va, offset);
        if (!range)
        {
            return;
        }
        img.upload_bytes = offset;
        trackGuestWrites(img, !range->gpu_use_writes_pages);
        if (!regions.empty())
        {
            for (auto& c : regions)
            {
                c.bufferOffset += range->offset;
            }
            vkCmdCopyBufferToImage(cb, range->buffer, img.image, VK_IMAGE_LAYOUT_GENERAL,
                                   static_cast<uint32_t>(regions.size()), regions.data());
        }
        if (detiled.empty())
        {
            return;
        }
        std::optional<StagingBuffer> staging = detileReady() ? acquireStaging(staging_bytes) : std::nullopt;
        if (!staging)
        {
            undetiled_levels_.fetch_add(detiled.size(), std::memory_order_relaxed);
            return;
        }
        const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
        vk_.vkCmdBindShadersEXT(cb, 1, &stage, &detile_shader_);
        std::vector<VkBufferImageCopy> copies;
        for (DetileLevel& t : detiled)
        {
            t.params.src = range->address + t.src_offset;
            t.params.dst = staging->address + t.dst_offset;
            vkCmdPushConstants(cb, detile_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(DetileParams), &t.params);
            vkCmdDispatch(cb, t.groups[0], t.groups[1], t.groups[2]);
            t.copy.bufferOffset = t.dst_offset;
            copies.push_back(t.copy);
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
        vkCmdCopyBufferToImage(cb, staging->buffer, img.image, VK_IMAGE_LAYOUT_GENERAL,
                               static_cast<uint32_t>(copies.size()), copies.data());
        detiled_levels_.fetch_add(detiled.size(), std::memory_order_relaxed);
        after_submission->push_back([this, s = *staging] { releaseStaging(s); });
    }

    void VkImageCache::forget(uint64_t va, uint64_t size)
    {
        Retired r{};
        for (auto it = images_.lower_bound(va); it != images_.end() && it->first < va + size;)
        {
            r.images.push_back(std::move(it->second));
            it = images_.erase(it);
        }
        if (!r.images.empty())
        {
            r.marks = vk_.queueMarks();
            retired_.push_back(std::move(r));
        }
    }

    VkSampler VkImageCache::sampler(const std::array<uint32_t, 4>& key, const VkSamplerCreateInfo& info)
    {
        if (auto it = samplers_.find(key); it != samplers_.end())
        {
            return it->second;
        }
        VkSampler s = VK_NULL_HANDLE;
        if (vkCreateSampler(vk_.device(), &info, nullptr, &s) != VK_SUCCESS)
        {
            return VK_NULL_HANDLE;
        }
        samplers_.emplace(key, s);
        return s;
    }
} // namespace ame::xbox::d3d12
