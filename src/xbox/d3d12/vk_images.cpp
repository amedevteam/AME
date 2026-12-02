#include "xbox/d3d12/vk_images.hpp"

#include "common/log.hpp"
#include "common/mem_stats.hpp"
#include "xbox/d3d12/gpu_profile.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <tuple>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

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

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
        alignas(4) constexpr uint8_t kRgb9e5ConvertSpirv[] = {
#embed "rgb9e5_convert.spv"
        };
#pragma clang diagnostic pop

        // rgb9e5_convert.comp's push constants.
        struct Rgb9e5ConvertParams
        {
            uint64_t src;
            uint64_t dst;
            uint32_t src_row_bytes;
            uint32_t dst_row_bytes;
            uint32_t width;
            uint32_t rows;
            uint32_t to_rgb9e5;
        };
        static_assert(sizeof(Rgb9e5ConvertParams) == 40);
        constexpr uint32_t kRgb9e5ConvertGroup = 64; // rgb9e5_convert.comp local_size_x

        constexpr uint32_t kDetileGroup = 8;                        // detile.comp local_size_x/y
        constexpr VkDeviceSize kStagingPoolBytes = 64ull << 20;     // free staging kept for reuse
        constexpr VkDeviceSize kStagingGranule = 256ull << 10;      // 256 KiB staging allocation granule
        constexpr VkDeviceSize kBatchScratchTarget = 32ull << 20;   // bounded scratch buffer reused across waves
        constexpr double kPrepareBatchWaitBudgetMs = 20.0;          // total soft wait budget per prepareBatch()
        constexpr std::chrono::milliseconds kHardBackpressureWait{100}; // hard cap wait when in-flight > 2x cap
        constexpr VkDeviceSize kMaxSingleImageBytes = 2ull << 30;   // console texture ceiling (R1)
        constexpr VkDeviceSize kSlabSmallCutoff = 64ull << 10;      // segregate tiny static textures from streamed BCn
        constexpr uint64_t kResidencyUpdateFrames = 30;
        constexpr uint64_t kColdImageFrames = 60;

        uint64_t hostPhysicalRamBytes() noexcept
        {
#if defined(_WIN32)
            MEMORYSTATUSEX st{};
            st.dwLength = sizeof(st);
            if (GlobalMemoryStatusEx(&st))
            {
                return static_cast<uint64_t>(st.ullTotalPhys);
            }
            return 0;
#else
            const long pages = ::sysconf(_SC_PHYS_PAGES);
            const long page_size = ::sysconf(_SC_PAGESIZE);
            if (pages > 0 && page_size > 0)
            {
                return static_cast<uint64_t>(pages) * static_cast<uint64_t>(page_size);
            }
            return 0;
#endif
        }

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

        bool shouldOverflowSampled(const VkBackend& vk, VkDeviceSize extra)
        {
            const VkMemoryBudget b = vk.queryMemoryBudget(false);
            if (b.device_size == 0)
            {
                return false; // software renderer without a device-local heap
            }
            if (b.device_budget == 0)
            {
                return true; // explicit 0 budget cap
            }
            return b.device_usage + extra > b.device_budget;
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

    struct VkImageSlab
    {
        VkDeviceMemory memory{VK_NULL_HANDLE};
        VkDeviceSize size{0};
        uint32_t memory_type{0};
        bool device_local{false};
        bool small_bucket{false};
        float priority{memory_priority::kSampled};
        uint32_t live_count{0};
        std::vector<std::pair<VkDeviceSize, VkDeviceSize>> free_ranges{};
    };

    size_t VkImageCache::ExtImageFmtKeyHash::operator()(const ExtImageFmtKey& k) const noexcept
    {
        uint64_t h = static_cast<uint64_t>(k.format) * 0x9E3779B97F4A7C15ull;
        h ^= k.mod + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(k.handle_type) + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
        h ^= (static_cast<uint64_t>(k.usage) | (static_cast<uint64_t>(k.flags) << 32)) + 0x9E3779B97F4A7C15ull +
             (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }

    size_t VkImageCache::OptImageFmtKeyHash::operator()(const OptImageFmtKey& k) const noexcept
    {
        uint64_t h = (static_cast<uint64_t>(k.format) | (static_cast<uint64_t>(k.type) << 32)) * 0x9E3779B97F4A7C15ull;
        h ^= (static_cast<uint64_t>(k.usage) | (static_cast<uint64_t>(k.flags) << 32)) + 0x9E3779B97F4A7C15ull +
             (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }

    bool VkGuestImage::ViewKey::operator<(const ViewKey& o) const noexcept
    {
        auto tie = [](const ViewKey& k) {
            return std::tie(k.type, k.format, k.aspects, k.components.r, k.components.g, k.components.b, k.components.a,
                            k.mip, k.mips, k.layer, k.layers);
        };
        return tie(*this) < tie(o);
    }

    void ImageCacheMutex::lockContended()
    {
        if (!gpuProfileEnabled())
        {
            mutex_.lock();
            return;
        }
        const auto start = std::chrono::steady_clock::now();
        mutex_.lock();
        gpuProfileAddCpu(GpuProfileCpu::image_lock_wait, std::chrono::steady_clock::now() - start);
    }

    VkImageCache::VkImageCache(VkBackend& vk) : vk_(vk)
    {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(vk_.physicalDevice(), &props);
        max_sampler_anisotropy_ = std::max(1.0f, props.limits.maxSamplerAnisotropy);
        max_sampler_lod_bias_ = std::max(0.0f, props.limits.maxSamplerLodBias);
        const VkPhysicalDeviceMemoryProperties& mp = vk_.memoryProperties();
        for (uint32_t i = 0; i < mp.memoryTypeCount && i < 32u; ++i)
        {
            if ((mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0)
            {
                device_local_type_mask_ |= (uint32_t{1} << i);
            }
        }
        const char* zc_env = std::getenv("AME_ZERO_COPY_IMAGES");
        const bool zc_off = zc_env && (zc_env[0] == '0' || std::strcmp(zc_env, "off") == 0);
        zero_copy_enabled_ = !zc_off && vk_.isIntegratedGpu() && vk_.isRadv() && vk_.imageDrmFormatModifier();
        if (zero_copy_enabled_)
        {
            AME_LOG_INFO("d3d12_xs",
                         "zero-copy UMA images enabled (VK_EXT_image_drm_format_modifier: LINEAR, 64KB_S, 64KB_D)");
        }

        const char* cpu_detile_env = std::getenv("AME_CPU_DETILE");
        const bool cpu_detile_off =
            cpu_detile_env && (cpu_detile_env[0] == '0' || std::strcmp(cpu_detile_env, "off") == 0);
        cpu_detile_enabled_ = !cpu_detile_off;
        const char* hash_env = std::getenv("AME_UPLOAD_HASH");
        upload_hash_ = hash_env && hash_env[0] == '1';

        if (hostPhysicalRamBytes() >= (32ull << 30))
        {
            cpu_staging_pool_cap_ = 512ull << 20;
            cpu_staging_in_flight_cap_ = 1024ull << 20;
        }
        else
        {
            cpu_staging_pool_cap_ = 256ull << 20;
            cpu_staging_in_flight_cap_ = 512ull << 20;
        }

        // Integrated UMA GPUs (e.g. RADV with 32 GiB shared memory) benefit from large slabs to minimize both
        // amdgpu_bo_create kernel compaction stalls and RADV global_bo_list sorting overhead on every submit.
        // Discrete GPUs use smaller slabs to avoid pinning scarce dedicated VRAM.
        if (vk_.isIntegratedGpu())
        {
            slab_max_image_bytes_ = 16ull << 20;
            slab_min_bytes_ = 8ull << 20;
            slab_mid_bytes_ = 32ull << 20;
            slab_max_bytes_ = 64ull << 20;
        }
        else
        {
            slab_max_image_bytes_ = 4ull << 20;
            slab_min_bytes_ = 4ull << 20;
            slab_mid_bytes_ = 8ull << 20;
            slab_max_bytes_ = 16ull << 20;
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
        for (auto& img : overwritten_retired_)
        {
            destroy(*img);
        }
        for (auto& slab : slabs_)
        {
            if (slab && slab->memory != VK_NULL_HANDLE)
            {
                vkFreeMemory(vk_.device(), slab->memory, nullptr);
                mem_stats::sub(mem_stats::Category::vk_images, static_cast<int64_t>(slab->size));
                slab->memory = VK_NULL_HANDLE;
            }
        }
        slabs_.clear();
        for (auto& [key, s] : samplers_)
        {
            vkDestroySampler(vk_.device(), s, nullptr);
        }
        for (const StagingBuffer& s : staging_free_)
        {
            destroyStaging(s);
        }
        for (const CpuStagingBuffer& s : cpu_staging_free_)
        {
            destroyCpuStaging(s);
        }
        if (detile_shader_ != VK_NULL_HANDLE)
        {
            vk_.destroyShader(detile_shader_);
        }
        if (detile_layout_ != VK_NULL_HANDLE)
        {
            vkDestroyPipelineLayout(vk_.device(), detile_layout_, nullptr);
        }
        if (rgb9e5_shader_ != VK_NULL_HANDLE)
        {
            vk_.destroyShader(rgb9e5_shader_);
        }
        if (rgb9e5_layout_ != VK_NULL_HANDLE)
        {
            vkDestroyPipelineLayout(vk_.device(), rgb9e5_layout_, nullptr);
        }
    }

    bool VkImageCache::rgb9e5ConvertReady()
    {
        if (rgb9e5_tried_)
        {
            return rgb9e5_shader_ != VK_NULL_HANDLE;
        }
        rgb9e5_tried_ = true;
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Rgb9e5ConvertParams)};
        VkPipelineLayoutCreateInfo li{};
        li.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        li.pushConstantRangeCount = 1;
        li.pPushConstantRanges = &range;
        if (vkCreatePipelineLayout(vk_.device(), &li, nullptr, &rgb9e5_layout_) != VK_SUCCESS)
        {
            rgb9e5_layout_ = VK_NULL_HANDLE;
            AME_LOG_WARN("d3d12_xs", "RGB9E5 conversion unavailable (pipeline layout)");
            return false;
        }
        VkShaderCreateInfoEXT si{};
        si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
        si.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
        si.codeSize = sizeof(kRgb9e5ConvertSpirv);
        si.pCode = kRgb9e5ConvertSpirv;
        si.pName = "main";
        si.pushConstantRangeCount = 1;
        si.pPushConstantRanges = &range;
        if (VkResult r = vk_.createShader(si, 0, &rgb9e5_shader_); r != VK_SUCCESS)
        {
            rgb9e5_shader_ = VK_NULL_HANDLE;
            AME_LOG_WARN("d3d12_xs", "RGB9E5 conversion unavailable (shader object: %d)", r);
            return false;
        }
        return true;
    }

    bool VkImageCache::convertRgb9e5(VkCommandBuffer cb, VkGuestImage& img, const VkImageSubresourceLayers& sub,
                                     VkOffset3D offset, VkExtent3D extent, bool to_rgb9e5,
                                     std::vector<std::function<void()>>& after_submission, VkDeviceAddress dst,
                                     uint32_t dst_row_bytes)
    {
        const uint64_t row_bytes = uint64_t(extent.width) * 4u;
        const uint64_t rows = uint64_t(extent.height) * extent.depth * sub.layerCount;
        if (row_bytes == 0 || rows == 0 || img.desc.texel_bytes != 4u || img.desc.block_compressed ||
            !rgb9e5ConvertReady())
        {
            return false;
        }
        const std::optional<StagingBuffer> staging = acquireStaging(row_bytes * rows);
        if (!staging)
        {
            return false;
        }
        after_submission.push_back([this, s = *staging] { releaseStaging(s); });
        auto barrier = [cb](VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
                            VkAccessFlags2 dst_access) {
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
        };
        constexpr VkAccessFlags2 kAll = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        barrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, kAll, VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkBufferImageCopy c{};
        c.imageSubresource = sub;
        c.imageOffset = offset;
        c.imageExtent = extent;
        vkCmdCopyImageToBuffer(cb, img.image, VK_IMAGE_LAYOUT_GENERAL, staging->buffer, 1, &c);
        barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
        vk_.vkCmdBindShadersEXT(cb, 1, &stage, &rgb9e5_shader_);
        constexpr uint64_t kMaxRows = 65535; // the minimum maxComputeWorkGroupCount[1]
        for (uint64_t row = 0; row < rows; row += kMaxRows)
        {
            Rgb9e5ConvertParams pc{};
            pc.src = staging->address + row * row_bytes;
            pc.src_row_bytes = static_cast<uint32_t>(row_bytes);
            pc.dst = dst != 0 ? dst + row * dst_row_bytes : pc.src;
            pc.dst_row_bytes = dst != 0 ? dst_row_bytes : pc.src_row_bytes;
            pc.width = extent.width;
            pc.rows = static_cast<uint32_t>(std::min(kMaxRows, rows - row));
            pc.to_rgb9e5 = to_rgb9e5 ? 1u : 0u;
            vkCmdPushConstants(cb, rgb9e5_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, (extent.width + kRgb9e5ConvertGroup - 1) / kRgb9e5ConvertGroup, pc.rows, 1);
        }
        if (dst == 0)
        {
            barrier(VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            vkCmdCopyBufferToImage(cb, staging->buffer, img.image, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
        }
        barrier(VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, kAll, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, kAll);
        return true;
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
                    VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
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

    std::optional<VkImageCache::CpuStagingBuffer> VkImageCache::acquireCpuStaging(VkDeviceSize size,
                                                                                  std::chrono::milliseconds max_wait,
                                                                                  double* wait_ms_out,
                                                                                  double* alloc_ms_out)
    {
        const VkDeviceSize want_size =
            size <= kBatchScratchTarget ? kBatchScratchTarget : alignUp(size, kStagingGranule);
        {
            std::unique_lock lock(cpu_staging_mutex_);
            if (cpu_staging_in_flight_ > 0 && !vk_.deviceLost())
            {
                const bool need_soft_wait =
                    max_wait.count() > 0 && cpu_staging_in_flight_ + want_size > cpu_staging_in_flight_cap_;
                const bool need_hard_wait = cpu_staging_in_flight_ + want_size > 2 * cpu_staging_in_flight_cap_;
                if (need_soft_wait || need_hard_wait)
                {
                    const auto t_wait_start = std::chrono::steady_clock::now();
                    if (need_soft_wait)
                    {
                        const auto soft_deadline = t_wait_start + max_wait;
                        while (cpu_staging_in_flight_ > 0 &&
                               cpu_staging_in_flight_ + want_size > cpu_staging_in_flight_cap_ && !vk_.deviceLost())
                        {
                            if (cpu_staging_cv_.wait_until(lock, soft_deadline) == std::cv_status::timeout)
                            {
                                break;
                            }
                        }
                    }
                    if (cpu_staging_in_flight_ > 0 &&
                        cpu_staging_in_flight_ + want_size > 2 * cpu_staging_in_flight_cap_ && !vk_.deviceLost())
                    {
                        const auto hard_deadline = t_wait_start + std::max(max_wait, kHardBackpressureWait);
                        while (cpu_staging_in_flight_ > 0 &&
                               cpu_staging_in_flight_ + want_size > 2 * cpu_staging_in_flight_cap_ &&
                               !vk_.deviceLost())
                        {
                            if (cpu_staging_cv_.wait_until(lock, hard_deadline) == std::cv_status::timeout)
                            {
                                break;
                            }
                        }
                    }
                    if (wait_ms_out)
                    {
                        *wait_ms_out +=
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_wait_start)
                                .count();
                    }
                }
            }

            auto best = cpu_staging_free_.end();
            for (auto it = cpu_staging_free_.begin(); it != cpu_staging_free_.end(); ++it)
            {
                if (it->size >= want_size && (best == cpu_staging_free_.end() || it->size < best->size))
                {
                    best = it;
                }
            }
            if (best != cpu_staging_free_.end())
            {
                const CpuStagingBuffer s = *best;
                cpu_staging_free_.erase(best);
                cpu_staging_free_bytes_ -= s.size;
                cpu_staging_in_flight_ += s.size;
                return s;
            }
        }

        const auto t_alloc_start = alloc_ms_out ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto finish_alloc_timing = [&] {
            if (alloc_ms_out)
            {
                *alloc_ms_out +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_alloc_start).count();
            }
        };

        CpuStagingBuffer s{};
        s.size = want_size;

        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = s.size;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkDevice dev = vk_.device();
        if (vkCreateBuffer(dev, &bci, nullptr, &s.buffer) != VK_SUCCESS)
        {
            finish_alloc_timing();
            return std::nullopt;
        }

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, s.buffer, &req);

        VkMemoryAllocRequest alloc_req{};
        alloc_req.requirements = req;
        alloc_req.required_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        alloc_req.preferred_flags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        alloc_req.avoid_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        alloc_req.priority = memory_priority::kStaging;

        const VkMemoryAllocation alloc = vk_.allocateMemory(alloc_req);
        s.memory = alloc.memory;

        void* mapped = nullptr;
        if (s.memory == VK_NULL_HANDLE || vkBindBufferMemory(dev, s.buffer, s.memory, 0) != VK_SUCCESS ||
            vkMapMemory(dev, s.memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
        {
            destroyCpuStaging(s);
            finish_alloc_timing();
            return std::nullopt;
        }
        finish_alloc_timing();

        s.mapped = static_cast<uint8_t*>(mapped);
        mem_stats::add(mem_stats::Category::vk_images, static_cast<int64_t>(s.size));

        {
            std::lock_guard lock(cpu_staging_mutex_);
            cpu_staging_in_flight_ += s.size;
        }
        return s;
    }

    void VkImageCache::releaseCpuStaging(const CpuStagingBuffer& s)
    {
        bool keep = false;
        {
            std::lock_guard lock(cpu_staging_mutex_);
            cpu_staging_in_flight_ = cpu_staging_in_flight_ >= s.size ? cpu_staging_in_flight_ - s.size : 0;
            if (cpu_staging_free_bytes_ + s.size <= cpu_staging_pool_cap_)
            {
                cpu_staging_free_.push_back(s);
                cpu_staging_free_bytes_ += s.size;
                keep = true;
            }
        }
        cpu_staging_cv_.notify_all();
        if (!keep)
        {
            destroyCpuStaging(s);
        }
    }

    void VkImageCache::destroyCpuStaging(const CpuStagingBuffer& s) noexcept
    {
        VkDevice dev = vk_.device();
        if (s.buffer != VK_NULL_HANDLE)
        {
            vkDestroyBuffer(dev, s.buffer, nullptr);
        }
        if (s.memory != VK_NULL_HANDLE)
        {
            if (s.mapped)
            {
                vkUnmapMemory(dev, s.memory);
            }
            vkFreeMemory(dev, s.memory, nullptr);
            mem_stats::sub(mem_stats::Category::vk_images, static_cast<int64_t>(s.size));
        }
    }

    const std::vector<VkDrmFormatModifierPropertiesEXT>& VkImageCache::drmModPropsLocked(VkFormat format)
    {
        if (auto it = drm_mod_cache_.find(format); it != drm_mod_cache_.end())
        {
            return it->second;
        }
        std::vector<VkDrmFormatModifierPropertiesEXT> props;
        VkDrmFormatModifierPropertiesListEXT mod_list{};
        mod_list.sType = VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT;
        VkFormatProperties2 fp2{};
        fp2.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
        fp2.pNext = &mod_list;
        vkGetPhysicalDeviceFormatProperties2(vk_.physicalDevice(), format, &fp2);
        if (mod_list.drmFormatModifierCount > 0)
        {
            props.resize(mod_list.drmFormatModifierCount);
            mod_list.pDrmFormatModifierProperties = props.data();
            vkGetPhysicalDeviceFormatProperties2(vk_.physicalDevice(), format, &fp2);
        }
        return drm_mod_cache_.emplace(format, std::move(props)).first->second;
    }

    bool rgb9e5Trace() noexcept
    {
        static const bool enabled = [] {
            const char* v = std::getenv("AME_RGB9E5_TRACE");
            return v != nullptr && v[0] == '1';
        }();
        return enabled;
    }

    namespace
    {
        // AME_RGB9E5_TRACE: an acquire of an image, once per image, requested format, role and outcome.
        void traceRgb9e5Once(const VkGuestImage& img, VkFormat requested, ImageRole role, const char* what)
        {
            static std::mutex m;
            static std::set<std::tuple<const VkGuestImage*, int, int, const char*>> seen;
            {
                std::lock_guard lock(m);
                if (!seen.emplace(&img, static_cast<int>(requested), static_cast<int>(role), what).second)
                {
                    return;
                }
            }
            AME_LOG_INFO("d3d12_xs", "rgb9e5: %s 0x%llX %ux%u image format %d%s%s, requested %d role %d", what,
                         static_cast<unsigned long long>(img.desc.va), img.desc.width, img.desc.height,
                         static_cast<int>(img.desc.format), img.rgb9e5_as_b10g11r11 ? " substitute" : "",
                         img.gpu_written ? " gpu-written" : "", static_cast<int>(requested), static_cast<int>(role));
        }
    } // namespace

    bool VkImageCache::substituteRgb9e5Locked()
    {
        // RGB9E5 (DXGI R9G9B9E5_SHAREDEXP) is neither a storage image nor a colour attachment format on NVIDIA
        // (driver 610; RADV has both), yet the title writes it: its upscaler output (1920x1080 at 0x5DEB20000,
        // written by the FidelityFX kernels or our passthrough blit) feeds exposure, tone mapping and the
        // composite. Every write was lost and the whole frame stayed black on NVIDIA only. Images the title writes
        // as RGB9E5 are therefore created and viewed as B10G11R11_UFLOAT, which has both features there, the same
        // 4-byte texel and a similar unsigned float range (VkGuestImage::rgb9e5_as_b10g11r11). Only those: the title also writes
        // packed RGB9E5 through R32_UINT UAVs (its sky tables) and samples that memory as RGB9E5, so a substitute
        // view there would decode real RGB9E5 bits as B10G11R11. NVIDIA samples RGB9E5 natively.
        static const bool force = [] {
            // AME_FORCE_RGB9E5_SUBSTITUTE=1 substitutes on every device, to compare the substitute on RADV.
            const char* v = std::getenv("AME_FORCE_RGB9E5_SUBSTITUTE");
            return v != nullptr && v[0] == '1';
        }();
        const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
        return force ||
               (formatPropsLocked(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32).optimalTilingFeatures & need) != need;
    }

    const VkFormatProperties& VkImageCache::formatPropsLocked(VkFormat format)
    {
        if (auto it = format_props_cache_.find(format); it != format_props_cache_.end())
        {
            return it->second;
        }
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(vk_.physicalDevice(), format, &fp);
        return format_props_cache_.emplace(format, fp).first->second;
    }

    bool VkImageCache::slabAllocLocked(const VkMemoryRequirements& req, float prio, bool want_host_overflow,
                                       VkGuestImage& img)
    {
        const VkDeviceSize align = std::max<VkDeviceSize>(req.alignment, 256u);
        const bool has_local_type = (req.memoryTypeBits & device_local_type_mask_) != 0;
        const bool has_host_type = (req.memoryTypeBits & ~device_local_type_mask_) != 0;
        const bool want_device_local = has_local_type && !(want_host_overflow && has_host_type);

        auto try_carve = [&](VkImageSlab& slab) -> bool {
            for (auto it = slab.free_ranges.begin(); it != slab.free_ranges.end(); ++it)
            {
                const VkDeviceSize start = it->first;
                const VkDeviceSize end = it->second;
                const VkDeviceSize aligned = alignUp(start, align);
                if (aligned > end || req.size > end - aligned)
                {
                    continue;
                }
                const VkDeviceSize alloc_end = aligned + req.size;
                if (aligned > start && alloc_end < end)
                {
                    it->second = aligned;
                    slab.free_ranges.emplace(std::next(it), alloc_end, end);
                }
                else if (aligned > start)
                {
                    it->second = aligned;
                }
                else if (alloc_end < end)
                {
                    it->first = alloc_end;
                }
                else
                {
                    slab.free_ranges.erase(it);
                }
                ++slab.live_count;
                if (slab.device_local && prio > slab.priority)
                {
                    slab.priority = prio;
                    vk_.setMemoryPriority(slab.memory, prio);
                }
                img.slab = &slab;
                img.memory = slab.memory;
                img.memory_offset = aligned;
                img.memory_bytes = req.size;
                img.device_local = slab.device_local;
                return true;
            }
            return false;
        };

        const bool small_bucket = req.size <= kSlabSmallCutoff;
        size_t local_slabs = 0;
        size_t host_slabs = 0;
        for (const auto& slab : slabs_)
        {
            if (slab->small_bucket != small_bucket || (req.memoryTypeBits & (uint32_t{1} << slab->memory_type)) == 0)
            {
                continue;
            }
            if (slab->device_local)
            {
                ++local_slabs;
                if (want_device_local && try_carve(*slab))
                {
                    return true;
                }
            }
            else
            {
                ++host_slabs;
                if (!want_device_local && try_carve(*slab))
                {
                    return true;
                }
            }
        }

        const size_t bucket_slabs = want_device_local ? local_slabs : host_slabs;
        VkDeviceSize target_size = slab_max_bytes_;
        if (bucket_slabs == 0)
        {
            target_size = slab_min_bytes_;
        }
        else if (bucket_slabs == 1)
        {
            target_size = slab_mid_bytes_;
        }

        // If a new device-local slab of `target_size` would spill to host memory under the current VRAM budget,
        // reuse any existing host slab first instead of creating redundant host slabs.
        if (want_device_local && has_host_type && prio < memory_priority::kStorage &&
            shouldOverflowSampled(vk_, target_size))
        {
            for (const auto& slab : slabs_)
            {
                if (slab->small_bucket == small_bucket && !slab->device_local &&
                    (req.memoryTypeBits & (uint32_t{1} << slab->memory_type)) != 0 && try_carve(*slab))
                {
                    return true;
                }
            }
        }
        std::array<VkDeviceSize, 2> try_sizes{target_size, slab_min_bytes_};
        const size_t n_sizes = target_size > slab_min_bytes_ ? 2u : 1u;
        for (size_t i = 0; i < n_sizes; ++i)
        {
            const VkDeviceSize slab_size = std::max(try_sizes[i], alignUp(req.size, slab_min_bytes_));
            VkMemoryAllocRequest slab_req{};
            slab_req.requirements.size = slab_size;
            slab_req.requirements.alignment = std::max<VkDeviceSize>(req.alignment, 65536u);
            slab_req.requirements.memoryTypeBits = req.memoryTypeBits;
            slab_req.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            slab_req.priority = prio;
            slab_req.allow_host_overflow = true;
            const VkMemoryAllocation alloc = vk_.allocateMemory(slab_req);
            if (alloc.memory == VK_NULL_HANDLE)
            {
                continue;
            }
            auto slab = std::make_unique<VkImageSlab>();
            slab->memory = alloc.memory;
            slab->size = slab_size;
            slab->memory_type = alloc.memory_type;
            slab->device_local = alloc.device_local;
            slab->small_bucket = small_bucket;
            slab->priority = alloc.device_local ? prio : std::min(prio, memory_priority::kStaging);
            slab->free_ranges.emplace_back(0, slab_size);
            mem_stats::add(mem_stats::Category::vk_images, static_cast<int64_t>(slab_size));
            VkImageSlab* raw = slab.get();
            slabs_.push_back(std::move(slab));
            if (try_carve(*raw))
            {
                return true;
            }
            // Should be unreachable since slab_size >= req.size and offset 0 is always aligned.
            vkFreeMemory(vk_.device(), raw->memory, nullptr);
            mem_stats::sub(mem_stats::Category::vk_images, static_cast<int64_t>(raw->size));
            raw->memory = VK_NULL_HANDLE;
            slabs_.pop_back();
            return false;
        }
        return false;
    }

    void VkImageCache::slabFreeLocked(VkImageSlab* slab, VkDeviceSize offset, VkDeviceSize size) noexcept
    {
        if (!slab)
        {
            return;
        }
        const VkDeviceSize end = offset + size;
        auto it = std::lower_bound(slab->free_ranges.begin(), slab->free_ranges.end(), offset,
                                   [](const auto& r, VkDeviceSize off) { return r.first < off; });
        const bool merge_prev = it != slab->free_ranges.begin() && std::prev(it)->second == offset;
        const bool merge_next = it != slab->free_ranges.end() && end == it->first;
        if (merge_prev && merge_next)
        {
            std::prev(it)->second = it->second;
            slab->free_ranges.erase(it);
        }
        else if (merge_prev)
        {
            std::prev(it)->second = end;
        }
        else if (merge_next)
        {
            it->first = offset;
        }
        else
        {
            slab->free_ranges.emplace(it, offset, end);
        }
        if (slab->live_count > 0)
        {
            --slab->live_count;
        }
        if (slab->live_count == 0)
        {
            if (slab->memory != VK_NULL_HANDLE)
            {
                vkFreeMemory(vk_.device(), slab->memory, nullptr);
                mem_stats::sub(mem_stats::Category::vk_images, static_cast<int64_t>(slab->size));
                slab->memory = VK_NULL_HANDLE;
            }
            std::erase_if(slabs_, [slab](const std::unique_ptr<VkImageSlab>& s) { return s.get() == slab; });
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
        if (img.slab != nullptr)
        {
            slabFreeLocked(img.slab, img.memory_offset, img.memory_bytes);
            img.slab = nullptr;
            img.memory_offset = 0;
            img.memory_bytes = 0;
        }
        else if (img.memory != VK_NULL_HANDLE)
        {
            vkFreeMemory(d, img.memory, nullptr);
            if (img.memory_bytes != 0)
            {
                mem_stats::sub(mem_stats::Category::vk_images, static_cast<int64_t>(img.memory_bytes));
            }
        }
        img.image = VK_NULL_HANDLE;
        img.memory = VK_NULL_HANDLE;
        img.zero_copy = false;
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
        img.partial_watch_ranges.clear();
    }

    void VkImageCache::detachImageLocked(VkGuestImage& img) noexcept
    {
        unwatchLocked(img);
        dirty_images_.erase(&img);
        large_images_.erase(&img);
        overwritten_images_.erase(&img);
    }

    void VkImageCache::noteImageSpanLocked(VkGuestImage& img, uint64_t span)
    {
        img.guest_span = std::max(img.guest_span, span);
        if (img.guest_span > kLargeImageSpan)
        {
            large_images_.insert(&img);
        }
        else
        {
            max_small_guest_span_ = std::max(max_small_guest_span_, img.guest_span);
        }
    }

    void VkImageCache::noteRetiredImageRangeLocked(uint64_t gen, uint64_t va, uint64_t span)
    {
        if (retired_image_ranges_.size() >= kRetiredImageRangeHistory)
        {
            retired_image_ranges_.pop_front();
        }
        retired_image_ranges_.push_back({gen, va, std::max<uint64_t>(span, 1u)});
    }

    void VkImageCache::retireImagePtrLocked(VkGuestImage* target,
                                            std::vector<std::unique_ptr<VkGuestImage>>& retired_imgs,
                                            std::vector<std::pair<uint64_t, uint64_t>>& retired_vas)
    {
        auto [lo, hi] = images_.equal_range(target->desc.va);
        for (auto it = lo; it != hi; ++it)
        {
            if (it->second.get() == target)
            {
                const uint64_t span = std::max<uint64_t>({target->upload_bytes, target->guest_span, 1u});
                retired_vas.emplace_back(target->desc.va, span);
                detachImageLocked(*it->second);
                retired_imgs.push_back(std::move(it->second));
                images_.erase(it);
                return;
            }
        }
    }

    bool VkImageCache::retiredImageRangesSince(uint64_t last_gen, uint64_t& cur_gen,
                                               std::vector<std::pair<uint64_t, uint64_t>>& out) const
    {
        cur_gen = replace_generation_.load(std::memory_order_acquire);
        if (cur_gen == last_gen)
        {
            return true;
        }
        if (retired_image_ranges_.empty() || retired_image_ranges_.front().gen > last_gen + 1u)
        {
            return false;
        }
        for (const RetiredImageRange& r : retired_image_ranges_)
        {
            if (r.gen > last_gen)
            {
                out.emplace_back(r.va, r.span);
            }
        }
        return true;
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
        // Render targets are GPU-written (no CPU upload benefit, need device-local VRAM / DCC, and must not bind
        // external modifiers directly). Also skip when address reporting is active so every image gets tracked.
        if (!zero_copy_enabled_ || effective_role == ImageRole::target || vk_.recordsImageAddresses() ||
            sanitized.type != VK_IMAGE_TYPE_2D || sanitized.samples != VK_SAMPLE_COUNT_1_BIT ||
            isDepth(sanitized.format) || sanitized.block_compressed)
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
            // Verify single-mip layout agreement via vkGetImageSubresourceLayout (multi-mip DRM modifier layouts are
            // not verified per mip here).
            if (sanitized.mips != 1u || l->mip_levels[0].offset != 0u || l->mip_levels[0].pitch_bytes == 0u)
            {
                return nullptr;
            }
            mod = (m0_sw == 9u) ? kDrmModAmd64kS : kDrmModAmd64kD;
        }
        else
        {
            return nullptr;
        }

        // Verify the physical device advertises this DRM modifier as single-plane with the required tiling features
        // (cached per format to avoid repeating vkGetPhysicalDeviceFormatProperties2 before touching XMem).
        VkFormatFeatureFlags required_feats = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if (effective_role == ImageRole::storage)
        {
            required_feats |= VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
        }
        VkFormatFeatureFlags mod_feats = 0;
        bool mod_ok = false;
        for (const auto& mp : drmModPropsLocked(sanitized.format))
        {
            if (mp.drmFormatModifier == mod && mp.drmFormatModifierPlaneCount == 1u &&
                (mp.drmFormatModifierTilingFeatures & required_feats) == required_feats)
            {
                mod_feats = mp.drmFormatModifierTilingFeatures;
                mod_ok = true;
                break;
            }
        }
        if (!mod_ok)
        {
            return nullptr;
        }

        VkExternalMemoryHandleTypeFlagBits handle_type{};
        VkDeviceSize granule = 0;
        // Restrict zero-copy images to dma-buf (udmabuf pins the physical pages independently of guest VMA unmaps;
        // amdgpu userptr BOs invalidate GPUVM PTEs on munmap/mprotect and stall inside amdgpu_mn_invalidate_node).
        if (!vk_.chooseImageImportHandle(sanitized.va, l->size, handle_type, granule) || granule == 0 ||
            handle_type != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
        {
            return nullptr;
        }
        const uint64_t base_va = alignDown(sanitized.va, granule);
        const uint64_t base_offset = sanitized.va - base_va;
        if (!explicit_linear && base_offset != 0)
        {
            return nullptr;
        }
        const uint64_t guest_span_from_base = base_offset + l->size;
        // Skip tiny linear textures whose page-rounded external BO would amplify GTT footprint and ioctl count
        // (e.g. 256 B - 16 KiB linear buffers backed by 64 KiB udmabuf BOs); those pack cleanly into optimal slabs.
        if (explicit_linear && (l->size < granule || alignUp(guest_span_from_base, granule) > l->size * 2u))
        {
            return nullptr;
        }
        const uint64_t plane_offset = base_offset + l->mip_levels[0].offset;
        if (explicit_linear && (plane_offset % 256u) != 0)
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
            const ExtImageFmtKey key{sanitized.format, mod, handle_type, usage, flags};
            auto it = ext_img_fmt_cache_.find(key);
            if (it == ext_img_fmt_cache_.end())
            {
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
                std::optional<VkImageFormatProperties> val;
                if (vkGetPhysicalDeviceImageFormatProperties2(vk_.physicalDevice(), &ifi, &ifp2) == VK_SUCCESS &&
                    (efp.externalMemoryProperties.externalMemoryFeatures &
                     VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) != 0)
                {
                    val = ifp2.imageFormatProperties;
                }
                it = ext_img_fmt_cache_.emplace(key, val).first;
            }
            if (!it->second)
            {
                return false;
            }
            out_ifp = *it->second;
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
        if ((usage & VK_IMAGE_USAGE_STORAGE_BIT) == 0 && (mod_feats & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0)
        {
            VkImageFormatProperties ifp{};
            if (probe_ext(usage | VK_IMAGE_USAGE_STORAGE_BIT, flags, ifp))
            {
                usage |= VK_IMAGE_USAGE_STORAGE_BIT;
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
        img->mutable_format = (flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0;
        img->usage = usage;
        img->zero_copy_mod = mod;
        img->zero_copy_view_formats = std::move(view_formats);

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
        // For tiled DRM modifiers (64KB_S / 64KB_D), drivers may report arrayPitch == 0; array size is verified via
        // total req.size == l->size instead.
        bool array_pitch_ok = true;
        if (sanitized.layers > 1u && (explicit_linear || plane_lay.arrayPitch != 0))
        {
            array_pitch_ok = (plane_lay.arrayPitch == l->array_slice_bytes);
        }

        bool size_and_offset_ok = false;
        if (explicit_linear)
        {
            size_and_offset_ok = (req.size <= guest_span_from_base && plane_lay.offset == plane_offset);
        }
        else
        {
            size_and_offset_ok = (req.size == l->size && plane_lay.offset == 0);
        }

        const bool layout_matches = req.size > 0 && (req.alignment == 0 || (base_va % req.alignment) == 0) &&
                                    plane_lay.rowPitch == l->mip_levels[0].pitch_bytes && array_pitch_ok &&
                                    size_and_offset_ok;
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
        // An RGB9E5 image the title writes holds B10G11R11 bits where the device cannot write RGB9E5. The resource
        // flags decide where known: bindless descriptors acquire storage images with the sampled role.
        const bool rgb9e5_write = want.format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 &&
                                  (want.writable || role != ImageRole::sampled) &&
                                  !rgb9e5_native_vas_.contains(want.va) && substituteRgb9e5Locked();
        if (rgb9e5_write)
        {
            sanitized.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        }
        const uint32_t extent_d = sanitized.type == VK_IMAGE_TYPE_3D ? sanitized.depth : 1u;
        const uint32_t max_mips =
            32u - static_cast<uint32_t>(std::countl_zero(std::max({sanitized.width, sanitized.height, extent_d, 1u})));
        sanitized.mips = sanitized.samples != VK_SAMPLE_COUNT_1_BIT ? 1u : std::min(sanitized.mips, max_mips);
        const uint64_t cur_frame = frame_.load(std::memory_order_relaxed);
        const ImageRole effective_role = isDepth(sanitized.format) ? ImageRole::target : role;
        auto touch = [&](VkGuestImage& img) {
            img.last_used_frame = cur_frame;
            auto raise_priority = [&](float prio) {
                img.memory_priority = prio;
                if (img.slab != nullptr)
                {
                    if (prio > img.slab->priority)
                    {
                        img.slab->priority = prio;
                        vk_.setMemoryPriority(img.slab->memory, prio);
                    }
                }
                else
                {
                    vk_.setMemoryPriority(img.memory, prio);
                }
            };
            if (static_cast<uint8_t>(effective_role) > static_cast<uint8_t>(img.role))
            {
                img.role = effective_role;
                const float prio = priorityFor(img.role);
                if (img.device_local && prio > img.memory_priority)
                {
                    raise_priority(prio);
                }
            }
            else if (img.device_local && img.role == ImageRole::sampled && img.memory_priority < memory_priority::kSampled)
            {
                raise_priority(memory_priority::kSampled);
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
            // The bits of an existing image keep their encoding. An RGB9E5 write needs the B10G11R11 image, so a
            // native RGB9E5 image (the title sampled the memory first, e.g. the upscaler output) is replaced: it has
            // no storage or attachment use on such a device. A substitute is replaced by a native image once the
            // title accesses its bits in another format (rgb9e5_native_vas_). Any other image (e.g. one written as
            // R32_UINT) keeps its bits and stays native.
            const bool rgb9e5_ok = img.rgb9e5_as_b10g11r11
                                       ? !rgb9e5_native_vas_.contains(want.va)
                                       : !(rgb9e5_write && d.format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32);
            const bool role_ok =
                !img.zero_copy ||
                ((effective_role != ImageRole::target ||
                  (img.usage & (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)) != 0) &&
                 (effective_role != ImageRole::storage || (img.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0));
            if (rgb9e5Trace() && same_class &&
                (img.rgb9e5_as_b10g11r11 || want.format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32))
            {
                traceRgb9e5Once(img, want.format, role, rgb9e5_ok ? "acquire reuse" : "acquire replace (encoding)");
            }
            if (same_class && role_ok && rgb9e5_ok && d.mips >= sanitized.mips && d.layers >= sanitized.layers &&
                d.depth >= sanitized.depth && d.samples == sanitized.samples)
            {
                touch(img);
                return &img;
            }
            // Depth buffers read through a colour SRV keep the depth shadow image (views read the depth aspect).
            // Never return a depth image when the caller wants a colour render target or storage UAV, or when
            // dimensions/samples/mips/layers differ — those must replace the depth image cleanly.
            if (!same_class && isDepth(d.format) && effective_role == ImageRole::sampled &&
                d.samples == sanitized.samples && d.mips >= sanitized.mips && d.layers >= sanitized.layers &&
                d.depth >= sanitized.depth)
            {
                touch(img);
                return &img;
            }
            if (same_class || isDepth(d.format) || effective_role == ImageRole::target)
            {
                // Replace a too-small image, an incompatible zero-copy image, or a depth/colour target alias at the
                // same VA and extent.
                const uint64_t old_span = std::max<uint64_t>({img.upload_bytes, img.guest_span, 1u});
                const uint64_t old_va = img.desc.va;
                Retired r{};
                r.marks = vk_.queueMarks();
                detachImageLocked(*it->second);
                r.images.push_back(std::move(it->second));
                images_.erase(it);
                generation_.fetch_add(1, std::memory_order_relaxed);
                const uint64_t new_gen = replace_generation_.fetch_add(1, std::memory_order_release) + 1u;
                noteRetiredImageRangeLocked(new_gen, old_va, old_span);
                retired_.push_back(std::move(r));
                break;
            }
        }
        if (sanitized.layout && sanitized.layout->size != 0)
        {
            noteOverwrittenLocked(sanitized.va, sanitized.layout->size);
        }
        reapLocked();

        // A zero-copy substitute would leave B10G11R11 bits in guest memory, where everything else expects RGB9E5.
        if (auto zc = rgb9e5_write ? nullptr : tryCreateZeroCopy(sanitized, effective_role, cur_frame))
        {
            noteImageSpanLocked(*zc, zc->guest_span);
            auto* out = zc.get();
            images_.emplace(want.va, std::move(zc));
            generation_.fetch_add(1, std::memory_order_relaxed);
            return out;
        }

        auto img = std::make_unique<VkGuestImage>();
        img->desc = sanitized;
        img->rgb9e5_as_b10g11r11 = rgb9e5_write;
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
            const OptImageFmtKey key{ci.format, ci.imageType, usage, flags};
            auto it = opt_img_fmt_cache_.find(key);
            if (it == opt_img_fmt_cache_.end())
            {
                VkImageFormatProperties fresh{};
                std::optional<VkImageFormatProperties> val;
                if (vkGetPhysicalDeviceImageFormatProperties(vk_.physicalDevice(), ci.format, ci.imageType, ci.tiling,
                                                             usage, flags, &fresh) == VK_SUCCESS)
                {
                    val = fresh;
                }
                it = opt_img_fmt_cache_.emplace(key, val).first;
            }
            if (!it->second)
            {
                return false;
            }
            out_ifp = *it->second;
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
        img->mutable_format = (ci.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0;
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
        const float prio = priorityFor(effective_role);
        const bool can_slab = effective_role != ImageRole::target && !ded_req.requiresDedicatedAllocation &&
                              !vk_.recordsImageAddresses() && req.size <= slab_max_image_bytes_ &&
                              req.alignment <= slab_min_bytes_;
        bool slabbed = false;
        if (can_slab)
        {
            const bool want_overflow = effective_role == ImageRole::sampled && shouldOverflowSampled(vk_, req.size);
            slabbed = slabAllocLocked(req, prio, want_overflow, *img);
        }
        if (!slabbed)
        {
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
            VkMemoryAllocRequest alloc_req{};
            alloc_req.requirements = req;
            alloc_req.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            alloc_req.priority = prio;
            alloc_req.allow_host_overflow = true;
            alloc_req.next = &dedicated;
            const VkMemoryAllocation alloc = vk_.allocateMemory(alloc_req);
            img->memory = alloc.memory;
            img->memory_offset = 0;
            img->device_local = alloc.device_local;
            if (img->memory == VK_NULL_HANDLE)
            {
                AME_LOG_WARN("d3d12_xs", "image %ux%u at 0x%llX: out of device and host memory (%llu bytes)",
                             want.width, want.height, static_cast<unsigned long long>(want.va),
                             static_cast<unsigned long long>(req.size));
                destroy(*img);
                return nullptr;
            }
            img->memory_bytes = req.size;
            mem_stats::add(mem_stats::Category::vk_images, static_cast<int64_t>(req.size));
        }
        img->role = effective_role;
        img->memory_priority = img->device_local ? prio : std::min(prio, memory_priority::kStaging);
        img->last_used_frame = cur_frame;
        if (vkBindImageMemory(dev, img->image, img->memory, img->memory_offset) != VK_SUCCESS)
        {
            AME_LOG_WARN("d3d12_xs", "image %ux%u at 0x%llX: vkBindImageMemory failed", want.width, want.height,
                         static_cast<unsigned long long>(want.va));
            destroy(*img);
            return nullptr;
        }
        if (vk_.recordsImageAddresses())
        {
            VkDeviceMemoryOpaqueCaptureAddressInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO;
            ai.memory = img->memory;
            img->memory_address = vkGetDeviceMemoryOpaqueCaptureAddress(dev, &ai);
            vk_.noteBinding(img->memory_address, req.size, VK_OBJECT_TYPE_IMAGE,
                             reinterpret_cast<uint64_t>(img->image), true);
        }
        noteImageSpanLocked(*img, sanitized.layout ? sanitized.layout->size : req.size);
        if (rgb9e5Trace() && want.format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)
        {
            AME_LOG_INFO("d3d12_xs", "rgb9e5: create 0x%llX %ux%u mips %u layers %u role %d writable %d -> %s",
                         static_cast<unsigned long long>(want.va), want.width, want.height, sanitized.mips,
                         sanitized.layers, static_cast<int>(role), want.writable ? 1 : 0,
                         rgb9e5_write ? "B10G11R11 substitute" : "native RGB9E5");
        }
        auto* out = img.get();
        images_.emplace(want.va, std::move(img));
        generation_.fetch_add(1, std::memory_order_relaxed);
        return out;
    }

    VkImageView VkImageCache::view(VkGuestImage& img, VkImageViewType type, VkFormat format,
                                     VkImageAspectFlags aspects, VkComponentMapping components, uint32_t mip,
                                     uint32_t mips, uint32_t layer, uint32_t layers, VkImageUsageFlags required_usage)
    {
        mip = std::min(mip, img.desc.mips - 1);
        mips = std::clamp<uint32_t>(mips, 1, img.desc.mips - mip);
        const VkFormat requested = format;
        format = viewFormat(img, format);
        if (img.rgb9e5_as_b10g11r11 && format != img.desc.format && rgb9e5_native_vas_.insert(img.desc.va).second)
        {
            // Another format reads or writes the raw bits, which are B10G11R11 where the title expects RGB9E5 (e.g.
            // R32_UINT stores of packed RGB9E5). No view makes that consistent, so the memory gets a native RGB9E5
            // image on its next acquire.
            AME_LOG_WARN("d3d12_xs", "rgb9e5: substitute 0x%llX viewed as format %d; native RGB9E5 from now on",
                         static_cast<unsigned long long>(img.desc.va), static_cast<int>(requested));
        }
        if (isDepth(img.desc.format))
        {
            // Depth images are only viewed in their own format; colour aliases read the depth aspect.
            format = img.desc.format;
            if (!(aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)))
            {
                aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
            }
        }
        else if (img.desc.block_compressed || !img.mutable_format)
        {
            format = img.desc.format;
        }
        else if (img.zero_copy &&
                 std::find(img.zero_copy_view_formats.begin(), img.zero_copy_view_formats.end(), format) ==
                     img.zero_copy_view_formats.end())
        {
            format = img.desc.format;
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
        // For 3D images viewed as 2D / 2D_ARRAY slices (VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT), the slice range
        // indexes depth slices at `mip` (single mip only). Plain 3D views have a single array layer (0, 1).
        uint32_t total_layers = img.desc.layers;
        if (img.desc.type == VK_IMAGE_TYPE_3D)
        {
            if (type == VK_IMAGE_VIEW_TYPE_2D || type == VK_IMAGE_VIEW_TYPE_2D_ARRAY)
            {
                mips = 1u;
                total_layers = std::max(1u, img.desc.depth >> mip);
            }
            else
            {
                total_layers = 1u;
            }
        }
        layer = std::min(layer, total_layers - 1);
        layers = std::clamp<uint32_t>(layers, 1, total_layers - layer);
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
        VkImageUsageFlags effective_usage = img.usage;
        // A view format without storage/attachment support (e.g. sRGB) must not claim those usages.
        VkFormatFeatureFlags feats = 0;
        if (img.zero_copy)
        {
            for (const auto& mp : drmModPropsLocked(format))
            {
                if (mp.drmFormatModifier == img.zero_copy_mod)
                {
                    feats = mp.drmFormatModifierTilingFeatures;
                    break;
                }
            }
        }
        else
        {
            feats = formatPropsLocked(format).optimalTilingFeatures;
        }
        if (!(feats & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT))
        {
            effective_usage &= ~VkImageUsageFlags(VK_IMAGE_USAGE_SAMPLED_BIT);
        }
        if (!(feats & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT))
        {
            effective_usage &= ~VkImageUsageFlags(VK_IMAGE_USAGE_STORAGE_BIT);
        }
        if (!(feats & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT))
        {
            effective_usage &= ~VkImageUsageFlags(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        }
        if (!(feats & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT))
        {
            effective_usage &= ~VkImageUsageFlags(VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
        }
        if (effective_usage == 0 || (required_usage != 0 && (effective_usage & required_usage) != required_usage))
        {
            return VK_NULL_HANDLE;
        }
        const VkGuestImage::ViewKey key{type, format, aspects, components, mip, mips, layer, layers};
        if (auto it = img.views.find(key); it != img.views.end())
        {
            return it->second;
        }
        VkImageViewUsageCreateInfo usage{};
        usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        usage.usage = effective_usage;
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
        if (rgb9e5Trace() && (img.rgb9e5_as_b10g11r11 || requested == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 ||
                              img.desc.format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32))
        {
            AME_LOG_INFO("d3d12_xs", "rgb9e5: view 0x%llX image format %d%s, requested %d -> %d usage 0x%X mip %u",
                         static_cast<unsigned long long>(img.desc.va), static_cast<int>(img.desc.format),
                         img.rgb9e5_as_b10g11r11 ? " substitute" : "", static_cast<int>(requested),
                         static_cast<int>(format), effective_usage, mip);
        }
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
        if (overwritten_pending_.exchange(false, std::memory_order_acq_rel))
        {
            std::lock_guard lock(mutex_);
            retireOverwrittenLocked();
        }
        if (std::chrono::steady_clock::now() - upload_log_time_ >= std::chrono::seconds(10))
        {
            std::lock_guard lock(mutex_);
            logUploadCausesLocked();
        }
        if (cur_frame % kResidencyUpdateFrames != 0)
        {
            return;
        }
        {
            std::lock_guard lock(mutex_);
            reapLocked();
            if (vk_.pageableDeviceLocalMemory())
            {
                std::unordered_map<VkImageSlab*, float> slab_max_prio;
                for (auto& [va, img] : images_)
                {
                    if (img->device_local && img->role == ImageRole::sampled && !img->gpu_written &&
                        img->memory_priority > memory_priority::kCold &&
                        cur_frame > img->last_used_frame + kColdImageFrames)
                    {
                        img->memory_priority = memory_priority::kCold;
                        if (img->slab == nullptr)
                        {
                            vk_.setMemoryPriority(img->memory, memory_priority::kCold);
                        }
                    }
                    if (img->slab != nullptr && img->device_local)
                    {
                        auto [it, inserted] = slab_max_prio.emplace(img->slab, img->memory_priority);
                        if (!inserted)
                        {
                            it->second = std::max(it->second, img->memory_priority);
                        }
                    }
                }
                for (const auto& [slab, max_prio] : slab_max_prio)
                {
                    if (max_prio < slab->priority)
                    {
                        slab->priority = max_prio;
                        vk_.setMemoryPriority(slab->memory, max_prio);
                    }
                }
            }
        }
        if (deviceBudgetTight(vk_))
        {
            trimDeviceLocalStaging();
        }
    }

    void VkImageCache::markReloadLocked(VkGuestImage& img, uint16_t causes) noexcept
    {
        img.loaded = false;
        img.reload_causes = causes;
        reuploads_.fetch_add(1, std::memory_order_relaxed);
    }

    void VkImageCache::noteUploadLocked(VkGuestImage& img, uint64_t bytes)
    {
        namespace wc = platform::write_cause;
        const uint16_t c = img.reload_causes;
        UploadKind kind = upload_other;
        if (!img.uploaded)
        {
            kind = upload_new;
        }
        else if (c & reload_cause::mapping)
        {
            kind = upload_mapping;
        }
        else if (c & wc::lost)
        {
            kind = upload_lost;
        }
        else if (c & wc::producer)
        {
            kind = upload_producer;
        }
        else if (c & wc::reported)
        {
            kind = upload_reported;
        }
        else if (c & wc::scan)
        {
            kind = upload_scan;
        }
        else if (c & wc::rearm)
        {
            kind = upload_rearm;
        }
        else if (c & wc::own)
        {
            kind = upload_own;
        }
        else if (c & wc::epoch)
        {
            kind = upload_epoch;
        }
        else if (c & reload_cause::fingerprint)
        {
            kind = upload_fingerprint;
        }
        else if (c & reload_cause::watch_stale)
        {
            kind = upload_stale;
        }
        UploadCount& n = upload_counts_[kind];
        ++n.images;
        n.bytes += bytes;
        if ((c & 0xFFu) != 0 && (c & wc::primary) == 0)
        {
            ++n.alias_only;
        }
        if (upload_hash_ && bytes != 0)
        {
            const uint64_t h = fingerprintOf(img.desc.va, bytes);
            UploadedBytes& last = upload_hashes_[img.desc.va];
            if (last.size == bytes && last.hash == h)
            {
                ++n.unchanged;
            }
            last = {bytes, h};
        }
        img.uploaded = true;
        img.reload_causes = 0;
    }

    void VkImageCache::logUploadCausesLocked()
    {
        static constexpr const char* kNames[upload_kinds] = {"new",      "mapping", "lost",  "producer",
                                                             "reported", "scan",    "rearm", "own",
                                                             "epoch",    "fingerprint", "stale", "other"};
        const auto now = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(now - upload_log_time_).count();
        upload_log_time_ = now;
        std::string causes;
        uint64_t total = 0;
        for (size_t k = 0; k < upload_kinds; ++k)
        {
            const UploadCount& n = upload_counts_[k];
            total += n.images;
            if (n.images == 0)
            {
                continue;
            }
            char buf[160];
            std::snprintf(buf, sizeof(buf), " %s %llu (%.0f MiB, %llu alias-only, %llu unchanged)", kNames[k],
                          static_cast<unsigned long long>(n.images), static_cast<double>(n.bytes) / 1048576.0,
                          static_cast<unsigned long long>(n.alias_only), static_cast<unsigned long long>(n.unchanged));
            causes += buf;
        }
        const platform::WriteTracker::Counters t = platform::WriteTracker::instance().counters();
        AME_LOG_INFO("d3d12_xs",
                     "image uploads in the last %.0f s: %llu by cause:%s; watch time track %.0f ms, rearm %.0f ms, arm "
                     "%.0f ms; tracker: %zu watches (%zu ranges, %.0f MiB), %zu spans, %zu pending, %llu span "
                     "fallbacks (%llu collects), %llu lost ranges; %zu live images",
                     secs, static_cast<unsigned long long>(total), causes.c_str(), track_ms_, rearm_ms_, arm_ms_,
                     t.watches, t.ranges, static_cast<double>(t.watched_bytes) / 1048576.0, t.spans, t.pending,
                     static_cast<unsigned long long>(t.span_fallbacks),
                     static_cast<unsigned long long>(t.fallback_collects),
                     static_cast<unsigned long long>(t.lost_ranges), images_.size());
        upload_counts_ = {};
        track_ms_ = rearm_ms_ = arm_ms_ = 0.0;
    }

    VkImageCache::WriteStats VkImageCache::takeWriteStats() noexcept
    {
        return {reuploads_.exchange(0, std::memory_order_relaxed), hashed_bytes_.exchange(0, std::memory_order_relaxed),
                watch_checks_.exchange(0, std::memory_order_relaxed),
                retired_overwritten_.exchange(0, std::memory_order_relaxed)};
    }

    void VkImageCache::mappingChanged(uint64_t va, uint64_t size)
    {
        std::lock_guard lock(changes_mutex_);
        mapping_changes_.push_back({va, size});
        mapping_changes_pending_.store(true, std::memory_order_release);
    }

    void VkImageCache::onHostPointerImported(uint64_t va, uint64_t size)
    {
        if (size == 0)
        {
            return;
        }
        std::lock_guard lock(changes_mutex_);
        host_pointer_imports_.push_back({va, size});
        mapping_changes_pending_.store(true, std::memory_order_release);
    }

    void VkImageCache::applyMappingChangesLocked()
    {
        if (!mapping_changes_pending_.load(std::memory_order_acquire))
        {
            return;
        }
        std::vector<platform::WriteRange> changes;
        std::vector<platform::WriteRange> host_imports;
        {
            std::lock_guard lock(changes_mutex_);
            changes.swap(mapping_changes_);
            host_imports.swap(host_pointer_imports_);
            mapping_changes_pending_.store(false, std::memory_order_relaxed);
        }
        if (!host_imports.empty())
        {
            platform::WriteTracker& tracker = platform::WriteTracker::instance();
            std::vector<platform::WriteTracker::WatchId> overlapping;
            tracker.watchesOverlapping(host_imports, overlapping);
            for (platform::WriteTracker::WatchId id : overlapping)
            {
                auto it = by_watch_.find(id);
                if (it == by_watch_.end())
                {
                    continue;
                }

                VkGuestImage& img = *it->second;
                unwatchLocked(img);
                img.watch_stale = false;
                if (!img.partial_upload && img.upload_bytes > 0)
                {
                    img.fingerprint = fingerprintOf(img.desc.va, img.upload_bytes);
                    img.checked_frame = frame_.load(std::memory_order_relaxed);
                }
            }

            for (const platform::WriteRange& hi : host_imports)
            {
                tracker.excludeBridgedRange(hi.addr, hi.size);
            }
        }
        if (changes.empty())
        {
            return;
        }
        // Coalesce overlapping/adjacent mapping notifications before scanning `images_` so scattered page-mapping
        // bursts do not repeatedly traverse the same red-black tree neighborhood.
        std::sort(changes.begin(), changes.end(),
                  [](const platform::WriteRange& a, const platform::WriteRange& b) { return a.addr < b.addr; });
        size_t merged_n = 0;
        for (const platform::WriteRange& c : changes)
        {
            if (c.size == 0)
            {
                continue;
            }
            const uint64_t c_end = c.addr > UINT64_MAX - c.size ? UINT64_MAX : c.addr + c.size;
            if (merged_n > 0)
            {
                platform::WriteRange& prev = changes[merged_n - 1];
                const uint64_t prev_end = prev.addr > UINT64_MAX - prev.size ? UINT64_MAX : prev.addr + prev.size;
                if (c.addr <= prev_end)
                {
                    if (c_end > prev_end)
                    {
                        prev.size = c_end - prev.addr;
                    }
                    continue;
                }
            }
            changes[merged_n++] = {c.addr, c_end - c.addr};
        }
        changes.resize(merged_n);

        Retired r{};
        std::vector<std::pair<uint64_t, uint64_t>> retired_vas;
        auto mark_dirty = [&](VkGuestImage& img) {
            img.mapping_dirty = true;
            dirty_images_.insert(&img);
            // Unwatch immediately so remapped/unmapped pages never remain in WriteTracker's coalesced uffd spans
            // and poison subsequent harvest() calls. The next prepare() reloads and re-watches resident pages.
            if (img.watch)
            {
                unwatchLocked(img);
            }
            img.watch_stale = false;
        };
        for (const platform::WriteRange& c : changes)
        {
            const uint64_t c_end = c.addr > UINT64_MAX - c.size ? UINT64_MAX : c.addr + c.size;
            const uint64_t from = c.addr > max_small_guest_span_ ? c.addr - max_small_guest_span_ : 0;
            for (auto it = images_.lower_bound(from); it != images_.end() && it->first < c_end;)
            {
                VkGuestImage& img = *it->second;
                const uint64_t span = std::max(img.upload_bytes, img.guest_span);
                const uint64_t img_end = img.desc.va > UINT64_MAX - span ? UINT64_MAX : img.desc.va + span;
                if (span > 0 && img_end > c.addr)
                {
                    if (img.zero_copy)
                    {
                        // Zero-copy images bind directly to the old physical pages: retire so the next acquire
                        // imports the newly mapped pages.
                        retired_vas.emplace_back(img.desc.va, span);
                        detachImageLocked(*it->second);
                        r.images.push_back(std::move(it->second));
                        it = images_.erase(it);
                        continue;
                    }
                    mark_dirty(img);
                }
                ++it;
            }
            if (!large_images_.empty())
            {
                std::vector<VkGuestImage*> to_retire;
                for (VkGuestImage* img : large_images_)
                {
                    const uint64_t span = std::max(img->upload_bytes, img->guest_span);
                    const uint64_t img_end = img->desc.va > UINT64_MAX - span ? UINT64_MAX : img->desc.va + span;
                    if (img->desc.va < c_end && img_end > c.addr)
                    {
                        if (img->zero_copy)
                        {
                            to_retire.push_back(img);
                        }
                        else
                        {
                            mark_dirty(*img);
                        }
                    }
                }
                for (VkGuestImage* target : to_retire)
                {
                    retireImagePtrLocked(target, r.images, retired_vas);
                }
            }
        }

        if (!r.images.empty())
        {
            generation_.fetch_add(1, std::memory_order_relaxed);
            for (const auto& [r_va, r_span] : retired_vas)
            {
                const uint64_t new_gen = replace_generation_.fetch_add(1, std::memory_order_release) + 1u;
                noteRetiredImageRangeLocked(new_gen, r_va, r_span);
            }
            r.marks = vk_.queueMarks();
            retired_.push_back(std::move(r));
        }
    }

    void VkImageCache::trackGuestWrites(VkGuestImage& img, bool watchable,
                                        std::vector<PendingWatch>* pending_watches)
    {
        img.partial_upload = false;
        noteImageSpanLocked(img, img.upload_bytes);
        platform::WriteTracker& tracker = platform::WriteTracker::instance();
        if (img.watch && (img.watch_stale || !watchable || !img.partial_watch_ranges.empty() ||
                          !tracker.isWatchIntact(img.watch)))
        {
            unwatchLocked(img);
        }

        if (img.watch)
        {
            // Acknowledge any writes queued before this upload and re-arm WP before guest bytes are read.
            if (pending_watches)
            {
                pending_watches->push_back({&img, false, {}, {}, true});
            }
            else
            {
                (void)tracker.takeWritten(img.watch);
            }
        }
        else if (watchable && tracker.mode() != platform::WriteTracking::none)
        {
            std::vector<platform::WriteRange> ranges{{img.desc.va, img.upload_bytes}};
            if (alias_source_)
            {
                std::vector<platform::WriteRange> aliases;
                alias_source_(img.desc.va, img.upload_bytes, aliases);
                for (const platform::WriteRange& a : aliases)
                {
                    if (!vk_.usesHostPointerForRange(a.addr, a.size))
                    {
                        ranges.push_back(a);
                    }
                }
            }
            img.watch_stale = false;
            if (pending_watches)
            {
                img.checked_submission = submission_.load(std::memory_order_relaxed);
                pending_watches->push_back({&img, false, std::move(ranges), {}});
                return;
            }
            img.watch = tracker.watch(ranges);
            if (img.watch)
            {
                by_watch_[img.watch] = &img;
            }
        }
        img.checked_submission = submission_.load(std::memory_order_relaxed);
        if (!img.watch)
        {
            img.fingerprint = fingerprintOf(img.desc.va, img.upload_bytes);
            img.checked_frame = frame_.load(std::memory_order_relaxed);
        }
    }

    void VkImageCache::trackPartialGuestWrites(VkGuestImage& img, std::span<const platform::WriteRange> mapped_ranges,
                                               bool watchable, std::vector<PendingWatch>* pending_watches)
    {
        img.partial_upload = true;
        img.upload_bytes = 0;
        noteImageSpanLocked(img, img.guest_span);
        platform::WriteTracker& tracker = platform::WriteTracker::instance();
        std::vector<platform::WriteRange> merged;
        merged.reserve(mapped_ranges.size());
        for (const platform::WriteRange& r : mapped_ranges)
        {
            if (r.size > 0 && r.addr <= UINT64_MAX - r.size)
            {
                merged.push_back(r);
            }
        }
        std::sort(merged.begin(), merged.end(),
                  [](const platform::WriteRange& a, const platform::WriteRange& b) { return a.addr < b.addr; });
        size_t out_n = 0;
        for (size_t i = 0; i < merged.size(); ++i)
        {
            const platform::WriteRange& cur = merged[i];
            if (out_n > 0)
            {
                platform::WriteRange& prev = merged[out_n - 1];
                const uint64_t prev_end = prev.addr + prev.size;
                if (cur.addr <= prev_end)
                {
                    const uint64_t cur_end = cur.addr + cur.size;
                    if (cur_end > prev_end)
                    {
                        prev.size = cur_end - prev.addr;
                    }
                    continue;
                }
            }
            merged[out_n++] = cur;
        }
        merged.resize(out_n);

        const bool keep_existing = img.watch && !img.watch_stale && watchable && !merged.empty() &&
                                   img.partial_watch_ranges == merged && tracker.isWatchIntact(img.watch);
        if (keep_existing)
        {
            if (pending_watches)
            {
                pending_watches->push_back({&img, true, {}, {}, true});
            }
            else
            {
                (void)tracker.takeWritten(img.watch);
            }
        }
        else
        {
            if (img.watch)
            {
                unwatchLocked(img);
            }
            img.watch_stale = false;
            if (!merged.empty() && watchable && tracker.mode() != platform::WriteTracking::none)
            {
                std::vector<platform::WriteRange> ranges = merged;
                if (alias_source_)
                {
                    std::vector<platform::WriteRange> aliases;
                    for (const platform::WriteRange& r : merged)
                    {
                        aliases.clear();
                        alias_source_(r.addr, r.size, aliases);
                        for (const platform::WriteRange& a : aliases)
                        {
                            if (!vk_.usesHostPointerForRange(a.addr, a.size))
                            {
                                ranges.push_back(a);
                            }
                        }
                    }
                }
                if (pending_watches)
                {
                    pending_watches->push_back({&img, true, std::move(ranges), std::move(merged)});
                }
                else
                {
                    img.watch = tracker.watch(ranges);
                    if (img.watch)
                    {
                        by_watch_[img.watch] = &img;
                        img.partial_watch_ranges = std::move(merged);
                    }
                }
            }
        }
        img.checked_submission = submission_.load(std::memory_order_relaxed);
        img.checked_frame = frame_.load(std::memory_order_relaxed);
    }

    bool VkImageCache::harvestLocked(platform::WriteTracker::HarvestStats* stats)
    {
        auto& tracker = platform::WriteTracker::instance();
        if (tracker.mode() != platform::WriteTracking::uffd_wp)
        {
            return false;
        }
        // One harvest covers every submission that started before it, and a translation reads the pending flags
        // only after its own start, so once per started submission is enough (not once per bindless sync).
        const uint64_t submission = submission_.load(std::memory_order_relaxed);
        if (harvested_submission_ == submission)
        {
            return true;
        }
        std::vector<platform::WriteTracker::WatchId> pending;
        if (!tracker.harvest(pending, stats))
        {
            return false;
        }
        harvested_submission_ = submission;
        for (const platform::WriteTracker::WatchId wid : pending)
        {
            const auto it = by_watch_.find(wid);
            if (it == by_watch_.end())
            {
                continue;
            }
            VkGuestImage* img = it->second;
            uint8_t causes = 0;
            tracker.takePending(wid, &causes);
            img->checked_submission = submission;
            if (!img->zero_copy && !img->gpu_written && img->loaded)
            {
                markReloadLocked(*img, causes);
                dirty_images_.insert(img);
            }
        }
        return true;
    }

    bool VkImageCache::harvestGuestWrites(std::vector<VkGuestImage*>& dirty_out,
                                          platform::WriteTracker::HarvestStats* stats)
    {
        applyMappingChangesLocked();
        if (!harvestLocked(stats))
        {
            return false;
        }
        for (VkGuestImage* img : dirty_images_)
        {
            if (img->mapping_dirty)
            {
                img->mapping_dirty = false;
                if (!img->zero_copy && !img->gpu_written && img->loaded)
                {
                    markReloadLocked(*img, reload_cause::mapping);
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

    void VkImageCache::checkGuestWrites(VkGuestImage& img, bool apply_changes) noexcept
    {
        if (img.zero_copy || !img.loaded || img.gpu_written)
        {
            return;
        }
        if (apply_changes)
        {
            applyMappingChangesLocked();
        }
        if (img.mapping_dirty)
        {
            img.mapping_dirty = false;
            dirty_images_.erase(&img);
            markReloadLocked(img, reload_cause::mapping);
            return;
        }
        if (!img.upload_bytes && !img.watch)
        {
            return;
        }
        bool changed = false;
        uint16_t causes = 0;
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
            uint8_t write_causes = 0;
            changed = img.watch_stale || (harvestLocked(nullptr) ? tracker.takePending(img.watch, &write_causes)
                                                                 : tracker.takeWritten(img.watch, &write_causes));
            causes = img.watch_stale ? reload_cause::watch_stale : write_causes;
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
            causes = reload_cause::fingerprint;
        }
        if (changed)
        {
            markReloadLocked(img, causes);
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
        const auto start = std::chrono::steady_clock::now();
        rgb9e5_uploaded_.clear();
        uploadBatch(cb, items, after_submission, split);
        // Guest memory holds RGB9E5 bits, which substitutes keep as B10G11R11.
        for (VkGuestImage* img : rgb9e5_uploaded_)
        {
            bool ok = after_submission != nullptr;
            const bool volume = img->desc.type == VK_IMAGE_TYPE_3D;
            for (uint32_t m = 0; ok && m < img->desc.mips; ++m)
            {
                const VkExtent3D extent{std::max(1u, img->desc.width >> m), std::max(1u, img->desc.height >> m),
                                        volume ? std::max(1u, img->desc.depth >> m) : 1u};
                const VkImageSubresourceLayers sub{VK_IMAGE_ASPECT_COLOR_BIT, m, 0, volume ? 1u : img->desc.layers};
                ok = convertRgb9e5(cb, *img, sub, {0, 0, 0}, extent, false, *after_submission);
            }
            if (rgb9e5Trace() || !ok)
            {
                AME_LOG_INFO("d3d12_xs", "rgb9e5: upload 0x%llX %ux%u mips %u: guest RGB9E5 %s",
                             static_cast<unsigned long long>(img->desc.va), img->desc.width, img->desc.height,
                             img->desc.mips, ok ? "converted to B10G11R11" : "NOT converted");
            }
        }
        rgb9e5_uploaded_.clear();
        if (gpuProfileEnabled())
        {
            gpuProfileAddCpu(GpuProfileCpu::image_upload, std::chrono::steady_clock::now() - start);
        }
    }

    void VkImageCache::uploadBatch(VkCommandBuffer& cb, std::span<const std::pair<VkGuestImage*, bool>> items,
                                   std::vector<std::function<void()>>* after_submission, const PrepareSplit* split)
    {
        if (items.empty())
        {
            return;
        }
        const auto t_start = std::chrono::steady_clock::now();
        applyMappingChangesLocked();
        const bool can_split = split && static_cast<bool>(split->split_cb);
        const bool use_cpu_detile = cpu_detile_enabled_ && after_submission && split && split->allow_cpu_detile;
        uint32_t chunks_submitted = 1;
        uint32_t cpu_zero_tasks = 0;
        double prep_ms = 0.0;
        double watch_ms = 0.0;
        double wait_ms = 0.0;
        double alloc_ms = 0.0;
        double detile_ms = 0.0;
        double cut_ms = 0.0;
        double rearm_ms = 0.0;
        double arm_ms = 0.0;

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
            CpuDetileTask cpu{};
            uint32_t groups[3]{};
            VkBufferImageCopy copy{};
            VkDeviceSize dst_bytes{0};
        };
        struct CpuLinearCopy
        {
            VkImage image{VK_NULL_HANDLE};
            const uint8_t* src{nullptr};
            VkDeviceSize bytes{0};
            VkBufferImageCopy copy{};
        };
        std::vector<DetileTask> detile_tasks;
        std::vector<CpuLinearCopy> cpu_linear_copies;
        std::vector<PendingWatch> pending_watches;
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
                const auto t_cut = std::chrono::steady_clock::now();
                VkCommandBuffer next = split->split_cb();
                cut_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cut).count();
                if (next != VK_NULL_HANDLE)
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
                checkGuestWrites(*img, false);
            }
            if (!load || img->loaded)
            {
                continue;
            }
            img->loaded = true;
            ++uploaded_images;
            if (img->rgb9e5_as_b10g11r11)
            {
                rgb9e5_uploaded_.push_back(img);
            }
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
            noteImageSpanLocked(*img, total_guest_bytes);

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

            std::vector<std::pair<VkBufferImageCopy, uint64_t>> full_regions; // (copy, byte span) when map_state == full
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

                const uint32_t bpe_log2 = static_cast<uint32_t>(std::countr_zero(d.texel_bytes));
                const uint32_t dst_row_bytes = static_cast<uint32_t>(alignUp(uint64_t{w_blocks} * d.texel_bytes, 4));
                const uint32_t dst_depth_bytes = dst_row_bytes * h_blocks;
                const uint32_t dst_slice_bytes = dst_depth_bytes * extent.depth;

                pd.src_offset = l->blockBase(m);
                pd.src_end = alignUp(last + 1, uint64_t{1} << sp.block_bits);

                if (use_cpu_detile)
                {
                    CpuDetileTask& ct = pd.task.cpu;
                    ct.src = reinterpret_cast<const uint8_t*>(d.va + pd.src_offset);
                    ct.src_limit = pd.src_end > pd.src_offset ? (pd.src_end - pd.src_offset) : 0u;
                    ct.bpe = d.texel_bytes;
                    ct.width = w_blocks;
                    ct.height = h_blocks;
                    ct.depth = extent.depth;
                    ct.layers = layers;
                    ct.src_slice_bytes = static_cast<uint32_t>(l->array_slice_bytes);
                    ct.dst_row_bytes = dst_row_bytes;
                    ct.dst_depth_bytes = dst_depth_bytes;
                    ct.dst_slice_bytes = dst_slice_bytes;
                    ct.pitch_elements = lm.pitch_elements;
                    ct.tail_x = lm.tail_x;
                    ct.tail_y = lm.tail_y;
                    ct.tail_z = lm.tail_z;
                    ct.pattern = &sp;
                }
                else
                {
                    DetileParams& p = pd.task.params;
                    p.src_slice_bytes = static_cast<uint32_t>(l->array_slice_bytes);
                    p.dst_row_bytes = dst_row_bytes;
                    p.dst_depth_bytes = dst_depth_bytes;
                    p.dst_slice_bytes = dst_slice_bytes;
                    p.width = w_blocks;
                    p.height = h_blocks;
                    p.depth = extent.depth;
                    p.layers = layers;
                    p.pitch_blocks = lm.pitch_elements >> sp.x_bits;
                    p.origin = lm.tail_x | (lm.tail_y << 11) | (lm.tail_z << 22);
                    p.shape = bpe_log2 | (sp.block_bits << 4) | (sp.x_bits << 9) | (sp.y_bits << 14) |
                              (sp.z_bits << 19);
                    for (uint32_t b = 0; b < SwizzlePattern::kAxisBits; ++b)
                    {
                        const uint32_t shift = b % 2 * 16;
                        p.offsets[b / 2] |= uint32_t{sp.x_offset[b]} << shift;
                        p.offsets[8 + b / 2] |= uint32_t{sp.y_offset[b]} << shift;
                        p.offsets[16 + b / 2] |= uint32_t{sp.z_offset[b]} << shift;
                    }
                    const uint32_t row_words = bpe_log2 >= 2 ? w_blocks : (dst_row_bytes / 4);
                    pd.task.groups[0] = (row_words + kDetileGroup - 1) / kDetileGroup;
                    pd.task.groups[1] = (h_blocks + kDetileGroup - 1) / kDetileGroup;
                    pd.task.groups[2] = extent.depth * layers;
                }

                pd.task.copy.bufferRowLength = dst_row_bytes / d.texel_bytes * block;
                pd.task.copy.bufferImageHeight = h_blocks * block;
                pd.task.copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, layers};
                pd.task.copy.imageExtent = extent;
                pd.task.dst_bytes = uint64_t{dst_slice_bytes} * layers;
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

                                if (use_cpu_detile)
                                {
                                    partial_any_gpu_writes =
                                        partial_any_gpu_writes || vk_.usesHostPointerForRange(mip_va, mip_bytes);
                                }
                                else
                                {
                                    auto mr = vk_.resolve(mip_va, mip_bytes);
                                    if (!mr)
                                    {
                                        continue;
                                    }
                                    pd.task.params.src = mr->address;
                                    partial_any_gpu_writes = partial_any_gpu_writes || mr->gpu_use_writes_pages;
                                }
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
                            if (use_cpu_detile)
                            {
                                VkBufferImageCopy mc = c;
                                mc.bufferOffset = 0;
                                cpu_linear_copies.push_back(
                                    {img->image, reinterpret_cast<const uint8_t*>(slice_va), span, mc});
                                ++partial_row_copies;
                                img_linear_bytes += span;
                                partial_any_gpu_writes =
                                    partial_any_gpu_writes || vk_.usesHostPointerForRange(slice_va, span);
                                partial_watch_ranges.push_back({slice_va, span});
                            }
                            else if (auto mr = vk_.resolve(slice_va, span))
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
                            full_regions.emplace_back(c, span);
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
                            if (use_cpu_detile)
                            {
                                c.bufferOffset = 0;
                                cpu_linear_copies.push_back(
                                    {img->image, reinterpret_cast<const uint8_t*>(mip_va), bytes, c});
                                ++partial_row_copies;
                                img_linear_bytes += bytes;
                                partial_any_gpu_writes =
                                    partial_any_gpu_writes || vk_.usesHostPointerForRange(mip_va, bytes);
                                partial_watch_ranges.push_back({mip_va, bytes});
                            }
                            else if (auto mr = vk_.resolve(mip_va, bytes))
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
                        full_regions.emplace_back(c, bytes);
                        img_linear_bytes += bytes;
                    }
                    offset += bytes;
                }
            }

            if (map_state == RangeMapping::partial)
            {
                logUpload(d, img_detiled.size(), partial_row_copies);
                noteUploadLocked(*img, 0);
                {
                    const auto t_watch = std::chrono::steady_clock::now();
                    trackPartialGuestWrites(*img, partial_watch_ranges, !partial_any_gpu_writes, &pending_watches);
                    watch_ms +=
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_watch).count();
                }
                if (partial_row_copies > 0)
                {
                    linear_copies_total += static_cast<uint32_t>(partial_row_copies);
                    total_linear_bytes += img_linear_bytes;
                    if (!use_cpu_detile)
                    {
                        chunk_linear_copies += static_cast<uint32_t>(partial_row_copies);
                        chunk_linear_bytes += img_linear_bytes;
                        maybe_split_linear();
                    }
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

                // On the CPU-detile path, stage both tiled and linear levels directly from host RAM into pooled
                // CpuStagingBuffers, avoiding thousands of vk_.resolve() BO imports into RADV's global_bo_list.
                if (use_cpu_detile)
                {
                    img->upload_bytes = total_guest_bytes;
                    noteUploadLocked(*img, total_guest_bytes);
                    {
                        const auto t_watch = std::chrono::steady_clock::now();
                        trackGuestWrites(*img, !vk_.usesHostPointerForRange(d.va, total_guest_bytes),
                                         &pending_watches);
                        watch_ms +=
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_watch)
                                .count();
                    }

                    for (const auto& [c, span] : full_regions)
                    {
                        if (span == 0)
                        {
                            continue;
                        }
                        VkBufferImageCopy mc = c;
                        mc.bufferOffset = 0;
                        cpu_linear_copies.push_back(
                            {img->image, reinterpret_cast<const uint8_t*>(d.va + c.bufferOffset), span, mc});
                    }
                    linear_copies_total += static_cast<uint32_t>(full_regions.size());
                    total_linear_bytes += img_linear_bytes;

                    for (const PlannedDetile& pd : img_detiled)
                    {
                        const VkDeviceSize need = alignUp(pd.task.dst_bytes, 16);
                        total_detile_bytes += need;
                        max_single_task_bytes = std::max(max_single_task_bytes, need);
                        detile_tasks.push_back(pd.task);
                    }
                    continue;
                }

                auto range = vk_.resolve(d.va, total_guest_bytes);
                if (!range)
                {
                    continue;
                }
                img->upload_bytes = total_guest_bytes;
                noteUploadLocked(*img, total_guest_bytes);
                {
                    const auto t_watch = std::chrono::steady_clock::now();
                    trackGuestWrites(*img, !range->gpu_use_writes_pages, &pending_watches);
                    watch_ms +=
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_watch).count();
                }

                if (!full_regions.empty())
                {
                    std::vector<VkBufferImageCopy> resolved_regions;
                    resolved_regions.reserve(full_regions.size());
                    for (const auto& [c, span] : full_regions)
                    {
                        VkBufferImageCopy rc = c;
                        rc.bufferOffset += range->offset;
                        resolved_regions.push_back(rc);
                    }
                    vkCmdCopyBufferToImage(cb, range->buffer, img->image, VK_IMAGE_LAYOUT_GENERAL,
                                           static_cast<uint32_t>(resolved_regions.size()), resolved_regions.data());
                    linear_copies_total += static_cast<uint32_t>(resolved_regions.size());
                    chunk_linear_copies += static_cast<uint32_t>(resolved_regions.size());
                    chunk_linear_bytes += img_linear_bytes;
                    total_linear_bytes += img_linear_bytes;
                    maybe_split_linear();
                }

                for (PlannedDetile& pd : img_detiled)
                {
                    if (!use_cpu_detile)
                    {
                        pd.task.params.src = range->address + pd.src_offset;
                    }
                    const VkDeviceSize need = alignUp(pd.task.dst_bytes, 16);
                    total_detile_bytes += need;
                    max_single_task_bytes = std::max(max_single_task_bytes, need);
                    detile_tasks.push_back(pd.task);
                }
            }
        }

        if (!pending_watches.empty())
        {
            const auto t_watch = std::chrono::steady_clock::now();
            std::vector<platform::WriteTracker::WatchId> rearms;
            std::erase_if(pending_watches, [&](const PendingWatch& pw) {
                if (pw.rearm && pw.img->watch != 0)
                {
                    rearms.push_back(pw.img->watch);
                }
                return pw.rearm;
            });
            platform::WriteTracker::instance().rearmBatch(rearms);
            const auto t_arm = std::chrono::steady_clock::now();
            rearm_ms = std::chrono::duration<double, std::milli>(t_arm - t_watch).count();
            std::vector<std::vector<platform::WriteRange>> batch_ranges;
            batch_ranges.reserve(pending_watches.size());
            for (PendingWatch& pw : pending_watches)
            {
                batch_ranges.push_back(std::move(pw.watch_ranges));
            }
            std::vector<platform::WriteTracker::WatchId> out_ids(pending_watches.size(), 0);
            platform::WriteTracker::instance().watchBatch(batch_ranges, out_ids);
            arm_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_arm).count();
            const uint64_t cur_frame = frame_.load(std::memory_order_relaxed);
            for (size_t i = 0; i < pending_watches.size(); ++i)
            {
                PendingWatch& pw = pending_watches[i];
                VkGuestImage& img = *pw.img;
                const platform::WriteTracker::WatchId wid = out_ids[i];
                img.watch = wid;
                if (wid != 0)
                {
                    by_watch_[wid] = &img;
                    if (pw.partial)
                    {
                        img.partial_watch_ranges = std::move(pw.partial_ranges);
                    }
                }
                else if (!pw.partial)
                {
                    img.fingerprint = fingerprintOf(img.desc.va, img.upload_bytes);
                    img.checked_frame = cur_frame;
                }
            }
            watch_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_watch).count();
        }
        {
            const double phase12_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
            prep_ms = std::max(0.0, phase12_ms - watch_ms - cut_ms);
            track_ms_ += watch_ms - rearm_ms - arm_ms;
            rearm_ms_ += rearm_ms;
            arm_ms_ += arm_ms;
        }

        auto log_large_batch = [&] {
            if (uploaded_images >= 32u || (total_detile_bytes + total_linear_bytes) >= (16ull << 20) ||
                chunks_submitted > 1u)
            {
                const double elapsed_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
                char timing_buf[160] = "";
                if (elapsed_ms >= 100.0)
                {
                    std::snprintf(timing_buf, sizeof(timing_buf),
                                  " [prep=%.1f watch=%.1f(rearm=%.1f arm=%.1f) wait=%.1f alloc=%.1f detile=%.1f "
                                  "cut=%.1f]",
                                  prep_ms, watch_ms, rearm_ms, arm_ms, wait_ms, alloc_ms, detile_ms, cut_ms);
                }
                AME_LOG_INFO("d3d12_xs",
                             "image prepareBatch: %u uploaded (%zu unique, %u BC, %llu zero-copy total), modes[lin=%u "
                             "4kS=%u 64kS=%u 64kD=%u X=%u oth=%u], %zu %s detile tasks (%.1f MiB, %u zero), %u linear "
                             "copies (%.1f MiB), %u chunk(s) in %.1f ms%s",
                             uploaded_images, unique_items.size(), bc_images,
                             static_cast<unsigned long long>(zero_copy_images_.load(std::memory_order_relaxed)),
                             mode_linear, mode_4k_s, mode_64k_s, mode_64k_d, mode_x, mode_other, detile_tasks.size(),
                             use_cpu_detile ? "cpu" : "gpu",
                             static_cast<double>(total_detile_bytes) / (1024.0 * 1024.0), cpu_zero_tasks,
                             linear_copies_total, static_cast<double>(total_linear_bytes) / (1024.0 * 1024.0),
                             chunks_submitted, elapsed_ms, timing_buf);
            }
        };

        // Phase 3: Stage linear copies and detile all queued tiled mips into staging buffers and copy to images.
        if (detile_tasks.empty() && cpu_linear_copies.empty())
        {
            log_large_batch();
            return;
        }

        if (use_cpu_detile)
        {
            VkDeviceSize chunk_cap = kBatchScratchTarget;
            if (can_split && split->max_bytes_per_chunk != 0)
            {
                chunk_cap = std::min(kBatchScratchTarget, split->max_bytes_per_chunk);
            }
            const uint32_t max_tasks = (can_split && split->max_tasks_per_chunk != 0) ? split->max_tasks_per_chunk : 0u;

            std::vector<VkBufferImageCopy> merged_copies;
            std::vector<CpuDetileTask> wave_cpu;
            size_t lin_idx = 0;
            size_t det_idx = 0;

            // Pack linear copies and detile tasks into unified staging waves so small linear uploads share chunk 1
            // with detile tasks instead of forcing an extra command-buffer split.
            while (lin_idx < cpu_linear_copies.size() || det_idx < detile_tasks.size())
            {
                if (vk_.deviceLost())
                {
                    break;
                }

                size_t lin_end = lin_idx;
                size_t det_end = det_idx;
                VkDeviceSize wave_bytes = 0;
                uint32_t wave_count = 0;

                while (lin_end < cpu_linear_copies.size())
                {
                    const VkDeviceSize need = alignUp(cpu_linear_copies[lin_end].bytes, 16);
                    const bool over_bytes = wave_count > 0 && wave_bytes + need > chunk_cap;
                    const bool over_tasks = max_tasks != 0 && wave_count >= max_tasks;
                    if (over_bytes || over_tasks)
                    {
                        break;
                    }
                    wave_bytes += need;
                    ++wave_count;
                    ++lin_end;
                }

                while (det_end < detile_tasks.size())
                {
                    const VkDeviceSize need = alignUp(detile_tasks[det_end].dst_bytes, 16);
                    const bool over_bytes = wave_count > 0 && wave_bytes + need > chunk_cap;
                    const bool over_tasks = max_tasks != 0 && wave_count >= max_tasks;
                    if (over_bytes || over_tasks)
                    {
                        break;
                    }
                    wave_bytes += need;
                    ++wave_count;
                    ++det_end;
                }

                if (lin_end == lin_idx && det_end == det_idx)
                {
                    break;
                }

                std::chrono::milliseconds max_wait{0};
                if (can_split && chunks_submitted > 1u && wait_ms < kPrepareBatchWaitBudgetMs)
                {
                    const double rem = kPrepareBatchWaitBudgetMs - wait_ms;
                    max_wait = std::chrono::milliseconds(std::max<int64_t>(1, static_cast<int64_t>(rem)));
                }
                std::optional<CpuStagingBuffer> staging = acquireCpuStaging(wave_bytes, max_wait, &wait_ms, &alloc_ms);
                if (!staging)
                {
                    if (det_idx < detile_tasks.size())
                    {
                        undetiled_levels_.fetch_add(detile_tasks.size() - det_idx, std::memory_order_relaxed);
                    }
                    break;
                }

                const auto t_detile = std::chrono::steady_clock::now();
                VkDeviceSize cursor = 0;
                for (size_t k = lin_idx; k < lin_end; ++k)
                {
                    CpuLinearCopy& lc = cpu_linear_copies[k];
                    const VkDeviceSize need = alignUp(lc.bytes, 16);
                    std::memcpy(staging->mapped + cursor, lc.src, static_cast<size_t>(lc.bytes));
                    lc.copy.bufferOffset = cursor;
                    cursor += need;
                }

                const size_t wave_det_count = det_end - det_idx;
                if (wave_det_count > 0)
                {
                    wave_cpu.clear();
                    wave_cpu.reserve(wave_det_count);
                    for (size_t k = det_idx; k < det_end; ++k)
                    {
                        DetileTask& t = detile_tasks[k];
                        const VkDeviceSize need = alignUp(t.dst_bytes, 16);
                        t.cpu.dst = staging->mapped + cursor;
                        t.copy.bufferOffset = cursor;
                        wave_cpu.push_back(t.cpu);
                        cursor += need;
                    }

                    cpu_detile_pool_.runBatch(wave_cpu);

                    for (const CpuDetileTask& ct : wave_cpu)
                    {
                        if (ct.all_zero)
                        {
                            ++cpu_zero_tasks;
                        }
                    }
                }
                detile_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_detile).count();

                size_t k = lin_idx;
                while (k < lin_end)
                {
                    const VkImage target = cpu_linear_copies[k].image;
                    merged_copies.clear();
                    while (k < lin_end && cpu_linear_copies[k].image == target)
                    {
                        merged_copies.push_back(cpu_linear_copies[k].copy);
                        ++k;
                    }
                    vkCmdCopyBufferToImage(cb, staging->buffer, target, VK_IMAGE_LAYOUT_GENERAL,
                                           static_cast<uint32_t>(merged_copies.size()), merged_copies.data());
                }

                k = det_idx;
                while (k < det_end)
                {
                    const VkImage target = detile_tasks[k].image;
                    merged_copies.clear();
                    while (k < det_end && detile_tasks[k].image == target)
                    {
                        merged_copies.push_back(detile_tasks[k].copy);
                        ++k;
                    }
                    vkCmdCopyBufferToImage(cb, staging->buffer, target, VK_IMAGE_LAYOUT_GENERAL,
                                           static_cast<uint32_t>(merged_copies.size()), merged_copies.data());
                }

                after_submission->push_back([this, s = *staging] { releaseCpuStaging(s); });
                if (wave_det_count > 0)
                {
                    detiled_levels_.fetch_add(wave_det_count, std::memory_order_relaxed);
                }
                lin_idx = lin_end;
                det_idx = det_end;

                if ((lin_idx < cpu_linear_copies.size() || det_idx < detile_tasks.size()) && can_split)
                {
                    const auto t_cut = std::chrono::steady_clock::now();
                    VkCommandBuffer next = split->split_cb();
                    cut_ms +=
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cut).count();
                    if (next == VK_NULL_HANDLE)
                    {
                        if (vk_.deviceLost())
                        {
                            break;
                        }
                    }
                    else
                    {
                        cb = next;
                        ++chunks_submitted;
                    }
                }
            }

            log_large_batch();
            return;
        }

        VkDeviceSize scratch_cap = kBatchScratchTarget;
        if (can_split && split->max_bytes_per_chunk != 0)
        {
            scratch_cap = std::min(kBatchScratchTarget, split->max_bytes_per_chunk);
        }

        const VkDeviceSize scratch_target =
            std::min(total_detile_bytes, std::max(scratch_cap, max_single_task_bytes));
        std::optional<StagingBuffer> staging;
        if (detileReady())
        {
            staging = acquireStaging(scratch_target);
        }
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
                    const auto t_cut = std::chrono::steady_clock::now();
                    VkCommandBuffer next = split->split_cb();
                    cut_ms +=
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cut).count();
                    if (next != VK_NULL_HANDLE)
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
        reapLocked();
        const uint64_t end = va > UINT64_MAX - size ? UINT64_MAX : va + size;
        const uint64_t from = va > max_small_guest_span_ ? va - max_small_guest_span_ : 0;
        Retired r{};
        std::vector<std::pair<uint64_t, uint64_t>> retired_vas;
        for (auto it = images_.lower_bound(from); it != images_.end() && it->first < end;)
        {
            const VkGuestImage& img = *it->second;
            // Use the guest footprint, not Vulkan's rounded-up allocation size `memory_bytes` (P2).
            const uint64_t span = std::max<uint64_t>({img.upload_bytes, img.guest_span, 1u});
            const uint64_t img_end = img.desc.va > UINT64_MAX - span ? UINT64_MAX : img.desc.va + span;
            if (img_end > va)
            {
                retired_vas.emplace_back(img.desc.va, span);
                detachImageLocked(*it->second);
                r.images.push_back(std::move(it->second));
                it = images_.erase(it);
            }
            else
            {
                ++it;
            }
        }
        if (!large_images_.empty())
        {
            std::vector<VkGuestImage*> to_retire;
            for (VkGuestImage* img : large_images_)
            {
                const uint64_t span = std::max<uint64_t>({img->upload_bytes, img->guest_span, 1u});
                const uint64_t img_end = img->desc.va > UINT64_MAX - span ? UINT64_MAX : img->desc.va + span;
                if (img->desc.va < end && img_end > va)
                {
                    to_retire.push_back(img);
                }
            }
            for (VkGuestImage* target : to_retire)
            {
                retireImagePtrLocked(target, r.images, retired_vas);
            }
        }

        if (!r.images.empty())
        {
            generation_.fetch_add(1, std::memory_order_relaxed);
            for (const auto& [r_va, r_span] : retired_vas)
            {
                const uint64_t new_gen = replace_generation_.fetch_add(1, std::memory_order_release) + 1u;
                noteRetiredImageRangeLocked(new_gen, r_va, r_span);
            }
            r.marks = vk_.queueMarks();
            retired_.push_back(std::move(r));
        }
    }

    bool VkImageCache::isStaleLocked(const VkGuestImage& img) const
    {
        // Only images uploaded before and whose bytes changed since: two live views of the same unchanged memory
        // (aliases, sub-views) both stay, so they cannot evict each other on every use.
        if (img.role != ImageRole::sampled || img.gpu_written || img.zero_copy || img.guest_span == 0)
        {
            return false;
        }
        return !img.loaded || img.mapping_dirty ||
               (img.watch != 0 && platform::WriteTracker::instance().isPending(img.watch));
    }

    void VkImageCache::noteOverwrittenLocked(uint64_t va, uint64_t span)
    {
        // AME_RETIRE_OVERWRITTEN=0 keeps overwritten images (to rule the retirement out when chasing a fault).
        static const bool enabled = [] {
            const char* v = std::getenv("AME_RETIRE_OVERWRITTEN");
            return !(v && v[0] == '0');
        }();
        if (!enabled || va > UINT64_MAX - span)
        {
            return;
        }
        const uint64_t end = va + span;
        auto overwritten = [&](const VkGuestImage& img) {
            const uint64_t img_span = std::max<uint64_t>({img.upload_bytes, img.guest_span, 1u});
            const uint64_t img_end = img.desc.va > UINT64_MAX - img_span ? UINT64_MAX : img.desc.va + img_span;
            return img.desc.va < end && img_end > va && isStaleLocked(img);
        };
        const size_t before = overwritten_images_.size();
        const uint64_t from = va > max_small_guest_span_ ? va - max_small_guest_span_ : 0;
        for (auto it = images_.lower_bound(from); it != images_.end() && it->first < end; ++it)
        {
            if (it->second->guest_span <= kLargeImageSpan && overwritten(*it->second))
            {
                overwritten_images_.insert(it->second.get());
            }
        }
        for (VkGuestImage* img : large_images_)
        {
            if (overwritten(*img))
            {
                overwritten_images_.insert(img);
            }
        }
        if (overwritten_images_.size() != before)
        {
            overwritten_pending_.store(true, std::memory_order_release);
        }
    }

    void VkImageCache::retireOverwrittenLocked()
    {
        // Last frame's images get their queue marks now: a submission still being recorded when they left the map
        // has been submitted since.
        if (!overwritten_retired_.empty())
        {
            Retired r{};
            r.images = std::move(overwritten_retired_);
            overwritten_retired_.clear();
            r.marks = vk_.queueMarks();
            retired_.push_back(std::move(r));
        }
        if (overwritten_images_.empty())
        {
            return;
        }
        std::vector<std::pair<uint64_t, uint64_t>> retired_vas;
        // An image uploaded again since it was noted is still in use through some descriptor: retiring it would
        // only have that descriptor create it again (a driver free and allocation each time).
        std::vector<VkGuestImage*> targets;
        for (VkGuestImage* img : overwritten_images_)
        {
            if (isStaleLocked(*img))
            {
                targets.push_back(img);
            }
        }
        overwritten_images_.clear();
        const size_t before = overwritten_retired_.size();
        for (VkGuestImage* target : targets)
        {
            retireImagePtrLocked(target, overwritten_retired_, retired_vas);
        }
        retired_overwritten_.fetch_add(overwritten_retired_.size() - before, std::memory_order_relaxed);
        overwritten_log_count_ += overwritten_retired_.size() - before;
        if (const auto now = std::chrono::steady_clock::now(); now - overwritten_log_time_ >= std::chrono::seconds(10))
        {
            AME_LOG_INFO("d3d12_xs", "overwritten images retired: %llu in the last %.0f s (%zu live images)",
                         static_cast<unsigned long long>(overwritten_log_count_),
                         std::chrono::duration<double>(now - overwritten_log_time_).count(), images_.size());
            overwritten_log_count_ = 0;
            overwritten_log_time_ = now;
        }
        generation_.fetch_add(1, std::memory_order_relaxed);
        for (const auto& [r_va, r_span] : retired_vas)
        {
            const uint64_t new_gen = replace_generation_.fetch_add(1, std::memory_order_release) + 1u;
            noteRetiredImageRangeLocked(new_gen, r_va, r_span);
        }
        // Back for the next frame's first step even when nothing new is noted by then.
        overwritten_pending_.store(true, std::memory_order_release);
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
