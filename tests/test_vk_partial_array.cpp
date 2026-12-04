// A streamed texture array whose top level is not mapped yet: every array slice holds a whole mip chain, so the
// bytes from level 1 of the first slice to level 1 of the last take in the unmapped level 0 of the slices between.
// The levels that are mapped must still be loaded, slice by slice (in game: BC5 arrays of character skin read
// zero, so faces and hands rendered black until the top level streamed in). A two-slice tiled R8 array in 4 KiB
// Morton blocks, detiled on the CPU and on the GPU; then level 0 maps and the whole image is loaded. Runs on the
// default GPU and on AMD (AME_VK_DEVICE=AMD); skips (77) without a usable Vulkan device.

#include "common/config.hpp"
#include "xbox/d3d12/texture_layout.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace
{
    using namespace ame;
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr uint32_t kWidth = 256;
    constexpr uint32_t kHeight = 128;
    constexpr uint32_t kMips = 3;
    constexpr uint32_t kLayers = 2;
    constexpr uint32_t kBlockBits = 12; // 4 KiB blocks of 64x64 R8 elements
    constexpr uint32_t kBlockSide = 64;

    // Readback: level m of slice s at kReadOffset[m] + s * kReadLevelBytes[m].
    constexpr std::array<uint64_t, kMips> kReadLevelBytes{kWidth * kHeight, (kWidth / 2) * (kHeight / 2),
                                                          (kWidth / 4) * (kHeight / 4)};
    constexpr std::array<uint64_t, kMips> kReadOffset{0, kReadLevelBytes[0] * kLayers,
                                                      (kReadLevelBytes[0] + kReadLevelBytes[1]) * kLayers};
    constexpr uint64_t kReadBytes = (kReadLevelBytes[0] + kReadLevelBytes[1] + kReadLevelBytes[2]) * kLayers;

    SwizzlePattern mortonPattern()
    {
        SwizzlePattern p{};
        p.block_bits = kBlockBits;
        p.x_bits = 6;
        p.y_bits = 6;
        for (uint32_t b = 0; b < 6; ++b)
        {
            p.x_offset[b] = static_cast<uint16_t>(1u << (2 * b));
            p.y_offset[b] = static_cast<uint16_t>(1u << (2 * b + 1));
        }
        return p;
    }

    TextureLayout arrayLayout(const SwizzlePattern& pattern)
    {
        TextureLayout l{};
        l.bytes_per_element = 1;
        l.mips = kMips;
        l.planes = 1;
        l.base_alignment = uint64_t{1} << kBlockBits;
        uint64_t offset = 0;
        for (uint32_t m = 0; m < kMips; ++m)
        {
            TextureLayout::Mip& lm = l.mip_levels[m];
            const uint32_t pitch = std::max(kWidth >> m, kBlockSide);
            const uint32_t rows = std::max(kHeight >> m, kBlockSide);
            lm.offset = offset;
            lm.size = uint64_t{pitch} * rows;
            lm.slice_2d_bytes = lm.size;
            lm.pitch_bytes = pitch;
            lm.pitch_elements = pitch;
            lm.padded_height_elements = rows;
            lm.swizzle_mode = 5; // 4KB_S
            lm.swizzle = &pattern;
            offset += lm.size;
        }
        l.array_slice_bytes = offset;
        l.size = offset * kLayers;
        return l;
    }

    int fail(const char* variant, const char* what)
    {
        std::fprintf(stderr, "[FAIL] %s: %s\n", variant, what);
        return 1;
    }

    struct HostBuffer
    {
        VkBackend* vk{nullptr};
        VkBuffer buffer{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        uint8_t* mapped{nullptr};

        bool create(VkBackend& backend, VkDeviceSize size)
        {
            vk = &backend;
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = size;
            bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            if (vkCreateBuffer(vk->device(), &bci, nullptr, &buffer) != VK_SUCCESS)
            {
                return false;
            }
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(vk->device(), buffer, &req);
            VkMemoryAllocRequest ar{};
            ar.requirements = req;
            ar.required_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            ar.priority = memory_priority::kStaging;
            memory = vk->allocateMemory(ar).memory;
            void* p = nullptr;
            if (memory == VK_NULL_HANDLE || vkBindBufferMemory(vk->device(), buffer, memory, 0) != VK_SUCCESS ||
                vkMapMemory(vk->device(), memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS)
            {
                return false;
            }
            mapped = static_cast<uint8_t*>(p);
            return true;
        }

        ~HostBuffer()
        {
            if (buffer != VK_NULL_HANDLE)
            {
                vkDestroyBuffer(vk->device(), buffer, nullptr);
            }
            if (memory != VK_NULL_HANDLE)
            {
                vkFreeMemory(vk->device(), memory, nullptr);
            }
        }
    };

    // Prepares the image as a translation would and reads every level of every slice back.
    bool uploadAndRead(VkBackend& vk, VkImageCache& images, VkGuestImage& img, HostBuffer& back, bool cpu_detile)
    {
        images.nextSubmission();
        VkQueueState& q = vk.universalQueue();
        uint64_t submitted = 0;
        {
            std::lock_guard lock(q.submit_mutex);
            VkCommandBuffer cb = vk.beginCommands(q);
            if (cb == VK_NULL_HANDLE)
            {
                return false;
            }
            std::vector<std::function<void()>> before;
            std::vector<std::function<void()>> after;
            VkImageCache::PrepareSplit split{};
            split.allow_cpu_detile = cpu_detile;
            split.before_submission = &before;
            const std::pair<VkGuestImage*, bool> item{&img, true};
            {
                std::lock_guard il(images.mutex());
                images.prepareBatch(cb, std::span(&item, 1), &after, &split);
            }
            for (const auto& fn : before)
            {
                fn();
            }
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            VkDependencyInfo di{};
            di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            di.memoryBarrierCount = 1;
            di.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cb, &di);
            std::array<VkBufferImageCopy, kMips> copies{};
            for (uint32_t m = 0; m < kMips; ++m)
            {
                copies[m].bufferOffset = kReadOffset[m];
                copies[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, kLayers};
                copies[m].imageExtent = {kWidth >> m, kHeight >> m, 1};
            }
            vkCmdCopyImageToBuffer(cb, img.image, VK_IMAGE_LAYOUT_GENERAL, back.buffer, kMips, copies.data());
            vkEndCommandBuffer(cb);
            submitted = vk.submit(q, std::span(&cb, 1), {}, {}, [&vk, &q, cb, after = std::move(after)]() {
                for (const auto& fn : after)
                {
                    fn();
                }
                vk.freeCommands(q, cb);
            });
        }
        if (submitted == 0 || !vk.waitValue(q, submitted, 5'000'000'000ull))
        {
            return false;
        }
        std::lock_guard lock(q.submit_mutex);
        vk.collect(q);
        return true;
    }

    // Whether level `mip` of slice `slice` read back equals guest memory.
    bool levelEquals(const HostBuffer& back, const TextureLayout& l, const uint8_t* guest, uint32_t mip,
                     uint32_t slice)
    {
        const uint32_t w = kWidth >> mip;
        const uint32_t h = kHeight >> mip;
        const uint8_t* level = back.mapped + kReadOffset[mip] + slice * kReadLevelBytes[mip];
        for (uint32_t y = 0; y < h; ++y)
        {
            for (uint32_t x = 0; x < w; ++x)
            {
                if (level[uint64_t{y} * w + x] != guest[l.elementOffset(mip, x, y, slice)])
                {
                    return false;
                }
            }
        }
        return true;
    }

    int runVariant(VkBackend& vk, const TextureLayout& layout, const char* name, bool cpu_detile)
    {
        void* raw = nullptr;
        if (posix_memalign(&raw, 65536, layout.size) != 0 || !raw)
        {
            return fail(name, "posix_memalign");
        }
        std::unique_ptr<void, decltype(&std::free)> guard(raw, &std::free);
        auto* guest = static_cast<uint8_t*>(raw);
        for (uint64_t i = 0; i < layout.size; ++i)
        {
            guest[i] = static_cast<uint8_t>(1u + i * 7u + i / 4096u);
        }
        const uint64_t va = reinterpret_cast<uint64_t>(raw);

        // Level 0 of every slice unmapped until `top_mapped`.
        bool top_mapped = false;
        auto unmapped = [&](uint64_t a, uint64_t b) {
            for (uint32_t s = 0; s < kLayers && !top_mapped; ++s)
            {
                const uint64_t lo = va + s * layout.array_slice_bytes;
                const uint64_t hi = lo + layout.mip_levels[0].size;
                if (a < hi && b > lo)
                {
                    return true;
                }
            }
            return false;
        };
        VkImageCache images(vk);
        images.setMappingQuery([&](uint64_t a, uint64_t size) {
            if (!unmapped(a, a + size))
            {
                return VkImageCache::RangeMapping::full;
            }
            for (uint64_t p = a; p < a + size; p += 4096)
            {
                if (!unmapped(p, p + 4096))
                {
                    return VkImageCache::RangeMapping::partial;
                }
            }
            return VkImageCache::RangeMapping::unmapped;
        });

        VkImageDesc desc{};
        desc.va = va;
        desc.type = VK_IMAGE_TYPE_2D;
        desc.format = VK_FORMAT_R8_UNORM;
        desc.width = kWidth;
        desc.height = kHeight;
        desc.mips = kMips;
        desc.layers = kLayers;
        desc.texel_bytes = 1;
        desc.layout = &layout;
        VkGuestImage* img = images.acquire(desc, ImageRole::sampled);
        HostBuffer back;
        if (!img || !back.create(vk, kReadBytes))
        {
            return fail(name, "image / readback buffer");
        }
        if (!uploadAndRead(vk, images, *img, back, cpu_detile))
        {
            return fail(name, "submission");
        }
        for (uint32_t s = 0; s < kLayers; ++s)
        {
            for (uint32_t m = 1; m < kMips; ++m)
            {
                if (!levelEquals(back, layout, guest, m, s))
                {
                    std::fprintf(stderr, "[FAIL] %s: level %u of slice %u, mapped, was not loaded\n", name, m, s);
                    return 1;
                }
            }
        }

        top_mapped = true;
        for (uint32_t s = 0; s < kLayers; ++s)
        {
            images.mappingChanged(va + s * layout.array_slice_bytes, layout.mip_levels[0].size);
        }
        if (!images.needsPrepare(*img, true) || !uploadAndRead(vk, images, *img, back, cpu_detile))
        {
            return fail(name, "the mapped top level did not reload the image");
        }
        for (uint32_t s = 0; s < kLayers; ++s)
        {
            for (uint32_t m = 0; m < kMips; ++m)
            {
                if (!levelEquals(back, layout, guest, m, s))
                {
                    std::fprintf(stderr, "[FAIL] %s: level %u of slice %u differs once all is mapped\n", name, m, s);
                    return 1;
                }
            }
        }
        vk.waitIdle();
        vk.forget(va, layout.size);
        return 0;
    }
} // namespace

int main()
{
    // A zero-copy UMA image reads guest memory itself; the staged upload is the one under test.
    ame::ConfigOverride settings;
    settings->vk.zero_copy_images = false;
    std::string err;
    VkConfig config{};
    config.preferred_device = ame::config().vk.device;
    auto vk = VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    const SwizzlePattern pattern = mortonPattern();
    const TextureLayout layout = arrayLayout(pattern);
    for (const bool cpu : {true, false})
    {
        const char* name = cpu ? "CPU detile" : "GPU detile";
        if (const int r = runVariant(*vk, layout, name, cpu); r != 0)
        {
            return r;
        }
    }
    std::printf("[PASS] vk_partial_array (%s)\n", vk->deviceName().c_str());
    return 0;
}
