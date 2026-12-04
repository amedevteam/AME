// A new image takes memory an image destroyed before it used (a slab range freed and carved again): what the upload
// does not write still holds the old image's bytes. Levels of a streamed texture that are not mapped yet are not
// uploaded, and the console reads unmapped pages as zero; here they showed the textures that had used the memory
// before (in game: large green and pink blocks on textures late in a run, once slabs were being reused). The image
// A at one address is uploaded (0xEE) and destroyed; B, of the same size, at another address, then takes its
// memory: wholly unmapped, its levels read zero; with level 0 unmapped and level 1 mapped, level 0 reads zero and
// level 1 its guest bytes. Copied on the CPU and through imports. Runs on the default GPU and on AMD
// (AME_VK_DEVICE=AMD); skips (77) without a usable Vulkan device.

#include "common/config.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace
{
    using namespace ame;
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr uint32_t kWidth = 256;
    constexpr uint32_t kHeight = 256;
    constexpr uint32_t kMips = 2;
    // Packed rows (no console layout): level 0, then level 1.
    constexpr std::array<uint64_t, kMips> kLevelBytes{kWidth * kHeight, (kWidth / 2) * (kHeight / 2)};
    constexpr std::array<uint64_t, kMips> kLevelOffset{0, kLevelBytes[0]};
    constexpr uint64_t kBytes = kLevelBytes[0] + kLevelBytes[1];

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

    struct Guest
    {
        std::unique_ptr<void, decltype(&std::free)> block{nullptr, &std::free};
        uint64_t va{0};

        bool create(uint8_t fill)
        {
            void* raw = nullptr;
            if (posix_memalign(&raw, 65536, kBytes) != 0 || !raw)
            {
                return false;
            }
            block.reset(raw);
            std::memset(raw, fill, kBytes);
            va = reinterpret_cast<uint64_t>(raw);
            return true;
        }
    };

    VkImageDesc descAt(uint64_t va)
    {
        VkImageDesc desc{};
        desc.va = va;
        desc.type = VK_IMAGE_TYPE_2D;
        desc.format = VK_FORMAT_R8_UNORM;
        desc.width = kWidth;
        desc.height = kHeight;
        desc.mips = kMips;
        desc.texel_bytes = 1;
        return desc;
    }

    // Prepares the image as a translation would and reads both levels back.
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
                copies[m].bufferOffset = kLevelOffset[m];
                copies[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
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

    // Whether every byte of level `mip` read back is `value`.
    bool levelIs(const HostBuffer& back, uint32_t mip, uint8_t value)
    {
        const uint8_t* level = back.mapped + kLevelOffset[mip];
        for (uint64_t i = 0; i < kLevelBytes[mip]; ++i)
        {
            if (level[i] != value)
            {
                return false;
            }
        }
        return true;
    }

    struct Placement
    {
        VkDeviceMemory memory{VK_NULL_HANDLE};
        VkDeviceSize offset{0};
    };

    // Uploads image A (every byte 0xEE) and destroys it; returns where its memory was.
    bool useAndDestroy(VkBackend& vk, VkImageCache& images, const Guest& a, HostBuffer& back, bool cpu_detile,
                       Placement& where)
    {
        VkGuestImage* img = nullptr;
        {
            std::lock_guard il(images.mutex());
            img = images.acquire(descAt(a.va), ImageRole::sampled);
        }
        if (!img || !uploadAndRead(vk, images, *img, back, cpu_detile) || !levelIs(back, 0, 0xEE) ||
            !levelIs(back, 1, 0xEE))
        {
            return false;
        }
        where = {img->memory, img->memory_offset};
        {
            std::lock_guard il(images.mutex());
            images.forget(a.va, kBytes);
        }
        // The next frame gives the retired image the queue marks it waits for; once they pass, the next forget()
        // destroys it and frees its range.
        images.nextFrame();
        vk.waitIdle();
        std::lock_guard il(images.mutex());
        images.forget(a.va, kBytes);
        return true;
    }

    int runVariant(VkBackend& vk, const char* name, bool cpu_detile, bool level1_mapped)
    {
        Guest a;
        Guest b;
        HostBuffer back;
        if (!a.create(0xEE) || !b.create(0x5A) || !back.create(vk, kBytes))
        {
            return fail(name, "guest memory / readback buffer");
        }
        VkImageCache images(vk);
        // B's level 0 is never mapped; its level 1 is when `level1_mapped`.
        images.setMappingQuery([&](uint64_t va, uint64_t size) {
            const uint64_t level0_end = b.va + kLevelBytes[0];
            const uint64_t end = b.va + kBytes;
            if (va + size <= b.va || va >= end)
            {
                return VkImageCache::RangeMapping::full;
            }
            if (!level1_mapped || (va < level0_end && va + size <= level0_end))
            {
                return VkImageCache::RangeMapping::unmapped;
            }
            return va >= level0_end ? VkImageCache::RangeMapping::full : VkImageCache::RangeMapping::partial;
        });

        Placement was{};
        if (!useAndDestroy(vk, images, a, back, cpu_detile, was))
        {
            return fail(name, "image A was not uploaded");
        }
        VkGuestImage* img = nullptr;
        {
            std::lock_guard il(images.mutex());
            img = images.acquire(descAt(b.va), ImageRole::sampled);
        }
        if (!img)
        {
            return fail(name, "image B");
        }
        if (img->memory != was.memory || img->memory_offset != was.offset)
        {
            // Not the case under test: B's memory is not A's.
            std::printf("[NOTE] %s: image B did not take image A's memory\n", name);
        }
        std::memset(back.mapped, 0xCC, kBytes);
        if (!uploadAndRead(vk, images, *img, back, cpu_detile))
        {
            return fail(name, "submission");
        }
        if (!levelIs(back, 0, 0))
        {
            std::fprintf(stderr, "[FAIL] %s: unmapped level 0 reads 0x%02X (image A's bytes are 0xEE), not zero\n",
                         name, back.mapped[kLevelOffset[0]]);
            return 1;
        }
        if (!levelIs(back, 1, level1_mapped ? 0x5A : 0))
        {
            std::fprintf(stderr, "[FAIL] %s: level 1 reads 0x%02X, not 0x%02X\n", name, back.mapped[kLevelOffset[1]],
                         level1_mapped ? 0x5A : 0);
            return 1;
        }
        vk.waitIdle();
        vk.forget(a.va, kBytes);
        vk.forget(b.va, kBytes);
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
    for (const bool cpu : {true, false})
    {
        for (const bool partial : {false, true})
        {
            const std::string name = std::string(cpu ? "CPU copy" : "import copy") +
                                     (partial ? ", level 0 unmapped" : ", all unmapped");
            if (const int r = runVariant(*vk, name.c_str(), cpu, partial); r != 0)
            {
                return r;
            }
        }
    }
    std::printf("[PASS] vk_image_stale_memory (%s)\n", vk->deviceName().c_str());
    return 0;
}
