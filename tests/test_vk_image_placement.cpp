// Where VkImageCache puts images once device-local usage is at its budget (capped with
// VkBackend::setDeviceBudgetCap):
//  1. A sampled image takes free space in a device-local block of another bucket (a block of small images) before it
//     goes to host memory: that space is VRAM held already.
//  2. A host block three quarters free whose images fit in the other host blocks drains into them, also when a
//     bindless heap holds its images (VkImageCache::setReferencedQuery): a held image leaves the map but stays alive
//     until no slot views it, the image made again for its address goes to another block, and the drained block is
//     freed once its images are destroyed.
// Runs on the default GPU and on AMD (AME_VK_DEVICE=AMD); skips (77) without a usable device.

#include "check.hpp"
#include "common/config.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace
{
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr uint64_t kStride = 1ull << 20; // guest bytes per image
    constexpr uint64_t kImages = 64;

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };

    // Guest memory the images' addresses point into (never uploaded: placement alone is under test).
    struct Guest
    {
        std::unique_ptr<uint8_t[], AlignedFree> bytes{
            static_cast<uint8_t*>(std::aligned_alloc(64 * 1024, kStride * kImages))};
        uint64_t va(uint64_t i) const { return reinterpret_cast<uint64_t>(bytes.get()) + i * kStride; }
    };

    VkImageDesc descOf(uint64_t va, uint32_t side)
    {
        VkImageDesc d{};
        d.va = va;
        d.type = VK_IMAGE_TYPE_2D;
        d.format = VK_FORMAT_R8G8B8A8_UNORM;
        d.width = side;
        d.height = side;
        d.texel_bytes = 4;
        return d;
    }

    VkGuestImage* acquire(VkImageCache& images, uint64_t va, uint32_t side)
    {
        std::lock_guard il(images.mutex());
        return images.acquire(descOf(va, side), ImageRole::sampled);
    }

    void atBudget(VkBackend& vk)
    {
        vk.setDeviceBudgetCap(std::nullopt);
        vk.setDeviceBudgetCap(vk.queryMemoryBudget(true).device_usage);
    }

    void frames(VkImageCache& images, uint64_t n)
    {
        for (uint64_t i = 0; i < n; ++i)
        {
            images.nextFrame();
        }
    }

    // 1. Free space in a block of small images takes a larger image that would otherwise go to host memory.
    bool otherBucket(VkBackend& vk)
    {
        Guest g;
        VkImageCache images(vk);
        vk.setDeviceBudgetCap(std::nullopt);
        VkGuestImage* small = acquire(images, g.va(0), 64); // 16 KiB: the small images' bucket
        REQUIRE(small && small->slab);
        if (!small->device_local)
        {
            std::printf("[INFO] %s put a small image in host memory under the budget; not checked\n",
                        vk.deviceName().c_str());
            vk.setDeviceBudgetCap(std::nullopt);
            return true;
        }
        atBudget(vk);
        VkGuestImage* large = acquire(images, g.va(1), 512); // 1 MiB: the sampled images' bucket
        vk.setDeviceBudgetCap(std::nullopt);
        REQUIRE(large);
        CHECK(large->device_local);
        CHECK(large->slab == small->slab);
        vk.waitIdle();
        std::printf("[PASS] an image over the budget takes another bucket's device-local block space\n");
        return true;
    }

    // 2. A mostly free host block drains into the other one, bindless-held images included, and is freed.
    bool drainHostBlock(VkBackend& vk)
    {
        Guest g;
        VkImageCache images(vk);
        atBudget(vk);
        // Fill host blocks until two exist: the first full, the second holding the last image.
        std::vector<VkGuestImage*> first;
        VkGuestImage* in_second = nullptr;
        for (uint64_t i = 0; i < kImages && !in_second; ++i)
        {
            VkGuestImage* img = acquire(images, g.va(i), 512);
            REQUIRE(img);
            if (img->device_local || !img->slab)
            {
                std::printf("[INFO] %s placed an image device-local over the budget; host blocks not checked\n",
                            vk.deviceName().c_str());
                vk.setDeviceBudgetCap(std::nullopt);
                return true;
            }
            if (!first.empty() && img->slab != first.front()->slab)
            {
                in_second = img;
            }
            else
            {
                first.push_back(img);
            }
        }
        REQUIRE(in_second && first.size() >= 4);
        VkImageSlab* const drained = first.front()->slab;
        VkImageSlab* const kept = in_second->slab;
        // All but one image of the first block go: it is mostly free.
        {
            std::lock_guard il(images.mutex());
            for (size_t i = 1; i < first.size(); ++i)
            {
                images.forget(first[i]->desc.va, kStride);
            }
        }
        VkGuestImage* const held = first.front();
        const uint64_t held_va = held->desc.va;
        uint64_t held_id = held->id;
        uint64_t blocks_before = 0;
        {
            std::lock_guard il(images.mutex());
            blocks_before = images.memoryStatsLocked().host_blocks;
            images.setReferencedQuery([&held_id](std::span<const uint64_t> ids, std::vector<uint8_t>& referenced) {
                for (size_t i = 0; i < ids.size(); ++i)
                {
                    referenced[i] = ids[i] == held_id ? 1u : 0u;
                }
            });
        }
        vk.waitIdle();
        frames(images, 64);
        const uint64_t old_id = held_id;
        {
            std::lock_guard il(images.mutex());
            CHECK(images.findById(held_va, old_id) == nullptr);
            CHECK(images.retiredAliveLocked(old_id));
        }
        // Its slot syncs again: the image made for it goes to the other block.
        VkGuestImage* again = acquire(images, held_va, 512);
        REQUIRE(again);
        CHECK(again->id != old_id);
        CHECK(again->slab == kept);
        CHECK(again->slab != drained);
        held_id = again->id;
        vk.waitIdle();
        frames(images, 64);
        uint64_t blocks_after = 0;
        {
            std::lock_guard il(images.mutex());
            CHECK(!images.retiredAliveLocked(old_id));
            blocks_after = images.memoryStatsLocked().host_blocks;
            images.setReferencedQuery({});
        }
        CHECK(blocks_after + 1 == blocks_before);
        vk.setDeviceBudgetCap(std::nullopt);
        vk.waitIdle();
        std::printf("[PASS] a mostly free host block drains, bindless-held images too, and is freed (%llu -> %llu)\n",
                    static_cast<unsigned long long>(blocks_before), static_cast<unsigned long long>(blocks_after));
        return true;
    }
} // namespace

int main()
{
    // Zero-copy UMA images live in guest memory; block placement is under test.
    ame::ConfigOverride settings;
    settings->vk.zero_copy_images = false;
    settings->vk.image_evict = true;
    std::string err;
    VkConfig config{};
    config.preferred_device = ame::config().vk.device;
    auto vk = VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    if (vk->queryMemoryBudget(true).device_budget == 0)
    {
        std::printf("[SKIP] %s reports no device-local budget\n", vk->deviceName().c_str());
        return kSkip;
    }
    for (bool (*run)(VkBackend&) : {otherBucket, drainHostBlock})
    {
        run(*vk);
    }
    if (g_failures != 0)
    {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] vk_image_placement (%s)\n", vk->deviceName().c_str());
    return 0;
}
