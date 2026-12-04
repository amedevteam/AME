// VkImageCache image memory under streaming churn:
//  1. What the driver asks for: dedicated allocation preferred / required, size and alignment, for the kinds of
//     image the title makes (printed).
//  2. Rounds of a texture-streaming mix (BC textures of 32-2048 texels a side with mips) made in batches off the
//     lock as bindless syncs make them (acquireOrPlan, createImage, reserveMemoryLocked, bindImage, createView,
//     publishLocked), plus render targets and depth buffers through acquire() under the lock as translations make
//     them; each round forgets half of them, reaps and makes as many again. Prints the time per image by step, the
//     driver calls (allocations under the lock, off it and ahead, frees, views) and the memory held per live byte.
//     Checks every image is made and, on discrete GPUs, that images share allocations (at most one driver
//     allocation per 16 images).
//  3. A forgotten image a gated submission still uses keeps its memory: images made before the submission completes
//     never overlap its range (the _vvl run also traps on a use of a destroyed object).
// Runs on the default GPU, on AMD (AME_VK_DEVICE=AMD) and under validation; skips (77) without a usable device.

#include "check.hpp"
#include "common/config.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdio>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace
{
    using namespace ame::xbox::d3d12;
    using Clock = std::chrono::steady_clock;

    constexpr int kSkip = 77;
    constexpr uint64_t kVaBase = 0x100000000ull;
    constexpr uint64_t kVaStride = 0x2000000ull; // above the largest image's footprint
    constexpr int kTextures = 600;               // live after each round
    constexpr int kRounds = 4;
    constexpr int kBatch = 100; // images per bindless sync

    double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

    // A BC texture with its mip chain: sides 32-2048 (smaller ones more often), square or 2:1.
    VkImageDesc textureDesc(uint64_t slot, std::mt19937_64& rng)
    {
        static constexpr std::array<uint32_t, 7> kWeights{10, 15, 20, 20, 17, 12, 6};
        uint32_t pick = static_cast<uint32_t>(rng() % 100);
        uint32_t level = 0;
        while (pick >= kWeights[level])
        {
            pick -= kWeights[level];
            ++level;
        }
        const bool bc1 = rng() % 2 != 0;
        VkImageDesc d{};
        d.va = kVaBase + slot * kVaStride;
        d.type = VK_IMAGE_TYPE_2D;
        d.format = bc1 ? VK_FORMAT_BC1_RGBA_UNORM_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK;
        d.texel_bytes = bc1 ? 8 : 16;
        d.block_compressed = true;
        d.width = 32u << level;
        d.height = rng() % 3 == 0 ? d.width / 2 : d.width;
        d.mips = 32u - static_cast<uint32_t>(std::countl_zero(std::max(d.width, d.height)));
        return d;
    }

    VkImageDesc targetDesc(uint64_t slot, VkFormat format, uint32_t texel_bytes, uint32_t width, uint32_t height)
    {
        VkImageDesc d{};
        d.va = kVaBase + slot * kVaStride;
        d.type = VK_IMAGE_TYPE_2D;
        d.format = format;
        d.texel_bytes = texel_bytes;
        d.width = width;
        d.height = height;
        d.writable = true;
        return d;
    }

    // 1.
    void probeDedicated(VkBackend& vk)
    {
        struct Kind
        {
            const char* name;
            VkFormat format;
            uint32_t width, height, mips;
            VkImageUsageFlags usage;
            VkImageCreateFlags flags;
        };
        constexpr VkImageUsageFlags kSampled =
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        constexpr VkImageUsageFlags kColor =
            kSampled | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        constexpr VkImageCreateFlags kMutable =
            VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        const std::array<Kind, 6> kinds{{
            {"BC7 256x256 mips", VK_FORMAT_BC7_UNORM_BLOCK, 256, 256, 9, kSampled, 0},
            {"BC7 2048x2048 mips", VK_FORMAT_BC7_UNORM_BLOCK, 2048, 2048, 12, kSampled, 0},
            {"RGBA8 512x512 colour", VK_FORMAT_R8G8B8A8_UNORM, 512, 512, 1, kColor, kMutable},
            {"RGBA8 1920x1080 colour", VK_FORMAT_R8G8B8A8_UNORM, 1920, 1080, 1, kColor, kMutable},
            {"D32 1920x1080 depth", VK_FORMAT_D32_SFLOAT, 1920, 1080, 1,
             kSampled | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, 0},
            {"RGBA16F 3840x2160 colour", VK_FORMAT_R16G16B16A16_SFLOAT, 3840, 2160, 1, kColor, kMutable},
        }};
        for (const Kind& k : kinds)
        {
            VkImageCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ci.flags = k.flags;
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = k.format;
            ci.extent = {k.width, k.height, 1};
            ci.mipLevels = k.mips;
            ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_OPTIMAL;
            ci.usage = k.usage;
            VkImage image = VK_NULL_HANDLE;
            if (vkCreateImage(vk.device(), &ci, nullptr, &image) != VK_SUCCESS)
            {
                std::printf("[INFO]   %-26s not supported\n", k.name);
                continue;
            }
            VkImageMemoryRequirementsInfo2 mri{};
            mri.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2;
            mri.image = image;
            VkMemoryDedicatedRequirements ded{};
            ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
            VkMemoryRequirements2 mr2{};
            mr2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
            mr2.pNext = &ded;
            vkGetImageMemoryRequirements2(vk.device(), &mri, &mr2);
            std::printf("[INFO]   %-26s %8.2f MiB align %6llu types 0x%x dedicated: prefers %u requires %u\n", k.name,
                        static_cast<double>(mr2.memoryRequirements.size) / (1 << 20),
                        static_cast<unsigned long long>(mr2.memoryRequirements.alignment),
                        mr2.memoryRequirements.memoryTypeBits, ded.prefersDedicatedAllocation,
                        ded.requiresDedicatedAllocation);
            vkDestroyImage(vk.device(), image, nullptr);
        }
    }

    struct Steps
    {
        double plan{0}, create{0}, reserve{0}, bind{0}, view{0}, publish{0}, locked_acquire{0};
        uint64_t textures{0}, targets{0};
    };

    struct Planned
    {
        std::optional<VkImageCache::ImageBuild> build;
        std::optional<VkImageCache::ViewRequest> request;
        VkImageView made{VK_NULL_HANDLE};
    };

    // One bindless sync's worth of new textures, made as makeDeferredLocked makes them.
    bool makeBatch(VkImageCache& images, std::span<const VkImageDesc> descs, Steps& s)
    {
        std::vector<Planned> work(descs.size());
        auto t = Clock::now();
        {
            std::lock_guard il(images.mutex());
            for (size_t i = 0; i < descs.size(); ++i)
            {
                Planned& p = work[i];
                REQUIRE(images.acquireOrPlan(descs[i], ImageRole::sampled, p.build) == nullptr && p.build);
                p.request = images.viewRequestLocked(*p.build->img, VK_IMAGE_VIEW_TYPE_2D, descs[i].format, 0u,
                                                     VkComponentMapping{}, 0u, descs[i].mips, 0u, 1u);
                REQUIRE(p.request);
                p.build->unlocked = true;
            }
            images.pin();
        }
        s.plan += msSince(t);
        t = Clock::now();
        for (Planned& p : work)
        {
            images.createImage(*p.build);
        }
        s.create += msSince(t);
        t = Clock::now();
        {
            std::lock_guard il(images.mutex());
            for (Planned& p : work)
            {
                images.reserveMemoryLocked(*p.build);
            }
        }
        s.reserve += msSince(t);
        for (Planned& p : work)
        {
            t = Clock::now();
            images.bindImage(*p.build);
            s.bind += msSince(t);
            t = Clock::now();
            REQUIRE(!p.build->failed);
            p.made = images.createView(p.build->img->image, *p.request);
            s.view += msSince(t);
        }
        t = Clock::now();
        std::lock_guard il(images.mutex());
        images.unpin();
        for (Planned& p : work)
        {
            if (p.made != VK_NULL_HANDLE)
            {
                p.build->img->views.emplace(p.request->key, p.made);
            }
            REQUIRE(images.publishLocked(*p.build) != nullptr);
        }
        s.publish += msSince(t);
        s.textures += descs.size();
        return true;
    }

    // 2.
    bool churn(VkBackend& vk)
    {
        VkImageCache images(vk);
        std::mt19937_64 rng(3);
        Steps s{};
        std::vector<VkImageDesc> live;
        uint64_t next_slot = 0;
        (void)images.takeDriverCalls();
        const auto t_all = Clock::now();
        for (int round = 0; round < kRounds; ++round)
        {
            if (round != 0)
            {
                // Streamed out: half of the textures go, retired as resources the title destroyed.
                std::shuffle(live.begin(), live.end(), rng);
                std::lock_guard il(images.mutex());
                for (size_t i = live.size() / 2; i < live.size(); ++i)
                {
                    images.forget(live[i].va, kVaStride);
                }
                live.resize(live.size() / 2);
                images.forget(1u, 1u); // reaps them: nothing used them
            }
            std::vector<VkImageDesc> fresh;
            while (live.size() + fresh.size() < kTextures)
            {
                fresh.push_back(textureDesc(next_slot++, rng));
            }
            for (size_t i = 0; i < fresh.size(); i += kBatch)
            {
                const size_t n = std::min<size_t>(kBatch, fresh.size() - i);
                REQUIRE(makeBatch(images, std::span(fresh).subspan(i, n), s));
            }
            live.insert(live.end(), fresh.begin(), fresh.end());
            // A frame's render targets, made again each round as after a resolution change.
            const std::array<VkImageDesc, 3> targets{
                targetDesc(next_slot++, VK_FORMAT_R8G8B8A8_UNORM, 4, 1920, 1080),
                targetDesc(next_slot++, VK_FORMAT_D32_SFLOAT, 4, 1920, 1080),
                targetDesc(next_slot++, VK_FORMAT_R16G16B16A16_SFLOAT, 8, 640, 360),
            };
            for (const VkImageDesc& d : targets)
            {
                const auto t = Clock::now();
                std::lock_guard il(images.mutex());
                REQUIRE(images.acquire(d, ImageRole::target) != nullptr);
                s.locked_acquire += msSince(t);
                ++s.targets;
            }
            images.nextFrame();
        }
        const double all_ms = msSince(t_all);
        const VkImageCache::DriverCallStats calls = images.takeDriverCalls();
        VkImageCache::MemoryStats m{};
        {
            std::lock_guard il(images.mutex());
            m = images.memoryStatsLocked();
        }
        const double n = static_cast<double>(s.textures);
        const auto us = [&](double ms) { return ms * 1000.0 / n; };
        std::printf("[INFO] %s: %llu textures in batches of %d off the lock, %llu targets under it, %d rounds, "
                    "%.0f ms\n",
                    vk.deviceName().c_str(), static_cast<unsigned long long>(s.textures), kBatch,
                    static_cast<unsigned long long>(s.targets), kRounds, all_ms);
        std::printf("[INFO]   per texture: plan %.1f us, create %.1f, reserve (under the lock) %.1f, bind %.1f, view "
                    "%.1f, publish %.1f; per target under the lock %.0f us\n",
                    us(s.plan), us(s.create), us(s.reserve), us(s.bind), us(s.view), us(s.publish),
                    s.locked_acquire * 1000.0 / static_cast<double>(s.targets));
        const auto call = [](const std::pair<uint64_t, double>& c) {
            return std::to_string(c.first) + " (" + std::to_string(static_cast<int>(c.second + 0.5)) + " ms)";
        };
        std::printf("[INFO]   driver calls: allocations under the lock %s, off it %s, ahead %s; frees %s; views "
                    "under the lock %s, off it %s\n",
                    call(calls.allocs_locked).c_str(), call(calls.allocs_unlocked).c_str(),
                    call(calls.allocs_ahead).c_str(), call(calls.frees).c_str(), call(calls.views_locked).c_str(),
                    call(calls.views_unlocked).c_str());
        const uint64_t live_bytes = m.suballocated_bytes + m.dedicated_bytes;
        const uint64_t held = m.local_block_bytes + m.host_block_bytes + m.dedicated_bytes;
        std::printf("[INFO]   memory: %llu images in blocks (%.0f MiB), %llu with their own (%.0f MiB); blocks "
                    "device-local %llu (%.0f MiB, %.0f free), host %llu (%.0f MiB, %.0f free), %llu ready; held/live "
                    "%.3f\n",
                    static_cast<unsigned long long>(m.suballocated), static_cast<double>(m.suballocated_bytes) / (1 << 20),
                    static_cast<unsigned long long>(m.dedicated), static_cast<double>(m.dedicated_bytes) / (1 << 20),
                    static_cast<unsigned long long>(m.local_blocks), static_cast<double>(m.local_block_bytes) / (1 << 20),
                    static_cast<double>(m.local_block_free) / (1 << 20), static_cast<unsigned long long>(m.host_blocks),
                    static_cast<double>(m.host_block_bytes) / (1 << 20),
                    static_cast<double>(m.host_block_free) / (1 << 20), static_cast<unsigned long long>(m.ready_blocks),
                    live_bytes ? static_cast<double>(held) / static_cast<double>(live_bytes) : 0.0);
        CHECK(m.suballocated + m.dedicated >= static_cast<uint64_t>(kTextures));
        if (!vk.isIntegratedGpu())
        {
            const uint64_t allocs = calls.allocs_locked.first + calls.allocs_unlocked.first + calls.allocs_ahead.first;
            CHECK(allocs * 16 <= s.textures + s.targets);
        }
        vk.waitIdle();
        std::printf("[PASS] streaming churn\n");
        return true;
    }

    // 3.
    bool inFlightKept(VkBackend& vk)
    {
        VkImageCache images(vk);
        const VkImageDesc d = targetDesc(0, VK_FORMAT_R8G8B8A8_UNORM, 4, 512, 512);
        VkGuestImage* img = nullptr;
        {
            std::lock_guard il(images.mutex());
            img = images.acquire(d, ImageRole::sampled);
        }
        REQUIRE(img);
        const VkDeviceMemory memory = img->memory;
        const VkDeviceSize begin = img->memory_offset;
        const VkDeviceSize end = begin + img->memory_bytes;
        VkSemaphoreTypeCreateInfo ti{};
        ti.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        si.pNext = &ti;
        VkSemaphore gate = VK_NULL_HANDLE;
        REQUIRE(vkCreateSemaphore(vk.device(), &si, nullptr, &gate) == VK_SUCCESS);
        uint64_t value = 0;
        {
            VkQueueState& q = vk.universalQueue();
            std::lock_guard lock(q.submit_mutex);
            VkCommandBuffer cb = vk.beginCommands(q);
            REQUIRE(cb != VK_NULL_HANDLE);
            {
                std::lock_guard il(images.mutex());
                images.prepare(cb, *img, false);
                images.referenced(cb, *img);
            }
            const VkClearColorValue color{};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(cb, img->image, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &range);
            vkEndCommandBuffer(cb);
            const std::pair<VkSemaphore, uint64_t> wait{gate, 1};
            value = vk.submit(q, std::span(&cb, 1), std::span(&wait, 1), {},
                              [&vk, &q, cb]() { vk.freeCommands(q, cb); });
        }
        REQUIRE(value != 0);
        bool overlapped = false;
        {
            std::lock_guard il(images.mutex());
            images.forget(d.va, kVaStride);
        }
        for (uint64_t i = 1; i <= 64; ++i)
        {
            images.nextFrame();
            std::lock_guard il(images.mutex());
            images.forget(1u, 1u);
            VkGuestImage* other = images.acquire(targetDesc(i, VK_FORMAT_R8G8B8A8_UNORM, 4, 512, 512),
                                                 ImageRole::sampled);
            REQUIRE(other);
            overlapped |= other->memory == memory && other->memory_offset < end &&
                          begin < other->memory_offset + other->memory_bytes;
        }
        VkSemaphoreSignalInfo sig{};
        sig.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        sig.semaphore = gate;
        sig.value = 1;
        vkSignalSemaphore(vk.device(), &sig);
        const bool done = vk.waitValue(vk.universalQueue(), value, 10'000'000'000ull);
        {
            std::lock_guard lock(vk.universalQueue().submit_mutex);
            vk.collect(vk.universalQueue());
        }
        vkDestroySemaphore(vk.device(), gate, nullptr);
        REQUIRE(done);
        CHECK(!overlapped);
        vk.waitIdle();
        std::printf("[PASS] a forgotten image in flight keeps its memory\n");
        return true;
    }
} // namespace

int main()
{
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
    std::printf("[INFO] %s memory requirements:\n", vk->deviceName().c_str());
    probeDedicated(*vk);
    churn(*vk);
    inFlightKept(*vk);
    vk->waitIdle();
    if (g_failures != 0)
    {
        return 1;
    }
    std::printf("[PASS] vk_image_churn (%s)\n", vk->deviceName().c_str());
    return 0;
}
