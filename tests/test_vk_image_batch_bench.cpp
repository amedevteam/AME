// Bindless syncs making their new images in batches off the locks, on five queue threads at once, as GTA 6's world
// frames do (in-game: ~580 new images and a view each per sync). Each sync plans its images under VkImageCache's lock
// and a stand-in for the bindless lock, lets go of both to create, allocate, bind and view them (memory reserved
// under the image lock), takes both back and publishes; then, before its draws would use the heap, it waits for the
// windows other syncs had open (BindlessHeapSystem::makeDeferredLocked / waitForDeferredLocked). Prints where the
// time goes: per-image driver work by step, the time the locks were held while publishing, the windows' length and
// the waits for other syncs' windows. Fails only on a setup error. Runs on the default GPU and on AMD
// (AME_VK_DEVICE=AMD); skips (77) without a usable device.

#include "common/config.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace
{
    using namespace ame::xbox::d3d12;
    using Clock = std::chrono::steady_clock;

    constexpr int kSkip = 77;
    constexpr int kQueues = 5;
    constexpr int kSyncs = 2;   // per queue thread
    constexpr int kImages = 580; // new images per sync
    constexpr uint64_t kVaBase = 0x100000000ull;
    constexpr uint64_t kVaStride = 0x40000ull; // above the largest image's footprint

    double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

    // Block-compressed textures of 32-512 texels a side with full mip chains, as most of the in-game ones are.
    VkImageDesc descFor(uint64_t index)
    {
        static constexpr std::array<std::pair<VkFormat, uint32_t>, 4> kFormats{{
            {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 8},
            {VK_FORMAT_BC3_UNORM_BLOCK, 16},
            {VK_FORMAT_BC5_UNORM_BLOCK, 16},
            {VK_FORMAT_BC7_UNORM_BLOCK, 16},
        }};
        static constexpr std::array<uint32_t, 5> kSides{32, 64, 128, 256, 512};
        VkImageDesc d{};
        d.va = kVaBase + index * kVaStride;
        d.type = VK_IMAGE_TYPE_2D;
        d.format = kFormats[index % kFormats.size()].first;
        d.texel_bytes = kFormats[index % kFormats.size()].second;
        d.block_compressed = true;
        d.width = kSides[(index / 4) % kSides.size()];
        d.height = kSides[(index / 3) % kSides.size()];
        d.mips = 32u - static_cast<uint32_t>(std::countl_zero(std::max(d.width, d.height)));
        return d;
    }

    struct Step
    {
        double ms{0.0};
        void add(Clock::time_point t) { ms += msSince(t); }
    };

    struct Stats
    {
        Step plan, create, reserve, bind, view, publish, window, wait, total;
        uint64_t images{0};
        double max_window{0.0};
        double max_wait{0.0};
        void merge(const Stats& o)
        {
            for (auto [a, b] : {std::pair{&plan, &o.plan}, {&create, &o.create}, {&reserve, &o.reserve},
                                {&bind, &o.bind}, {&view, &o.view}, {&publish, &o.publish}, {&window, &o.window},
                                {&wait, &o.wait}, {&total, &o.total}})
            {
                a->ms += b->ms;
            }
            images += o.images;
            max_window = std::max(max_window, o.max_window);
            max_wait = std::max(max_wait, o.max_wait);
        }
    };

    // The windows syncs have open, as BindlessHeapSystem keeps them.
    struct Windows
    {
        std::mutex mutex;
        std::condition_variable cv;
        uint64_t opened{0};
        std::vector<uint64_t> open;

        uint64_t begin()
        {
            std::lock_guard l(mutex);
            open.push_back(++opened);
            return opened;
        }
        void end(uint64_t ticket)
        {
            {
                std::lock_guard l(mutex);
                std::erase(open, ticket);
            }
            cv.notify_all();
        }
        // The windows open when it looked, not those opened while it waits.
        bool wait()
        {
            std::unique_lock l(mutex);
            const uint64_t seen = opened;
            auto done = [&] { return std::none_of(open.begin(), open.end(), [&](uint64_t t) { return t <= seen; }); };
            if (done())
            {
                return false;
            }
            cv.wait(l, done);
            return true;
        }
    };

    struct Planned
    {
        std::optional<VkImageCache::ImageBuild> build;
        std::optional<VkImageCache::ViewRequest> request;
        VkImageView made{VK_NULL_HANDLE};
    };

    bool sync(VkImageCache& images, std::mutex& bindless, Windows& windows, uint64_t first, Stats& s)
    {
        const auto t_total = Clock::now();
        std::unique_lock il(images.mutex());
        std::unique_lock bl(bindless);
        std::vector<Planned> work(kImages);
        auto t = Clock::now();
        for (int i = 0; i < kImages; ++i)
        {
            Planned& p = work[static_cast<size_t>(i)];
            const VkImageDesc d = descFor(first + static_cast<uint64_t>(i));
            if (images.acquireOrPlan(d, ImageRole::sampled, p.build) != nullptr || !p.build)
            {
                std::fprintf(stderr, "image %d: no build planned\n", i);
                return false;
            }
            p.request = images.viewRequestLocked(*p.build->img, VK_IMAGE_VIEW_TYPE_2D, d.format, 0u,
                                                 VkComponentMapping{}, 0u, d.mips, 0u, 1u);
            if (!p.request)
            {
                std::fprintf(stderr, "image %d: no view\n", i);
                return false;
            }
            p.build->unlocked = true;
        }
        s.plan.add(t);

        const auto t_window = Clock::now();
        images.pin();
        const uint64_t ticket = windows.begin();
        bl.unlock();
        il.unlock();
        t = Clock::now();
        for (Planned& p : work)
        {
            images.createImage(*p.build);
        }
        s.create.add(t);
        t = Clock::now();
        {
            std::lock_guard l(images.mutex());
            for (Planned& p : work)
            {
                images.reserveMemoryLocked(*p.build);
            }
        }
        s.reserve.add(t);
        for (Planned& p : work)
        {
            t = Clock::now();
            images.bindImage(*p.build);
            s.bind.add(t);
            t = Clock::now();
            if (!p.build->failed)
            {
                p.made = images.createView(p.build->img->image, *p.request);
            }
            s.view.add(t);
        }
        il.lock();
        bl.lock();
        images.unpin();
        windows.end(ticket);
        const double window_ms = msSince(t_window);
        s.window.ms += window_ms;
        s.max_window = std::max(s.max_window, window_ms);
        t = Clock::now();
        for (Planned& p : work)
        {
            if (p.made != VK_NULL_HANDLE)
            {
                p.build->img->views.emplace(p.request->key, p.made);
            }
            if (images.publishLocked(*p.build) == nullptr)
            {
                std::fprintf(stderr, "image 0x%llx: not published\n",
                             static_cast<unsigned long long>(p.build->want.va));
                return false;
            }
        }
        s.publish.add(t);
        bl.unlock();
        il.unlock();

        // Before its draws use the heap.
        t = Clock::now();
        windows.wait();
        const double wait_ms = msSince(t);
        s.wait.ms += wait_ms;
        s.max_wait = std::max(s.max_wait, wait_ms);
        s.images += kImages;
        s.total.add(t_total);
        return true;
    }

    bool run(VkBackend& vk)
    {
        VkImageCache images(vk);
        std::mutex bindless;
        Windows windows;
        std::array<Stats, kQueues> stats{};
        std::array<bool, kQueues> ok{};
        std::vector<std::thread> threads;
        const auto t_wall = Clock::now();
        for (int q = 0; q < kQueues; ++q)
        {
            threads.emplace_back([&, q] {
                ok[static_cast<size_t>(q)] = true;
                for (int i = 0; i < kSyncs && ok[static_cast<size_t>(q)]; ++i)
                {
                    const uint64_t first = static_cast<uint64_t>((i * kQueues + q) * kImages);
                    ok[static_cast<size_t>(q)] = sync(images, bindless, windows, first, stats[static_cast<size_t>(q)]);
                }
            });
        }
        for (std::thread& th : threads)
        {
            th.join();
        }
        const double wall_ms = msSince(t_wall);
        if (std::find(ok.begin(), ok.end(), false) != ok.end())
        {
            return false;
        }
        Stats all{};
        for (const Stats& s : stats)
        {
            all.merge(s);
        }
        const double n = static_cast<double>(all.images);
        const double syncs = kQueues * kSyncs;
        auto us = [&](const Step& st) { return st.ms * 1000.0 / n; };
        std::printf("[INFO] %s: %d syncs of %d new images on %d threads in %.0f ms wall\n", vk.deviceName().c_str(),
                    kQueues * kSyncs, kImages, kQueues, wall_ms);
        std::printf("[INFO]   per image: plan %.1f us, create %.1f, reserve %.1f, bind %.1f, view %.1f, publish %.1f "
                    "(all threads, driver steps off the locks)\n",
                    us(all.plan), us(all.create), us(all.reserve), us(all.bind), us(all.view), us(all.publish));
        std::printf("[INFO]   per sync: locks held planning %.1f ms and publishing %.1f ms; window %.1f ms (max %.1f); "
                    "waited for other windows %.1f ms (max %.1f); sync %.1f ms\n",
                    all.plan.ms / syncs, all.publish.ms / syncs, all.window.ms / syncs, all.max_window,
                    all.wait.ms / syncs, all.max_wait, all.total.ms / syncs);
        const VkImageCache::DriverCallStats calls = images.takeDriverCalls();
        std::printf("[INFO]   vkAllocateMemory: under the lock %llu (%.1f ms), off it %llu (%.1f ms), ahead %llu "
                    "(%.1f ms)\n",
                    static_cast<unsigned long long>(calls.allocs_locked.first), calls.allocs_locked.second,
                    static_cast<unsigned long long>(calls.allocs_unlocked.first), calls.allocs_unlocked.second,
                    static_cast<unsigned long long>(calls.allocs_ahead.first), calls.allocs_ahead.second);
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
    if (!run(*vk))
    {
        return 1;
    }
    vk->waitIdle();
    std::printf("[PASS] vk_image_batch_bench (%s)\n", vk->deviceName().c_str());
    return 0;
}
