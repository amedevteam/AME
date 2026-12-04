// Guest-write harvests at the scale of GTA 6's world frames. A harvest walks the page tables of every watched texture
// (here GiBs of populated, write-protected memory mapped in scattered 64 KiB views as xmem maps physical pages, while a
// title thread keeps writing some of it), which takes milliseconds per harvest.
//
// Part 1, the image cache's lock: translations on five queue threads each start a submission, then record draws that
// each take VkImageCache's lock and ask for the harvest the bindless sync needs. Run with the harvest taken under the
// lock by the translation's first draw, and with harvestForTranslation() before the lock.
//
// Part 2, harvest points: a frame as the runtime queues it. The title submits work to the direct queue and to four
// compute queues, each compute batch waits on a value a direct batch writes, and the queue threads translate it in
// order (a wait released by the producer's submission continues on the GPU timeline). Run with every translation
// needing a harvest that started after the translation did (before), and with work needing one that started after
// its ExecuteCommandLists (now): continuations, and batches that queued while their queue was busy or parked, share
// the harvests the work before them took.
//
// Prints wall time, harvests and the time translations waited for them; fails only on a setup error. Skips (77)
// without uffd_wp tracking or a Vulkan device. AME_HARVEST_BENCH_MIB sets the watched size (default 4096),
// AME_HARVEST_BENCH_VIEW_KIB the size of the scattered views (default 64; 0 maps one view).

#include "common/config.hpp"
#include "platform/host_vm.hpp"
#include "platform/host_write_tracker.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace
{
    using namespace ame;
    using namespace ame::xbox::d3d12;
    using Clock = std::chrono::steady_clock;

    constexpr int kSkip = 77;
    constexpr uint64_t kPage = 4096;
    constexpr uint64_t kWatchBytes = 256 * 1024;
    constexpr int kQueues = 5;
    constexpr int kTranslations = 24; // per queue thread
    constexpr int kDraws = 120;       // per translation
    constexpr auto kDrawWork = std::chrono::microseconds(40);

    double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

    void spin(std::chrono::microseconds us)
    {
        const auto until = Clock::now() + us;
        while (Clock::now() < until)
        {
        }
    }

    // The title writing into a few textures while the queues translate: `pages` random pages every `every`.
    class Writer
    {
      public:
        Writer(uint8_t* guest, uint64_t bytes, int pages, std::chrono::microseconds every)
            : thread_([this, guest, bytes, pages, every] {
                  std::mt19937_64 rng(1);
                  while (!stop_.load(std::memory_order_relaxed))
                  {
                      for (int i = 0; i < pages; ++i)
                      {
                          guest[(rng() % (bytes / kPage)) * kPage] ^= 1;
                      }
                      std::this_thread::sleep_for(every);
                  }
              })
        {
        }
        ~Writer()
        {
            stop_ = true;
            thread_.join();
        }

      private:
        std::atomic<bool> stop_{false};
        std::thread thread_;
    };

    struct LockResult
    {
        double wall_ms{0.0};
        double lock_wait_ms{0.0};
    };

    LockResult runLock(VkImageCache& images, uint8_t* guest, uint64_t bytes, bool before_lock)
    {
        Writer writer(guest, bytes, 64, std::chrono::microseconds(200));
        std::atomic<int64_t> lock_wait_ns{0};
        const auto start = Clock::now();
        std::vector<std::thread> queues;
        for (int q = 0; q < kQueues; ++q)
        {
            queues.emplace_back([&] {
                for (int t = 0; t < kTranslations; ++t)
                {
                    images.nextSubmission();
                    if (before_lock)
                    {
                        images.harvestForTranslation();
                    }
                    for (int d = 0; d < kDraws; ++d)
                    {
                        const auto wait = Clock::now();
                        std::lock_guard lock(images.mutex());
                        lock_wait_ns.fetch_add((Clock::now() - wait).count(), std::memory_order_relaxed);
                        images.harvestLocked();
                        spin(kDrawWork);
                    }
                }
            });
        }
        for (std::thread& t : queues)
        {
            t.join();
        }
        return {msSince(start), static_cast<double>(lock_wait_ns.load()) / 1e6};
    }

    // Part 2. Per frame: kDirectBatches on the direct queue, then one batch per compute queue that waits on the value
    // direct batch 2c + 1 writes. Translation times are in the range the world frames show (CPU translate 150-200
    // ms/frame over ~26 translations).
    constexpr int kFrames = 20;
    constexpr int kDirectBatches = 8;
    constexpr auto kDirectWork = std::chrono::microseconds(5000);
    constexpr auto kComputeWork = std::chrono::microseconds(1500);
    constexpr auto kTitleWorkBetweenSubmits = std::chrono::microseconds(1500);

    struct Batch
    {
        uint64_t point{0}; // VkImageCache::harvestPoint() at its ExecuteCommandLists
        int waits_on{-1};  // compute: the direct batch whose write its wait needs (-1 = none)
    };

    // A queue thread's FIFO of submitted batches.
    struct QueueFifo
    {
        std::mutex mutex{};
        std::condition_variable cv{};
        std::deque<Batch> items{};
        bool done{false};

        void push(Batch b)
        {
            std::lock_guard lock(mutex);
            items.push_back(b);
            cv.notify_one();
        }
        bool pop(Batch& out)
        {
            std::unique_lock lock(mutex);
            cv.wait(lock, [&] { return done || !items.empty(); });
            if (items.empty())
            {
                return false;
            }
            out = items.front();
            items.pop_front();
            return true;
        }
    };

    struct FrameResult
    {
        double wall_ms{0.0};
        double harvest_wait_ms{0.0};
        uint64_t translations{0};
        uint64_t scans{0};
    };

    FrameResult runFrames(VkImageCache& images, uint8_t* guest, uint64_t bytes, bool submit_points)
    {
        // Each written page costs every harvest after it a re-arm, however many there are: few, as in the world.
        Writer writer(guest, bytes, 16, std::chrono::microseconds(1000));
        std::atomic<int64_t> harvest_ns{0};
        std::atomic<uint64_t> translations{0};
        // The direct batches of the current frame that have been translated (their writes are submitted).
        std::mutex progress_mutex;
        std::condition_variable progress_cv;
        int direct_translated = 0;
        int frame_done = 0;

        auto translate = [&](uint64_t needs, std::chrono::microseconds work) {
            const auto start = Clock::now();
            images.nextSubmission(submit_points ? needs : 0);
            images.harvestForTranslation();
            harvest_ns.fetch_add((Clock::now() - start).count(), std::memory_order_relaxed);
            translations.fetch_add(1, std::memory_order_relaxed);
            spin(work);
        };

        std::vector<QueueFifo> fifos(kQueues);
        std::vector<std::thread> threads;
        threads.emplace_back([&] {
            Batch b;
            while (fifos[0].pop(b))
            {
                translate(b.point, kDirectWork);
                std::lock_guard lock(progress_mutex);
                ++direct_translated;
                ++frame_done;
                progress_cv.notify_all();
            }
        });
        for (int q = 1; q < kQueues; ++q)
        {
            threads.emplace_back([&, q] {
                Batch b;
                while (fifos[q].pop(b))
                {
                    translate(b.point, kComputeWork);
                    {
                        // Parked until the producer's write is submitted, then chained onto its timeline.
                        std::unique_lock lock(progress_mutex);
                        progress_cv.wait(lock, [&] { return direct_translated > b.waits_on; });
                    }
                    translate(b.point, kComputeWork);
                    std::lock_guard lock(progress_mutex);
                    ++frame_done;
                    progress_cv.notify_all();
                }
            });
        }

        const uint64_t scans_before = images.harvestScans();
        const auto start = Clock::now();
        for (int frame = 0; frame < kFrames; ++frame)
        {
            {
                std::lock_guard lock(progress_mutex);
                direct_translated = 0;
                frame_done = 0;
            }
            for (int q = 1; q < kQueues; ++q)
            {
                fifos[q].push({images.harvestPoint(), 2 * (q - 1) + 1});
            }
            for (int b = 0; b < kDirectBatches; ++b)
            {
                spin(kTitleWorkBetweenSubmits);
                fifos[0].push({images.harvestPoint(), -1});
            }
            // PresentX: the next frame starts once this one's work is translated.
            std::unique_lock lock(progress_mutex);
            progress_cv.wait(lock, [&] { return frame_done == kDirectBatches + kQueues - 1; });
        }
        const double wall = msSince(start);
        for (QueueFifo& f : fifos)
        {
            std::lock_guard lock(f.mutex);
            f.done = true;
            f.cv.notify_all();
        }
        for (std::thread& t : threads)
        {
            t.join();
        }
        return {wall, static_cast<double>(harvest_ns.load()) / 1e6, translations.load(),
                images.harvestScans() - scans_before};
    }
} // namespace

int main()
{
    auto& tracker = platform::WriteTracker::instance();
    if (tracker.mode() != platform::WriteTracking::uffd_wp)
    {
        std::printf("[SKIP] needs uffd_wp write tracking\n");
        return kSkip;
    }
    uint64_t mib = 4096;
    if (const char* env = std::getenv("AME_HARVEST_BENCH_MIB"))
    {
        mib = std::max<uint64_t>(16, std::strtoull(env, nullptr, 10));
    }
    uint64_t view_bytes = 64 * 1024;
    if (const char* env = std::getenv("AME_HARVEST_BENCH_VIEW_KIB"))
    {
        view_bytes = std::strtoull(env, nullptr, 10) * 1024;
    }
    std::string err;
    VkConfig config{};
    config.preferred_device = ame::config().vk.device;
    auto vk = VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    VkImageCache images(*vk);

    // Texture memory as xmem maps it: a shared section, every page populated, its physical pages in views placed in
    // scattered order so the kernel keeps one VMA per view.
    const uint64_t bytes = mib << 20;
    const platform::VmSectionHandle section = platform::vmSectionCreate(bytes);
    if (section == platform::kInvalidVmSection)
    {
        std::printf("[SKIP] cannot create a %llu MiB section\n", static_cast<unsigned long long>(mib));
        return kSkip;
    }
    uint8_t* guest = nullptr;
    const platform::VmProt rw = platform::VmProt::read | platform::VmProt::write;
    if (view_bytes == 0 || bytes % view_bytes != 0)
    {
        view_bytes = 0;
        guest = static_cast<uint8_t*>(
            platform::vmMapView(section, 0, bytes, nullptr, platform::VmPlacement::anywhere, rw));
    }
    else
    {
        guest = static_cast<uint8_t*>(platform::vmReservePlaceholder(bytes, view_bytes));
        std::vector<uint64_t> order(bytes / view_bytes);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), std::mt19937_64(7));
        for (size_t i = 0; guest && i < order.size(); ++i)
        {
            if (!platform::vmMapView(section, order[i] * view_bytes, view_bytes, guest + i * view_bytes,
                                     platform::VmPlacement::replace, rw))
            {
                guest = nullptr;
            }
        }
    }
    if (!guest)
    {
        std::printf("[SKIP] cannot map %llu MiB\n", static_cast<unsigned long long>(mib));
        return kSkip;
    }
    for (uint64_t off = 0; off < bytes; off += kPage)
    {
        guest[off] = 1;
    }
    const uint64_t base = reinterpret_cast<uint64_t>(guest);
    tracker.registerRegion(base, bytes);
    std::vector<std::vector<platform::WriteRange>> batch;
    for (uint64_t off = 0; off < bytes; off += kWatchBytes)
    {
        batch.push_back({{base + off, kWatchBytes}});
    }
    std::vector<platform::WriteTracker::WatchId> ids(batch.size(), 0);
    tracker.watchBatch(batch, ids);
    if (std::count(ids.begin(), ids.end(), 0) != 0)
    {
        std::fprintf(stderr, "[FAIL] a watch failed\n");
        return 1;
    }
    std::vector<platform::WriteTracker::WatchId> pending;
    tracker.harvest(pending);
    auto t0 = Clock::now();
    constexpr int kTimed = 10;
    for (int i = 0; i < kTimed; ++i)
    {
        tracker.harvest(pending);
    }
    std::printf("image_harvest_bench: %zu watches over %llu MiB in %s, one harvest %.2f ms\n", ids.size(),
                static_cast<unsigned long long>(mib),
                view_bytes != 0 ? (std::to_string(bytes / view_bytes) + " scattered views").c_str() : "one view",
                msSince(t0) / kTimed);

    std::printf(" the image cache's lock: %d queue threads x %d translations x %d draws of %lld us\n", kQueues,
                kTranslations, kDraws, static_cast<long long>(kDrawWork.count()));
    for (const bool before_lock : {false, true})
    {
        const LockResult r = runLock(images, guest, bytes, before_lock);
        std::printf("  harvest %-12s %9.1f ms wall, %7.2f ms per translation, lock wait %9.1f ms\n",
                    before_lock ? "before lock" : "under lock", r.wall_ms, r.wall_ms / double(kTranslations),
                    r.lock_wait_ms);
    }

    std::printf(" harvest points: %d frames of %d direct batches and %d compute batches that wait on them\n", kFrames,
                kDirectBatches, kQueues - 1);
    for (const bool submit_points : {false, true})
    {
        const FrameResult r = runFrames(images, guest, bytes, submit_points);
        std::printf("  harvest after %-27s %7.1f ms/frame wall, %5.1f translations/frame, %5.1f harvests/frame, "
                    "%6.1f ms/frame waiting for them\n",
                    submit_points ? "ExecuteCommandLists" : "the translation's start", r.wall_ms / kFrames,
                    double(r.translations) / kFrames, double(r.scans) / kFrames, r.harvest_wait_ms / kFrames);
    }
    for (const platform::WriteTracker::WatchId id : ids)
    {
        tracker.unwatch(id);
    }
    return 0;
}
