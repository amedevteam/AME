// platform::WriteTracker at the scale of a streaming title: tens of thousands of texture watches (4 KiB - 64 MiB,
// some split into page lists, a third with an alias view) over two views of one section registered like xmem's.
// Times watchBatch, watch, rearmBatch, harvest, markWritten, noteProducerWrites, takeWritten and unwatch, and how
// long a loader thread waits in markWritten while another thread re-arms and harvests, and harvests that mostly find
// nothing written (AME_HARVEST_FAULT_GATE=0 for the walk every time), and harvests with watches their consumer leaves
// pending, handed out every time or once (the cursor). Prints the numbers; fails only when a watch
// cannot be made. Skips (77) without uffd_wp tracking. AME_WT_BENCH_WATCHES sets the count
// (default 40000).

#include "platform/host_vm.hpp"
#include "platform/host_write_tracker.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <unordered_map>
#include <vector>

namespace
{
    using namespace ame::platform;

    constexpr int kSkip = 77;
    constexpr uint64_t kPage = 4096;
    constexpr size_t kBatch = 256;

    double nowMs()
    {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    struct Texture
    {
        std::vector<WriteRange> ranges{}; // primary view, then aliases
        WriteTracker::WatchId id{0};
    };

    uint64_t pickSize(std::mt19937_64& rng)
    {
        const uint64_t roll = rng() % 1000;
        auto pages = [&](uint64_t lo, uint64_t hi) { return (lo + rng() % (hi - lo + 1)) * kPage; };
        if (roll < 700)
        {
            return pages(1, 16); // 4-64 KiB
        }
        if (roll < 950)
        {
            return pages(16, 128); // 64-512 KiB
        }
        if (roll < 995)
        {
            return pages(128, 1024); // 0.5-4 MiB
        }
        return pages(4096, 16384); // 16-64 MiB
    }

    void report(const char* what, double ms, size_t ops)
    {
        std::printf("  %-34s %10.2f ms  %9.2f us/op  (%zu ops)\n", what, ms, ops ? ms * 1e3 / double(ops) : 0.0, ops);
    }
} // namespace

int main()
{
    WriteTracker& tracker = WriteTracker::instance();
    if (tracker.mode() != WriteTracking::uffd_wp)
    {
        std::printf("write_tracker_bench: needs uffd_wp tracking (mode %s)\n", writeTrackingName(tracker.mode()));
        return kSkip;
    }
    size_t count = 40000;
    if (const char* env = std::getenv("AME_WT_BENCH_WATCHES"))
    {
        count = std::max<size_t>(1, std::strtoull(env, nullptr, 10));
    }

    std::mt19937_64 rng(0x5eed);
    std::vector<Texture> textures(count);
    uint64_t offset = 0;
    for (Texture& t : textures)
    {
        offset += (rng() % 17) * kPage; // padding between allocations, sometimes none
        const uint64_t size = pickSize(rng);
        if (rng() % 10 == 0 && size >= 8 * kPage)
        {
            // A partly resident texture: only some of its pages are mapped.
            const uint64_t pages = size / kPage;
            for (uint64_t p = 0; p < pages;)
            {
                const uint64_t run = 1 + rng() % 4;
                t.ranges.push_back({offset + p * kPage, std::min(run, pages - p) * kPage});
                p += run + 1 + rng() % 3;
            }
        }
        else
        {
            t.ranges.push_back({offset, size});
        }
        offset += size;
    }
    const uint64_t section_size = (offset + (2ull << 20)) & ~((2ull << 20) - 1);
    const VmSectionHandle section = vmSectionCreate(section_size);
    auto* v1 = static_cast<uint8_t*>(
        vmMapView(section, 0, section_size, nullptr, VmPlacement::anywhere, VmProt::read | VmProt::write));
    auto* v2 = static_cast<uint8_t*>(
        vmMapView(section, 0, section_size, nullptr, VmPlacement::anywhere, VmProt::read | VmProt::write));
    if (section == kInvalidVmSection || !v1 || !v2)
    {
        std::printf("write_tracker_bench: cannot map %llu MiB twice\n",
                    static_cast<unsigned long long>(section_size >> 20));
        return kSkip;
    }
    tracker.registerRegion(reinterpret_cast<uint64_t>(v1), section_size);
    tracker.registerRegion(reinterpret_cast<uint64_t>(v2), section_size);
    const uint64_t base1 = reinterpret_cast<uint64_t>(v1);
    const uint64_t base2 = reinterpret_cast<uint64_t>(v2);
    size_t total_ranges = 0;
    for (Texture& t : textures)
    {
        const size_t primary = t.ranges.size();
        const bool alias = rng() % 3 == 0;
        for (size_t i = 0; i < primary; ++i)
        {
            const uint64_t off = t.ranges[i].addr;
            t.ranges[i].addr = base1 + off;
            if (alias)
            {
                t.ranges.push_back({base2 + off, t.ranges[i].size});
            }
        }
        total_ranges += t.ranges.size();
    }
    std::printf("write_tracker_bench: %zu watches, %zu ranges, %llu MiB per view\n", count, total_ranges,
                static_cast<unsigned long long>(section_size >> 20));

    // The last eighth is watched one at a time, the rest in batches as the image cache does.
    const size_t batched = count - count / 8;
    double t0 = nowMs();
    for (size_t at = 0; at < batched; at += kBatch)
    {
        const size_t n = std::min(kBatch, batched - at);
        std::vector<std::vector<WriteRange>> batch(n);
        for (size_t i = 0; i < n; ++i)
        {
            batch[i] = textures[at + i].ranges;
        }
        std::vector<WriteTracker::WatchId> ids(n, 0);
        tracker.watchBatch(batch, ids);
        for (size_t i = 0; i < n; ++i)
        {
            textures[at + i].id = ids[i];
        }
    }
    report("watchBatch (256 per call)", nowMs() - t0, batched);
    t0 = nowMs();
    for (size_t i = batched; i < count; ++i)
    {
        textures[i].id = tracker.watch(textures[i].ranges);
    }
    report("watch", nowMs() - t0, count - batched);
    for (const Texture& t : textures)
    {
        if (t.id == 0)
        {
            std::printf("write_tracker_bench: a watch failed\n");
            return 1;
        }
    }

    std::vector<WriteTracker::WatchId> pending;
    t0 = nowMs();
    tracker.harvest(pending);
    report("harvest (first, builds spans)", nowMs() - t0, 1);

    // Writes into a few hundred textures per round, then the consumers' sweep.
    auto dirtySome = [&](size_t n) {
        for (size_t i = 0; i < n; ++i)
        {
            const Texture& t = textures[rng() % count];
            const WriteRange& r = t.ranges[rng() % t.ranges.size()];
            const bool second = r.addr >= base2 && r.addr < base2 + section_size;
            (second ? v2 : v1)[r.addr - (second ? base2 : base1) + (rng() % (r.size / kPage)) * kPage] = 1;
        }
    };
    double harvest_ms = 0.0;
    constexpr int kRounds = 20;
    for (int round = 0; round < kRounds; ++round)
    {
        dirtySome(300);
        t0 = nowMs();
        tracker.harvest(pending);
        harvest_ms += nowMs() - t0;
        for (const WriteTracker::WatchId id : pending)
        {
            tracker.takePending(id);
        }
    }
    report("harvest (300 dirty textures)", harvest_ms, kRounds);

    // As in a title's frame, most harvests find nothing written: one in ten follows a write to one texture.
    constexpr int kQuietRounds = 200;
    double quiet_ms = 0.0;
    const uint64_t skipped_before = tracker.counters().harvests_skipped;
    for (int round = 0; round < kQuietRounds; ++round)
    {
        if (round % 10 == 0)
        {
            dirtySome(1);
        }
        t0 = nowMs();
        tracker.harvest(pending);
        quiet_ms += nowMs() - t0;
        for (const WriteTracker::WatchId id : pending)
        {
            tracker.takePending(id);
        }
    }
    report("harvest (one in ten after a write)", quiet_ms, kQuietRounds);
    std::printf("  %-34s %10llu of %d\n", "  of which skipped (fault gate)",
                static_cast<unsigned long long>(tracker.counters().harvests_skipped - skipped_before), kQuietRounds);

    // Watches their consumer leaves pending (images waiting for their upload, with reported writes kept as spans), as
    // the image cache marks a harvest's watches: handed out on every harvest, or only once after they were written.
    {
        std::unordered_map<WriteTracker::WatchId, bool> stuck; // by_watch_'s lookup; true: left pending
        for (size_t i = 0; i < count; ++i)
        {
            stuck.emplace(textures[i].id, false);
        }
        for (size_t i = 0; i < count / 5; ++i)
        {
            const Texture& t = textures[rng() % count];
            tracker.keepWrittenSpans(t.id);
            tracker.noteProducerWrites(std::span(&t.ranges[0], 1));
            stuck[t.id] = true;
        }
        auto run = [&](bool with_cursor) {
            uint64_t cursor = 0;
            size_t handed = 0;
            const double s = nowMs();
            for (int round = 0; round < kQuietRounds; ++round)
            {
                if (round % 10 == 0)
                {
                    dirtySome(1);
                }
                tracker.harvest(pending, nullptr, with_cursor ? &cursor : nullptr);
                handed += pending.size();
                for (const WriteTracker::WatchId id : pending)
                {
                    const auto it = stuck.find(id);
                    if (it == stuck.end() || (with_cursor && it->second))
                    {
                        continue;
                    }
                    tracker.takePending(id);
                }
            }
            report(with_cursor ? "harvest + marking, cursor" : "harvest + marking, every pending", nowMs() - s,
                   kQuietRounds);
            std::printf("  %-34s %10.1f per harvest\n", "  watches handed out", double(handed) / kQuietRounds);
        };
        std::printf("  (%zu watches left pending)\n", std::count_if(stuck.begin(), stuck.end(),
                                                                     [](const auto& e) { return e.second; }));
        run(false);
        run(true);
        // Uploaded: the spans taken, then the flag.
        std::vector<ame::CoveredSpan> spans;
        for (const auto& [id, left] : stuck)
        {
            if (left)
            {
                tracker.takeWrittenSpans(id, tracker.writerVersion(), spans);
                tracker.takePending(id);
            }
        }
    }

    double rearm_ms = 0.0;
    for (int round = 0; round < kRounds; ++round)
    {
        dirtySome(100);
        std::vector<WriteTracker::WatchId> ids(kBatch);
        for (WriteTracker::WatchId& id : ids)
        {
            id = textures[rng() % count].id;
        }
        t0 = nowMs();
        tracker.rearmBatch(ids);
        rearm_ms += nowMs() - t0;
    }
    report("rearmBatch (256 per call)", rearm_ms, kRounds);

    t0 = nowMs();
    for (int i = 0; i < 2000; ++i)
    {
        (void)tracker.takeWritten(textures[rng() % count].id);
    }
    report("takeWritten", nowMs() - t0, 2000);

    std::vector<WriteRange> marks(20000);
    for (WriteRange& m : marks)
    {
        const uint64_t off = rng() % (section_size - (64 << 10));
        m = {(rng() % 2 ? base1 : base2) + off, 1 + rng() % (64 << 10)};
    }
    t0 = nowMs();
    for (const WriteRange& m : marks)
    {
        tracker.markWritten(std::span(&m, 1));
    }
    report("markWritten (<= 64 KiB)", nowMs() - t0, marks.size());

    t0 = nowMs();
    for (size_t i = 0; i < 5000; ++i)
    {
        const Texture& t = textures[rng() % count];
        tracker.noteProducerWrites(std::span(&t.ranges[0], 1));
    }
    report("noteProducerWrites (a texture)", nowMs() - t0, 5000);

    // A loader thread reporting writes while the image thread re-arms batches and a translation thread harvests.
    {
        std::atomic<bool> stop{false};
        std::atomic<size_t> loader_ops{0};
        double loader_max_ms = 0.0;
        double loader_total_ms = 0.0;
        std::thread loader([&] {
            std::mt19937_64 lrng(7);
            while (!stop.load(std::memory_order_relaxed))
            {
                const WriteRange& m = marks[lrng() % marks.size()];
                const double s = nowMs();
                tracker.markWritten(std::span(&m, 1));
                const double d = nowMs() - s;
                loader_total_ms += d;
                loader_max_ms = std::max(loader_max_ms, d);
                loader_ops.fetch_add(1, std::memory_order_relaxed);
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        });
        std::thread harvester([&] {
            std::vector<WriteTracker::WatchId> out;
            while (!stop.load(std::memory_order_relaxed))
            {
                tracker.harvest(out);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
        t0 = nowMs();
        for (int round = 0; round < kRounds; ++round)
        {
            dirtySome(100);
            std::vector<WriteTracker::WatchId> ids(kBatch);
            for (WriteTracker::WatchId& id : ids)
            {
                id = textures[rng() % count].id;
            }
            tracker.rearmBatch(ids);
        }
        const double contended_ms = nowMs() - t0;
        stop = true;
        loader.join();
        harvester.join();
        report("rearmBatch, contended", contended_ms, kRounds);
        const size_t n = loader_ops.load();
        std::printf("  %-34s %10.3f ms avg  %8.3f ms max  (%zu ops)\n", "markWritten wait, contended",
                    n ? loader_total_ms / double(n) : 0.0, loader_max_ms, n);
    }

    // Streaming churn: half the textures leave and come back in batches.
    std::vector<size_t> order(count);
    for (size_t i = 0; i < count; ++i)
    {
        order[i] = i;
    }
    std::shuffle(order.begin(), order.end(), rng);
    const size_t half = count / 2;
    t0 = nowMs();
    for (size_t i = 0; i < half; ++i)
    {
        tracker.unwatch(textures[order[i]].id);
        textures[order[i]].id = 0;
    }
    report("unwatch (random half)", nowMs() - t0, half);
    t0 = nowMs();
    for (size_t at = 0; at < half; at += kBatch)
    {
        const size_t n = std::min(kBatch, half - at);
        std::vector<std::vector<WriteRange>> batch(n);
        for (size_t i = 0; i < n; ++i)
        {
            batch[i] = textures[order[at + i]].ranges;
        }
        std::vector<WriteTracker::WatchId> ids(n, 0);
        tracker.watchBatch(batch, ids);
        for (size_t i = 0; i < n; ++i)
        {
            textures[order[at + i]].id = ids[i];
        }
    }
    report("watchBatch (re-watch half)", nowMs() - t0, half);
    t0 = nowMs();
    tracker.harvest(pending);
    report("harvest (after churn)", nowMs() - t0, 1);

    t0 = nowMs();
    for (const Texture& t : textures)
    {
        tracker.unwatch(t.id);
    }
    report("unwatch (all)", nowMs() - t0, count);

    tracker.unregisterRegion(base1, section_size);
    tracker.unregisterRegion(base2, section_size);
    vmUnmapView(v1, section_size);
    vmUnmapView(v2, section_size);
    vmSectionClose(section);
    return tracker.watchCount() == 0 ? 0 : 1;
}
