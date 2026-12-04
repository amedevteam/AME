// platform::WriteTracker on private memory, section views and their aliases: untouched pages stay clean, written
// ones are reported once, overlapping watches all see a write, remapped ranges read as written, soft-dirty epochs,
// and watch() refusing when tracking is off; IntervalSet against the sorted lists it replaced, the overlap index
// against brute force, and unlocked scans racing consumers. The mode comes from AME_WRITE_TRACKER (one ctest per mode).

#include "check.hpp"
#include "common/config.hpp"
#include "platform/host_vm.hpp"
#include "platform/host_write_tracker.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace
{
    using namespace ame::platform;

    constexpr size_t kSize = 1 << 20;
    constexpr uint64_t kPage = 4096;

    WriteTracker& tracker()
    {
        return WriteTracker::instance();
    }

    bool softDirty()
    {
        return tracker().mode() == WriteTracking::soft_dirty;
    }

    uint64_t addr(const void* p)
    {
        return reinterpret_cast<uint64_t>(p);
    }

    // Soft-dirty reports a write on the first query of an epoch or after the epoch ends; the other modes on the
    // next query. Either way the write is seen by the time this returns, and only once.
    bool written(WriteTracker::WatchId id)
    {
        if (softDirty())
        {
            const bool live = tracker().takeWritten(id);
            tracker().nextEpoch();
            const bool after = tracker().takeWritten(id);
            return live || after;
        }
        return tracker().takeWritten(id);
    }

    // Starts each case in a fresh epoch, so soft-dirty bits from setting the memory up do not count.
    void settle()
    {
        tracker().nextEpoch();
    }

    void testPrivate()
    {
        auto* p = static_cast<uint8_t*>(vmReserve(nullptr, kSize));
        CHECK(p && vmCommit(p, kSize, VmProt::read | VmProt::write));
        if (!p)
        {
            return;
        }
        std::memset(p, 1, kSize);
        settle();
        const WriteRange a{addr(p), 8 * kPage};
        const WriteRange b{addr(p) + 16 * kPage, 8 * kPage};
        const WriteTracker::WatchId wa = tracker().watch(std::span(&a, 1));
        const WriteTracker::WatchId wb = tracker().watch(std::span(&b, 1));
        CHECK(wa != 0 && wb != 0);
        CHECK(!written(wa));
        CHECK(!written(wb));
        p[3 * kPage + 5] = 2;
        CHECK(written(wa));
        CHECK(!written(wb)); // untouched pages stay clean
        CHECK(!written(wa)); // reported once
        p[12 * kPage] = 2;   // between the two watches
        CHECK(!written(wa));
        CHECK(!written(wb));
        p[16 * kPage] = 3;
        p[23 * kPage + kPage - 1] = 3;
        CHECK(written(wb));
        CHECK(!written(wa));
        tracker().unwatch(wa);
        tracker().unwatch(wb);
        p[0] = 4; // still writable after unwatch
        CHECK(p[0] == 4);
        vmRelease(p, kSize);
    }

    void testSectionViews()
    {
        const VmSectionHandle s = vmSectionCreate(kSize);
        CHECK(s != kInvalidVmSection);
        auto* v1 = static_cast<uint8_t*>(
            vmMapView(s, 0, kSize, nullptr, VmPlacement::anywhere, VmProt::read | VmProt::write));
        auto* v2 = static_cast<uint8_t*>(
            vmMapView(s, 0, kSize, nullptr, VmPlacement::anywhere, VmProt::read | VmProt::write));
        CHECK(v1 && v2 && v1 != v2);
        if (!v1 || !v2)
        {
            return;
        }
        std::memset(v1, 1, kSize);
        CHECK(v2[kSize - 1] == 1);
        settle();
        // A texture seen through its own view and the alias other code writes through.
        const WriteRange both[] = {{addr(v1) + 64 * kPage, 16 * kPage}, {addr(v2) + 64 * kPage, 16 * kPage}};
        const WriteRange v1_only{addr(v1) + 64 * kPage, 16 * kPage};
        const WriteTracker::WatchId w = tracker().watch(both);
        const WriteTracker::WatchId w1 = tracker().watch(std::span(&v1_only, 1));
        CHECK(w != 0 && w1 != 0);
        CHECK(!written(w));
        v1[70 * kPage] = 2;
        CHECK(written(w));
        CHECK(written(w1)); // the same page through an overlapping watch, after w re-armed it
        v2[71 * kPage] = 2; // through the alias only
        CHECK(written(w));
        CHECK(!written(w1)); // page table entries are per view: v1's watch does not see it
        CHECK(v1[71 * kPage] == 2);
        CHECK(!written(w));
        tracker().unwatch(w);
        tracker().unwatch(w1);
        vmUnmapView(v1, kSize);
        vmUnmapView(v2, kSize);
        vmSectionClose(s);
    }

    void testOverlappingWatches()
    {
        auto* p = static_cast<uint8_t*>(vmReserve(nullptr, kSize));
        CHECK(p && vmCommit(p, kSize, VmProt::read | VmProt::write));
        if (!p)
        {
            return;
        }
        std::memset(p, 1, kSize);
        settle();
        const WriteRange big{addr(p), 32 * kPage};
        const WriteRange small{addr(p) + 8 * kPage, kPage};
        const WriteTracker::WatchId wb = tracker().watch(std::span(&big, 1));
        const WriteTracker::WatchId ws = tracker().watch(std::span(&small, 1));
        CHECK(wb && ws);
        p[8 * kPage + 100] = 9;
        CHECK(written(wb));
        CHECK(written(ws));
        CHECK(!written(wb));
        CHECK(!written(ws));
        p[20 * kPage] = 9;
        CHECK(!written(ws));
        CHECK(written(wb));
        tracker().unwatch(wb);
        tracker().unwatch(ws);
        vmRelease(p, kSize);
    }

    // A watch made over pages another watch holds (an alias, an image reinterpreting the same memory) arms them
    // again; a write the older watch had not been told about yet still reaches it, through watch() and watchBatch().
    void testNewWatchKeepsOlderWrites()
    {
        auto* p = static_cast<uint8_t*>(vmReserve(nullptr, kSize));
        CHECK(p && vmCommit(p, kSize, VmProt::read | VmProt::write));
        if (!p)
        {
            return;
        }
        std::memset(p, 1, kSize);
        settle();
        const WriteRange older{addr(p), 16 * kPage};
        const WriteTracker::WatchId wo = tracker().watch(std::span(&older, 1));
        CHECK(wo != 0);
        p[3 * kPage] = 2;
        const WriteRange newer{addr(p) + 2 * kPage, 4 * kPage};
        const WriteTracker::WatchId wn = tracker().watch(std::span(&newer, 1));
        CHECK(wn != 0);
        CHECK(written(wo));
        // Soft-dirty bits report a write made earlier in the epoch to a watch made after it.
        CHECK(softDirty() || !written(wn));
        p[10 * kPage] = 2;
        std::vector<std::vector<WriteRange>> batch{{{addr(p) + 9 * kPage, 2 * kPage}}};
        std::vector<WriteTracker::WatchId> ids(1, 0);
        tracker().watchBatch(batch, ids);
        CHECK(ids[0] != 0);
        std::vector<WriteTracker::WatchId> pending;
        if (tracker().harvest(pending))
        {
            CHECK(std::find(pending.begin(), pending.end(), wo) != pending.end());
            CHECK(std::find(pending.begin(), pending.end(), ids[0]) == pending.end());
            CHECK(tracker().takePending(wo));
        }
        else
        {
            CHECK(written(wo));
        }
        CHECK(softDirty() || !written(ids[0]));
        tracker().unwatch(wo);
        tracker().unwatch(wn);
        tracker().unwatch(ids[0]);
        vmRelease(p, kSize);
    }

    // A view mapped over a watched range (an XMem remap) is not silently clean.
    void testRemap()
    {
        const VmSectionHandle s = vmSectionCreate(kSize);
        void* place = vmReservePlaceholder(kSize, 0x10000);
        CHECK(s != kInvalidVmSection && place);
        if (s == kInvalidVmSection || !place)
        {
            return;
        }
        auto* v = static_cast<uint8_t*>(
            vmMapView(s, 0, kSize / 2, place, VmPlacement::replace, VmProt::read | VmProt::write));
        CHECK(v == place);
        if (!v)
        {
            return;
        }
        std::memset(v, 1, kSize / 2);
        settle();
        const WriteRange r{addr(v), kSize / 2};
        const WriteTracker::WatchId w = tracker().watch(std::span(&r, 1));
        CHECK(w != 0);
        CHECK(!written(w));
        CHECK(vmMapView(s, kSize / 2, kSize / 2, place, VmPlacement::replace, VmProt::read | VmProt::write) ==
              place);
        CHECK(written(w));
        CHECK(!written(w));
        v[5] = 7;
        CHECK(written(w));
        tracker().unwatch(w);
        vmReleasePlaceholder(place, kSize);
        vmSectionClose(s);
    }

    // Soft-dirty: a write shows on the epoch's first query; later writes in the epoch only after it ends.
    void testEpochs()
    {
        if (!softDirty())
        {
            return;
        }
        auto* p = static_cast<uint8_t*>(vmReserve(nullptr, kSize));
        CHECK(p && vmCommit(p, kSize, VmProt::read | VmProt::write));
        if (!p)
        {
            return;
        }
        std::memset(p, 1, kSize);
        settle();
        const WriteRange r{addr(p), 4 * kPage};
        const WriteTracker::WatchId w = tracker().watch(std::span(&r, 1));
        tracker().nextEpoch();
        p[0] = 2;
        CHECK(tracker().takeWritten(w));
        CHECK(!tracker().takeWritten(w));
        p[kPage] = 2;
        CHECK(!tracker().takeWritten(w));
        tracker().nextEpoch();
        CHECK(tracker().takeWritten(w));
        CHECK(!tracker().takeWritten(w));
        tracker().nextEpoch();
        CHECK(!tracker().takeWritten(w));
        tracker().unwatch(w);
        vmRelease(p, kSize);
    }

    // Coalesced harvest() + takePending() + markWritten() + remapped-VMA fallback inside a coalesced span.
    void testHarvestAndMarkWritten()
    {
        const VmSectionHandle s = vmSectionCreate(kSize);
        void* place = vmReservePlaceholder(kSize, kSize);
        CHECK(s != kInvalidVmSection && place);
        if (s == kInvalidVmSection || !place)
        {
            return;
        }
        auto* p = static_cast<uint8_t*>(vmMapView(s, 0, kSize, place, VmPlacement::replace, VmProt::read | VmProt::write));
        CHECK(p == place);
        if (!p)
        {
            vmReleasePlaceholder(place, kSize);
            vmSectionClose(s);
            return;
        }
        std::memset(p, 1, kSize);
        settle();

        // Three adjacent watches that coalesce into one single uffd_wp span.
        const WriteRange r0{addr(p), 4 * kPage};
        const WriteRange r1{addr(p + 4 * kPage), 4 * kPage};
        const WriteRange r2{addr(p + 8 * kPage), 4 * kPage};
        const WriteTracker::WatchId w0 = tracker().watch(std::span(&r0, 1));
        const WriteTracker::WatchId w1 = tracker().watch(std::span(&r1, 1));
        const WriteTracker::WatchId w2 = tracker().watch(std::span(&r2, 1));
        CHECK(w0 != 0 && w1 != 0 && w2 != 0);

        // markWritten() marks only overlapping watch(es) pending without touching neighbors.
        const WriteRange mark_r{addr(p + 5 * kPage), kPage};
        tracker().markWritten(std::span(&mark_r, 1));
        CHECK(!tracker().takePending(w0));
        CHECK(tracker().takePending(w1));
        CHECK(!tracker().takePending(w1));
        CHECK(!tracker().takePending(w2));

        // Reported writes are byte exact: a write to another part of a watched page does not mark a watch that
        // covers only part of it.
        const WriteRange half{addr(p + 12 * kPage), kPage / 2};
        const WriteTracker::WatchId wh = tracker().watch(std::span(&half, 1));
        CHECK(wh != 0);
        const WriteRange other_half{addr(p + 12 * kPage) + kPage / 2, kPage / 4};
        tracker().markWritten(std::span(&other_half, 1));
        CHECK(!tracker().takePending(wh));
        const WriteRange inside{addr(p + 12 * kPage) + 16, 16};
        tracker().markWritten(std::span(&inside, 1));
        CHECK(tracker().takePending(wh));
        tracker().unwatch(wh);

        if (tracker().mode() == WriteTracking::uffd_wp)
        {
            std::vector<WriteTracker::WatchId> pending;
            CHECK(tracker().harvest(pending));
            CHECK(tracker().coalescedSpanCount() == 1);
            CHECK(pending.empty());

            // Write inside w0 and w2 only; w1 stays clean.
            p[kPage] = 42;
            p[9 * kPage] = 99;
            CHECK(tracker().harvest(pending));
            CHECK(tracker().takePending(w0));
            CHECK(!tracker().takePending(w1));
            CHECK(tracker().takePending(w2));
            CHECK(!tracker().takePending(w0));
            CHECK(!tracker().takePending(w2));

            // Subsequent harvest with no new writes finds nothing.
            pending.clear();
            CHECK(tracker().harvest(pending));
            CHECK(pending.empty());

            // Remapping just the middle subrange splits the VMA and drops VM_UFFD_WP on w1; also write w2 before
            // harvesting so we verify sibling writes in the same coalesced span are never lost by the fallback.
            void* mid = p + 4 * kPage;
            CHECK(vmMapView(s, 0, 4 * kPage, mid, VmPlacement::replace, VmProt::read | VmProt::write) == mid);
            p[9 * kPage] = 88;
            pending.clear();
            CHECK(tracker().harvest(pending));
            CHECK(!tracker().takePending(w0));
            CHECK(tracker().takePending(w1));
            CHECK(tracker().takePending(w2));

            // After re-arming, a write to w1 is detected again cleanly.
            p[5 * kPage] = 77;
            pending.clear();
            CHECK(tracker().harvest(pending));
            CHECK(!tracker().takePending(w0));
            CHECK(tracker().takePending(w1));
            CHECK(!tracker().takePending(w2));
        }

        tracker().unwatch(w0);
        tracker().unwatch(w1);
        tracker().unwatch(w2);
        vmReleasePlaceholder(place, kSize);
        vmSectionClose(s);
    }

    // Pre-registered VMAs (registerRegion) + unmapped dead watch cleanup in harvest(): an unmapped range must
    // notify once, detach from coalesced spans, and never repeatedly poison sibling watches on subsequent harvests.
    void testRegisterRegionAndDeadWatch()
    {
#if !defined(_WIN32)
        if (tracker().mode() != WriteTracking::uffd_wp)
        {
            return;
        }
        auto* p = static_cast<uint8_t*>(
            ::mmap(nullptr, 16 * kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        CHECK(p != MAP_FAILED);
        if (p == MAP_FAILED)
        {
            return;
        }
        std::memset(p, 1, 16 * kPage);
        tracker().registerRegion(addr(p), 16 * kPage);

        const WriteRange r0{addr(p), 4 * kPage};
        const WriteRange r1{addr(p + 4 * kPage), 4 * kPage};
        const WriteRange r2{addr(p + 8 * kPage), 4 * kPage};
        const WriteTracker::WatchId w0 = tracker().watch(std::span(&r0, 1));
        const WriteTracker::WatchId w1 = tracker().watch(std::span(&r1, 1));
        const WriteTracker::WatchId w2 = tracker().watch(std::span(&r2, 1));
        CHECK(w0 != 0 && w1 != 0 && w2 != 0);
        CHECK(tracker().isWatchIntact(w0) && tracker().isWatchIntact(w1) && tracker().isWatchIntact(w2));

        std::vector<WriteTracker::WatchId> pending;
        CHECK(tracker().harvest(pending));
        CHECK(tracker().coalescedSpanCount() == 1);
        CHECK(pending.empty());

        // 1. Replace the middle watch's pages with a PROT_NONE placeholder (XMemUnmapPhysicalPages): PAGEMAP_SCAN
        //    rejects the unregistered VMA, harvest() notifies w1, and uffdArm re-registers cleanly so the next
        //    harvest is silent.
        CHECK(vmUnmapView(p + 4 * kPage, 4 * kPage, true));
        pending.clear();
        CHECK(tracker().harvest(pending));
        CHECK(tracker().takePending(w1));
        CHECK(tracker().isWatchIntact(w1));
        (void)tracker().takePending(w0);
        (void)tracker().takePending(w2);

        pending.clear();
        CHECK(tracker().harvest(pending));
        CHECK(pending.empty());

        // 2. Replace w1 with a file-backed MAP_SHARED mapping (which UFFDIO_REGISTER_MODE_WP rejects with EINVAL
        //    while PAGEMAP_SCAN rejects with EPERM): harvest() must notify w1 once and detach its dead range so
        //    it never poisons sibling watches on subsequent harvests.
        const int ro_fd = ::open("/proc/self/exe", O_RDONLY | O_CLOEXEC);
        CHECK(ro_fd >= 0);
        if (ro_fd >= 0)
        {
            void* mapped = ::mmap(p + 4 * kPage, 4 * kPage, PROT_READ, MAP_SHARED | MAP_FIXED, ro_fd, 0);
            ::close(ro_fd);
            // Mappings replaced outside host_vm are noted by hand, or a harvest finding no page fault would skip.
            WriteTracker::noteMappingChange();
            CHECK(mapped == p + 4 * kPage);
            pending.clear();
            CHECK(tracker().harvest(pending));
            CHECK(tracker().takePending(w1));
            CHECK(!tracker().isWatchIntact(w1));
            CHECK(tracker().isWatchIntact(w0) && tracker().isWatchIntact(w2));
            // Consume any one-time notification from the fallback pass.
            (void)tracker().takePending(w0);
            (void)tracker().takePending(w2);

            // Next harvest with no writes must be clean and split into 2 live spans (dead w1 detached).
            pending.clear();
            CHECK(tracker().harvest(pending));
            CHECK(pending.empty());
            CHECK(tracker().coalescedSpanCount() == 2);

            // Sibling watch w2 still detects new writes cleanly.
            p[9 * kPage] = 55;
            pending.clear();
            CHECK(tracker().harvest(pending));
            CHECK(!tracker().takePending(w0));
            CHECK(!tracker().takePending(w1));
            CHECK(tracker().takePending(w2));
        }

        tracker().unwatch(w0);
        tracker().unwatch(w1);
        tracker().unwatch(w2);
        tracker().unregisterRegion(addr(p), 16 * kPage);
        ::munmap(p, 16 * kPage);
#endif
    }

    // Gap-bridged coalescing within a registered uffd_wp region + self-healing hot unwatched gap exclusion.
    void testGapBridgedCoalescingAndHotGapExclusion()
    {
        if (tracker().mode() != WriteTracking::uffd_wp)
        {
            return;
        }
        constexpr size_t kWatchCount = 64;
        constexpr size_t kStride = 64 * 1024; // 4 KiB watched + 60 KiB unwatched gap
        constexpr size_t kTotal = kWatchCount * kStride;
        auto* p = static_cast<uint8_t*>(vmReserve(nullptr, kTotal));
        CHECK(p && vmCommit(p, kTotal, VmProt::read | VmProt::write));
        if (!p)
        {
            return;
        }
        // Touch the watched pages plus one static padding gap page (settled once on initial harvest, never split).
        for (size_t i = 0; i < kWatchCount; ++i)
        {
            p[i * kStride] = 1;
        }
        p[5 * kStride + 8 * kPage] = 1;

        tracker().registerRegion(addr(p), kTotal);

        std::vector<WriteTracker::WatchId> watches;
        watches.reserve(kWatchCount);
        for (size_t i = 0; i < kWatchCount; ++i)
        {
            const WriteRange r{addr(p + i * kStride), kPage};
            const WriteTracker::WatchId wid = tracker().watch(std::span(&r, 1));
            CHECK(wid != 0);
            watches.push_back(wid);
        }

        std::vector<WriteTracker::WatchId> pending;
        WriteTracker::HarvestStats stats{};
        CHECK(tracker().harvest(pending, &stats));
        CHECK(tracker().coalescedSpanCount() == 1);
        CHECK(stats.spans_scanned == 1);
        CHECK(stats.span_fallbacks == 0);
        CHECK(stats.unwatched_runs >= 1); // static padding page settled once
        CHECK(pending.empty());

        // Subsequent idle harvest must stay bridged (1 span) with zero unwatched runs.
        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(tracker().coalescedSpanCount() == 1);
        CHECK(stats.spans_scanned == 1);
        CHECK(stats.span_fallbacks == 0);
        CHECK(stats.unwatched_runs == 0);
        CHECK(pending.empty());

        // Real watched writes inside the single bridged span are detected accurately.
        p[0] = 11;
        p[31 * kStride + 100] = 22;
        p[63 * kStride + 200] = 33;
        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(stats.spans_scanned == 1);
        CHECK(stats.span_fallbacks == 0);
        CHECK(stats.unwatched_runs == 0);
        for (size_t i = 0; i < kWatchCount; ++i)
        {
            const bool expect_dirty = (i == 0 || i == 31 || i == 63);
            CHECK(tracker().takePending(watches[i]) == expect_dirty);
        }

        // First post-settle write to an unwatched gap page between watch 31 and watch 32 (kStride == 16 * kPage) +
        // a concurrent real watched write: initial harvest already saw and WP'd the gap once, so this second dirty
        // hit proves it is an active unwatched CPU buffer, unprotects it, and splits into 2 spans without missing
        // the real watched write.
        constexpr size_t kHotGapOffset = 31 * kStride + 8 * kPage;
        p[kHotGapOffset] = 77;
        p[32 * kStride + 50] = 99;
        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(stats.unwatched_runs == 1);
        CHECK(tracker().coalescedSpanCount() == 2);
        CHECK(tracker().takePending(watches[32]));
        CHECK(!tracker().takePending(watches[31]));

        // Second write to the excluded hot gap page triggers zero unwatched runs across the 2 spans.
        p[kHotGapOffset] = 88;
        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(stats.skipped || stats.spans_scanned == 2);
        CHECK(stats.span_fallbacks == 0);
        CHECK(stats.unwatched_runs == 0);
        CHECK(pending.empty());

        // Also exercise a gap page that was already WP'd before becoming a gap (watch + unwatch clears its
        // seen-unwatched history): first write keeps the span intact, second write splits it into 3 spans, and
        // third write produces zero unwatched runs.
        constexpr size_t kRetiredGapOffset = 15 * kStride + 8 * kPage;
        const WriteRange retired_r{addr(p + kRetiredGapOffset), kPage};
        const WriteTracker::WatchId w_retired = tracker().watch(std::span(&retired_r, 1));
        CHECK(w_retired != 0);
        tracker().unwatch(w_retired);
        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(tracker().coalescedSpanCount() == 2);
        CHECK(stats.unwatched_runs == 0);

        p[kRetiredGapOffset] = 11;
        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(pending.empty());
        CHECK(stats.unwatched_runs == 1);
        CHECK(tracker().coalescedSpanCount() == 2);

        p[kRetiredGapOffset] = 22;
        p[16 * kStride + 10] = 33;
        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(stats.unwatched_runs == 1);
        CHECK(tracker().coalescedSpanCount() == 3);
        CHECK(tracker().takePending(watches[16]));
        CHECK(!tracker().takePending(watches[15]));

        p[kRetiredGapOffset] = 33;
        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(stats.skipped || stats.spans_scanned == 3);
        CHECK(stats.span_fallbacks == 0);
        CHECK(stats.unwatched_runs == 0);
        CHECK(pending.empty());

        // Watches on both sides of the hot-gap splits continue detecting writes cleanly.
        p[15 * kStride + 7] = 44;
        p[16 * kStride + 7] = 45;
        p[31 * kStride + 7] = 55;
        p[32 * kStride + 7] = 66;
        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(stats.spans_scanned == 3);
        CHECK(stats.span_fallbacks == 0);
        CHECK(tracker().takePending(watches[15]));
        CHECK(tracker().takePending(watches[16]));
        CHECK(tracker().takePending(watches[31]));
        CHECK(tracker().takePending(watches[32]));

        for (const WriteTracker::WatchId wid : watches)
        {
            tracker().unwatch(wid);
        }
        tracker().unregisterRegion(addr(p), kTotal);
        vmRelease(p, kTotal);
    }

    // Unmapping a bridged gap (both without and with unregisterRegion) must never trigger repeat fallback storms.
    void testUnmappedBridgedGapNoFallbackStorm()
    {
#if !defined(_WIN32)
        if (tracker().mode() != WriteTracking::uffd_wp)
        {
            return;
        }
        constexpr size_t kWatchCount = 16;
        constexpr size_t kStride = 64 * 1024;
        constexpr size_t kTotal = kWatchCount * kStride;
        auto* p = static_cast<uint8_t*>(
            ::mmap(nullptr, kTotal, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        CHECK(p != MAP_FAILED);
        if (p == MAP_FAILED)
        {
            return;
        }
        for (size_t i = 0; i < kWatchCount; ++i)
        {
            p[i * kStride] = 1;
        }
        tracker().registerRegion(addr(p), kTotal);

        std::vector<WriteTracker::WatchId> watches;
        watches.reserve(kWatchCount);
        for (size_t i = 0; i < kWatchCount; ++i)
        {
            const WriteRange r{addr(p + i * kStride), kPage};
            const WriteTracker::WatchId wid = tracker().watch(std::span(&r, 1));
            CHECK(wid != 0);
            watches.push_back(wid);
        }

        std::vector<WriteTracker::WatchId> pending;
        WriteTracker::HarvestStats stats{};
        CHECK(tracker().harvest(pending, &stats));
        CHECK(tracker().coalescedSpanCount() == 1);
        CHECK(stats.span_fallbacks == 0);
        CHECK(pending.empty());

        // 1. Replace an unwatched bridged gap with an unregistered PROT_NONE placeholder WITHOUT unregisterRegion:
        //    must suffer at most one fallback, preserve sibling writes, and split only that bad gap.
        CHECK(vmUnmapView(p + 7 * kStride + 4 * kPage, 8 * kPage, true));
        p[0] = 42;
        p[15 * kStride] = 43;
        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(stats.span_fallbacks == 1);
        CHECK(tracker().coalescedSpanCount() == 2);
        for (size_t i = 0; i < kWatchCount; ++i)
        {
            CHECK(tracker().isWatchIntact(watches[i]));
            const bool expect_dirty = (i == 0 || i == 15);
            CHECK(tracker().takePending(watches[i]) == expect_dirty);
        }

        // Subsequent harvests must incur zero fallbacks across the 2 remaining bridged spans.
        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(stats.spans_scanned == 2);
        CHECK(stats.span_fallbacks == 0);
        CHECK(pending.empty());

        p[8 * kStride] = 77;
        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(stats.spans_scanned == 2);
        CHECK(stats.span_fallbacks == 0);
        CHECK(tracker().takePending(watches[8]));

        // 2. Unmapping another bridged gap WITH unregisterRegion() first incurs zero fallbacks immediately.
        tracker().unregisterRegion(addr(p + 3 * kStride + 4 * kPage), 8 * kPage);
        CHECK(vmUnmapView(p + 3 * kStride + 4 * kPage, 8 * kPage, true));
        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(stats.span_fallbacks == 0);
        CHECK(stats.spans_scanned == 3);
        CHECK(tracker().coalescedSpanCount() == 3);
        CHECK(pending.empty());

        for (const WriteTracker::WatchId wid : watches)
        {
            tracker().unwatch(wid);
        }
        tracker().unregisterRegion(addr(p), kTotal);
        ::munmap(p, kTotal);
#endif
    }

    // Spatial index accuracy in markWritten() / unwatch() for a range over 16 MiB and ranges straddling buckets.
    void testMarkWrittenSpatialBucketsAndLargeRanges()
    {
        constexpr size_t kMiB = 1ull << 20;
        constexpr size_t kLargeTestSize = 24 * kMiB;
        auto* p = static_cast<uint8_t*>(vmReserve(nullptr, kLargeTestSize));
        CHECK(p && vmCommit(p, kLargeTestSize, VmProt::read | VmProt::write));
        if (!p)
        {
            return;
        }
        settle();

        // Exercise creation + unwatch of a >16 MiB watch to verify large-entry cleanup.
        const WriteRange tmp_large{addr(p), 20 * kMiB};
        const WriteTracker::WatchId w_tmp = tracker().watch(std::span(&tmp_large, 1));
        CHECK(w_tmp != 0);
        tracker().unwatch(w_tmp);

        const WriteRange r_large{addr(p), 20 * kMiB};                          // > 16 MiB
        const WriteRange r_small_lo{addr(p + 20 * kMiB + 4096), kPage};        // single bucket
        const WriteRange r_small_cross{addr(p + 22 * kMiB - 65536), 131072};   // straddles 1 MiB bucket boundary
        const WriteRange r_small_hi{addr(p + 23 * kMiB + 512 * 1024), kPage};  // distinct upper bucket

        const WriteTracker::WatchId w_large = tracker().watch(std::span(&r_large, 1));
        const WriteTracker::WatchId w_small_lo = tracker().watch(std::span(&r_small_lo, 1));
        const WriteTracker::WatchId w_small_cross = tracker().watch(std::span(&r_small_cross, 1));
        const WriteTracker::WatchId w_small_hi = tracker().watch(std::span(&r_small_hi, 1));
        CHECK(w_large != 0 && w_small_lo != 0 && w_small_cross != 0 && w_small_hi != 0);

        auto checkPending = [&](bool large, bool lo, bool cross, bool hi) {
            CHECK(tracker().takePending(w_large) == large);
            CHECK(tracker().takePending(w_small_lo) == lo);
            CHECK(tracker().takePending(w_small_cross) == cross);
            CHECK(tracker().takePending(w_small_hi) == hi);
        };

        // Middle of >16 MiB large range.
        WriteRange mark{addr(p + 10 * kMiB), kPage};
        tracker().markWritten(std::span(&mark, 1));
        checkPending(true, false, false, false);

        // Last page of >16 MiB large range.
        mark = {addr(p + 20 * kMiB - kPage), kPage};
        tracker().markWritten(std::span(&mark, 1));
        checkPending(true, false, false, false);

        // Unwatched gap right between w_large and w_small_lo.
        mark = {addr(p + 20 * kMiB), kPage};
        tracker().markWritten(std::span(&mark, 1));
        checkPending(false, false, false, false);

        // Sub-page mark inside w_small_lo.
        mark = {addr(p + 20 * kMiB + 4096 + 64), 128};
        tracker().markWritten(std::span(&mark, 1));
        checkPending(false, true, false, false);

        // Lower bucket half and upper bucket half of straddling watch w_small_cross.
        mark = {addr(p + 22 * kMiB - 32768), kPage};
        tracker().markWritten(std::span(&mark, 1));
        checkPending(false, false, true, false);

        mark = {addr(p + 22 * kMiB + 32768), kPage};
        tracker().markWritten(std::span(&mark, 1));
        checkPending(false, false, true, false);

        // Multi-bucket range hitting w_small_cross and w_small_hi only.
        mark = {addr(p + 22 * kMiB), 2 * kMiB};
        tracker().markWritten(std::span(&mark, 1));
        checkPending(false, false, true, true);

        // Range spanning the tail of w_large and w_small_lo.
        mark = {addr(p + 19 * kMiB), 2 * kMiB};
        tracker().markWritten(std::span(&mark, 1));
        checkPending(true, true, false, false);

        // Huge range covering all four watches at once.
        mark = {addr(p), kLargeTestSize};
        tracker().markWritten(std::span(&mark, 1));
        checkPending(true, true, true, true);

        // Unwatch w_large and w_small_cross and verify they are cleanly removed from the index.
        tracker().unwatch(w_large);
        tracker().unwatch(w_small_cross);
        tracker().markWritten(std::span(&mark, 1));
        CHECK(!tracker().takePending(w_large));
        CHECK(tracker().takePending(w_small_lo));
        CHECK(!tracker().takePending(w_small_cross));
        CHECK(tracker().takePending(w_small_hi));

        tracker().unwatch(w_small_lo);
        tracker().unwatch(w_small_hi);
        vmRelease(p, kLargeTestSize);
    }

    // watchBatch(): adjacent + non-adjacent ranges, multi-range items, write detection, takePending/takeWritten,
    // unwatch, and per-item fallback when one range in a coalesced batch span cannot be armed.
    void testWatchBatch()
    {
        auto* p = static_cast<uint8_t*>(vmReserve(nullptr, kSize));
        CHECK(p && vmCommit(p, kSize, VmProt::read | VmProt::write));
        if (!p)
        {
            return;
        }
        std::memset(p, 1, kSize);
        settle();

        std::vector<std::vector<WriteRange>> batch = {
            {{addr(p), 4 * kPage}},                                                     // 0: adjacent to 1
            {{addr(p + 4 * kPage), 4 * kPage}},                                         // 1: adjacent to 0
            {{addr(p + 16 * kPage), 4 * kPage}},                                        // 2: non-adjacent
            {{addr(p + 32 * kPage), 2 * kPage}, {addr(p + 40 * kPage), 2 * kPage}},     // 3: multi-range item
            {},                                                                         // 4: empty -> 0
        };
        std::vector<WriteTracker::WatchId> ids(batch.size(), 999);
        tracker().watchBatch(batch, ids);
        CHECK(ids[0] != 0 && ids[1] != 0 && ids[2] != 0 && ids[3] != 0);
        CHECK(ids[4] == 0);
        CHECK(ids[0] != ids[1] && ids[1] != ids[2] && ids[2] != ids[3] && ids[0] != ids[3]);
        CHECK(!written(ids[0]) && !written(ids[1]) && !written(ids[2]) && !written(ids[3]));

        if (tracker().mode() == WriteTracking::uffd_wp)
        {
            std::vector<WriteTracker::WatchId> pending;
            CHECK(tracker().harvest(pending));
            // 0+1 coalesce into 1 span, 2 is 1 span, 3 has 2 non-adjacent sub-ranges -> 4 spans total.
            CHECK(tracker().coalescedSpanCount() == 4);
            CHECK(pending.empty());

            p[kPage + 7] = 11;
            p[41 * kPage + 3] = 22;
            CHECK(tracker().harvest(pending));
            CHECK(tracker().takePending(ids[0]));
            CHECK(!tracker().takePending(ids[1]));
            CHECK(!tracker().takePending(ids[2]));
            CHECK(tracker().takePending(ids[3]));
            CHECK(!tracker().takePending(ids[0]));
            CHECK(!tracker().takePending(ids[3]));
        }

        // Write detection via takeWritten() across all active modes.
        p[5 * kPage + 12] = 33;
        p[18 * kPage + 99] = 44;
        CHECK(!written(ids[0]));
        CHECK(written(ids[1]));
        CHECK(written(ids[2]));
        CHECK(!written(ids[3]));
        CHECK(!written(ids[1]));
        CHECK(!written(ids[2]));

        // markWritten() + takePending() on batch-created watch.
        const WriteRange mark_r{addr(p + 32 * kPage), kPage};
        tracker().markWritten(std::span(&mark_r, 1));
        CHECK(!tracker().takePending(ids[0]));
        CHECK(!tracker().takePending(ids[1]));
        CHECK(!tracker().takePending(ids[2]));
        CHECK(tracker().takePending(ids[3]));
        CHECK(!tracker().takePending(ids[3]));

        for (const WriteTracker::WatchId wid : ids)
        {
            tracker().unwatch(wid);
        }
        p[0] = 55;
        CHECK(p[0] == 55);
        vmRelease(p, kSize);

#if !defined(_WIN32)
        if (tracker().mode() == WriteTracking::uffd_wp)
        {
            // Fallback test: an unarmable file-backed MAP_SHARED mapping sits between two valid adjacent items so the
            // merged span fails arm(), and watchBatch() must fall back to arming valid items individually while
            // failing only items touching the invalid range.
            auto* q = static_cast<uint8_t*>(
                ::mmap(nullptr, 16 * kPage, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
            CHECK(q != MAP_FAILED);
            if (q != MAP_FAILED)
            {
                std::memset(q, 1, 16 * kPage);
                const int ro_fd = ::open("/proc/self/exe", O_RDONLY | O_CLOEXEC);
                CHECK(ro_fd >= 0);
                if (ro_fd >= 0)
                {
                    void* mapped = ::mmap(q + 4 * kPage, 4 * kPage, PROT_READ, MAP_SHARED | MAP_FIXED, ro_fd, 0);
                    ::close(ro_fd);
                    CHECK(mapped == q + 4 * kPage);

                    std::vector<std::vector<WriteRange>> fb_batch = {
                        {{addr(q), 4 * kPage}},                                             // 0: valid, adjacent to bad
                        {{addr(q + 4 * kPage), 4 * kPage}},                                 // 1: invalid -> 0
                        {{addr(q + 8 * kPage), 4 * kPage}},                                 // 2: valid, adjacent to bad
                        {{addr(q + 12 * kPage), 2 * kPage}, {addr(q + 4 * kPage), kPage}},  // 3: mixed -> 0
                        {{addr(q + 14 * kPage), 2 * kPage}},                                // 4: valid, separate
                    };
                    std::vector<WriteTracker::WatchId> fb_ids(fb_batch.size(), 999);
                    tracker().watchBatch(fb_batch, fb_ids);
                    CHECK(fb_ids[0] != 0);
                    CHECK(fb_ids[1] == 0);
                    CHECK(fb_ids[2] != 0);
                    CHECK(fb_ids[3] == 0);
                    CHECK(fb_ids[4] != 0);

                    std::vector<WriteTracker::WatchId> pending;
                    CHECK(tracker().harvest(pending));
                    CHECK(pending.empty());

                    q[kPage] = 7;
                    q[9 * kPage] = 8;
                    q[15 * kPage] = 9;
                    CHECK(tracker().harvest(pending));
                    CHECK(tracker().takePending(fb_ids[0]));
                    CHECK(tracker().takePending(fb_ids[2]));
                    CHECK(tracker().takePending(fb_ids[4]));

                    tracker().unwatch(fb_ids[0]);
                    tracker().unwatch(fb_ids[2]);
                    tracker().unwatch(fb_ids[4]);
                }
                ::munmap(q, 16 * kPage);
            }
        }
#endif
    }

    // excludeBridgedRange(): on an unarmed pre-registered region (prevents bridging without issuing unnecessary WP
    // clear) and on armed regions (both watch()-armed and bridged-harvest()-armed, verifying WP is actually cleared).
    void testExcludeBridgedRange()
    {
#if !defined(_WIN32)
        if (tracker().mode() != WriteTracking::uffd_wp)
        {
            return;
        }
        constexpr size_t kWatchCount = 16;
        constexpr size_t kStride = 64 * 1024;
        constexpr size_t kTotal = kWatchCount * kStride;
        auto* p = static_cast<uint8_t*>(
            ::mmap(nullptr, kTotal, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        CHECK(p != MAP_FAILED);
        if (p == MAP_FAILED)
        {
            return;
        }
        for (size_t i = 0; i < kWatchCount; ++i)
        {
            p[i * kStride] = 1;
        }
        // Touch a gap page in stride 3 (excluded while unarmed), stride 9 (armed via watch+unwatch then excluded),
        // and stride 12 (armed via bridged harvest then excluded).
        const uint64_t unarmed_gap = addr(p + 3 * kStride + 4 * kPage);
        const uint64_t armed_gap = addr(p + 9 * kStride + 4 * kPage);
        const uint64_t harvest_gap = addr(p + 12 * kStride + 4 * kPage);
        p[3 * kStride + 4 * kPage] = 1;
        p[9 * kStride + 4 * kPage] = 1;
        p[12 * kStride + 4 * kPage] = 1;

        tracker().registerRegion(addr(p), kTotal);

        // 1. Exclude unarmed pre-registered region before creating watches.
        tracker().excludeBridgedRange(unarmed_gap, 4 * kPage);
        // Repeat call on same region must be a clean no-op.
        tracker().excludeBridgedRange(unarmed_gap, 4 * kPage);

        std::vector<std::vector<WriteRange>> batch;
        batch.reserve(kWatchCount);
        for (size_t i = 0; i < kWatchCount; ++i)
        {
            batch.push_back({{addr(p + i * kStride), kPage}});
        }
        std::vector<WriteTracker::WatchId> watches(kWatchCount, 0);
        tracker().watchBatch(batch, watches);
        for (size_t i = 0; i < kWatchCount; ++i)
        {
            CHECK(watches[i] != 0);
        }

        // First harvest: adjacent watches must NOT bridge across unarmed_gap (2 spans), while harvest_gap inside
        // span 2 is seen dirty once and gets write-protected by harvest().
        std::vector<WriteTracker::WatchId> pending;
        WriteTracker::HarvestStats stats{};
        CHECK(tracker().harvest(pending, &stats));
        CHECK(tracker().coalescedSpanCount() == 2);
        CHECK(stats.spans_scanned == 2);
        CHECK(stats.span_fallbacks == 0);
        CHECK(pending.empty());

        // Writing to the excluded unarmed gap causes zero unwatched runs and does not disturb neighbor watches.
        p[3 * kStride + 4 * kPage] = 42;
        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(stats.skipped || stats.spans_scanned == 2);
        CHECK(stats.unwatched_runs == 0);
        CHECK(pending.empty());

        // 2. Arm armed_gap via watch() + unwatch() (WP remains set), verify WP is active, then excludeBridgedRange()
        //    and verify WP is cleared and span splits into 3.
        const WriteRange armed_r{armed_gap, 4 * kPage};
        const WriteTracker::WatchId w_tmp = tracker().watch(std::span(&armed_r, 1));
        CHECK(w_tmp != 0);
        tracker().unwatch(w_tmp);

        std::vector<WriteRange> runs;
        CHECK(write_tracker_os::collect(armed_gap, 4 * kPage, WriteTracking::uffd_wp, false, runs));
        CHECK(runs.empty()); // WP is set -> PAGE_IS_WRITTEN is false

        tracker().excludeBridgedRange(armed_gap, 4 * kPage);

        runs.clear();
        CHECK(write_tracker_os::collect(armed_gap, 4 * kPage, WriteTracking::uffd_wp, false, runs));
        CHECK(runs.size() == 1 && runs[0].addr == armed_gap && runs[0].size == 4 * kPage); // WP cleared

        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(tracker().coalescedSpanCount() == 3);
        CHECK(stats.spans_scanned == 3);
        CHECK(stats.unwatched_runs == 0);

        // 3. harvest_gap was armed by bridged harvest() above; verify WP is active, then excludeBridgedRange()
        //    must clear WP and split into 4 spans.
        runs.clear();
        CHECK(write_tracker_os::collect(harvest_gap, kPage, WriteTracking::uffd_wp, false, runs));
        CHECK(runs.empty()); // WP is set from bridged harvest()

        tracker().excludeBridgedRange(harvest_gap, kPage);

        runs.clear();
        CHECK(write_tracker_os::collect(harvest_gap, kPage, WriteTracking::uffd_wp, false, runs));
        CHECK(runs.size() == 1 && runs[0].addr == harvest_gap && runs[0].size == kPage); // WP cleared

        pending.clear();
        CHECK(tracker().harvest(pending, &stats));
        CHECK(tracker().coalescedSpanCount() == 4);
        CHECK(stats.spans_scanned == 4);
        CHECK(stats.unwatched_runs == 0);

        for (const WriteTracker::WatchId wid : watches)
        {
            tracker().unwatch(wid);
        }
        tracker().unregisterRegion(addr(p), kTotal);
        ::munmap(p, kTotal);
#endif
    }

    // Pages the producer wrote whole are watched without page protection: only its reports count there. A watch
    // reaching past them, or made after they were dropped, is protected as usual.
    void testProducerWrites()
    {
        auto* p = static_cast<uint8_t*>(vmReserve(nullptr, kSize));
        CHECK(p && vmCommit(p, kSize, VmProt::read | VmProt::write));
        if (!p)
        {
            return;
        }
        std::memset(p, 1, kSize);
        settle();
        // Pages 1-8 whole; pages 0 and 9 only in part.
        const WriteRange loaded{addr(p) + kPage - 16, 8 * kPage + 32};
        tracker().noteProducerWrites(std::span(&loaded, 1));

        const WriteRange inside{addr(p) + 2 * kPage, 4 * kPage};
        const WriteRange edge{addr(p) + 8 * kPage, 2 * kPage};
        const WriteTracker::WatchId wi = tracker().watch(std::span(&inside, 1));
        const WriteTracker::WatchId we = tracker().watch(std::span(&edge, 1));
        std::vector<std::vector<WriteRange>> batch{{inside}, {edge}};
        std::vector<WriteTracker::WatchId> ids(2, 0);
        tracker().watchBatch(batch, ids);
        CHECK(wi != 0 && we != 0 && ids[0] != 0 && ids[1] != 0);
        CHECK(!written(wi) && !written(we) && !written(ids[0]) && !written(ids[1]));

        p[3 * kPage] = 2; // the assumption: the title does not store to loaded data
        CHECK(!written(wi));
        CHECK(!written(ids[0]));
        p[9 * kPage + 8] = 2; // page 9 was only partly loaded, so it stays protected
        CHECK(written(we));
        CHECK(written(ids[1]));

        const WriteRange reload{addr(p) + 4 * kPage, kPage};
        tracker().noteProducerWrites(std::span(&reload, 1));
        CHECK(written(wi));
        CHECK(written(ids[0]));
        CHECK(!written(wi));

        tracker().dropProducerRange(addr(p), 16 * kPage);
        const WriteTracker::WatchId wd = tracker().watch(std::span(&inside, 1));
        CHECK(wd != 0 && !written(wd));
        p[5 * kPage] = 3;
        CHECK(written(wd));

        for (const WriteTracker::WatchId id : {wi, we, ids[0], ids[1], wd})
        {
            tracker().unwatch(id);
        }
        vmRelease(p, kSize);
    }

    // SpanCoverage against a byte map: later writes replace the parts they cover, since() and dropThrough() by version.
    void testSpanCoverage()
    {
        constexpr uint64_t kBytes = 96;
        std::mt19937_64 rng(77);
        int mismatches = 0;
        for (int round = 0; round < 50; ++round)
        {
            ame::SpanCoverage cover;
            std::vector<uint64_t> version(kBytes, 0); // 0: never written
            std::vector<uint8_t> unknown(kBytes, 0);
            uint64_t dropped = 0;
            for (uint64_t v = 1; v <= 60; ++v)
            {
                const uint64_t a = rng() % kBytes;
                const uint64_t b = a + rng() % (kBytes - a + 1);
                const bool unk = rng() % 5 == 0;
                cover.write(a, b, v, unk ? ame::SpanState::unknown : ame::SpanState::written);
                for (uint64_t i = a; i < b; ++i)
                {
                    version[i] = v;
                    unknown[i] = unk;
                }
                if (rng() % 10 == 0)
                {
                    dropped = v - rng() % 3;
                    cover.dropThrough(dropped);
                    for (uint64_t i = 0; i < kBytes; ++i)
                    {
                        version[i] = version[i] <= dropped ? 0 : version[i];
                    }
                }
                const uint64_t after = rng() % (v + 1);
                const uint64_t qa = rng() % kBytes;
                const uint64_t qb = qa + rng() % (kBytes - qa + 1);
                std::vector<uint64_t> got(kBytes, 0);
                std::vector<uint8_t> got_unknown(kBytes, 0);
                uint64_t prev_end = 0;
                for (const ame::CoveredSpan& span : cover.since(after, qa, qb))
                {
                    mismatches += span.start < prev_end || span.end <= span.start || span.start < qa || span.end > qb;
                    prev_end = span.end;
                    for (uint64_t i = span.start; i < span.end && i < kBytes; ++i)
                    {
                        got[i] = span.version;
                        got_unknown[i] = span.state == ame::SpanState::unknown;
                    }
                }
                for (uint64_t i = 0; i < kBytes; ++i)
                {
                    const bool want = i >= qa && i < qb && version[i] > after;
                    mismatches += want ? (got[i] != version[i] || got_unknown[i] != unknown[i]) : got[i] != 0;
                }
            }
        }
        CHECK(mismatches == 0);
    }

    // Reported writes reach a watch as versioned spans of its first range; a watch that keeps them stays pending
    // until they are taken, and a write seen only through an alias leaves the first range unknown.
    void testWrittenSpans()
    {
        const VmSectionHandle section = vmSectionCreate(kSize);
        auto* v1 = static_cast<uint8_t*>(
            vmMapView(section, 0, kSize, nullptr, VmPlacement::anywhere, VmProt::read | VmProt::write));
        auto* v2 = static_cast<uint8_t*>(
            vmMapView(section, 0, kSize, nullptr, VmPlacement::anywhere, VmProt::read | VmProt::write));
        CHECK(section != kInvalidVmSection && v1 && v2);
        if (section == kInvalidVmSection || !v1 || !v2)
        {
            return;
        }
        tracker().registerRegion(addr(v1), kSize);
        tracker().registerRegion(addr(v2), kSize);
        const std::vector<WriteRange> ranges{{addr(v1) + 16 * kPage, 32 * kPage}, {addr(v2) + 16 * kPage, 32 * kPage}};
        const WriteTracker::WatchId id = tracker().watch(ranges);
        CHECK(id != 0);
        tracker().keepWrittenSpans(id);
        const uint64_t base = addr(v1) + 16 * kPage;

        const uint64_t v0 = tracker().writerVersion();
        const WriteRange first{base + 100, 300};
        const WriteRange second{base + 5 * kPage, 2 * kPage};
        tracker().noteProducerWrites(std::span(&first, 1));
        tracker().markWritten(std::span(&second, 1));
        CHECK(tracker().writerVersion() == v0 + 2);
        uint8_t causes = 0;
        CHECK(tracker().takePending(id, &causes));
        CHECK((causes & write_cause::producer) && (causes & write_cause::reported) && (causes & write_cause::primary));
        // Not taken yet: still pending.
        CHECK(tracker().takePending(id));
        std::vector<ame::CoveredSpan> spans;
        tracker().takeWrittenSpans(id, v0 + 1, spans);
        CHECK(spans.size() == 1 && spans[0].start == first.addr && spans[0].end == first.addr + first.size &&
              spans[0].version == v0 + 1 && spans[0].state == ame::SpanState::written);
        CHECK(tracker().takePending(id));
        tracker().takeWrittenSpans(id, tracker().writerVersion(), spans);
        CHECK(spans.size() == 1 && spans[0].start == second.addr && spans[0].version == v0 + 2);
        CHECK(tracker().takePending(id));
        CHECK(!tracker().takePending(id));

        // A write reported only through the alias: the watch's first range is unknown as a whole.
        const WriteRange alias_only{addr(v2) + 20 * kPage, 64};
        tracker().noteProducerWrites(std::span(&alias_only, 1));
        CHECK(tracker().takePending(id, &causes) && (causes & write_cause::primary) == 0);
        tracker().takeWrittenSpans(id, tracker().writerVersion(), spans);
        CHECK(spans.size() == 1 && spans[0].start == base && spans[0].end == base + 32 * kPage &&
              spans[0].state == ame::SpanState::unknown);
        CHECK(tracker().takePending(id));
        CHECK(!tracker().takePending(id));

        // A watch that does not keep its spans drops them with its pending flag.
        const WriteTracker::WatchId plain = tracker().watch(std::span(&ranges[0], 1));
        tracker().noteProducerWrites(std::span(&first, 1));
        CHECK(tracker().takePending(plain));
        CHECK(!tracker().takePending(plain));
        tracker().takeWrittenSpans(plain, tracker().writerVersion(), spans);
        CHECK(spans.empty());

        tracker().dropProducerRange(addr(v1), kSize);
        tracker().dropProducerRange(addr(v2), kSize);
        tracker().unwatch(id);
        tracker().unwatch(plain);
        vmUnmapView(v1, kSize);
        vmUnmapView(v2, kSize);
        vmSectionClose(section);
    }

    // A reported-only watch sees no CPU store, by scan or by its own collection, and every reported write into its
    // first range as a span with that write's version.
    void testReportedWatch()
    {
        auto* p = static_cast<uint8_t*>(vmReserve(nullptr, kSize));
        CHECK(p && vmCommit(p, kSize, VmProt::read | VmProt::write));
        if (!p)
        {
            return;
        }
        std::memset(p, 1, kSize);
        settle();
        const WriteRange range{addr(p) + 4 * kPage, 16 * kPage};
        const WriteTracker::WatchId id = tracker().watchReported(std::span(&range, 1));
        CHECK(id != 0);
        p[6 * kPage] = 2;
        std::vector<WriteTracker::WatchId> pending;
        if (tracker().harvest(pending))
        {
            CHECK(std::find(pending.begin(), pending.end(), id) == pending.end());
        }
        CHECK(!written(id));

        const uint64_t v0 = tracker().writerVersion();
        const WriteRange loaded{addr(p) + 8 * kPage, 2 * kPage};
        tracker().noteProducerWrites(std::span(&loaded, 1));
        CHECK(tracker().writerVersion() == v0 + 1);
        CHECK(tracker().isPending(id));
        std::vector<ame::CoveredSpan> spans;
        tracker().takeWrittenSpans(id, tracker().writerVersion(), spans);
        CHECK(spans.size() == 1 && spans[0].start == loaded.addr && spans[0].end == loaded.addr + loaded.size &&
              spans[0].version == v0 + 1 && spans[0].state == ame::SpanState::written);
        CHECK(tracker().takePending(id));
        CHECK(!tracker().takePending(id));
        tracker().dropProducerRange(addr(p), kSize);
        tracker().unwatch(id);
        vmRelease(p, kSize);
    }

    // rearmBatch acknowledges writes made before it, like takeWritten, and later writes are reported again; a
    // write it finds still reaches an overlapping watch outside the batch.
    void testRearmBatch()
    {
        auto* p = static_cast<uint8_t*>(vmReserve(nullptr, kSize));
        CHECK(p && vmCommit(p, kSize, VmProt::read | VmProt::write));
        if (!p)
        {
            return;
        }
        std::memset(p, 1, kSize);
        settle();
        const WriteRange a{addr(p), 4 * kPage};
        const WriteRange b{addr(p) + 4 * kPage, 4 * kPage};
        const WriteRange c{addr(p) + 2 * kPage, 4 * kPage};
        const WriteTracker::WatchId wa = tracker().watch(std::span(&a, 1));
        const WriteTracker::WatchId wb = tracker().watch(std::span(&b, 1));
        const WriteTracker::WatchId wc = tracker().watch(std::span(&c, 1));
        CHECK(wa != 0 && wb != 0 && wc != 0);
        p[kPage] = 2;
        p[3 * kPage] = 2;
        p[5 * kPage] = 2;
        const WriteTracker::WatchId batch[] = {wa, wb};
        tracker().rearmBatch(batch);
        CHECK(written(wc)); // pages 3 and 5 are in c too
        if (softDirty())
        {
            // Bits only clear at an epoch end, so this epoch's writes come back once after it.
            settle();
            (void)tracker().takeWritten(wa);
            (void)tracker().takeWritten(wb);
        }
        CHECK(!written(wa));
        CHECK(!written(wb));
        p[6 * kPage] = 3;
        CHECK(written(wb));
        CHECK(!written(wa));
        for (const WriteTracker::WatchId id : {wa, wb, wc})
        {
            tracker().unwatch(id);
        }
        vmRelease(p, kSize);
    }

    // The sorted-vector interval lists IntervalSet replaced, as the reference for its results.
    namespace interval_ref
    {
        using List = std::vector<ame::Interval>;

        bool insert(List& list, uint64_t start, uint64_t end)
        {
            if (end <= start)
            {
                return false;
            }
            auto it = std::lower_bound(list.begin(), list.end(), start,
                                       [](const ame::Interval& iv, uint64_t val) { return iv.end < val; });
            if (it != list.end() && it->start <= start && it->end >= end)
            {
                return false;
            }
            uint64_t new_start = start;
            uint64_t new_end = end;
            auto merge_end = it;
            while (merge_end != list.end() && merge_end->start <= new_end)
            {
                new_start = std::min(new_start, merge_end->start);
                new_end = std::max(new_end, merge_end->end);
                ++merge_end;
            }
            if (it == merge_end)
            {
                list.insert(it, {new_start, new_end});
            }
            else
            {
                *it = {new_start, new_end};
                list.erase(it + 1, merge_end);
            }
            return true;
        }

        bool subtract(List& list, uint64_t start, uint64_t end)
        {
            if (end <= start)
            {
                return false;
            }
            auto it = std::lower_bound(list.begin(), list.end(), start,
                                       [](const ame::Interval& iv, uint64_t val) { return iv.end <= val; });
            if (it == list.end() || it->start >= end)
            {
                return false;
            }
            if (it->start < start && it->end > end)
            {
                const uint64_t tail_end = it->end;
                it->end = start;
                list.insert(it + 1, {end, tail_end});
                return true;
            }
            if (it->start < start)
            {
                it->end = start;
                ++it;
            }
            auto erase_end = it;
            while (erase_end != list.end() && erase_end->end <= end)
            {
                ++erase_end;
            }
            if (erase_end != list.end() && erase_end->start < end)
            {
                erase_end->start = end;
            }
            list.erase(it, erase_end);
            return true;
        }

        bool contains(const List& list, uint64_t start, uint64_t end)
        {
            if (end <= start)
            {
                return false;
            }
            const auto it = std::lower_bound(list.begin(), list.end(), end,
                                             [](const ame::Interval& iv, uint64_t val) { return iv.end < val; });
            return it != list.end() && it->start <= start;
        }

        bool intersects(const List& list, uint64_t start, uint64_t end)
        {
            if (end <= start)
            {
                return false;
            }
            const auto it = std::lower_bound(list.begin(), list.end(), start,
                                             [](const ame::Interval& iv, uint64_t val) { return iv.end <= val; });
            return it != list.end() && it->start < end;
        }

        void intersect(const List& list, uint64_t start, uint64_t end, List& out)
        {
            if (end <= start)
            {
                return;
            }
            auto it = std::lower_bound(list.begin(), list.end(), start,
                                       [](const ame::Interval& iv, uint64_t val) { return iv.end <= val; });
            for (; it != list.end() && it->start < end; ++it)
            {
                const uint64_t lo = std::max(it->start, start);
                const uint64_t hi = std::min(it->end, end);
                if (hi > lo)
                {
                    out.push_back({lo, hi});
                }
            }
        }

        bool same(const List& a, const List& b)
        {
            return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const auto& x, const auto& y) {
                       return x.start == y.start && x.end == y.end;
                   });
        }
    } // namespace interval_ref

    // IntervalSet gives the old lists' answers and contents (and covered lengths and run ends) for random inserts,
    // subtractions and queries, with touching, nested and empty ranges and ranges at both ends of the address space.
    void testIntervalSet()
    {
        std::mt19937_64 rng(1234);
        auto coord = [&]() -> uint64_t {
            const uint64_t v = rng() % 65;
            return rng() % 16 == 0 ? UINT64_MAX - (64 - v) : v;
        };
        int mismatches = 0;
        for (int round = 0; round < 20; ++round)
        {
            ame::IntervalSet set;
            interval_ref::List ref;
            for (int op = 0; op < 400; ++op)
            {
                uint64_t a = coord();
                uint64_t b = coord();
                if (a > b)
                {
                    std::swap(a, b);
                }
                if (rng() % 8 == 0)
                {
                    b = a; // empty
                }
                const uint64_t kind = rng() % 5;
                int got = 0;
                int want = 0;
                if (kind < 2)
                {
                    got = set.insert(a, b);
                    want = interval_ref::insert(ref, a, b);
                }
                else if (kind < 4)
                {
                    got = set.subtract(a, b);
                    want = interval_ref::subtract(ref, a, b);
                }
                else
                {
                    interval_ref::List got_parts;
                    interval_ref::List want_parts;
                    set.intersect(a, b, got_parts);
                    interval_ref::intersect(ref, a, b, want_parts);
                    mismatches += !interval_ref::same(got_parts, want_parts);
                    uint64_t want_covered = 0;
                    for (const ame::Interval& iv : want_parts)
                    {
                        want_covered += iv.end - iv.start;
                    }
                    mismatches += set.coveredLength(a, b) != want_covered;
                    // The end of the run holding `a`: what a page-by-page walk from `a` reaches.
                    uint64_t want_end = a;
                    for (const ame::Interval& iv : ref)
                    {
                        if (iv.start <= a && a < iv.end)
                        {
                            want_end = iv.end;
                        }
                    }
                    mismatches += set.endOfIntervalAt(a) != want_end;
                    got = int(set.contains(a, b)) * 2 + int(set.intersects(a, b));
                    want = int(interval_ref::contains(ref, a, b)) * 2 + int(interval_ref::intersects(ref, a, b));
                }
                interval_ref::List contents;
                set.forEach([&](const ame::Interval& iv) { contents.push_back(iv); });
                mismatches += got != want || !interval_ref::same(contents, ref) || set.size() != ref.size();
            }
        }
        CHECK(mismatches == 0);
    }

    // watchesOverlapping() and markWritten() agree with a brute-force overlap test for ranges at and across the
    // index's bucket edges (64 KiB, 1 MiB, 16 MiB), overlapping watches and multi-range watches, and report each
    // watch once, before and after some watches leave.
    void testIndexAgainstBruteForce()
    {
        constexpr uint64_t kMiB = 1ull << 20;
        constexpr uint64_t kSpan = 96 * kMiB;
        auto* raw = static_cast<uint8_t*>(vmReserve(nullptr, kSpan));
        CHECK(raw && vmCommit(raw, kSpan, VmProt::read | VmProt::write));
        if (!raw)
        {
            return;
        }
        settle();
        const uint64_t base = (addr(raw) + 16 * kMiB - 1) & ~(16 * kMiB - 1);
        const uint64_t limit = addr(raw) + kSpan;
        struct Watch
        {
            std::vector<WriteRange> ranges;
            WriteTracker::WatchId id{0};
        };
        std::vector<Watch> watches = {
            {{{base, 64 * 1024}}},                                       // one 64 KiB bucket
            {{{base + 128 * 1024 - kPage, 64 * 1024}}},                  // across a 64 KiB edge
            {{{base + kMiB - 8 * kPage, 17 * kPage}}},                   // across a 1 MiB edge
            {{{base + kPage, 16 * kMiB}}},                               // across a 16 MiB edge
            {{{base + 120 * 1024, kMiB}}},                               // overlaps the first three
            {{{base + 3 * kMiB, kPage}, {base + 5 * kMiB - kPage, 2 * kPage}, {base + 40 * kMiB, 20 * kMiB}}},
            {{{base + 32 * kMiB - 64 * 1024, 128 * 1024}}},              // across a 16 MiB and a 1 MiB edge
        };
        std::mt19937_64 rng(99);
        for (int i = 0; i < 40; ++i)
        {
            const uint64_t at = base + (rng() % ((limit - base - 2 * kMiB) / kPage)) * kPage;
            watches.push_back({{{at, (1 + rng() % 300) * kPage}}});
        }
        for (Watch& w : watches)
        {
            w.id = tracker().watch(w.ranges);
            CHECK(w.id != 0);
        }

        int mismatches = 0;
        auto check = [&](const WriteRange& q) {
            std::vector<WriteTracker::WatchId> want;
            for (const Watch& w : watches)
            {
                for (const WriteRange& r : w.ranges)
                {
                    if (w.id != 0 && r.addr < q.addr + q.size && q.addr < r.addr + r.size)
                    {
                        want.push_back(w.id);
                        break;
                    }
                }
            }
            std::vector<WriteTracker::WatchId> got;
            tracker().watchesOverlapping(std::span(&q, 1), got);
            std::sort(got.begin(), got.end());
            std::sort(want.begin(), want.end());
            mismatches += got != want;

            tracker().markWritten(std::span(&q, 1));
            for (const Watch& w : watches)
            {
                if (w.id != 0)
                {
                    const bool hit = std::binary_search(want.begin(), want.end(), w.id);
                    mismatches += tracker().takePending(w.id) != hit;
                }
            }
        };
        auto sweep = [&] {
            const uint64_t edges[] = {base, base + 64 * 1024, base + 128 * 1024, base + kMiB, base + 16 * kMiB,
                                      base + 32 * kMiB, base + 48 * kMiB};
            for (const uint64_t e : edges)
            {
                check({e - kPage, kPage});
                check({e, kPage});
                check({e - 1, 2});
            }
            for (int i = 0; i < 300; ++i)
            {
                const uint64_t at = base + rng() % (limit - base - 4 * kMiB);
                check({at, 1 + rng() % (rng() % 4 == 0 ? 3 * kMiB : 64 * 1024)});
            }
            check({base, limit - base});
        };
        sweep();
        for (size_t i = 0; i < watches.size(); i += 2)
        {
            tracker().unwatch(watches[i].id);
            watches[i].id = 0;
        }
        sweep();
        CHECK(mismatches == 0);
        for (const Watch& w : watches)
        {
            tracker().unwatch(w.id);
        }
        vmRelease(raw, kSpan);
    }

    // harvest() and rearmBatch() scan with the tracker unlocked. A write made before takeWritten() or harvest()
    // starts is still reported when another thread's scan of an overlapping watch re-armed the page first.
    void testScansRacingConsumers()
    {
        if (tracker().mode() != WriteTracking::uffd_wp)
        {
            return;
        }
        auto* p = static_cast<uint8_t*>(vmReserve(nullptr, kSize));
        CHECK(p && vmCommit(p, kSize, VmProt::read | VmProt::write));
        if (!p)
        {
            return;
        }
        std::memset(p, 1, kSize);
        const WriteRange whole{addr(p), 64 * kPage};
        const WriteRange one{addr(p) + 8 * kPage, kPage};
        const WriteTracker::WatchId w_whole = tracker().watch(std::span(&whole, 1));
        const WriteTracker::WatchId w_one = tracker().watch(std::span(&one, 1));
        CHECK(w_whole != 0 && w_one != 0);

        std::atomic<bool> stop{false};
        std::thread rearmer([&] {
            while (!stop.load(std::memory_order_relaxed))
            {
                tracker().rearmBatch(std::span(&w_whole, 1));
            }
        });
        std::thread harvester([&] {
            std::vector<WriteTracker::WatchId> out;
            while (!stop.load(std::memory_order_relaxed))
            {
                tracker().harvest(out);
            }
        });
        int missed_take = 0;
        int missed_harvest = 0;
        std::vector<WriteTracker::WatchId> pending;
        for (int i = 0; i < 2000; ++i)
        {
            p[8 * kPage + (i % 64)] = static_cast<uint8_t>(i);
            missed_take += !tracker().takeWritten(w_one);
            p[8 * kPage + (i % 64)] = static_cast<uint8_t>(i + 1);
            tracker().harvest(pending);
            missed_harvest += std::find(pending.begin(), pending.end(), w_one) == pending.end();
            tracker().takePending(w_one);
        }
        stop = true;
        rearmer.join();
        harvester.join();
        CHECK(missed_take == 0);
        CHECK(missed_harvest == 0);
        tracker().unwatch(w_whole);
        tracker().unwatch(w_one);
        vmRelease(p, kSize);
    }

    // harvest() skips its walk when the process took no page fault and changed no mapping since a walk began
    // (AME_HARVEST_FAULT_GATE): with nothing written it skips, a write by any thread (the kernel's own included) or a
    // view mapped over a watched range makes the next one walk and find it, and while a thread writes pages at
    // random times no write made before a harvest started is missed, skipped harvests in between included.
    void testFaultGate()
    {
#if !defined(_WIN32)
        if (tracker().mode() != WriteTracking::uffd_wp)
        {
            return;
        }
        const bool gate = ame::config().platform.harvest_fault_gate;
        constexpr uint64_t kPages = 64;
        const VmSectionHandle s = vmSectionCreate(2 * kPages * kPage);
        void* place = vmReservePlaceholder(kPages * kPage, 0x10000);
        CHECK(s != kInvalidVmSection && place);
        if (s == kInvalidVmSection || !place)
        {
            return;
        }
        auto* p = static_cast<uint8_t*>(
            vmMapView(s, 0, kPages * kPage, place, VmPlacement::replace, VmProt::read | VmProt::write));
        CHECK(p == place);
        if (!p)
        {
            vmReleasePlaceholder(place, kPages * kPage);
            vmSectionClose(s);
            return;
        }
        std::memset(p, 1, kPages * kPage);
        tracker().registerRegion(addr(p), kPages * kPage);
        std::vector<WriteTracker::WatchId> ids(kPages);
        for (uint64_t i = 0; i < kPages; ++i)
        {
            const WriteRange r{addr(p) + i * kPage, kPage};
            ids[i] = tracker().watch(std::span(&r, 1));
            CHECK(ids[i] != 0);
        }
        std::vector<WriteTracker::WatchId> pending;
        pending.reserve(kPages);
        WriteTracker::HarvestStats stats{};
        auto harvestSkips = [&] {
            // Allocations of the first calls may fault; the gate settles once nothing does.
            for (int i = 0; i < 8; ++i)
            {
                CHECK(tracker().harvest(pending, &stats));
                if (stats.skipped)
                {
                    return true;
                }
            }
            return false;
        };
        auto reported = [&](uint64_t page) {
            return std::find(pending.begin(), pending.end(), ids[page]) != pending.end() &&
                   tracker().takePending(ids[page]);
        };
        CHECK(harvestSkips() == gate);
        CHECK(pending.empty());

        p[5 * kPage] = 2;
        CHECK(tracker().harvest(pending, &stats));
        CHECK(!stats.skipped);
        CHECK(reported(5));
        CHECK(harvestSkips() == gate);

        // A write the kernel makes for a syscall faults like the title's.
        int pipe_fds[2] = {-1, -1};
        CHECK(::pipe(pipe_fds) == 0);
        CHECK(::write(pipe_fds[1], "abc", 3) == 3);
        CHECK(::read(pipe_fds[0], p + 9 * kPage, 3) == 3);
        ::close(pipe_fds[0]);
        ::close(pipe_fds[1]);
        CHECK(tracker().harvest(pending, &stats));
        CHECK(!stats.skipped);
        CHECK(reported(9));
        CHECK(harvestSkips() == gate);

        // Other pages of the section mapped over the watched view: no page faults, but every watch changed.
        CHECK(vmMapView(s, kPages * kPage, kPages * kPage, place, VmPlacement::replace,
                        VmProt::read | VmProt::write) == place);
        CHECK(tracker().harvest(pending, &stats));
        CHECK(!stats.skipped);
        CHECK(reported(0) && reported(kPages - 1));
        tracker().registerRegion(addr(p), kPages * kPage);
        for (uint64_t i = 0; i < kPages; ++i)
        {
            (void)tracker().takeWritten(ids[i]);
            (void)tracker().takePending(ids[i]);
        }
        CHECK(harvestSkips() == gate);

        // A writer thread marks each page it wrote; whatever was marked before a harvest started is reported by it.
        std::vector<std::atomic<uint8_t>> written(kPages);
        std::atomic<bool> stop{false};
        std::thread writer([&] {
            std::mt19937_64 rng(7);
            while (!stop.load(std::memory_order_relaxed))
            {
                const uint64_t page = rng() % kPages;
                if (written[page].load(std::memory_order_acquire) == 0)
                {
                    p[page * kPage + rng() % kPage] = static_cast<uint8_t>(rng());
                    written[page].store(1, std::memory_order_release);
                }
                if (rng() % 4 == 0)
                {
                    std::this_thread::sleep_for(std::chrono::microseconds(rng() % 300));
                }
            }
        });
        int missed = 0;
        int skipped = 0;
        std::vector<uint64_t> before;
        for (int round = 0; round < 3000; ++round)
        {
            before.clear();
            for (uint64_t i = 0; i < kPages; ++i)
            {
                if (written[i].load(std::memory_order_acquire) != 0)
                {
                    before.push_back(i);
                }
            }
            CHECK(tracker().harvest(pending, &stats));
            skipped += stats.skipped ? 1 : 0;
            for (const uint64_t i : before)
            {
                missed += reported(i) ? 0 : 1;
                written[i].store(0, std::memory_order_release);
            }
            if (round % 3 == 0)
            {
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        }
        stop = true;
        writer.join();
        CHECK(missed == 0);
        CHECK(gate ? skipped > 0 : skipped == 0);
        std::printf("write_tracker: fault gate %s, %d of 3000 harvests racing a writer skipped\n",
                    gate ? "on" : "off", skipped);

        for (const WriteTracker::WatchId id : ids)
        {
            tracker().unwatch(id);
        }
        tracker().unregisterRegion(addr(p), kPages * kPage);
        vmReleasePlaceholder(place, kPages * kPage);
        vmSectionClose(s);
#endif
    }

    // harvest() walks a span longer than its scan piece (32 MiB) in pieces on several threads: writes on either side
    // of every piece boundary are found, a range inside one piece losing its tracking leaves the other pieces' writes
    // found, and a write made before a harvest starts is never missed while other threads write and harvest.
    void testLongSpanPieces()
    {
        if (tracker().mode() != WriteTracking::uffd_wp)
        {
            return;
        }
        constexpr uint64_t kWatch = 1ull << 20;
        constexpr uint64_t kLong = 160ull << 20;
        constexpr uint64_t kPiece = 32ull << 20;
        const VmSectionHandle s = vmSectionCreate(kLong);
        void* place = vmReservePlaceholder(kLong, kLong);
        CHECK(s != kInvalidVmSection && place);
        if (s == kInvalidVmSection || !place)
        {
            return;
        }
        auto* p = static_cast<uint8_t*>(
            vmMapView(s, 0, kLong, place, VmPlacement::replace, VmProt::read | VmProt::write));
        CHECK(p == place);
        if (!p)
        {
            vmReleasePlaceholder(place, kLong);
            vmSectionClose(s);
            return;
        }
        std::memset(p, 1, kLong);
        const uint64_t base = addr(p);
        std::vector<std::vector<WriteRange>> batch;
        for (uint64_t off = 0; off < kLong; off += kWatch)
        {
            batch.push_back({{base + off, kWatch}});
        }
        std::vector<WriteTracker::WatchId> ids(batch.size(), 0);
        tracker().watchBatch(batch, ids);
        CHECK(std::count(ids.begin(), ids.end(), 0) == 0);
        std::vector<WriteTracker::WatchId> pending;
        WriteTracker::HarvestStats stats{};
        CHECK(tracker().harvest(pending, &stats));
        CHECK(stats.spans_scanned == 1 && stats.pieces_scanned >= kLong / kPiece);
        CHECK(stats.bytes_scanned == kLong);
        for (const WriteTracker::WatchId id : pending)
        {
            tracker().takePending(id);
        }

        auto watchOf = [&](uint64_t off) { return ids[off / kWatch]; };
        auto expectOnly = [&](const std::vector<uint64_t>& offs) {
            std::vector<WriteTracker::WatchId> out;
            CHECK(tracker().harvest(out));
            for (const uint64_t off : offs)
            {
                CHECK(std::find(out.begin(), out.end(), watchOf(off)) != out.end());
            }
            for (const WriteTracker::WatchId id : out)
            {
                CHECK(std::any_of(offs.begin(), offs.end(), [&](uint64_t off) { return watchOf(off) == id; }));
                tracker().takePending(id);
            }
        };

        // The first and last pages, and the pages on both sides of every 32 MiB boundary the span crosses.
        std::vector<uint64_t> offs{0, kLong - kPage};
        for (uint64_t b = ((base + kPiece) & ~(kPiece - 1)) - base; b < kLong; b += kPiece)
        {
            offs.push_back(b - kPage);
            offs.push_back(b);
        }
        for (const uint64_t off : offs)
        {
            p[off] ^= 1;
        }
        expectOnly(offs);
        expectOnly({});

        // A remapped range inside one piece loses VM_UFFD_WP; writes in the pieces around it are still found, and
        // the remapped watch reads as written.
        const uint64_t lost = 80ull << 20;
        CHECK(vmMapView(s, lost, kWatch, p + lost, VmPlacement::replace, VmProt::read | VmProt::write) == p + lost);
        p[kPage] ^= 1;
        p[kLong - 2 * kWatch] ^= 1;
        expectOnly({kPage, lost, kLong - 2 * kWatch});
        p[lost + kPage] ^= 1;
        expectOnly({lost + kPage});

        // Every write made before a harvest starts is in its result, with another thread writing elsewhere and
        // harvesting meanwhile.
        std::atomic<bool> stop{false};
        std::thread noise([&] {
            std::mt19937_64 rng(3);
            std::vector<WriteTracker::WatchId> out;
            while (!stop.load(std::memory_order_relaxed))
            {
                // The first half only; the checked writes go to the second.
                p[(rng() % (kLong / 2 / kPage)) * kPage] ^= 1;
                tracker().harvest(out);
            }
        });
        std::mt19937_64 rng(5);
        int missed = 0;
        for (int i = 0; i < 500; ++i)
        {
            const uint64_t off = kLong / 2 + (rng() % (kLong / 2 / kPage)) * kPage;
            p[off] ^= 1;
            std::vector<WriteTracker::WatchId> out;
            tracker().harvest(out);
            missed += std::find(out.begin(), out.end(), watchOf(off)) == out.end();
            tracker().takePending(watchOf(off));
        }
        stop = true;
        noise.join();
        CHECK(missed == 0);

        for (const WriteTracker::WatchId id : ids)
        {
            tracker().unwatch(id);
        }
        vmReleasePlaceholder(place, kLong);
        vmSectionClose(s);
    }

    // harvest() with a cursor hands a watch out once per time it is marked pending: one its consumer leaves pending
    // (an image waiting for its upload) is not handed out again until it is written again, a kept-span watch made
    // pending again by takePending() is, and a cursor of 0 gets every pending watch.
    void testHarvestCursor()
    {
        if (tracker().mode() != WriteTracking::uffd_wp)
        {
            return;
        }
        auto* p = static_cast<uint8_t*>(vmReserve(nullptr, kSize));
        CHECK(p && vmCommit(p, kSize, VmProt::read | VmProt::write));
        if (!p)
        {
            return;
        }
        std::memset(p, 1, kSize);
        settle();
        const WriteRange r0{addr(p), 4 * kPage};
        const WriteRange r1{addr(p + 4 * kPage), 4 * kPage};
        const WriteTracker::WatchId w0 = tracker().watch(std::span(&r0, 1));
        const WriteTracker::WatchId w1 = tracker().watch(std::span(&r1, 1));
        CHECK(w0 != 0 && w1 != 0);
        tracker().keepWrittenSpans(w1);
        auto has = [](const std::vector<WriteTracker::WatchId>& v, WriteTracker::WatchId id) {
            return std::find(v.begin(), v.end(), id) != v.end();
        };
        std::vector<WriteTracker::WatchId> pending;
        uint64_t cursor = 0;
        CHECK(tracker().harvest(pending, nullptr, &cursor));
        CHECK(cursor != 0);

        p[kPage] = 7;
        CHECK(tracker().harvest(pending, nullptr, &cursor));
        CHECK(has(pending, w0) && !has(pending, w1));
        // Left pending: not handed out again, though harvest() without a cursor still lists it.
        CHECK(tracker().harvest(pending, nullptr, &cursor));
        CHECK(!has(pending, w0));
        CHECK(tracker().harvest(pending));
        CHECK(has(pending, w0));
        uint64_t fresh = 0;
        CHECK(tracker().harvest(pending, nullptr, &fresh));
        CHECK(has(pending, w0));
        // Written again while pending: handed out again.
        tracker().markWritten(std::span(&r0, 1));
        CHECK(tracker().harvest(pending, nullptr, &cursor));
        CHECK(has(pending, w0));
        CHECK(tracker().takePending(w0));

        // A reported write into the kept-span watch: taking the flag leaves it pending for its spans, and it is
        // handed out again; once the spans are taken it is not.
        tracker().markWritten(std::span(&r1, 1));
        CHECK(tracker().harvest(pending, nullptr, &cursor));
        CHECK(has(pending, w1));
        CHECK(tracker().takePending(w1));
        CHECK(tracker().harvest(pending, nullptr, &cursor));
        CHECK(has(pending, w1));
        std::vector<ame::CoveredSpan> spans;
        tracker().takeWrittenSpans(w1, tracker().writerVersion(), spans);
        CHECK(!spans.empty());
        CHECK(tracker().takePending(w1));
        CHECK(tracker().harvest(pending, nullptr, &cursor));
        CHECK(!has(pending, w1));
        CHECK(!tracker().isPending(w1));

        tracker().unwatch(w0);
        tracker().unwatch(w1);
        vmRelease(p, kSize);
    }
} // namespace

int main()
{
    const WriteTracking mode = tracker().mode();
    std::printf("write_tracker: mode %s\n", writeTrackingName(mode));
    if (mode == WriteTracking::none)
    {
        // Callers fall back to comparing contents.
        uint8_t page[kPage]{};
        const WriteRange r{addr(page), sizeof(page)};
        CHECK(tracker().watch(std::span(&r, 1)) == 0);
        std::vector<std::vector<WriteRange>> batch{{{addr(page), sizeof(page)}}};
        std::vector<WriteTracker::WatchId> ids(1, 42);
        tracker().watchBatch(batch, ids);
        CHECK(ids[0] == 0);
        testIntervalSet();
        testSpanCoverage();
    }
    else
    {
        testIntervalSet();
        testSpanCoverage();
        testPrivate();
        testSectionViews();
        testOverlappingWatches();
        testNewWatchKeepsOlderWrites();
        testRemap();
        testEpochs();
        testHarvestAndMarkWritten();
        testRegisterRegionAndDeadWatch();
        testGapBridgedCoalescingAndHotGapExclusion();
        testUnmappedBridgedGapNoFallbackStorm();
        testMarkWrittenSpatialBucketsAndLargeRanges();
        testWatchBatch();
        testExcludeBridgedRange();
        testProducerWrites();
        testWrittenSpans();
        testReportedWatch();
        testRearmBatch();
        testIndexAgainstBruteForce();
        testScansRacingConsumers();
        testFaultGate();
        testLongSpanPieces();
        testHarvestCursor();
        CHECK(tracker().watchCount() == 0);
    }
    if (g_failures != 0)
    {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("write_tracker: all checks passed\n");
    return 0;
}
