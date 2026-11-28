// platform::WriteTracker on private memory, section views and their aliases: untouched pages stay clean, written
// ones are reported once, overlapping watches all see a write, remapped ranges read as written, soft-dirty epochs,
// and watch() refusing when tracking is off. The mode comes from AME_WRITE_TRACKER (one ctest per mode).

#include "platform/host_vm.hpp"
#include "platform/host_write_tracker.hpp"

#include <cstdio>
#include <cstring>

namespace
{
    int g_failures = 0;

#define CHECK(expr)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(expr))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #expr);                       \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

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
    }
    else
    {
        testPrivate();
        testSectionViews();
        testOverlappingWatches();
        testRemap();
        testEpochs();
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
