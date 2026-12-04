// raw_cells: the cells of guest memory that raw 64-bit addresses reach. A cell is dirty as a whole once, when it is
// first noted; afterwards only what changes inside noted cells is dirty, so steady state covers nothing and texture
// streaming outside noted cells costs nothing.

#include "check.hpp"
#include "xbox/d3d12/raw_cells.hpp"

#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

namespace
{
    namespace rc = ame::xbox::d3d12::raw_cells;
    using Ranges = std::vector<rc::Range>;

    void merging()
    {
        Ranges r = {{0x30000, 0x10000}, {0x10000, 0x10000}, {0x20000, 0x10000}, {0x50000, 0}, {0x18000, 0x4000}};
        rc::mergeRanges(r);
        CHECK((r == Ranges{{0x10000, 0x30000}})); // adjacent and overlapping ones join, empty ones go
        r = {{0x10000, 0x10000}, {0x30000, 0x10000}};
        rc::mergeRanges(r);
        CHECK(r.size() == 2);
    }

    // A new cell is dirty whole and moves the generation; noting it again does neither.
    void noting()
    {
        rc::CellSet set;
        const uint64_t cell = 0x5E4000000ull;
        const uint64_t g0 = set.generation();
        CHECK(set.note(cell + 0x817300u, 0x40u));
        const uint64_t g1 = set.generation();
        CHECK(g1 != g0);
        CHECK((set.takeDirty() == Ranges{{cell, rc::kCellBytes}}));
        CHECK(!set.note(cell + 0x10000u, 0x1000u));
        CHECK(set.generation() == g1);
        CHECK(set.takeDirty().empty());
        // A range across a cell boundary notes the next cell too.
        CHECK(set.note(cell + rc::kCellBytes - 0x100u, 0x200u));
        CHECK((set.takeDirty() == Ranges{{cell + rc::kCellBytes, rc::kCellBytes}}));
        CHECK(set.contains(cell + rc::kCellBytes + 5u));
        CHECK(!set.contains(cell + 2u * rc::kCellBytes));
        CHECK(!set.note(0, 0));
    }

    // Changes inside noted cells dirty exactly their part there; changes elsewhere (texture pages in other cells)
    // dirty nothing and leave the generation alone.
    void changes()
    {
        rc::CellSet set;
        const uint64_t a = 0x180000000ull;
        set.note(a, rc::kPageBytes);
        (void)set.takeDirty();
        const uint64_t g = set.generation();
        set.changed(a + rc::kCellBytes, 16u * rc::kPageBytes);
        CHECK(set.generation() == g);
        CHECK(set.takeDirty().empty());
        set.changed(a + 3u * rc::kPageBytes, 2u * rc::kPageBytes);
        set.changed(a + 5u * rc::kPageBytes, rc::kPageBytes);
        CHECK(set.generation() != g);
        CHECK((set.takeDirty() == Ranges{{a + 3u * rc::kPageBytes, 3u * rc::kPageBytes}}));
        // A change straddling the cell's end is clipped to it.
        set.changed(a + rc::kCellBytes - rc::kPageBytes, 4u * rc::kPageBytes);
        CHECK((set.takeDirty() == Ranges{{a + rc::kCellBytes - rc::kPageBytes, rc::kPageBytes}}));
        // A retry comes back at the next pass without a new generation of its own.
        const uint64_t g2 = set.generation();
        set.retryLater({{a + 7u * rc::kPageBytes, rc::kPageBytes}});
        CHECK(set.generation() == g2);
        CHECK((set.takeDirty() == Ranges{{a + 7u * rc::kPageBytes, rc::kPageBytes}}));
    }

    // The lock is a leaf: the xmem hooks note cells from a thread that may hold the device lock (XMemAlloc from
    // inside a d3d12 call reaches the allocation hook; taking the device lock there hung the title at boot).
    void leafLock()
    {
        rc::CellSet set;
        std::mutex device_lock;
        std::lock_guard held(device_lock);
        std::thread hook([&] { set.note(0x5E8000000ull, rc::kPageBytes); });
        hook.join();
        CHECK(set.contains(0x5E8000000ull));
    }
} // namespace

int main()
{
    merging();
    noting();
    changes();
    leafLock();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] raw_cells: %d checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] raw_cells\n");
    return 0;
}
