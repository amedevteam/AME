// bvh_check (AME_BVH_CHECK): a well-formed binary tree in XboxBvhBuilder.dll's layout passes; non-zero counters,
// a parent cycle, a parent pointing outside the internal nodes and inconsistent child links are each reported.

#include "xbox/d3d12/bvh_check.hpp"

#include <cstdio>
#include <vector>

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

    namespace bvh = ame::xbox::d3d12::bvh_check;

    struct Tree
    {
        uint32_t leaves{0};
        std::vector<uint32_t> counters;
        std::vector<uint32_t> parent;
        std::vector<uint32_t> children;

        bvh::Report check() const { return bvh::check(leaves, counters, parent, children); }
    };

    // Internal nodes numbered in preorder from the root (0), leaf j at internal + j, as the Karras build lays
    // them out (its numbering differs, the layout rules do not).
    uint32_t split(Tree& t, uint32_t lo, uint32_t hi, uint32_t& next)
    {
        const uint32_t internal = bvh::internalCount(t.leaves);
        if (hi - lo == 1)
        {
            return internal + lo;
        }
        const uint32_t node = next++;
        const uint32_t mid = lo + (hi - lo) / 2u;
        const uint32_t a = split(t, lo, mid, next);
        const uint32_t b = split(t, mid, hi, next);
        t.children[size_t{node} * 2u] = a;
        t.children[size_t{node} * 2u + 1u] = b;
        t.parent[a] = node;
        t.parent[b] = node;
        return node;
    }

    Tree makeTree(uint32_t leaves)
    {
        Tree t;
        t.leaves = leaves;
        const uint32_t internal = bvh::internalCount(leaves);
        t.counters.assign(internal, 0u);
        t.parent.assign(bvh::nodeCount(leaves), 0u);
        t.children.assign(size_t{internal} * 2u, UINT32_MAX);
        if (leaves == 1)
        {
            // The build's single-leaf case: root 0 with leaf 1 as its only child.
            t.children[0] = 1;
            return t;
        }
        uint32_t next = 0;
        split(t, 0, leaves, next);
        return t;
    }

    void wellFormed()
    {
        for (const uint32_t n : {1u, 2u, 3u, 7u, 64u, 1000u})
        {
            const bvh::Report r = makeTree(n).check();
            CHECK(r.ok());
            CHECK(r.internal == (n > 2 ? n - 1 : 1u));
        }
    }

    void nonZeroCounters()
    {
        Tree t = makeTree(100);
        t.counters[17] = 3;
        t.counters[40] = 1;
        const bvh::Report r = t.check();
        CHECK(!r.ok());
        CHECK(r.nonzero_counters == 2);
        CHECK(r.first_nonzero_counter == 17 && r.first_nonzero_value == 3);
        CHECK(r.stuck_leaves == 0 && r.bad_parents == 0);
    }

    void parentCycle()
    {
        Tree t = makeTree(64);
        // Node 1's parent becomes one of its own descendants: every leaf under it climbs forever.
        const uint32_t child = t.children[2];
        CHECK(child < bvh::internalCount(64));
        t.parent[1] = child;
        const bvh::Report r = t.check();
        CHECK(!r.ok());
        CHECK(r.stuck_leaves > 0);
        CHECK(r.stuck_cycle_node != UINT32_MAX);
        CHECK(r.bad_parents == 1 && r.first_bad_parent == 1);
        CHECK(r.bad_children == 1 && r.first_bad_child_owner == 0);
    }

    void parentOutOfRange()
    {
        Tree t = makeTree(10);
        // An encoded node pointer where a node index belongs (what the refit leaves behind).
        const uint32_t leaf = bvh::internalCount(10) + 4u;
        t.parent[leaf] = 0x12345u;
        const bvh::Report r = t.check();
        CHECK(!r.ok());
        CHECK(r.stuck_leaves == 1 && r.first_stuck_leaf == leaf && r.stuck_cycle_node == 0x12345u);
        CHECK(r.bad_parents == 1);
    }

    void rootParent()
    {
        Tree t = makeTree(5);
        t.parent[0] = 2;
        const bvh::Report r = t.check();
        CHECK(!r.root_parent_ok);
        CHECK(r.stuck_leaves == 0); // the climb stops at node 0 whatever its parent says
    }

    void shortBuffers()
    {
        Tree t = makeTree(8);
        t.parent.resize(3);
        const bvh::Report r = t.check();
        CHECK(r.ok()); // nothing to check: callers report unreadable buffers themselves
        CHECK(!bvh::describe(makeTree(8).check()).empty());
    }
} // namespace

int main()
{
    wellFormed();
    nonZeroCounters();
    parentCycle();
    parentOutOfRange();
    rootParent();
    shortBuffers();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("bvh_check: all checks passed\n");
    return 0;
}
