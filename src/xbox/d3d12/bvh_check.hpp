#pragma once

// AME_BVH_CHECK: the invariants XboxBvhBuilder.dll's bottom-up kernels rely on, checked on the CPU against the
// buffers a dispatch binds. Layout (from the DXIL of the Karras build BuildSplits 0x5D1D0): N leaves, internal nodes
// [0, I) with I = max(1, N - 1), leaf j at node I + j, parent[] one dword per node (parent[0] = 0 for the root),
// children[] two dwords per internal node (-1 = none). FindTreelets (0xAE100) and Construct (0x53FD0) climb
// from the leaves with an atomic add on counter[parent]: the first lane at a node stops, the second goes on.
// Counters must be zero, and every leaf's parent chain must reach node 0, or the climb never ends.

#include <cstdint>
#include <span>
#include <string>

namespace ame::xbox::d3d12::bvh_check
{
    struct Report
    {
        uint32_t leaves{0};
        uint32_t internal{0};
        uint32_t nonzero_counters{0};
        uint32_t first_nonzero_counter{UINT32_MAX};
        uint32_t first_nonzero_value{0};
        bool root_parent_ok{true};       // parent[0] == 0
        uint32_t bad_parents{0};         // node n >= 1 whose parent is not an internal node listing n as a child
        uint32_t first_bad_parent{UINT32_MAX};
        uint32_t first_bad_parent_value{0};
        uint32_t bad_children{0};        // child of internal node i that is out of range or whose parent is not i
        uint32_t first_bad_child_owner{UINT32_MAX};
        uint32_t first_bad_child_value{0};
        uint32_t stuck_leaves{0};        // leaves whose parent chain does not reach node 0
        uint32_t first_stuck_leaf{UINT32_MAX};
        uint32_t stuck_cycle_node{UINT32_MAX}; // a node on that chain's cycle (or the out-of-range parent)

        bool ok() const noexcept
        {
            return nonzero_counters == 0 && root_parent_ok && bad_parents == 0 && bad_children == 0 &&
                   stuck_leaves == 0;
        }
    };

    constexpr uint32_t internalCount(uint32_t leaves) noexcept
    {
        return leaves > 2u ? leaves - 1u : 1u;
    }
    constexpr uint32_t nodeCount(uint32_t leaves) noexcept
    {
        return internalCount(leaves) + leaves;
    }

    // `counters` covers the internal nodes (may be empty to skip that check), `parent` every node, `children`
    // two dwords per internal node.
    Report check(uint32_t leaves, std::span<const uint32_t> counters, std::span<const uint32_t> parent,
                 std::span<const uint32_t> children);

    std::string describe(const Report& r);
} // namespace ame::xbox::d3d12::bvh_check
