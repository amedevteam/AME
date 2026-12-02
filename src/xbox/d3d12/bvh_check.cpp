#include "xbox/d3d12/bvh_check.hpp"

#include <cstdio>
#include <vector>

namespace ame::xbox::d3d12::bvh_check
{
    Report check(uint32_t leaves, std::span<const uint32_t> counters, std::span<const uint32_t> parent,
                 std::span<const uint32_t> children)
    {
        Report r{};
        r.leaves = leaves;
        r.internal = internalCount(leaves);
        const uint32_t internal = r.internal;
        const uint32_t nodes = nodeCount(leaves);
        if (leaves == 0 || parent.size() < nodes || children.size() < size_t{internal} * 2u)
        {
            return r;
        }
        for (uint32_t i = 0; i < internal && i < counters.size(); ++i)
        {
            if (counters[i] != 0)
            {
                if (r.nonzero_counters++ == 0)
                {
                    r.first_nonzero_counter = i;
                    r.first_nonzero_value = counters[i];
                }
            }
        }
        r.root_parent_ok = parent[0] == 0;
        for (uint32_t n = 1; n < nodes; ++n)
        {
            const uint32_t p = parent[n];
            if (p >= internal || (children[size_t{p} * 2u] != n && children[size_t{p} * 2u + 1u] != n))
            {
                if (r.bad_parents++ == 0)
                {
                    r.first_bad_parent = n;
                    r.first_bad_parent_value = p;
                }
            }
        }
        for (uint32_t i = 0; i < internal; ++i)
        {
            for (uint32_t k = 0; k < 2; ++k)
            {
                const uint32_t c = children[size_t{i} * 2u + k];
                if (c == UINT32_MAX)
                {
                    continue;
                }
                if (c == 0 || c >= nodes || parent[c] != i)
                {
                    if (r.bad_children++ == 0)
                    {
                        r.first_bad_child_owner = i;
                        r.first_bad_child_value = c;
                    }
                }
            }
        }
        // 0 unknown, 1 reaches the root, 2 on the current walk, 3 does not reach the root.
        std::vector<uint8_t> state(nodes, 0);
        state[0] = 1;
        std::vector<uint32_t> path;
        for (uint32_t j = 0; j < leaves; ++j)
        {
            const uint32_t leaf = internal + j;
            path.clear();
            uint32_t n = leaf;
            uint8_t verdict = 0;
            uint32_t culprit = UINT32_MAX;
            while (verdict == 0)
            {
                if (n >= nodes)
                {
                    verdict = 3;
                    culprit = n;
                    break;
                }
                switch (state[n])
                {
                case 1: verdict = 1; break;
                case 3: verdict = 3; break;
                case 2:
                    verdict = 3;
                    culprit = n;
                    break;
                default:
                    state[n] = 2;
                    path.push_back(n);
                    n = parent[n];
                    break;
                }
            }
            for (const uint32_t p : path)
            {
                state[p] = verdict;
            }
            if (verdict == 3 && r.stuck_leaves++ == 0)
            {
                r.first_stuck_leaf = leaf;
                r.stuck_cycle_node = culprit;
            }
        }
        return r;
    }

    std::string describe(const Report& r)
    {
        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "leaves %u internal %u: nonzero counters %u (first [%u] = %u), parent[0] %s, bad parents %u "
                      "(first node %u -> %u), bad children %u (first %u -> %u), leaves not reaching the root %u "
                      "(first %u, cycle at %u)",
                      r.leaves, r.internal, r.nonzero_counters, r.first_nonzero_counter, r.first_nonzero_value,
                      r.root_parent_ok ? "ok" : "not 0", r.bad_parents, r.first_bad_parent, r.first_bad_parent_value,
                      r.bad_children, r.first_bad_child_owner, r.first_bad_child_value, r.stuck_leaves,
                      r.first_stuck_leaf, r.stuck_cycle_node);
        return buf;
    }
} // namespace ame::xbox::d3d12::bvh_check
