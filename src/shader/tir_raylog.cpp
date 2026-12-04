#include "shader/tir.hpp"

#include <spirv/unified1/spirv.hpp>

#include <array>
#include <cstdint>
#include <vector>

// TargetFeatures::rt_ray_log: the world rays of XboxRayQuery traversals, stored for ame-dev diff-rt to report
// which ray produced an output that differs.

namespace ame::shader::tir
{
    uint32_t logTraversalRays(Function& fn, const std::array<uint32_t, 3>& workgroup_size)
    {
        const std::vector<Traversal> travs = findTraversals(fn);
        const Dominators dom(fn);
        // Origin xyz, extent, direction xyz of a bvh instruction: RayLogEntry's order.
        static constexpr std::array<uint32_t, 7> kOperands{8u, 9u, 10u, 7u, 11u, 12u, 13u};
        uint32_t logged = 0;
        for (size_t i = 0; i < travs.size() && i < kRayLogSlots; ++i)
        {
            const Traversal& t = travs[i];
            std::array<uint32_t, 7> ray{};
            bool found = false;
            uint32_t logged_site = 0;
            for (const uint32_t site : t.sites)
            {
                found = true;
                for (size_t k = 0; k < kOperands.size() && found; ++k)
                {
                    const auto v = entryValue(fn, dom, t, fn.at(site).operands[kOperands[k]]);
                    found = v.has_value();
                    if (found) ray[k] = *v;
                }
                if (found)
                {
                    logged_site = site;
                    break;
                }
            }
            if (!found) continue;

            // At the site under its predicate: with the branches decided for the wave (findWaveBranches) a lane
            // may reach the traversal with EXEC clear and trace nothing. Each iteration stores the same entry values.
            const uint32_t h = fn.at(logged_site).block;
            const uint32_t pred = fn.at(logged_site).operands[0];
            auto op = [&](spv::Op o, uint32_t a, uint32_t b) { return fn.add(Op::spv, kU32, h, {a, b}, o); };
            auto mad = [&](uint32_t a, uint32_t b, uint32_t c) { return op(spv::OpIAdd, op(spv::OpIMul, a, b), c); };
            std::array<uint32_t, 3> lid{};
            std::array<uint32_t, 3> wid{};
            for (uint32_t k = 0; k < 3u; ++k)
            {
                lid[k] = fn.add(Op::local_id, kU32, h, {}, k);
                wid[k] = fn.add(Op::workgroup_id, kU32, h, {}, k);
            }
            const uint32_t local = mad(mad(lid[2], fn.constU32(workgroup_size[1]), lid[1]), fn.constU32(workgroup_size[0]), lid[0]);
            const uint32_t group = mad(mad(wid[2], fn.constU32(kRayLogGroupsX), wid[1]), fn.constU32(kRayLogGroupsX), wid[0]);
            const uint32_t invocation =
                mad(group, fn.constU32(workgroup_size[0] * workgroup_size[1] * workgroup_size[2]), local);
            const uint32_t offset = mad(invocation, fn.constU32(kRayLogSlots * sizeof(RayLogEntry)),
                                        fn.constU32(static_cast<uint32_t>(i * sizeof(RayLogEntry))));
            std::array<uint32_t, 8> words{};
            for (size_t k = 0; k < ray.size(); ++k)
            {
                const uint32_t v = ray[k];
                words[k] = fn.at(v).type == kU32 ? v : fn.add(Op::spv, kU32, h, {v}, spv::OpBitcast);
            }
            words[7] = fn.constU32(1u);
            for (uint32_t half = 0; half < 2u; ++half)
            {
                std::vector<uint32_t> ops{pred, fn.constU32(static_cast<uint32_t>(kRayLogVa)),
                                          fn.constU32(static_cast<uint32_t>(kRayLogVa >> 32)), offset, fn.constB1(true)};
                ops.insert(ops.end(), words.begin() + half * 4u, words.begin() + half * 4u + 4u);
                fn.add(Op::guest_store, kVoid, h, std::move(ops), 4u, 0u, half * 16u);
            }
            ++logged;
        }
        return logged;
    }
} // namespace ame::shader::tir
