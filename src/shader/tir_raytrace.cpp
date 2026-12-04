#include "shader/tir.hpp"
#include "shader/xdxr_shadow.hpp"

#include <spirv/unified1/GLSL.std.450.h>

#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <set>
#include <array>
#include <bit>
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// XboxRayQuery traversals in TIR. Titles compile the GDK's XDXRStandaloneTraverse headers into their shaders, so a
// traversal is a loop around image_bvh*_intersect_ray that walks the RDNA2 node format in guest memory (see
// docs/native_raytracing.md). This file finds those loops and replaces them with native ray queries.
namespace ame::shader::tir
{
    namespace
    {
        struct Loop
        {
            uint32_t header{0};
            std::vector<uint8_t> in{}; // per block
            std::vector<uint32_t> blocks{};
            uint32_t parent{kNone};
        };

        std::vector<Loop> naturalLoops(const Function& fn, const Dominators& dom)
        {
            const auto n = static_cast<uint32_t>(fn.blocks.size());
            std::vector<Loop> loops;
            std::vector<uint32_t> by_header(n, kNone);
            for (const uint32_t b : dom.rpo)
            {
                for (const uint32_t h : fn.blocks[b].succ)
                {
                    if (h == kNone || !dom.dominates(h, b)) continue;
                    if (by_header[h] == kNone)
                    {
                        by_header[h] = static_cast<uint32_t>(loops.size());
                        Loop l;
                        l.header = h;
                        l.in.assign(n, 0u);
                        l.in[h] = 1u;
                        loops.push_back(std::move(l));
                    }
                    Loop& l = loops[by_header[h]];
                    std::vector<uint32_t> work;
                    if (l.in[b] == 0u)
                    {
                        l.in[b] = 1u;
                        work.push_back(b);
                    }
                    while (!work.empty())
                    {
                        const uint32_t x = work.back();
                        work.pop_back();
                        for (const uint32_t p : fn.blocks[x].preds)
                        {
                            if (dom.rpo_index[p] == kNone || l.in[p] != 0u) continue;
                            l.in[p] = 1u;
                            work.push_back(p);
                        }
                    }
                }
            }
            for (Loop& l : loops)
            {
                for (uint32_t b = 0; b < n; ++b)
                {
                    if (l.in[b] != 0u) l.blocks.push_back(b);
                }
            }
            // The parent of a loop is the smallest other loop containing its header.
            for (uint32_t i = 0; i < loops.size(); ++i)
            {
                size_t best = SIZE_MAX;
                for (uint32_t j = 0; j < loops.size(); ++j)
                {
                    if (i == j || loops[j].in[loops[i].header] == 0u) continue;
                    if (loops[j].blocks.size() < best)
                    {
                        best = loops[j].blocks.size();
                        loops[i].parent = j;
                    }
                }
            }
            return loops;
        }
    } // namespace

    std::vector<Traversal> findTraversals(const Function& fn)
    {
        const Dominators dom(fn);
        const std::vector<Loop> loops = naturalLoops(fn, dom);
        const auto n = static_cast<uint32_t>(fn.blocks.size());

        // The innermost loop of each block.
        std::vector<uint32_t> innermost(n, kNone);
        for (uint32_t i = 0; i < loops.size(); ++i)
        {
            for (const uint32_t b : loops[i].blocks)
            {
                if (innermost[b] == kNone || loops[innermost[b]].blocks.size() > loops[i].blocks.size())
                {
                    innermost[b] = i;
                }
            }
        }
        // Loops with an intersect site in their own blocks (not only in nested loops), and those with one anywhere.
        std::vector<uint8_t> direct(loops.size(), 0u);
        std::vector<uint8_t> any(loops.size(), 0u);
        for (uint32_t b = 0; b < n; ++b)
        {
            if (innermost[b] == kNone) continue;
            for (const uint32_t v : fn.blocks[b].insts)
            {
                if (fn.at(v).op != Op::bvh) continue;
                direct[innermost[b]] = 1u;
                for (uint32_t l = innermost[b]; l != kNone; l = loops[l].parent) any[l] = 1u;
            }
        }

        // A traversal is the outermost loop of the header's walk: one with intersect sites whose parent has none of
        // its own. ShortStack is one loop; HT nests the per-lane BLAS loop in the wave-uniform TLAS walk. A loop
        // around whole traversals (over samples, say) has no site of its own.
        std::vector<Traversal> out;
        for (uint32_t i = 0; i < loops.size(); ++i)
        {
            if (any[i] == 0u) continue;
            const uint32_t p = loops[i].parent;
            if (p != kNone && direct[p] != 0u) continue;
            const Loop& l = loops[i];
            Traversal t;
            t.header = l.header;
            t.blocks = l.blocks;
            bool bvh64 = false;
            for (const uint32_t b : l.blocks)
            {
                const Block& blk = fn.blocks[b];
                for (const uint32_t s : blk.succ)
                {
                    if (s != kNone && l.in[s] == 0u && std::find(t.exits.begin(), t.exits.end(), s) == t.exits.end())
                    {
                        t.exits.push_back(s);
                    }
                }
                for (const uint32_t v : blk.insts)
                {
                    const Inst& in = fn.at(v);
                    ++t.insts;
                    if (in.op == Op::bvh)
                    {
                        t.sites.push_back(v);
                        bvh64 = bvh64 || in.a != 0u;
                    }
                    else if (isWaveOp(in.op))
                    {
                        t.wave_ops = true;
                    }
                    else if (in.op == Op::image || in.op == Op::buf_load || in.op == Op::typed_load)
                    {
                        // Node loads are guest_load: these are the any-hit code's material and texture reads.
                        ++t.resource_reads;
                    }
                }
            }
            std::sort(t.exits.begin(), t.exits.end());
            t.shape = bvh64 ? TraversalShape::short_stack : TraversalShape::hybrid;
            out.push_back(std::move(t));
        }
        std::sort(out.begin(), out.end(), [](const Traversal& a, const Traversal& b) { return a.header < b.header; });
        return out;
    }
    uint32_t traversalExit(const Function& fn, const Traversal& t, std::vector<uint32_t>* region)
    {
        std::vector<uint8_t> in(fn.blocks.size(), 0u);
        for (const uint32_t b : t.blocks) in[b] = 1u;
        if (region != nullptr) *region = t.blocks;
        uint32_t exit = kNone;
        for (uint32_t e : t.exits)
        {
            // Exits that only jump on (the header's break paths often pass through empty blocks to one join) belong
            // to the region that goes away.
            for (;;)
            {
                const Block& eb = fn.blocks[e];
                const bool only_from_region =
                    std::all_of(eb.preds.begin(), eb.preds.end(), [&](uint32_t p) { return in[p] != 0u; });
                if (!eb.insts.empty() || eb.succ[0] == kNone || eb.succ[1] != kNone || !only_from_region) break;
                in[e] = 1u;
                if (region != nullptr) region->push_back(e);
                e = eb.succ[0];
            }
            if (exit != kNone && exit != e) return kNone;
            exit = e;
        }
        return exit;
    }

    LoopSources loopSources(const Function& fn, const Traversal& t, uint32_t v)
    {
        auto inLoop = [&](uint32_t x) {
            const uint32_t b = fn.at(x).block;
            return b != kNone && std::binary_search(t.blocks.begin(), t.blocks.end(), b);
        };
        LoopSources out;
        std::vector<uint32_t> work{v};
        std::vector<uint32_t> seen;
        while (!work.empty())
        {
            const uint32_t x = work.back();
            work.pop_back();
            if (x == 0u || std::find(seen.begin(), seen.end(), x) != seen.end()) continue;
            seen.push_back(x);
            if (!inLoop(x))
            {
                out.entry.push_back(x);
                continue;
            }
            const Inst& in = fn.at(x);
            if (in.op == Op::phi)
            {
                work.insert(work.end(), in.operands.begin(), in.operands.end());
            }
            else if (in.op == Op::spv && in.a == spv::OpSelect)
            {
                // A lane that traces runs the loop with EXEC set (the wave's other lanes may run it with EXEC clear).
                work.push_back(in.operands[1]);
                if ((in.d & kExecSelect) == 0u) work.push_back(in.operands[2]);
            }
            else if ((in.op == Op::spv && in.a == spv::OpBitcast) || in.op == Op::first_lane)
            {
                // A wave-uniform copy (HT broadcasts its TLAS walk state) carries one lane's value.
                work.push_back(in.operands[0]);
            }
            else
            {
                out.computed.push_back(x);
            }
        }
        return out;
    }

    std::optional<uint32_t> entryValue(const Function& fn, const Dominators& dom, const Traversal& t, uint32_t v)
    {
        const LoopSources src = loopSources(fn, t, v);
        if (src.entry.size() != 1u) return std::nullopt;
        const uint32_t found = src.entry[0];
        const uint32_t b = fn.at(found).block;
        if (b != kNone && !dom.dominates(b, t.header)) return std::nullopt;
        return found;
    }

    bool cutTraversal(Function& fn, ir::Program& prog, const Traversal& t,
                      const std::function<void(uint32_t header)>& emit,
                      const std::function<uint32_t(uint32_t header, uint32_t value)>& replace, std::string* why)
    {
        auto fail = [&](const char* reason) {
            if (why != nullptr) *why = reason;
            return false;
        };
        const uint32_t h = t.header;
        const auto n = static_cast<uint32_t>(fn.blocks.size());
        std::vector<uint8_t> in(n, 0u);
        for (const uint32_t b : t.blocks) in[b] = 1u;
        std::vector<uint32_t> region;
        const uint32_t exit = traversalExit(fn, t, &region);
        if (exit == kNone) return fail("traversal loop with several exits");
        for (const uint32_t b : region) in[b] = 1u;
        std::sort(region.begin(), region.end());
        auto inLoop = [&](uint32_t v) {
            const uint32_t b = fn.at(v).block;
            return v != 0u && b != kNone && b < n && in[b] != 0u;
        };

        // The exit's phi operands from inside, merged into one from the header. Where they differ (the loop leaves
        // through several paths with different values), the phi itself is the value the replacement must give.
        std::vector<std::pair<uint32_t, uint32_t>> exit_phis; // phi, its value on the edge from the loop or kNone
        {
            const Block& e = fn.blocks[exit];
            for (const uint32_t p : e.insts)
            {
                const Inst& pi = fn.at(p);
                if (pi.op == Op::nop) continue;
                if (pi.op != Op::phi) break;
                uint32_t from_loop = 0u;
                for (size_t i = 0; i < e.preds.size(); ++i)
                {
                    if (in[e.preds[i]] == 0u) continue;
                    if (from_loop != 0u && from_loop != pi.operands[i]) from_loop = kNone;
                    else if (from_loop == 0u) from_loop = pi.operands[i];
                }
                exit_phis.emplace_back(p, from_loop);
            }
        }

        // Detach the loop: its blocks lose their edges, the header keeps its entries and goes to the exit.
        for (const uint32_t b : region)
        {
            const std::array<uint32_t, 2> succ = fn.blocks[b].succ; // removeEdge shifts the array
            for (const uint32_t s : succ)
            {
                if (s != kNone && in[s] == 0u) fn.removeEdge(b, s);
            }
        }
        for (const uint32_t b : region)
        {
            Block& blk = fn.blocks[b];
            if (b != h)
            {
                blk.preds.clear();
                blk.succ = {kNone, kNone};
                blk.cond = 0u;
                blk.reachable = false;
            }
        }
        Block& hb = fn.blocks[h];
        {
            std::vector<uint32_t> outside;
            for (const uint32_t p : hb.preds)
            {
                if (in[p] == 0u) outside.push_back(p);
            }
            // Header phis keep their operands from outside, in order.
            for (const uint32_t v : hb.insts)
            {
                Inst& pi = fn.at(v);
                if (pi.op == Op::nop) continue;
                if (pi.op != Op::phi) break;
                std::vector<uint32_t> ops;
                for (size_t i = 0; i < hb.preds.size(); ++i)
                {
                    if (in[hb.preds[i]] == 0u) ops.push_back(pi.operands[i]);
                }
                pi.operands = std::move(ops);
            }
            hb.preds = std::move(outside);
        }
        // Everything the loop computed is gone; header phis stay (their entry values) for `emit` to read.
        std::vector<uint32_t> keep;
        for (const uint32_t v : hb.insts)
        {
            if (fn.at(v).op == Op::phi) keep.push_back(v);
        }
        std::vector<uint32_t> dropped;
        for (const uint32_t b : region)
        {
            for (const uint32_t v : fn.blocks[b].insts)
            {
                if (b != h || fn.at(v).op != Op::phi) dropped.push_back(v);
            }
            if (b != h) fn.blocks[b].insts.clear();
        }
        hb.insts = std::move(keep);
        hb.succ = {exit, kNone};
        hb.cond = 0u;
        fn.addEdge(h, exit);
        emit(h);

        // Values of the loop read after it.
        std::unordered_map<uint32_t, uint32_t> repl;
        auto substitute = [&](uint32_t v) -> uint32_t {
            // Header phis included: after the loop they held the last iteration's value, not the entry one.
            if (!inLoop(v)) return v;
            if (const auto it = repl.find(v); it != repl.end()) return it->second;
            const uint32_t r = replace(h, v);
            repl.emplace(v, r);
            return r;
        };
        for (auto& [phi, val] : exit_phis)
        {
            fn.at(phi).operands.push_back(val == kNone ? replace(h, phi) : substitute(val));
        }
        for (uint32_t b = 0; b < n; ++b)
        {
            if (in[b] != 0u) continue;
            Block& blk = fn.blocks[b];
            for (const uint32_t v : blk.insts)
            {
                if (b == exit && fn.at(v).op == Op::phi) continue;
                for (uint32_t& o : fn.at(v).operands) o = substitute(o);
            }
            if (blk.cond != 0u) blk.cond = substitute(blk.cond);
        }
        for (const uint32_t v : dropped)
        {
            Inst& d = fn.at(v);
            d.op = Op::nop;
            d.operands.clear();
            d.block = kNone;
        }

        // The structurizer reads the lifted program's CFG: the header jumps to the exit.
        ir::BasicBlock& bb = prog.blocks[h];
        bool branch_last = false;
        if (!bb.insts.empty())
        {
            using K = ir::OpKind;
            const K op = bb.insts.back().op;
            branch_last = op == K::branch || op == K::cbranch_scc0 || op == K::cbranch_scc1 || op == K::cbranch_vccz ||
                          op == K::cbranch_vccnz || op == K::cbranch_execz || op == K::cbranch_execnz;
        }
        if (branch_last)
        {
            bb.insts.back().op = ir::OpKind::branch;
            bb.insts.back().target_block = exit;
        }
        else
        {
            ir::Instruction br{};
            br.op = ir::OpKind::branch;
            br.target_block = exit;
            if (!bb.insts.empty()) br.source_offset = bb.insts.back().source_offset;
            bb.insts.push_back(br);
        }
        bb.ends_with_endpgm = false;
        return true;
    }
    uint32_t cutTraversalsForMeasurement(Function& fn, ir::Program& prog)
    {
        const std::vector<Traversal> travs = findTraversals(fn);
        // Inputs first: cutting one loop can change another's exits but not what flows into it.
        const Dominators dom(fn);
        std::vector<std::array<uint32_t, 9>> inputs;
        for (const Traversal& t : travs)
        {
            // Node pointer lo / hi, origin, direction, extent of the first intersect site.
            static constexpr std::array<uint32_t, 9> kOperands{5u, 6u, 8u, 9u, 10u, 11u, 12u, 13u, 7u};
            std::array<uint32_t, 9> in{};
            const Inst& site = fn.at(t.sites[0]);
            for (size_t k = 0; k < kOperands.size(); ++k)
            {
                in[k] = entryValue(fn, dom, t, site.operands[kOperands[k]]).value_or(0u);
            }
            inputs.push_back(in);
        }
        uint32_t cut = 0;
        for (size_t i = 0; i < travs.size(); ++i)
        {
            const auto slot = static_cast<uint32_t>(i);
            const std::array<uint32_t, 9>& in = inputs[i];
            // Missing inputs read user data, so that nothing folds the query away.
            auto input = [&](uint32_t h, size_t k, Type ty) {
                uint32_t v = in[k] != 0u ? in[k] : fn.add(Op::user_data, kU32, h, {}, static_cast<uint32_t>(k));
                if (fn.at(v).type != ty) v = fn.add(Op::spv, ty, h, {v}, spv::OpBitcast);
                return v;
            };
            const bool ok = cutTraversal(
                fn, prog, travs[i],
                [&](uint32_t h) {
                    std::vector<uint32_t> ops{fn.constB1(true), input(h, 0, kU32), input(h, 1, kU32), fn.constU32(0u),
                                              fn.constU32(0xFFu)};
                    for (size_t k = 2; k < 5; ++k) ops.push_back(input(h, k, kF32));
                    ops.push_back(fn.constF32(0.0f));
                    for (size_t k = 5; k < 9; ++k) ops.push_back(input(h, k, kF32));
                    fn.add(Op::rq_trace, kVoid, h, std::move(ops), slot);
                },
                [&](uint32_t h, uint32_t v) {
                    const Type ty = fn.at(v).type;
                    RqGet g = RqGet::instance_custom_index;
                    if (ty == kF32) g = RqGet::t;
                    else if (ty == kB1) g = RqGet::front_face;
                    else if (ty != kU32) return fn.add(Op::undef, ty, h);
                    return fn.add(Op::rq_get, ty, h, {fn.constB1(true)}, slot, static_cast<uint32_t>(g), 1u);
                },
                nullptr);
            if (ok) ++cut;
        }
        return cut;
    }
    std::vector<uint32_t> traversalLiveOuts(const Function& fn, const Traversal& t)
    {
        std::vector<uint32_t> region;
        const uint32_t exit = traversalExit(fn, t, &region);
        std::vector<uint8_t> in(fn.blocks.size(), 0u);
        for (const uint32_t b : region) in[b] = 1u;
        auto inside = [&](uint32_t v) {
            const uint32_t b = fn.at(v).block;
            return v != 0u && b != kNone && in[b] != 0u;
        };
        std::vector<uint32_t> out;
        auto add = [&](uint32_t v) {
            if (std::find(out.begin(), out.end(), v) == out.end()) out.push_back(v);
        };
        for (uint32_t b = 0; b < fn.blocks.size(); ++b)
        {
            if (in[b] != 0u || !fn.blocks[b].reachable) continue;
            const Block& blk = fn.blocks[b];
            for (const uint32_t v : blk.insts)
            {
                const Inst& i = fn.at(v);
                if (b == exit && i.op == Op::phi)
                {
                    // One value from inside, or the phi itself where the loop's paths give different ones.
                    uint32_t from = 0u;
                    bool differ = false;
                    for (size_t k = 0; k < blk.preds.size(); ++k)
                    {
                        if (in[blk.preds[k]] == 0u) continue;
                        if (from != 0u && from != i.operands[k]) differ = true;
                        from = i.operands[k];
                    }
                    if (differ) add(v);
                    else if (from != 0u && inside(from)) add(from);
                    continue;
                }
                for (const uint32_t o : i.operands)
                {
                    if (inside(o)) add(o);
                }
            }
            if (blk.cond != 0u && inside(blk.cond)) add(blk.cond);
        }
        return out;
    }

    std::vector<uint32_t> deadLiveOuts(const Function& fn, const Traversal& t, std::span<const Traversal> all)
    {
        auto inLoop = [&](uint32_t x) {
            const uint32_t b = fn.at(x).block;
            return b != kNone && std::binary_search(t.blocks.begin(), t.blocks.end(), b);
        };
        auto inOther = [&](uint32_t x) {
            const uint32_t b = fn.at(x).block;
            for (const Traversal& o : all)
            {
                if (o.header != t.header && b != kNone && std::binary_search(o.blocks.begin(), o.blocks.end(), b))
                    return true;
            }
            return false;
        };
        std::vector<std::vector<uint32_t>> users(fn.insts.size());
        std::vector<uint8_t> cond_use(fn.insts.size(), 0u);
        for (const Block& blk : fn.blocks)
        {
            if (!blk.reachable) continue;
            for (const uint32_t v : blk.insts)
            {
                for (const uint32_t o : fn.at(v).operands)
                {
                    if (o != 0u) users[o].push_back(v);
                }
            }
            if (blk.cond != 0u) cond_use[blk.cond] = 1u;
        }
        // A live-out is dead for the lift when, followed forward through copies outside the loop, it only comes
        // back into the traversal (a register an enclosing loop carries around it): cutting the loop drops it.
        auto isCopy = [&](const Inst& i) {
            return i.op == Op::phi || (i.op == Op::spv && (i.a == spv::OpSelect || i.a == spv::OpBitcast));
        };
        std::vector<uint32_t> dead;
        for (const uint32_t v : traversalLiveOuts(fn, t))
        {
            std::vector<uint32_t> work{v};
            std::vector<uint32_t> seen;
            bool real = false;
            while (!work.empty() && !real)
            {
                const uint32_t x = work.back();
                work.pop_back();
                if (std::find(seen.begin(), seen.end(), x) != seen.end()) continue;
                seen.push_back(x);
                if (cond_use[x] != 0u && !inLoop(x)) real = true;
                for (const uint32_t u : users[x])
                {
                    if (inLoop(u)) continue;
                    const Inst& ui = fn.at(u);
                    if (inOther(u) && ui.op != Op::phi) continue;
                    // A select's condition is a real use; its arms are copies.
                    if (isCopy(ui) && !(ui.op == Op::spv && ui.a == spv::OpSelect && ui.operands[0] == x)) work.push_back(u);
                    else real = true;
                }
            }
            if (!real) dead.push_back(v);
        }
        std::sort(dead.begin(), dead.end());
        return dead;
    }

    namespace
    {
        // A traversal seen one iteration at a time: its loop-carried variables are the phis of its loop headers
        // (the outer walk and, for HT, the BLAS loop), and every other value in it is built from those, from
        // entry values and from what the iteration computes.
        struct TraversalView
        {
            const Function& fn;
            const Traversal& t;
            Dominators dom;

            TraversalView(const Function& f, const Traversal& tr) : fn(f), t(tr), dom(f) {}

            bool inLoop(uint32_t x) const
            {
                const uint32_t b = fn.at(x).block;
                return b != kNone && std::binary_search(t.blocks.begin(), t.blocks.end(), b);
            }

            bool isVariable(uint32_t x) const
            {
                const Inst& i = fn.at(x);
                if (i.op != Op::phi || !inLoop(x)) return false;
                for (const uint32_t p : fn.blocks[i.block].preds)
                {
                    if (dom.dominates(i.block, p)) return true;
                }
                return false;
            }

            static bool isCopy(const Inst& i)
            {
                return i.op == Op::phi || i.op == Op::first_lane ||
                       (i.op == Op::spv && (i.a == spv::OpSelect || i.a == spv::OpBitcast));
            }

            static void pushCopied(const Inst& i, std::vector<uint32_t>& work)
            {
                if (i.op == Op::phi) work.insert(work.end(), i.operands.begin(), i.operands.end());
                else if (i.op == Op::spv && i.a == spv::OpSelect)
                {
                    work.push_back(i.operands[1]);
                    work.push_back(i.operands[2]);
                }
                else work.push_back(i.operands[0]);
            }

            // What `roots` copy within one iteration: variables, entry values, constants and computed values.
            std::vector<uint32_t> sources(const std::vector<uint32_t>& roots) const
            {
                std::vector<uint32_t> out;
                std::vector<uint32_t> work = roots;
                std::vector<uint32_t> seen;
                while (!work.empty())
                {
                    const uint32_t x = work.back();
                    work.pop_back();
                    if (x == 0u || std::find(seen.begin(), seen.end(), x) != seen.end()) continue;
                    seen.push_back(x);
                    const Inst& in = fn.at(x);
                    if (!inLoop(x) || isVariable(x) || !isCopy(in)) out.push_back(x);
                    else pushCopied(in, work);
                }
                std::sort(out.begin(), out.end());
                return out;
            }

            // The intersect result components (bit k = result k) a value copies. The hit T and barycentric
            // numerators share registers with the sorted child pointers of box results, so only copies say
            // which component a value is.
            uint32_t copiedResults(uint32_t root) const
            {
                uint32_t m = 0u;
                for (const uint32_t x : sources({root}))
                {
                    const Inst& i = fn.at(x);
                    if (inLoop(x) && i.op == Op::spv && i.a == spv::OpCompositeExtract && fn.at(i.operands[0]).op == Op::bvh)
                        m |= 1u << (i.lits.empty() ? 0u : i.lits[0]);
                }
                return m;
            }

            bool builtFrom(uint32_t root, bool (*pred)(const Function&, uint32_t)) const
            {
                std::vector<uint32_t> work{root};
                std::vector<uint32_t> seen;
                while (!work.empty() && seen.size() < 64u)
                {
                    const uint32_t x = work.back();
                    work.pop_back();
                    if (x == 0u || !inLoop(x) || isVariable(x) || std::find(seen.begin(), seen.end(), x) != seen.end())
                        continue;
                    seen.push_back(x);
                    if (pred(fn, x)) return true;
                    work.insert(work.end(), fn.at(x).operands.begin(), fn.at(x).operands.end());
                }
                return false;
            }

            static bool isResult(const Function& f, uint32_t x)
            {
                const Inst& i = f.at(x);
                return i.op == Op::spv && i.a == spv::OpCompositeExtract && f.at(i.operands[0]).op == Op::bvh;
            }
            static bool isGuestLoad(const Function& f, uint32_t x) { return f.at(x).op == Op::guest_load; }

            // A hit value: the numerator component times the reciprocal of result 1.
            LiveOutKind hitValue(uint32_t x) const
            {
                const Inst& i = fn.at(x);
                const bool mul = i.op == Op::mul_legacy || (i.op == Op::spv && i.a == spv::OpFMul);
                if (!mul || i.operands.size() != 2u) return LiveOutKind::unknown;
                for (int k = 0; k < 2; ++k)
                {
                    uint32_t r = i.operands[k];
                    while (fn.at(r).op == Op::spv && fn.at(r).a == spv::OpBitcast) r = fn.at(r).operands[0];
                    const Inst& ri = fn.at(r);
                    const bool rcp = ri.op == Op::spv && ri.a == spv::OpFDiv && fn.constBits(ri.operands[0]) == 0x3f800000u &&
                                     copiedResults(ri.operands[1]) == 2u;
                    if (!rcp) continue;
                    switch (copiedResults(i.operands[1 - k]) & 0xDu)
                    {
                    case 1u: return LiveOutKind::hit_t;
                    case 4u: return LiveOutKind::bary_u;
                    case 8u: return LiveOutKind::bary_v;
                    default: return LiveOutKind::unknown;
                    }
                }
                return LiveOutKind::unknown;
            }

            // A node-pointer variable: updated from box results or a node load (the BLAS walk), or from wave
            // operations alone (HT's uniform TLAS walk).
            LiveOutKind nodeVariable(uint32_t h) const
            {
                bool walk = false;
                bool wave = false;
                for (const uint32_t x : sources(fn.at(h).operands))
                {
                    if (x == h || isVariable(x) || !inLoop(x) || fn.isConstant(x)) continue;
                    if (hitValue(x) != LiveOutKind::unknown) continue;
                    if (isWaveOp(fn.at(x).op))
                    {
                        wave = true;
                        continue;
                    }
                    walk = walk || builtFrom(x, isResult) || builtFrom(x, isGuestLoad);
                }
                if (walk) return LiveOutKind::leaf;
                if (wave) return LiveOutKind::instance;
                return LiveOutKind::unknown;
            }

            // Follows `roots` through variables to what can reach them over the whole loop. One kind of hit value
            // or node variable, plus constants and entry values (a miss keeps those), classifies the live-out.
            LiveOutKind classify(const std::vector<uint32_t>& roots) const
            {
                LiveOutKind kind = LiveOutKind::unknown;
                bool counter = false;
                bool state = false;
                StateUse use;
                std::vector<uint32_t> work = sources(roots);
                std::vector<uint32_t> seen;
                auto meet = [&](LiveOutKind k) {
                    if (kind == LiveOutKind::unknown || kind == k)
                    {
                        kind = k;
                        return true;
                    }
                    return false;
                };
                while (!work.empty())
                {
                    const uint32_t x = work.back();
                    work.pop_back();
                    if (std::find(seen.begin(), seen.end(), x) != seen.end()) continue;
                    seen.push_back(x);
                    const Inst& i = fn.at(x);
                    if (fn.isConstant(x) || !inLoop(x)) continue;
                    if (isVariable(x))
                    {
                        const LiveOutKind node = nodeVariable(x);
                        if (node != LiveOutKind::unknown)
                        {
                            if (!meet(node)) return LiveOutKind::unknown;
                            continue;
                        }
                        const std::vector<uint32_t> more = sources(i.operands);
                        work.insert(work.end(), more.begin(), more.end());
                        continue;
                    }
                    const LiveOutKind hit = hitValue(x);
                    if (hit != LiveOutKind::unknown)
                    {
                        if (!meet(hit)) return LiveOutKind::unknown;
                        continue;
                    }
                    if (i.op == Op::spv && i.a == spv::OpIAdd && fn.constBits(i.operands[1]) == 1u && isVariable(i.operands[0]))
                    {
                        counter = true;
                        const std::vector<uint32_t> more = sources({i.operands[0]});
                        work.insert(work.end(), more.begin(), more.end());
                        continue;
                    }
                    std::vector<uint32_t> vars;
                    if (!walkState(x, vars, use)) return LiveOutKind::unknown;
                    state = true;
                    for (const uint32_t v : vars)
                    {
                        const std::vector<uint32_t> more = sources({v});
                        work.insert(work.end(), more.begin(), more.end());
                    }
                }
                if (counter) return kind == LiveOutKind::unknown && !state ? LiveOutKind::counter : LiveOutKind::unknown;
                if (state)
                {
                    if (use.step) return LiveOutKind::stack;
                    if (use.derived || kind != LiveOutKind::unknown) return LiveOutKind::derived;
                    if (use.wave) return LiveOutKind::lane_mask;
                    return LiveOutKind::unknown;
                }
                return kind;
            }

            // What a value the walk keeps besides hits and pointers is built from. `step`: stack state (an add of a
            // constant other than 1, LDS stack slots, box results kept as the stack cache), empty again when the
            // traversal is done. `derived`: guest memory, float math, node pointers or hit values (the ray flags
            // and object-space ray after an instance's flags and transform, the instance mask test), rebuilt from
            // the committed hit. Otherwise, with `wave`, lane masks.
            struct StateUse
            {
                bool wave{false};
                bool step{false};
                bool derived{false};
            };

            // Whether `root` is such a value; the loop variables it reads go to `vars`. Resource reads (any-hit
            // code) are not walk state.
            bool walkState(uint32_t root, std::vector<uint32_t>& vars, StateUse& use) const
            {
                std::vector<uint32_t> work{root};
                std::vector<uint32_t> seen;
                while (!work.empty())
                {
                    const uint32_t x = work.back();
                    work.pop_back();
                    if (x == 0u || std::find(seen.begin(), seen.end(), x) != seen.end()) continue;
                    seen.push_back(x);
                    if (seen.size() > 512u) return false;
                    const Inst& i = fn.at(x);
                    if (fn.isConstant(x) || !inLoop(x)) continue;
                    if (isVariable(x))
                    {
                        if (nodeVariable(x) != LiveOutKind::unknown) use.derived = true;
                        else vars.push_back(x);
                        continue;
                    }
                    if (isWaveOp(i.op) || i.op == Op::mask_bit || i.op == Op::lane_id)
                    {
                        use.wave = true;
                        continue;
                    }
                    if (hitValue(x) != LiveOutKind::unknown)
                    {
                        use.derived = true;
                        continue;
                    }
                    if (isResult(fn, x))
                    {
                        use.step = true;
                        continue;
                    }
                    switch (i.op)
                    {
                    case Op::phi:
                        work.insert(work.end(), i.operands.begin(), i.operands.end());
                        continue;
                    case Op::lds_load:
                    case Op::lds_atomic:
                        use.step = true;
                        continue;
                    case Op::buf_load:
                    case Op::typed_load:
                    case Op::image:
                        // Loop-invariant reads only (constants the loop reloads); others are any-hit data.
                        for (const uint32_t o : i.operands)
                        {
                            if (o != 0u && inLoop(o)) return false;
                        }
                        use.derived = true;
                        continue;
                    case Op::guest_load:
                    case Op::code_word:
                    case Op::glsl:
                    case Op::rdna_f32:
                    case Op::mul_legacy:
                        use.derived = true;
                        break;
                    case Op::spv:
                        if (i.type == kF32) use.derived = true;
                        if ((i.a == spv::OpIAdd || i.a == spv::OpISub) && fn.isConstant(i.operands[1]) &&
                            fn.constBits(i.operands[1]) != 1u)
                            use.step = true;
                        break;
                    default:
                        return false;
                    }
                    work.insert(work.end(), i.operands.begin(), i.operands.end());
                }
                return true;
            }

            // Whether `target` is reached from `from` through copies and loop variables alone.
            bool copyReaches(uint32_t from, uint32_t target) const
            {
                std::vector<uint32_t> work{from};
                std::vector<uint32_t> seen;
                while (!work.empty() && seen.size() < 4096u)
                {
                    const uint32_t x = work.back();
                    work.pop_back();
                    if (x == target) return true;
                    if (x == 0u || !inLoop(x) || std::find(seen.begin(), seen.end(), x) != seen.end()) continue;
                    seen.push_back(x);
                    const Inst& i = fn.at(x);
                    if (isCopy(i)) pushCopied(i, work);
                }
                return false;
            }

            // A point where a header variable takes a value from outside its own copies: a phi edge (block,
            // predecessor) or a select arm (keyed by the condition: each value has its own select on one test).
            struct Entry
            {
                uint64_t key{0};
                uint32_t value{0};
            };

            // The entries of the variable behind `root`: copies (phis, selects, loop variables) that copy back into
            // it are its own (HT's outer and BLAS-loop phis of one header variable, its latch phis); any other
            // value is an entry, including another variable's copies (the pending pointer a commit copies).
            std::vector<Entry> entries(uint32_t root) const
            {
                std::vector<Entry> out;
                std::vector<uint32_t> work{root};
                std::vector<uint32_t> seen;
                auto follow = [&](uint32_t o) {
                    if (o == 0u || fn.isConstant(o) || !inLoop(o)) return false;
                    const Inst& oi = fn.at(o);
                    if (!isVariable(o) && oi.op != Op::phi && !(oi.op == Op::spv && oi.a == spv::OpSelect)) return false;
                    return copyReaches(o, root);
                };
                while (!work.empty())
                {
                    const uint32_t x = work.back();
                    work.pop_back();
                    if (std::find(seen.begin(), seen.end(), x) != seen.end()) continue;
                    seen.push_back(x);
                    const Inst& i = fn.at(x);
                    if (!inLoop(x)) continue;
                    if (i.op == Op::phi)
                    {
                        const auto& preds = fn.blocks[i.block].preds;
                        for (size_t k = 0; k < i.operands.size(); ++k)
                        {
                            if (follow(i.operands[k])) work.push_back(i.operands[k]);
                            else out.push_back(Entry{(uint64_t{i.block} << 32) | preds[k], i.operands[k]});
                        }
                    }
                    else if (i.op == Op::spv && i.a == spv::OpSelect)
                    {
                        for (uint32_t k = 1; k < 3; ++k)
                        {
                            if (follow(i.operands[k])) work.push_back(i.operands[k]);
                            else out.push_back(Entry{(uint64_t{0x80000000u | i.operands[0]} << 32) | k, i.operands[k]});
                        }
                    }
                }
                return out;
            }

            // A value from outside the loop or a constant: the variable's initial value or a reset.
            bool isInitial(uint32_t v) const { return fn.isConstant(v) || !inLoop(v); }

            uint32_t uncast(uint32_t v) const
            {
                while (fn.at(v).op == Op::spv && fn.at(v).a == spv::OpBitcast) v = fn.at(v).operands[0];
                return v;
            }

            // The values a live-out is taken from inside the loop (an exit phi's operands from the loop).
            std::vector<uint32_t> roots(uint32_t v) const
            {
                if (inLoop(v) || fn.at(v).op != Op::phi) return {v};
                std::vector<uint32_t> r;
                for (const uint32_t o : fn.at(v).operands)
                {
                    if (inLoop(o)) r.push_back(o);
                }
                return r;
            }
        };
    } // namespace

    std::vector<LiveOut> classifyLiveOuts(const Function& fn, const Traversal& t, std::span<const Traversal> all)
    {
        const TraversalView view(fn, t);
        const std::vector<uint32_t> dead = deadLiveOuts(fn, t, all);
        std::vector<LiveOut> out;
        for (const uint32_t v : traversalLiveOuts(fn, t))
        {
            const LiveOutKind kind =
                std::binary_search(dead.begin(), dead.end(), v) ? LiveOutKind::dead : view.classify(view.roots(v));
            out.push_back(LiveOut{v, kind});
        }
        // XDXR_CommitHit copies every pending field to its committed one in one place, so the points where the
        // committed T takes a hit value are the commits, and the committed pointers take their new values there
        // and nowhere else (besides their initial value and resets to constants). A pending pointer takes none
        // there. A pointer that does both, or a traversal without a committed T, is left unknown.
        std::vector<uint64_t> commits;
        for (const LiveOut& lo : out)
        {
            if (lo.kind != LiveOutKind::hit_t) continue;
            for (const uint32_t r : view.roots(lo.value))
            {
                for (const auto& e : view.entries(r))
                {
                    if (view.hitValue(view.uncast(e.value)) == LiveOutKind::hit_t) commits.push_back(e.key);
                }
            }
        }
        std::sort(commits.begin(), commits.end());
        commits.erase(std::unique(commits.begin(), commits.end()), commits.end());
        for (LiveOut& lo : out)
        {
            if (lo.kind != LiveOutKind::leaf && lo.kind != LiveOutKind::instance) continue;
            std::vector<uint64_t> changes;
            for (const uint32_t r : view.roots(lo.value))
            {
                for (const auto& e : view.entries(r))
                {
                    if (!view.isInitial(e.value)) changes.push_back(e.key);
                }
            }
            std::sort(changes.begin(), changes.end());
            changes.erase(std::unique(changes.begin(), changes.end()), changes.end());
            std::vector<uint64_t> both;
            std::set_intersection(commits.begin(), commits.end(), changes.begin(), changes.end(), std::back_inserter(both));
            if (!commits.empty() && changes == commits) continue;
            if (both.empty() && !changes.empty())
                lo.kind = lo.kind == LiveOutKind::leaf ? LiveOutKind::pending_leaf : LiveOutKind::pending_instance;
            else
                lo.kind = LiveOutKind::unknown;
        }
        return out;
    }

    namespace
    {
        bool isBranchOp(ir::OpKind op) noexcept
        {
            using K = ir::OpKind;
            return op == K::branch || op == K::cbranch_scc0 || op == K::cbranch_scc1 || op == K::cbranch_vccz ||
                   op == K::cbranch_vccnz || op == K::cbranch_execz || op == K::cbranch_execnz;
        }

        // The structurizer reads the lifted program's CFG: block b of `prog` takes the successors of TIR block b (a
        // conditional branch goes to succ[0] when the TIR condition holds, as lowering built it).
        void syncProgBlock(const Function& fn, ir::Program& prog, uint32_t b)
        {
            ir::BasicBlock& bb = prog.blocks[b];
            const Block& blk = fn.blocks[b];
            ir::Instruction br{};
            if (!bb.insts.empty())
            {
                br.source_offset = bb.insts.back().source_offset;
                if (isBranchOp(bb.insts.back().op) || bb.insts.back().op == ir::OpKind::endpgm) bb.insts.pop_back();
            }
            bb.ends_with_endpgm = false;
            bb.fallthrough_block.reset();
            bb.branch_target_block.reset();
            if (blk.succ[1] != kNone)
            {
                br.op = ir::OpKind::cbranch_scc1;
                br.target_block = blk.succ[0];
                bb.branch_target_block = blk.succ[0];
                bb.fallthrough_block = blk.succ[1];
            }
            else if (blk.succ[0] != kNone)
            {
                br.op = ir::OpKind::branch;
                br.target_block = blk.succ[0];
                bb.branch_target_block = blk.succ[0];
            }
            else
            {
                br.op = ir::OpKind::endpgm;
                bb.ends_with_endpgm = true;
            }
            bb.insts.push_back(br);
        }

        uint32_t newBlock(Function& fn, ir::Program& prog)
        {
            const auto b = static_cast<uint32_t>(fn.blocks.size());
            fn.blocks.emplace_back();
            ir::BasicBlock bb{};
            bb.id = b;
            prog.blocks.push_back(std::move(bb));
            return b;
        }

        void setJump(Function& fn, uint32_t from, uint32_t to)
        {
            fn.blocks[from].succ = {to, kNone};
            fn.blocks[from].cond = 0u;
            fn.addEdge(from, to);
        }

        // An export the lift leaves undefined, and why; liftTraversals proves the lifted program never reads it.
        struct Unread
        {
            uint32_t value;
            const char* reason;
            std::vector<std::pair<uint32_t, bool>> entry{}; // the branch decisions of every path into the walk
            uint32_t count_limit{0}; // the iteration count: the walk's limit L, which it never reaches
            int32_t count_offset{0}; // the count stays at most L + count_offset
            std::vector<std::pair<uint32_t, bool>> count_when{}; // where these hold
        };

        // One HT traversal replaced by a native ray query. The loop becomes
        //
        //   header (entry phis) -> init: rq_init -> proceed: rq_proceed ? candidate : after
        //   candidate: the values the any-hit code reads, rebuilt for the candidate -> any-hit region (kept)
        //   -> join: rq_confirm where the region committed, rq_terminate where it ended the walk -> proceed
        //   after: the exported values, rebuilt from the committed intersection -> the traversal's exit
        //
        // Values are rebuilt by repeating the loop's own arithmetic (clone) at a point of one iteration: the node
        // variables become the query's node pointers into the shadow tables (xdxr_shadow.hpp), hit values its
        // getters, branch conditions that hold at the point constants, and joins on the way selects.
        class TraversalLift
        {
        public:
            TraversalLift(Function& fn, ir::Program& prog, const Traversal& t, std::span<const Traversal> all,
                          uint32_t slot)
                : fn_(fn), prog_(prog), t_(t), all_(all), slot_(slot), view_(fn, t)
            {
            }

            // Exports not rebuilt from the header's meaning become undefined placeholders in `unread`.
            bool limitAssumed() const noexcept { return limit_assumed_; }
            // Why the results follow the query's candidate order (a kOrder* reason), nullptr if they do not.
            const char* orderDependent() const noexcept { return order_dependent_; }

            bool run(std::string* why, std::vector<Unread>& unread)
            {
                why_ = why;
                return analyze() && build(unread);
            }

        private:
            struct Ctx
            {
                uint32_t block{kNone};
                bool committed{false};
                std::unordered_map<uint32_t, uint32_t> memo{};
                std::unordered_map<uint32_t, bool> facts{};
                std::map<std::pair<uint32_t, uint32_t>, bool> equal{}; // integer compares the facts decided
                bool final_values{false}; // after the walk: other variables take their final value
                mutable std::unordered_map<uint32_t, int8_t> sides{}; // feasibleSide per branch block: 0, 1, -1
            };

            bool fail(const char* reason)
            {
                if (why_ != nullptr && why_->empty()) *why_ = reason;
                last_fail_ = reason;
                return false;
            }

            bool inRegion(uint32_t v) const
            {
                const uint32_t b = fn_.at(v).block;
                return v != 0u && b != kNone && b < in_.size() && in_[b] != 0u;
            }
            bool inR(uint32_t v) const
            {
                const uint32_t b = fn_.at(v).block;
                return v != 0u && b != kNone && b < in_r_.size() && in_r_[b] != 0u;
            }
            uint32_t uncast(uint32_t v) const { return view_.uncast(v); }
            bool isHitT(uint32_t v) const { return view_.hitValue(uncast(v)) == LiveOutKind::hit_t; }

            // v_readfirstlane as lowering builds it under a partial EXEC: the OR reduction of x in the lowest
            // active lane (searching both ballot words in a wave64). HT walks the TLAS wave-uniformly, so the
            // console reads values every lane shares this way (instance data, also in the any-hit code, which runs
            // for one instance at a time); per lane, as the query runs, the same value is the lane's own.
            uint32_t firstLaneCopy(uint32_t v) const
            {
                const Inst& r = fn_.at(v);
                if (r.op == Op::first_lane) return r.operands[0];
                if (r.op != Op::reduce || r.a != spv::OpGroupNonUniformBitwiseOr) return 0u;
                const Inst& s = fn_.at(r.operands[0]);
                if (s.op != Op::spv || s.a != spv::OpSelect || fn_.constBits(s.operands[2]) != 0u) return 0u;
                const Inst& c = fn_.at(s.operands[0]);
                if (c.op != Op::spv || c.a != spv::OpIEqual) return 0u;
                for (int k = 0; k < 2; ++k)
                {
                    if (fn_.at(c.operands[k]).op == Op::lane_id && lowestActiveLane(c.operands[1 - k], 0u))
                        return s.operands[1];
                }
                return 0u;
            }

            // select(B == 0, rest, FindILsb(B) + base) over ballot word B: the lowest lane of that word, else `rest`,
            // which is lane 0 or, in a wave64, the same over the high word (base 32).
            bool lowestActiveLane(uint32_t f, uint32_t base) const
            {
                const Inst& sel = fn_.at(f);
                if (sel.op != Op::spv || sel.a != spv::OpSelect) return false;
                uint32_t lsb_v = sel.operands[2];
                if (base != 0u)
                {
                    const Inst& add = fn_.at(lsb_v);
                    if (add.op != Op::spv || add.a != spv::OpIAdd || fn_.constBits(add.operands[1]) != base) return false;
                    lsb_v = add.operands[0];
                }
                const Inst& lsb = fn_.at(lsb_v);
                const Inst& none = fn_.at(sel.operands[0]);
                if (lsb.op != Op::glsl || lsb.a != GLSLstd450FindILsb || fn_.at(lsb.operands[0]).op != Op::ballot) return false;
                if (none.op != Op::spv || none.a != spv::OpIEqual || none.operands[0] != lsb.operands[0] ||
                    fn_.constBits(none.operands[1]) != 0u)
                    return false;
                return fn_.constBits(sel.operands[1]) == 0u || (base == 0u && lowestActiveLane(sel.operands[1], 32u));
            }

            uint32_t resolve(uint32_t v) const
            {
                for (auto it = alias_.find(v); it != alias_.end(); it = alias_.find(v)) v = it->second;
                return v;
            }

            // The one value from outside `loop` (a block set) that `v` copies on every iteration; 0 if not one.
            uint32_t invariantSource(uint32_t v, const std::vector<uint8_t>& loop) const
            {
                std::vector<uint32_t> work{v};
                std::vector<uint32_t> seen;
                uint32_t found = 0u;
                while (!work.empty())
                {
                    const uint32_t x = work.back();
                    work.pop_back();
                    if (x == 0u || std::find(seen.begin(), seen.end(), x) != seen.end()) continue;
                    seen.push_back(x);
                    const Inst& i = fn_.at(x);
                    const bool inside = i.block != kNone && i.block < loop.size() && loop[i.block] != 0u;
                    if (!inside || fn_.isConstant(x))
                    {
                        if (found != 0u && found != x) return 0u;
                        found = x;
                        continue;
                    }
                    if (const uint32_t y = firstLaneCopy(x)) work.push_back(y);
                    else if (TraversalView::isCopy(i)) TraversalView::pushCopied(i, work);
                    else return 0u;
                }
                return found;
            }

            // ---- Analysis ----

            bool analyze()
            {
                exit_ = traversalExit(fn_, t_, &region_);
                if (exit_ == kNone) return fail("traversal loop with several exits");
                const auto n = static_cast<uint32_t>(fn_.blocks.size());
                in_.assign(n, 0u);
                for (const uint32_t b : region_) in_[b] = 1u;
                in_r_.assign(n, 0u);
                // The loop's own exit edges (from its blocks to the path out).
                for (const uint32_t b : t_.blocks)
                {
                    for (const uint32_t s : fn_.blocks[b].succ)
                    {
                        if (s != kNone && !std::binary_search(t_.blocks.begin(), t_.blocks.end(), s))
                            exit_edges_from_.emplace_back(b, s);
                    }
                }
                // The walk's facts hold EXEC (findEntryExec) set: lanes with it clear keep their registers.
                exec_settled_ = findEntryExec();
                if (!checkIterationLimit()) return false;
                if (t_.shape == TraversalShape::short_stack) return analyzeShortStack();
                const Dominators& dom = view_.dom;

                // The BLAS loop: the nested loop with an intersect site.
                for (const Loop& l : naturalLoops(fn_, dom))
                {
                    if (l.header == t_.header || in_[l.header] == 0u) continue;
                    for (const uint32_t s : t_.sites)
                    {
                        if (l.in[fn_.at(s).block] == 0u) continue;
                        if (blas_header_ != kNone && blas_header_ != l.header) return fail("several BLAS loops");
                        blas_header_ = l.header;
                        in_blas_ = l.in;
                    }
                }
                if (blas_header_ == kNone) return fail("no BLAS loop");
                for (const uint32_t s : t_.sites)
                {
                    uint32_t& site = in_blas_[fn_.at(s).block] != 0u ? blas_site_ : tlas_site_;
                    if (site != 0u) return fail("several intersect sites per level");
                    site = s;
                }
                if (blas_site_ == 0u || tlas_site_ == 0u) return fail("missing TLAS or BLAS intersect site");
                {
                    const Inst& bs = fn_.at(blas_site_);
                    const Inst& ts = fn_.at(tlas_site_);
                    blas_node_ = uncast(bs.operands[5]);
                    tlas_node_ = uncast(ts.operands[5]);
                    t_var_ = uncast(bs.operands[7]);
                }
                if (!view_.isVariable(blas_node_) || fn_.at(blas_node_).block != blas_header_)
                    return fail("BLAS node pointer is not the BLAS loop's variable");
                if (!view_.isVariable(tlas_node_) || fn_.at(tlas_node_).block != t_.header)
                    return fail("TLAS node pointer is not the walk's variable");
                if (!view_.isVariable(t_var_)) return fail("ray extent is not a loop variable");
                if (!findCommits()) return false;
                if (j_ == kNone)
                {
                    // No commit edge beside any-hit code: none was compiled in (FORCE_OPAQUE, or a lambda without
                    // InlineAHS), and every accepted hit commits.
                    commits_.clear();
                    if (!findInputs() || !checkHtPackedState() || !findCommitWithoutAnyHit()) return false;
                    if (opacity_cull_ && !cullSkipsCommit()) return fail("opacity read without any-hit code");
                    live_outs_ = classifyLiveOuts(fn_, t_, all_);
                    return true;
                }
                if (!findAnyHit() || !findInputs() || !checkRayFlags()) return false;
                live_outs_ = classifyLiveOuts(fn_, t_, all_);
                return true;
            }

            bool tFamily(uint32_t v) const
            {
                return v == t_var_ || view_.copyReaches(v, t_var_) || view_.copyReaches(t_var_, v);
            }
            // A value that copies the committed T of before (no new hit).
            bool oldT(uint32_t v) const
            {
                for (const uint32_t s : view_.sources({v}))
                {
                    if (!view_.isVariable(s) || !tFamily(s)) return false;
                }
                return true;
            }

            // XDXR_CommitHit copies every pending field at once; the points where the T variable takes a hit T are
            // the commits (as classifyLiveOuts finds them).
            bool findCommits()
            {
                for (const auto& e : view_.entries(t_var_))
                {
                    if (isHitT(e.value)) commits_.push_back(e.key);
                }
                std::sort(commits_.begin(), commits_.end());
                commits_.erase(std::unique(commits_.begin(), commits_.end()), commits_.end());
                if (commits_.empty()) return fail("no commit");
                // The commit without any-hit code (the opaque path, or AHS disabled): a phi edge into the join J
                // from the block A whose other successor enters the any-hit region.
                for (const uint64_t k : commits_)
                {
                    if ((k >> 63) != 0u) continue;
                    const auto j = static_cast<uint32_t>(k >> 32);
                    const auto a = static_cast<uint32_t>(k);
                    const Block& ab = fn_.blocks[a];
                    if (ab.succ[1] == kNone || (ab.succ[0] != j && ab.succ[1] != j)) continue;
                    if (j_ != kNone) return fail("several opaque commit edges");
                    j_ = j;
                    a_ = a;
                    e_ = ab.succ[0] == j ? ab.succ[1] : ab.succ[0];
                }
                return true;
            }

            // The any-hit region: what the opaque test's other edge reaches before the join.
            bool findAnyHit()
            {
                if (fn_.blocks[e_].preds.size() != 1u) return fail("any-hit entry with several predecessors");
                std::vector<uint32_t> work{e_};
                while (!work.empty())
                {
                    const uint32_t b = work.back();
                    work.pop_back();
                    if (b == j_ || in_r_[b] != 0u) continue;
                    if (in_[b] == 0u || b == blas_header_ || b == t_.header) return fail("any-hit region leaves the walk");
                    in_r_[b] = 1u;
                    r_.push_back(b);
                    for (const uint32_t s : fn_.blocks[b].succ)
                    {
                        if (s != kNone) work.push_back(s);
                    }
                }
                std::sort(r_.begin(), r_.end());
                for (const uint32_t b : r_)
                {
                    const Block& blk = fn_.blocks[b];
                    if (blk.succ[0] == j_ && blk.succ[1] == j_) return fail("any-hit block branching twice to the join");
                    for (const uint32_t s : blk.succ)
                    {
                        if (s == j_) r_exits_.push_back(b);
                    }
                    if (b != e_ && !view_.dom.dominates(e_, b)) return fail("any-hit region entered twice");
                    for (const uint32_t v : blk.insts)
                    {
                        const Op op = fn_.at(v).op;
                        if (op == Op::bvh || op == Op::barrier || op == Op::lds_load || op == Op::lds_store ||
                            op == Op::lds_atomic)
                            return fail("walk state in the any-hit region");
                    }
                }
                if (r_exits_.empty()) return fail("any-hit region never reaches the join");

                // Per exit edge: committed or not (the T variable's join phi), and the walk's loop condition.
                const Block& jb = fn_.blocks[j_];
                auto predIndex = [&](uint32_t p) {
                    return static_cast<size_t>(std::find(jb.preds.begin(), jb.preds.end(), p) - jb.preds.begin());
                };
                const size_t ai = predIndex(a_);
                uint32_t t_phi = 0u;
                for (const uint32_t v : jb.insts)
                {
                    const Inst& pi = fn_.at(v);
                    if (pi.op == Op::nop) continue;
                    if (pi.op != Op::phi) break;
                    if (isHitT(pi.operands[ai]) && tFamily(v))
                    {
                        if (t_phi != 0u) return fail("several T phis at the join");
                        t_phi = v;
                    }
                }
                if (t_phi == 0u) return fail("no T phi at the join");
                for (const uint32_t p : r_exits_)
                {
                    const uint32_t o = fn_.at(t_phi).operands[predIndex(p)];
                    ExitEdge ee{p, 0u, 0u, false};
                    const Inst& oi = fn_.at(uncast(o));
                    if (isHitT(o))
                    {
                        ee.commit = fn_.constB1(true);
                    }
                    else if (oldT(o))
                    {
                        ee.commit = fn_.constB1(false);
                    }
                    else if (oi.op == Op::spv && oi.a == spv::OpSelect && isHitT(oi.operands[1]) && oldT(oi.operands[2]))
                    {
                        ee.commit = oi.operands[0];
                    }
                    else if (oi.op == Op::spv && oi.a == spv::OpSelect && oldT(oi.operands[1]) && isHitT(oi.operands[2]))
                    {
                        ee.commit = oi.operands[0];
                        ee.negate = true;
                    }
                    else if (const uint32_t c = commitOf(o, p))
                    {
                        ee.commit = c;
                    }
                    else
                    {
                        return fail("any-hit commit not settled by the T phi");
                    }
                    exit_edges_.push_back(ee);
                }

                // TRAVERSE_STEP_RESULT_BREAK (0) or ITERATE (3): the join phi that is a constant on the opaque edge
                // and that the BLAS loop compares with ITERATE. BREAK there means ACCEPT_FIRST_HIT_AND_END_SEARCH.
                uint32_t cond_phi = 0u;
                for (const uint32_t v : jb.insts)
                {
                    const Inst& pi = fn_.at(v);
                    if (pi.op == Op::nop) continue;
                    if (pi.op != Op::phi) break;
                    const auto k = fn_.constBits(pi.operands[ai]);
                    if (!k || (*k != 0u && *k != 3u) || pi.type != kU32 || !reachesIterateTest(v)) continue;
                    if (cond_phi != 0u) return fail("several loop condition phis at the join");
                    cond_phi = v;
                    first_hit_ = *k == 0u;
                    if (first_hit_) order_dependent_ = kOrderFirstHit;
                }
                if (cond_phi == 0u)
                {
                    // Without ACCEPT_FIRST_HIT and without anything the any-hit code decides for the walk, the
                    // loop condition stays ITERATE: what the walk compares with it reads neither the opaque test
                    // nor the any-hit region.
                    const uint32_t opaque = fn_.blocks[a_].cond;
                    if (loopConditionReads([&](uint32_t x) { return x == opaque || inR(x); }))
                        return fail("no loop condition at the join");
                    first_hit_ = false;
                    for (ExitEdge& ee : exit_edges_) ee.loop_cond = fn_.constU32(3u);
                    return true;
                }
                for (ExitEdge& ee : exit_edges_)
                {
                    ee.loop_cond = fn_.at(cond_phi).operands[predIndex(ee.block)];
                    if (inRegion(ee.loop_cond) && !inR(ee.loop_cond)) return fail("loop condition from outside the any-hit region");
                }
                return true;
            }

            // Whether the T a region exit passes to the join is a new hit: true for a hit T, false for the T of
            // before, and for selects between such values a b1 in `block` (the exit) built from their conditions.
            uint32_t commitOf(uint32_t o, uint32_t block, uint32_t depth = 0)
            {
                if (isHitT(o)) return fn_.constB1(true);
                if (oldT(o)) return fn_.constB1(false);
                const Inst& oi = fn_.at(uncast(o));
                if (depth > 8u || oi.op != Op::spv || oi.a != spv::OpSelect) return 0u;
                const std::array<uint32_t, 3> ops{oi.operands[0], oi.operands[1], oi.operands[2]}; // commitOf adds instructions, moving `oi`
                const uint32_t cond = ops[0];
                const uint32_t x = commitOf(ops[1], block, depth + 1u);
                const uint32_t y = commitOf(ops[2], block, depth + 1u);
                if (x == 0u || y == 0u) return 0u;
                if (x == y) return x;
                const auto kx = fn_.constBits(x);
                const auto ky = fn_.constBits(y);
                if (kx && ky) return *kx != 0u ? cond : fn_.add(Op::spv, kB1, block, {cond}, spv::OpLogicalNot);
                return fn_.add(Op::spv, kB1, block, {cond, x, y}, spv::OpSelect);
            }

            // Any-hit code the compiler folded into selects (an ignore decided by the front face and the opacity): no
            // branch enters it, and the T variable takes the hit T on select arms in one block B whose conditions read
            // IsOpaque. The commit is the b1 those selects pick (commitOf), evaluated per candidate in the Proceed
            // loop; a header variable that selects of B change for non-opaque candidates is any-hit state, carried
            // there as the branch form's is. The query commits opaque candidates without presenting them, so for
            // those the selects must commit and leave the state alone.
            bool findSelectAnyHit()
            {
                // The T selects of B; the root is the one the others feed.
                uint32_t b = kNone;
                std::vector<uint32_t> t_sels;
                for (const uint32_t blk : t_.blocks)
                {
                    for (const uint32_t v : fn_.blocks[blk].insts)
                    {
                        const Inst& i = fn_.at(v);
                        if (i.op != Op::spv || i.a != spv::OpSelect || !tFamily(v) || (!isHitT(i.operands[1]) && !isHitT(i.operands[2])))
                            continue;
                        if (b != kNone && b != blk) return fail("any-hit selects in several blocks");
                        b = blk;
                        t_sels.push_back(v);
                    }
                }
                if (b == kNone) return fail("opacity read without any-hit code");
                for (const uint64_t k : commits_)
                {
                    if ((k >> 63) == 0u) return fail("opacity read without any-hit code");
                }
                uint32_t root = 0u;
                for (const uint32_t v : fn_.blocks[b].insts)
                {
                    if (!tFamily(v) || fn_.at(v).op != Op::spv || fn_.at(v).a != spv::OpSelect) continue;
                    const bool fed = std::any_of(users(v).begin(), users(v).end(), [&](uint32_t u) {
                        return fn_.at(u).block == b && fn_.at(u).op == Op::spv && fn_.at(u).a == spv::OpSelect && tFamily(u);
                    });
                    if (fed) continue;
                    if (root != 0u) return fail("several any-hit T selects");
                    root = v;
                }
                if (root == 0u || std::find(t_sels.begin(), t_sels.end(), root) == t_sels.end()) return fail("several any-hit T selects");
                const uint32_t commit = commitOf(root, b);
                if (commit == 0u || fn_.isConstant(commit)) return fail("any-hit commit not settled by the T selects");

                // IsOpaque among what decides the commit.
                OpaqueTest ot{};
                {
                    std::vector<uint32_t> work{commit};
                    std::vector<uint32_t> seen;
                    while (!work.empty() && seen.size() < 256u)
                    {
                        const uint32_t x = work.back();
                        work.pop_back();
                        if (x == 0u || !inRegion(x) || view_.isVariable(x) || std::find(seen.begin(), seen.end(), x) != seen.end())
                            continue;
                        seen.push_back(x);
                        if (OpaqueTest o{}; fn_.at(x).type == kB1 && matchOpaqueTest(o, x))
                        {
                            if (ot.cmp != 0u && ot.cmp != o.cmp) return fail("several opaque tests in the any-hit selects");
                            ot = std::move(o);
                            continue;
                        }
                        work.insert(work.end(), fn_.at(x).operands.begin(), fn_.at(x).operands.end());
                    }
                }
                if (ot.cmp == 0u) return fail("opacity read without any-hit code");
                if (!readsPackedVar(ot, b) || !decidesOnlyCommit(ot)) return false;
                const bool non_opaque = fn_.at(ot.cmp).a == spv::OpINotEqual;

                // An opaque candidate commits; selects that may drop one are a cull (the ray's flags) rather than any-hit code.
                Ctx oc{};
                addFacts(oc, b, kNone);
                addFact(oc, ot.cmp, !non_opaque);
                closeFacts(oc);
                if (known(oc, commit) != true) return fail("opacity read without any-hit code");

                // What the opaque test decides through the walk's variables: the T, committed fields (every change
                // at a commit), and any-hit state (its next value a select of B for non-opaque candidates).
                auto committedField = [&](uint32_t p) {
                    const auto es = view_.entries(p);
                    return std::all_of(es.begin(), es.end(), [&](const auto& e) { return view_.isInitial(e.value) || commitKey(e.key); });
                };
                const Block& hb = fn_.blocks[t_.header];
                // dep: the values computed from the test within an iteration, up to the variables it reaches.
                std::vector<uint8_t> dep(fn_.insts.size(), 0u);
                std::vector<uint32_t> vars;
                std::vector<uint32_t> work(ot.test.begin(), ot.test.end());
                for (const uint32_t v : work) dep[v] = 1u;
                while (!work.empty())
                {
                    const uint32_t v = work.back();
                    work.pop_back();
                    for (const uint32_t u : users(v))
                    {
                        if (view_.isVariable(u) && fn_.at(u).block == t_.header)
                        {
                            if (std::find(vars.begin(), vars.end(), u) == vars.end()) vars.push_back(u);
                        }
                        else if (dep[u] == 0u)
                        {
                            dep[u] = 1u;
                            work.push_back(u);
                        }
                    }
                }
                for (const uint32_t u : vars)
                {
                    if (tFamily(u) || committedField(u)) continue;
                    uint32_t next = 0u;
                    std::vector<uint32_t> latch;
                    for (size_t k = 0; k < hb.preds.size(); ++k)
                    {
                        if (in_[hb.preds[k]] != 0u) latch.push_back(fn_.at(u).operands[k]);
                    }
                    for (const uint32_t x : fn_.blocks[b].insts)
                    {
                        const Inst& xi = fn_.at(x);
                        if (dep[x] == 0u || xi.op != Op::spv || xi.a != spv::OpSelect || copiesOnly(x, u, 0u)) continue;
                        if (std::all_of(latch.begin(), latch.end(), [&](uint32_t l) { return copiesOnly(l, u, x); })) next = x;
                    }
                    if (next == 0u) return fail("any-hit selects decide more than the commit");
                    uint32_t kept = next;
                    for (uint32_t n = 0; n < 64u; ++n)
                    {
                        const Inst& ki = fn_.at(kept);
                        const auto f = ki.op == Op::spv && ki.a == spv::OpSelect ? known(oc, ki.operands[0]) : std::nullopt;
                        if (!f) break;
                        kept = ki.operands[*f ? 1 : 2];
                    }
                    if (!copiesOnly(kept, u, 0u)) return fail("any-hit state changed by an opaque candidate");
                    ah_state_.push_back({u, next, 0u});
                }
                if (loopConditionReads([&](uint32_t x) { return dep[x] != 0u; })) return fail("no loop condition at the commit");
                commit_block_ = b;
                commit_cond_ = commit;
                commit_when_ = true;
                opaque_cmp_ = ot.cmp;
                opaque_cmp_non_opaque_ = non_opaque;
                select_any_hit_ = true;
                first_hit_ = false;
                return true;
            }

            // The instance node's metadata load, or the same load again (the address and form alike) in a loop that
            // writes no memory a guest load reads.
            bool isInstMeta(uint32_t x) const
            {
                if (x == inst_meta_) return true;
                if (x == 0u || inst_meta_ == 0u) return false;
                const Inst& a = fn_.at(x);
                const Inst& m = fn_.at(inst_meta_);
                if (a.op != Op::guest_load || a.type != m.type || a.a != m.a || a.b != m.b || a.c != m.c || a.operands != m.operands)
                    return false;
                for (const uint32_t b : t_.blocks)
                {
                    for (const uint32_t v : fn_.blocks[b].insts)
                    {
                        const Inst& i = fn_.at(v);
                        if (i.op == Op::guest_store || i.op == Op::buf_store || i.op == Op::buf_atomic || i.op == Op::typed_store ||
                            (i.op == Op::image && (i.d & kWritesMemory) != 0u))
                            return false;
                    }
                }
                return true;
            }

            bool reachesIterateTest(uint32_t v) const
            {
                std::vector<uint32_t> work{v};
                std::vector<uint32_t> seen;
                while (!work.empty() && seen.size() < 256u)
                {
                    const uint32_t x = work.back();
                    work.pop_back();
                    if (std::find(seen.begin(), seen.end(), x) != seen.end()) continue;
                    seen.push_back(x);
                    for (const uint32_t u : users(x))
                    {
                        const Inst& ui = fn_.at(u);
                        if (ui.op == Op::spv && (ui.a == spv::OpIEqual || ui.a == spv::OpINotEqual) &&
                            (fn_.constBits(ui.operands[0]) == 3u || fn_.constBits(ui.operands[1]) == 3u))
                            return true;
                        if (TraversalView::isCopy(ui)) work.push_back(u);
                    }
                }
                return false;
            }

            const std::vector<uint32_t>& users(uint32_t v) const
            {
                if (users_.empty())
                {
                    users_.resize(fn_.insts.size());
                    for (const uint32_t b : region_)
                    {
                        for (const uint32_t x : fn_.blocks[b].insts)
                        {
                            for (const uint32_t o : fn_.at(x).operands)
                            {
                                if (o != 0u && o < users_.size()) users_[o].push_back(x);
                            }
                        }
                    }
                }
                static const std::vector<uint32_t> kNoUsers;
                return v < users_.size() ? users_[v] : kNoUsers;
            }

            // Ray, TMin, TMax, TLAS and mask from the header's structure.
            bool findInputs()
            {
                const Inst& ts = fn_.at(tlas_site_);
                for (uint32_t k = 0; k < 3u; ++k)
                {
                    origin_[k] = ts.operands[8u + k];
                    dir_[k] = ts.operands[11u + k];
                }
                tlas_words_ = {ts.operands[1], ts.operands[2]};
                if (!findExtent()) return false;
                // The instance inclusion test: (InstanceIDAndMask & (mask << 24)) != 0 on the instance metadata.
                for (const uint32_t b : t_.blocks)
                {
                    if (in_blas_[b] != 0u) continue;
                    for (const uint32_t v : fn_.blocks[b].insts)
                    {
                        const Inst& i = fn_.at(v);
                        // With a mask of the top bits 0xFF << n the test is InstanceIDAndMask > (1 << (24 + n)) - 1
                        // (0xFFFFFF for the full mask), or that bound < InstanceIDAndMask.
                        const bool gt = i.op == Op::spv && i.a == spv::OpUGreaterThan;
                        const bool lt = i.op == Op::spv && i.a == spv::OpULessThan;
                        const auto bound = gt || lt ? constBitsReversed(i.operands[gt ? 1 : 0]) : std::nullopt;
                        if (bound && *bound >= 0xFFFFFFu && *bound != ~0u && ((*bound + 1u) & *bound) == 0u)
                        {
                            const Inst& word = fn_.at(i.operands[gt ? 0 : 1]);
                            if (word.op == Op::spv && word.a == spv::OpCompositeExtract && !word.lits.empty() && word.lits[0] == 0u &&
                                fn_.at(word.operands[0]).op == Op::guest_load && fn_.at(word.operands[0]).type.lanes == 4u)
                            {
                                // constU32 may add an instruction: `word` does not outlive it.
                                const uint32_t meta = word.operands[0];
                                const uint32_t m = fn_.constU32((~*bound >> 24) & 0xFFu);
                                if (mask_ != 0u && mask_ != m) return fail("several instance masks");
                                if (inst_meta_ != 0u && !isInstMeta(meta)) return fail("several instance metadata loads");
                                mask_ = m;
                                if (inst_meta_ == 0u) inst_meta_ = meta;
                            }
                            continue;
                        }
                        if (i.op != Op::spv || i.a != spv::OpINotEqual || fn_.constBits(i.operands[1]) != 0u) continue;
                        const Inst& andi = fn_.at(i.operands[0]);
                        if (andi.op != Op::spv || andi.a != spv::OpBitwiseAnd) continue;
                        const Inst& word = fn_.at(andi.operands[0]);
                        if (word.op != Op::spv || word.a != spv::OpCompositeExtract || word.lits.empty() || word.lits[0] != 0u ||
                            fn_.at(word.operands[0]).op != Op::guest_load || fn_.at(word.operands[0]).type.lanes != 4u)
                            continue;
                        const uint32_t k = andi.operands[1];
                        const uint32_t meta = word.operands[0];
                        uint32_t m = 0u;
                        if (const auto bits = fn_.constBits(k); bits && (*bits & 0xFFFFFFu) == 0u) m = fn_.constU32(*bits >> 24);
                        else if (fn_.at(k).op == Op::spv && fn_.at(k).a == spv::OpShiftLeftLogical &&
                                 fn_.constBits(fn_.at(k).operands[1]) == 24u)
                            m = fn_.at(k).operands[0];
                        else return fail("instance mask test of an unknown form");
                        if (mask_ != 0u && mask_ != m) return fail("several instance masks");
                        if (inst_meta_ != 0u && !isInstMeta(meta)) return fail("several instance metadata loads");
                        mask_ = m;
                        if (inst_meta_ == 0u) inst_meta_ = meta;
                    }
                }
                if (mask_ == 0u) return fail("no instance mask test");
                return true;
            }

            // A constant, or the bit reversal of one (the compiler's encoding of some s_mov constants).
            std::optional<uint32_t> constBitsReversed(uint32_t v) const
            {
                if (const auto k = fn_.constBits(v)) return k;
                const Inst& i = fn_.at(v);
                if (i.op != Op::spv || i.a != spv::OpBitReverse || i.operands.size() != 1u) return std::nullopt;
                const auto k = fn_.constBits(i.operands[0]);
                if (!k) return std::nullopt;
                uint32_t r = 0u;
                for (uint32_t b = 0; b < 32u; ++b) r |= ((*k >> b) & 1u) << (31u - b);
                return r;
            }

            // TMax (the T variable's initial value) and TMin (what a hit T is compared with besides the T).
            bool findExtent()
            {
                tmax_ = 0u;
                for (const auto& e : view_.entries(t_var_))
                {
                    if (!view_.isInitial(e.value)) continue;
                    if (tmax_ != 0u && tmax_ != e.value) return fail("several initial T values");
                    tmax_ = e.value;
                }
                if (tmax_ == 0u) return fail("no initial T");
                // !(hitT < XDXR_RayTMin() || hitT >= XDXR_RayTCurrent()): the console interval is [TMin, TCurrent).
                // The compiler keeps the TMin half as hitT >= TMin or as its rejection TMin > hitT. Any-hit code
                // compares the candidate T as it likes.
                for (const uint32_t b : t_.blocks)
                {
                    if (in_r_[b] != 0u) continue;
                    for (const uint32_t v : fn_.blocks[b].insts)
                    {
                        const Inst& i = fn_.at(v);
                        if (i.op != Op::spv) continue;
                        uint32_t other = 0u;
                        if ((i.a == spv::OpFOrdGreaterThanEqual || i.a == spv::OpFOrdLessThan) && isHitT(i.operands[0]))
                            other = i.operands[1];
                        else if ((i.a == spv::OpFOrdLessThanEqual || i.a == spv::OpFOrdGreaterThan) && isHitT(i.operands[1]))
                            other = i.operands[0];
                        if (other == 0u || isHitT(other) || tFamily(uncast(other))) continue;
                        if (tmin_ != 0u && tmin_ != other) return fail("several TMin compares");
                        tmin_ = other;
                    }
                }
                if (tmin_ == 0u) return fail("no TMin compare");
                return true;
            }

            // XDXR_ENABLE_ITERATION_LIMIT: the walk breaks once g_xdxrCountIterations, a variable advanced by 1,
            // reaches g_xdxrMaxIterations. The steps are the console BVH's node visits, which a native query has no
            // count of. The limit is a performance cap: the default (65536, a constant compare) and one the title
            // sets with SetMaxNumIterations (a loop-invariant non-constant) alike are taken as never reached, which
            // the program's lift notes.
            bool checkIterationLimit()
            {
                std::vector<uint32_t> family;
                for (const uint32_t b : t_.blocks)
                {
                    for (const uint32_t x : fn_.blocks[b].insts)
                    {
                        const Inst& i = fn_.at(x);
                        if (i.op != Op::spv || i.a != spv::OpIAdd || fn_.constBits(i.operands[1]) != 1u || !view_.isVariable(i.operands[0]))
                            continue;
                        family.assign({i.operands[0], x});
                        for (size_t k = 0; k < family.size(); ++k)
                        {
                            for (const uint32_t u : users(family[k]))
                            {
                                if (!view_.inLoop(u) || std::find(family.begin(), family.end(), u) != family.end()) continue;
                                const Inst& ui = fn_.at(u);
                                if (ui.op == Op::phi ||
                                    (ui.op == Op::spv && (ui.a == spv::OpBitcast || (ui.a == spv::OpSelect && ui.operands[0] != family[k]))))
                                {
                                    family.push_back(u);
                                    continue;
                                }
                                if (ui.op != Op::spv || ui.operands.size() != 2u) continue;
                                const bool left = ui.operands[0] == family[k];
                                const uint32_t limit = ui.operands[left ? 1 : 0];
                                // count >= 0xFFFFFFFF folds to count == 0xFFFFFFFF (and < to !=).
                                uint32_t a = ui.a;
                                if (fn_.constBits(limit) == 0xFFFFFFFFu && (a == spv::OpIEqual || a == spv::OpINotEqual))
                                {
                                    const bool eq = a == spv::OpIEqual;
                                    a = left ? (eq ? spv::OpUGreaterThanEqual : spv::OpULessThan) : (eq ? spv::OpULessThanEqual : spv::OpUGreaterThan);
                                }
                                if (a != spv::OpULessThan && a != spv::OpULessThanEqual && a != spv::OpUGreaterThan && a != spv::OpUGreaterThanEqual)
                                    continue;
                                if (!fn_.constBits(limit) && !invariantExpr(limit)) continue;
                                limit_assumed_ = true;
                                // Reached where count > L or count >= L holds, written either way round.
                                const bool reached_when = a == (left ? spv::OpUGreaterThan : spv::OpULessThan) ||
                                                          a == (left ? spv::OpUGreaterThanEqual : spv::OpULessThanEqual);
                                limit_tests_.emplace_back(u, !reached_when);
                                if (limit_ == 0u)
                                {
                                    // Never reached, every count the walk holds is one the test lets past:
                                    // below L, or at most L where the test reads count > L.
                                    const bool above = a == (left ? spv::OpUGreaterThan : spv::OpULessThan) ||
                                                       a == (left ? spv::OpULessThanEqual : spv::OpUGreaterThanEqual);
                                    limit_ = limit;
                                    limit_offset_ = above ? 0 : -1;
                                    limit_count_ = {family[0], family[1]};
                                }
                            }
                        }
                    }
                }
                return true;
            }

            // ---- ShortStack ----

            // XDXRStandaloneTraverseShortStack.hlsli's TraversalState_Divergent::Traverse_Step: one per-lane loop over
            // TLAS and BLAS nodes alike. m_nodePtr is one variable (an included instance node replaces it with the
            // BLAS root), the ray is reset to the world ray at instance nodes and transformed into the instance's
            // object space, m_packedState holds the last instance's flags (UpdateFlagsForInstance), and a leaf
            // sets the pending leaf pointer before its hit is tested. Without any-hit code every
            // accepted hit commits (disableAHS), which a query traced opaque reproduces; with it (the InlineAHS
            // lambda), IsOpaque decides between the commit and the any-hit code, as the HT any-hit lift has it.
            bool analyzeShortStack()
            {
                if (t_.sites.size() != 1u) return fail("several ShortStack intersect sites");
                const Inst& site = fn_.at(t_.sites[0]);
                node_var_ = nodeOperand(site.operands[5], site.operands[0]);
                if (node_var_ == 0u) return fail("node pointer operand of an unknown form");
                t_var_ = uncast(site.operands[7]);
                if (!view_.isVariable(t_var_)) return fail("ray extent is not a loop variable");
                for (uint32_t k = 0; k < 3u; ++k)
                {
                    origin_[k] = site.operands[8u + k];
                    dir_[k] = site.operands[11u + k];
                }
                if (!findTlasRoot() || !findPendingPointers() || !findMetadata() || !checkPackedState()) return false;
                // IsOpaque reads the forced opacity only where any-hit code may run for a non-opaque candidate.
                if (opacity_read_)
                {
                    if (!findCommits()) return false;
                    if (j_ != kNone)
                    {
                        if (!findAnyHit() || !checkOpaqueTest()) return false;
                    }
                    else
                    {
                        // Opacity the ray forces, else any-hit code folded into selects. Folded flags that force
                        // NON_OPAQUE without CULL_NON_OPAQUE send every candidate to those selects, and an IsOpaque
                        // test, false throughout, would pass for a cull that never fires: the selects come first.
                        const std::string before = why_ != nullptr ? *why_ : std::string{};
                        const std::vector<uint64_t> commits = std::move(commits_);
                        auto cull = [&] {
                            if (why_ != nullptr) *why_ = before;
                            commits_.clear();
                            ah_state_.clear();
                            return checkOpacityCull({packed_update_});
                        };
                        auto selects = [&] {
                            if (why_ != nullptr) *why_ = before;
                            commits_ = commits;
                            ah_state_.clear();
                            return findSelectAnyHit();
                        };
                        const bool non_opaque = ray_flags_ == 0u && (ray_flags_const_ & 0x3u) == 0x2u && (ray_flags_const_ & 0x80u) == 0u;
                        if (!(non_opaque ? selects() || cull() : cull() || selects())) return false;
                    }
                }
                const bool any_hit = opacity_read_ && !opacity_cull_;
                if (!findExtent() || !findMaskByValue() || (!any_hit && !findCommitWithoutAnyHit())) return false;
                if (opacity_cull_ && !cullSkipsCommit()) return fail("opacity read without any-hit code");
                live_outs_ = classifyLiveOuts(fn_, t_, all_);
                return true;
            }

            // nodePtr64 = (m_vaBVH_256BAligned << 8 >> 6 << 3) + m_nodePtr: the add's operand besides the BVH
            // base << 5, the iteration's node pointer (after a stack pop). A wave64 keeps the register of lanes
            // with EXEC clear (select(pred, x, register), pred the site's): the site reads x where it runs.
            uint32_t nodeOperand(uint32_t lo, uint32_t pred) const
            {
                lo = uncast(lo);
                if (const Inst& s = fn_.at(lo); s.op == Op::spv && s.a == spv::OpSelect && s.operands[0] == pred) lo = uncast(s.operands[1]);
                const Inst& x = fn_.at(lo);
                if (x.op != Op::spv || x.a != spv::OpCompositeExtract || x.lits.empty() || x.lits[0] != 0u) return 0u;
                const Inst& add = fn_.at(x.operands[0]);
                if (add.op != Op::spv || add.a != spv::OpIAddCarry || add.operands.size() != 2u) return 0u;
                for (int k = 0; k < 2; ++k)
                {
                    const Inst& sh = fn_.at(add.operands[k]);
                    if (sh.op == Op::spv && sh.a == spv::OpShiftLeftLogical && fn_.constBits(sh.operands[1]) == 5u)
                        return uncast(add.operands[1 - k]);
                }
                return 0u;
            }

            // Initialize: m_nodePtr = the root pointer at XboxBvh4Header_OffsetToRootNodePtr (48) of the TLAS header,
            // whose address is the query's TLAS.
            bool findTlasRoot()
            {
                uint32_t var = 0u;
                for (const uint32_t s : view_.sources({node_var_}))
                {
                    if (!view_.isVariable(s) || fn_.at(s).block != t_.header) continue;
                    if (var != 0u) return fail("node pointer from several variables");
                    var = s;
                }
                if (var == 0u) return fail("node pointer is not the walk's variable");
                uint32_t root = 0u;
                for (const auto& e : view_.entries(var))
                {
                    if (!view_.isInitial(e.value) || fn_.isConstant(e.value)) continue;
                    if (root != 0u && root != e.value) return fail("several initial node pointers");
                    root = e.value;
                }
                if (root == 0u) return fail("no initial node pointer");
                const Inst& ld = fn_.at(root);
                if (ld.op != Op::guest_load || ld.type != kU32 || ld.operands.size() < 4u) return fail("root node pointer not loaded from the TLAS header");
                uint32_t base = 0u;
                if (fn_.constBits(ld.operands[3]) == 48u)
                {
                    base = ld.operands[1];
                }
                else if (fn_.constBits(ld.operands[3]) == 0u)
                {
                    const Inst& a = fn_.at(ld.operands[1]);
                    if (a.op == Op::spv && (a.a == spv::OpBitwiseOr || a.a == spv::OpIAdd) && fn_.constBits(a.operands[1]) == 48u)
                        base = a.operands[0];
                }
                if (base == 0u) return fail("root node pointer not loaded from the TLAS header");
                tlas_in_ = {base, ld.operands[2]};
                return true;
            }

            // (m_nodePtr & 7) == XDXR_NODE_TYPE_INSTANCE
            bool isInstanceTest(uint32_t c) const
            {
                const Inst& i = fn_.at(c);
                if (i.op != Op::spv || i.a != spv::OpIEqual) return false;
                for (int k = 0; k < 2; ++k)
                {
                    const Inst& a = fn_.at(i.operands[k]);
                    if (fn_.constBits(i.operands[1 - k]) == xdxr_shadow::kNodeTypeInstance && a.op == Op::spv &&
                        a.a == spv::OpBitwiseAnd && fn_.constBits(a.operands[1]) == 7u && uncast(a.operands[0]) == node_var_)
                        return true;
                }
                return false;
            }

            // XDXR_SetPendingInstanceNodePtr(m_nodePtr) at instance nodes, XDXR_SetPendingBlasLeafNodePtr(m_nodePtr)
            // at the others: the header variables that take the node pointer, and nothing but constants otherwise,
            // on the node type test.
            bool findPendingPointers()
            {
                const Block& hb = fn_.blocks[t_.header];
                for (const uint32_t p : hb.insts)
                {
                    if (fn_.at(p).op == Op::nop) continue;
                    if (fn_.at(p).op != Op::phi) break;
                    if (p == node_var_ || !view_.isVariable(p)) continue;
                    int kind = -1; // 0 leaf, 1 instance
                    bool other = false;
                    for (const auto& e : view_.entries(p))
                    {
                        if (view_.isInitial(e.value)) continue;
                        const auto cond = static_cast<uint32_t>(e.key >> 32) & 0x7FFFFFFFu;
                        if (uncast(e.value) != node_var_ || (e.key >> 63) == 0u || !isInstanceTest(cond))
                        {
                            other = true;
                            break;
                        }
                        const int k = static_cast<uint32_t>(e.key) == 1u ? 1 : 0;
                        if (kind >= 0 && kind != k) other = true;
                        kind = k;
                    }
                    if (other || kind < 0) continue;
                    uint32_t& slot = kind == 1 ? tlas_node_ : blas_node_;
                    if (slot != 0u) return fail("several pending node pointers");
                    slot = p;
                }
                return true;
            }

            // A copy within one iteration of a pending pointer field: the field's variable or the node pointer it
            // takes. The pending pointer variable it copies, else 0.
            uint32_t pendingCopy(uint32_t v) const
            {
                if (t_.shape != TraversalShape::short_stack || !TraversalView::isCopy(fn_.at(v))) return 0u;
                uint32_t field = 0u;
                std::vector<uint32_t> work{v};
                std::vector<uint32_t> seen;
                while (!work.empty())
                {
                    const uint32_t x = work.back();
                    work.pop_back();
                    // Constants are the field's resets (XDXR_SetPendingInstanceNodePtr(0) back at the TLAS), which a
                    // leaf of the instance's BLAS follows by an instance visit.
                    if (x == node_var_ || fn_.isConstant(x) || std::find(seen.begin(), seen.end(), x) != seen.end()) continue;
                    seen.push_back(x);
                    if (x != 0u && (x == blas_node_ || x == tlas_node_))
                    {
                        if (field != 0u && field != x) return 0u;
                        field = x;
                        continue;
                    }
                    const Inst& i = fn_.at(x);
                    if (!inRegion(x) || view_.isVariable(x) || !TraversalView::isCopy(i) || i.op == Op::first_lane) return 0u;
                    TraversalView::pushCopied(i, work);
                }
                return field;
            }

            // GpuVALoad4 of the node's metadata (instance metadata 1 or the leaf's geometry index and flags): the
            // walk's one four-dword guest load (loaded again, it is the same word).
            bool findMetadata()
            {
                for (const uint32_t b : t_.blocks)
                {
                    for (const uint32_t v : fn_.blocks[b].insts)
                    {
                        const Inst& i = fn_.at(v);
                        if (i.op != Op::guest_load || i.type.lanes != 4u || isInstMeta(v)) continue;
                        if (inst_meta_ != 0u) return fail("several node metadata loads");
                        inst_meta_ = v;
                    }
                }
                if (inst_meta_ == 0u) return fail("no node metadata load");
                return true;
            }

            // The word-0 component of the metadata load that `v` reads, through the joins `c` decides.
            uint32_t metadataWord0(uint32_t v, const Ctx& c) const
            {
                std::vector<uint32_t> work{v};
                std::vector<uint32_t> seen;
                uint32_t found = 0u;
                while (!work.empty() && seen.size() < 256u)
                {
                    uint32_t x = work.back();
                    work.pop_back();
                    if (x == 0u || !inRegion(x) || view_.isVariable(x) || std::find(seen.begin(), seen.end(), x) != seen.end())
                        continue;
                    seen.push_back(x);
                    const Inst& i = fn_.at(x);
                    if (i.op == Op::phi)
                    {
                        if (const uint32_t o = pickArm(c, x)) work.push_back(o);
                        continue;
                    }
                    if (i.op == Op::spv && i.a == spv::OpCompositeExtract && isInstMeta(i.operands[0]) && i.lits.size() == 1u &&
                        i.lits[0] == 0u)
                    {
                        if (found != 0u && found != x) return 0u;
                        found = x;
                        continue;
                    }
                    work.insert(work.end(), i.operands.begin(), i.operands.end());
                }
                return found;
            }

            // The instance inclusion test (metadata1.x & (InstanceInclusionMask << 24)) != 0, as the compiler folded
            // the mask into it: a test of the metadata's first word that, at an instance node, evaluates to exactly
            // that for every value of the word's mask byte and some constant mask.
            bool findMaskByValue()
            {
                std::optional<uint32_t> mask;
                for (const uint32_t b : t_.blocks)
                {
                    for (const uint32_t v : fn_.blocks[b].insts)
                    {
                        const Inst& i = fn_.at(v);
                        if (i.op != Op::spv || i.type != kB1 || i.a == spv::OpLogicalNot) continue;
                        Ctx c{};
                        addFacts(c, b, kNone);
                        const uint32_t w0 = metadataWord0(v, c);
                        if (w0 == 0u) continue;
                        bits_ctx_ = &c;
                        std::array<uint8_t, 256> res{};
                        bool ok = true;
                        for (uint32_t n = 0; n < 256u && ok; ++n)
                        {
                            for (uint32_t noise = 0; noise < 2u && ok; ++noise)
                            {
                                const Subst sub{{w0, (n << 24) | (noise != 0u ? 0x00FFFFFFu : 0u)},
                                                {node_var_, xdxr_shadow::kNodeTypeInstance | (noise != 0u ? 0x7FFFFFF0u : 0u)}};
                                const auto got = full(bitsOf(v, &sub));
                                if (!got || (noise != 0u && *got != res[n])) ok = false;
                                else res[n] = static_cast<uint8_t>(*got);
                            }
                        }
                        bits_ctx_ = nullptr;
                        if (!ok) continue;
                        uint32_t m = 0u;
                        for (uint32_t k = 0; k < 8u; ++k)
                        {
                            if (res[1u << k] != 0u) m |= 1u << k;
                        }
                        for (uint32_t n = 0; n < 256u && ok; ++n) ok = (res[n] != 0u) == ((n & m) != 0u);
                        if (!ok || m == 0u) continue;
                        if (mask && *mask != m) return fail("several instance masks");
                        mask = m;
                    }
                }
                if (!mask) return fail("no instance mask test");
                mask_ = fn_.constU32(*mask);
                return true;
            }

            // m_packedState: the one header variable whose update is UpdateFlagsForInstance's, recognised by bit 1
            // taking the instance's TRIANGLE_FRONT_COUNTERCLOCKWISE (flags word bit 25), which it sets whatever the
            // ray flags. A leaf only follows an included instance node, so its bits 1-5 at a leaf are the update's,
            // which must hold no face culling and the instance's forced opacity, or ray flags (folded or run-time) as
            // the header packs them. Without any-hit code nothing may read bits 4-5 (IsOpaque's forced opacity): then
            // opacity decides nothing, and the query traces opaque.
            bool checkPackedState()
            {
                const Block& hb = fn_.blocks[t_.header];
                uint32_t update = 0u;
                for (const uint32_t p : hb.insts)
                {
                    if (fn_.at(p).op == Op::nop) continue;
                    if (fn_.at(p).op != Op::phi) break;
                    if (!view_.isVariable(p)) continue;
                    uint32_t u = 0u;
                    bool one = true;
                    for (const auto& e : view_.entries(p))
                    {
                        if (view_.isInitial(e.value)) continue;
                        if (u != 0u && u != e.value) one = false;
                        u = e.value;
                    }
                    if (!one || u == 0u) continue;
                    Ctx uc{};
                    addFacts(uc, fn_.at(u).block, kNone);
                    bits_ctx_ = &uc;
                    const Bits s = bitsOf(u);
                    bits_ctx_ = nullptr;
                    if (s[1] != Bit{Bit::flags_word, 25}) continue;
                    if (update != 0u) return fail("several packed ray states");
                    update = u;
                    packed_var_ = p;
                    packed_update_ = u;
                    const Bit zero{Bit::zero, 0};
                    // Ray flags show as face culling (bits 2-3) or as a forced opacity other than the instance's
                    // FORCE_OPAQUE / FORCE_NON_OPAQUE (flags word bits 26-27): a ray FORCE_NON_OPAQUE sends opaque
                    // geometry to the any-hit code as well.
                    if (s[2] != zero || s[3] != zero || s[4] != Bit{Bit::flags_word, 26} || s[5] != Bit{Bit::flags_word, 27})
                    {
                        bits_ctx_ = &uc;
                        const bool ok = findRayFlags(u);
                        bits_ctx_ = nullptr;
                        if (!ok) return false;
                    }
                }
                if (update == 0u) return fail("no packed ray state");
                opacity_read_ = (demandedBits(update) & 0x30u) != 0u;
                return true;
            }

            // HT without any-hit code: the values UpdateFlagsForInstance packs (bit 1 the instance's
            // TRIANGLE_FRONT_COUNTERCLOCKWISE), as checkPackedState requires of ShortStack's variable: nothing may
            // read the forced opacity (bits 4-5), so the query traces opaque, and the face culling is the ray flags'.
            bool checkHtPackedState()
            {
                std::vector<uint32_t> opacity_reads;
                bool found = false;
                uint32_t found_flags = 0u;
                uint32_t found_const = 0u;
                for (const uint32_t b : region_)
                {
                    for (const uint32_t u : fn_.blocks[b].insts)
                    {
                        const Inst& i = fn_.at(u);
                        if (i.op != Op::spv || i.a != spv::OpBitwiseOr || i.type != kU32) continue;
                        Ctx uc{};
                        addFacts(uc, b, kNone);
                        bits_ctx_ = &uc;
                        const Bits st = bitsOf(u);
                        bits_ctx_ = nullptr;
                        if (st[1] != Bit{Bit::flags_word, 25}) continue;
                        if ((demandedBits(u) & 0x30u) != 0u) opacity_reads.push_back(u);
                        const Bit zero{Bit::zero, 0};
                        ray_flags_ = 0u;
                        ray_flags_const_ = 0u;
                        if (st[2] != zero || st[3] != zero)
                        {
                            // Partial packings (the old state's bits kept beside new ones) are steps to the update:
                            // only values that pack like the header for some ray flags count.
                            const std::string before = why_ != nullptr ? *why_ : std::string{};
                            bits_ctx_ = &uc;
                            const bool ok = findRayFlags(u);
                            bits_ctx_ = nullptr;
                            if (why_ != nullptr) *why_ = before;
                            if (!ok) continue;
                        }
                        else if (std::any_of(st.begin() + 4, st.begin() + 6, [](const Bit& x) { return x.kind == Bit::unknown; }))
                        {
                            continue;
                        }
                        if (found && (found_flags != ray_flags_ || found_const != ray_flags_const_))
                            return fail("several packed ray states");
                        found = true;
                        found_flags = ray_flags_;
                        found_const = ray_flags_const_;
                    }
                }
                if (!found) return fail("no packed ray state");
                ray_flags_ = found_flags;
                ray_flags_const_ = found_const;
                return opacity_reads.empty() || checkOpacityCull(opacity_reads);
            }

            // The run-time ray flags as code may read them: ray_flags_ or a value it is computed from, the deepest
            // first (one that settles ray_flags_ settles every value computed from it).
            std::vector<uint32_t> rayFlagSources() const
            {
                std::vector<uint32_t> sources;
                if (ray_flags_ != 0u) sources.push_back(ray_flags_);
                for (size_t n = 0; n < sources.size() && n < 8u; ++n)
                {
                    const Inst& i = fn_.at(sources[n]);
                    if (i.op != Op::spv) continue;
                    for (const uint32_t o : i.operands)
                    {
                        if (!fn_.isConstant(o) && fn_.at(o).type == kU32) sources.push_back(o);
                    }
                }
                std::reverse(sources.begin(), sources.end());
                return sources;
            }

            // Bits `mask` of the traced flags, ray_flags_ | ray_flags_const_, when the source `src` holds f.
            std::optional<uint32_t> tracedFlags(uint32_t src, uint32_t f, uint32_t mask) const
            {
                if (ray_flags_ == 0u) return ray_flags_const_ & mask;
                const Subst sub{{src, f}};
                const auto g = full(bitsOf(ray_flags_, &sub), mask);
                if (!g) return std::nullopt;
                return *g | (ray_flags_const_ & mask);
            }

            // The bits of the result of `u` that bits `t` of its operand k can change: demandOn's converse.
            uint32_t taintThrough(const Inst& u, size_t k, uint32_t t) const
            {
                if (t == 0u) return 0u;
                if (u.op == Op::phi) return t;
                if (u.op != Op::spv) return ~0u;
                auto cst = [&](size_t j) { return j < u.operands.size() ? fn_.constBits(u.operands[j]) : std::nullopt; };
                auto field = [](uint32_t cnt) { return cnt >= 32u ? ~0u : (1u << cnt) - 1u; };
                switch (u.a)
                {
                case spv::OpBitcast:
                case spv::OpBitwiseOr:
                case spv::OpBitwiseXor:
                case spv::OpNot:
                    return t;
                case spv::OpSelect:
                    return k == 0u ? ~0u : t;
                case spv::OpBitwiseAnd:
                    if (const auto m = cst(1u - k)) return t & *m;
                    return t;
                case spv::OpShiftLeftLogical:
                case spv::OpShiftRightLogical:
                case spv::OpShiftRightArithmetic:
                {
                    const auto sh = cst(1);
                    if (k != 0u || !sh || *sh >= 32u) return ~0u;
                    if (u.a == spv::OpShiftLeftLogical) return t << *sh;
                    uint32_t r = t >> *sh;
                    if (u.a == spv::OpShiftRightArithmetic && (t >> 31) != 0u) r |= ~(~0u >> *sh);
                    return r;
                }
                case spv::OpBitFieldUExtract:
                case spv::OpBitFieldSExtract:
                {
                    const auto off = cst(1), cnt = cst(2);
                    if (k != 0u || !off || !cnt || *cnt == 0u || *off + *cnt > 32u) return ~0u;
                    uint32_t r = (t >> *off) & field(*cnt);
                    if (u.a == spv::OpBitFieldSExtract && ((r >> (*cnt - 1u)) & 1u) != 0u) r |= ~field(*cnt);
                    return r;
                }
                case spv::OpBitFieldInsert:
                {
                    const auto off = cst(2), cnt = cst(3);
                    if (!off || !cnt || *off + *cnt > 32u || k > 1u) return ~0u;
                    const uint32_t f = field(*cnt) << *off;
                    return k == 0u ? t & ~f : (t & field(*cnt)) << *off;
                }
                case spv::OpIAdd:
                case spv::OpISub:
                case spv::OpIMul:
                    // Carries only move up.
                    return ~0u << std::countr_zero(t);
                default:
                    return ~0u;
                }
            }

            // The bits of values in the walk that bits 4-5 of `seeds` can change, forward through their uses to a
            // fixed point, not past `stop`. Empty when it grows too large to settle.
            std::unordered_map<uint32_t, uint32_t> opacityTaint(const std::vector<uint32_t>& seeds,
                                                                const std::unordered_set<uint32_t>& stop) const
            {
                std::unordered_map<uint32_t, uint32_t> taint;
                std::vector<uint32_t> work;
                for (const uint32_t u : seeds)
                {
                    taint[u] |= 0x30u;
                    work.push_back(u);
                }
                while (!work.empty())
                {
                    if (taint.size() > 8192u) return {};
                    const uint32_t v = work.back();
                    work.pop_back();
                    if (stop.count(v) != 0u) continue;
                    const uint32_t t = taint[v];
                    for (const uint32_t u : users(v))
                    {
                        const Inst& ui = fn_.at(u);
                        uint32_t r = 0u;
                        for (size_t k = 0; k < ui.operands.size(); ++k)
                        {
                            if (ui.operands[k] == v) r |= taintThrough(ui, k, t);
                        }
                        uint32_t& tu = taint[u];
                        if ((r & ~tu) == 0u) continue;
                        tu |= r;
                        work.push_back(u);
                    }
                }
                return taint;
            }

            // The packed state IsOpaque's OR `ored` shifts, `state`, as the leaf reads it: through bitcasts and the
            // joins its block's branches decide, ShortStack's variable as its update (checkPackedState).
            uint32_t leafState(uint32_t ored, uint32_t state)
            {
                Ctx c{};
                addFacts(c, fn_.at(ored).block, kNone);
                uint32_t x = state;
                for (uint32_t n = 0; n < 64u && x != 0u && x != packed_var_; ++n)
                {
                    const Inst& i = fn_.at(x);
                    if (i.op == Op::spv && i.a == spv::OpBitcast) x = i.operands[0];
                    else if (i.op == Op::phi && !view_.isVariable(x)) x = pickArm(c, x);
                    else break;
                }
                return x != 0u && x == packed_var_ ? packed_update_ : x;
            }

            // Without any-hit code, where IsOpaque reads the forced opacity (bits 4-5 of the packed states
            // `reads`). Exact when the ray's flags G = F | T force the opacity, so IsOpaque is (G & 3) == 1 for
            // every candidate, and nothing but the leaf cull, G & (opaque ? CULL_OPAQUE : CULL_NON_OPAQUE),
            // observes it: the cull then holds for every candidate or for none.
            bool checkOpacityCull(const std::vector<uint32_t>& reads)
            {
                const auto taint = opacityTaint(reads, {});
                if (taint.empty()) return fail("opacity read without any-hit code");
                // IsOpaque's (forceFlags | geometryFlags & 1): an OR of (state >> 4) & 3 with a value of bit 0 only.
                struct Ored
                {
                    uint32_t ored;
                    uint32_t state;
                };
                std::vector<Ored> oreds;
                for (const auto& [v, t] : taint)
                {
                    const Inst& i = fn_.at(v);
                    if (i.op != Op::spv || i.a != spv::OpBitwiseOr || i.type != kU32 || i.operands.size() != 2u) continue;
                    for (size_t k = 0; k < 2u; ++k)
                    {
                        const Inst& m = fn_.at(i.operands[k]);
                        if (m.op != Op::spv || m.a != spv::OpBitwiseAnd || fn_.constBits(m.operands[1]) != 3u) continue;
                        const Inst& sh = fn_.at(m.operands[0]);
                        if (sh.op != Op::spv || sh.a != spv::OpShiftRightLogical || fn_.constBits(sh.operands[1]) != 4u) continue;
                        const Bits g = bitsOf(i.operands[1u - k]);
                        if (std::all_of(g.begin() + 1, g.end(), [](const Bit& x) { return x.kind == Bit::zero; }))
                            oreds.push_back({v, sh.operands[0]});
                    }
                }
                if (oreds.empty()) return fail("opacity read without any-hit code");
                std::sort(oreds.begin(), oreds.end(), [](const Ored& a, const Ored& b) { return a.ored < b.ored; });
                std::vector<uint32_t> sources = rayFlagSources();
                if (sources.empty()) sources.push_back(0u);
                static constexpr uint32_t kOtherF[2] = {0u, 0xFFFFFF3Cu};
                static constexpr uint32_t kOtherW[2] = {0u, 0xF0FFFFFFu};
                auto rayFlags = [](uint32_t n, uint32_t noise) {
                    return ((n & 1u) != 0u ? 0x1u : 0u) | ((n & 2u) != 0u ? 0x2u : 0u) | ((n & 4u) != 0u ? 0x40u : 0u) |
                           ((n & 8u) != 0u ? 0x80u : 0u) | kOtherF[noise];
                };
                auto traced = [&](uint32_t src, uint32_t f) { return tracedFlags(src, f, 0xC3u); };
                auto withFacts = [&](uint32_t v, auto&& body) {
                    Ctx c{};
                    addFacts(c, fn_.at(v).block, kNone);
                    bits_ctx_ = &c;
                    const bool r = body();
                    bits_ctx_ = nullptr;
                    return r;
                };
                // The ray forces the opacity, and the state each OR reads holds it in bits 4-5 for every instance
                // (ShortStack's variable at a leaf holds its update, as checkPackedState showed).
                uint32_t src = 0u;
                bool settled = false;
                for (const uint32_t s : sources)
                {
                    bool ok = true;
                    for (const Ored& o : oreds)
                    {
                        const uint32_t st = leafState(o.ored, o.state);
                        ok = ok && st != 0u && withFacts(st, [&] {
                            for (uint32_t n = 0; n < 16u; ++n)
                            {
                                for (uint32_t noise = 0; noise < 2u; ++noise)
                                {
                                    const auto g = traced(s, rayFlags(n, noise));
                                    if (!g || (*g & 3u) == 0u) return false;
                                    for (uint32_t wn = 0; wn < 16u; ++wn)
                                    {
                                        Subst sub{{inst_meta_, wn << 24 | kOtherW[noise]}};
                                        if (ray_flags_ != 0u) sub[s] = rayFlags(n, noise);
                                        if (full(bitsOf(st, &sub), 0x30u) != ((*g & 3u) << 4)) return false;
                                    }
                                }
                            }
                            return true;
                        });
                    }
                    if (ok)
                    {
                        src = s;
                        settled = true;
                        break;
                    }
                }
                if (!settled) return fail("opacity read without any-hit code");
                // The decisions that are the leaf cull, or its negation, for every flag and geometry opacity, with the
                // value they take when it culls.
                auto isCull = [&](uint32_t d, uint32_t ored) {
                    int polarity = -1;
                    const bool cull = withFacts(d, [&] {
                        for (uint32_t n = 0; n < 16u; ++n)
                        {
                            for (uint32_t noise = 0; noise < 2u; ++noise)
                            {
                                const auto g = traced(src, rayFlags(n, noise));
                                if (!g) return false;
                                const bool opaque = (*g & 3u) == 1u;
                                const bool culled = (*g & (opaque ? 0x40u : 0x80u)) != 0u;
                                for (uint32_t geom = 0; geom < 2u; ++geom)
                                {
                                    Subst sub{{ored, (*g & 3u) | geom}};
                                    if (ray_flags_ != 0u) sub[src] = rayFlags(n, noise);
                                    const auto got = full(bitsOf(d, &sub), 1u);
                                    if (!got) return false;
                                    const int p = (*got != 0u) == culled ? 1 : 0;
                                    if (polarity >= 0 && polarity != p) return false;
                                    polarity = p;
                                }
                            }
                        }
                        return true;
                    });
                    return cull ? polarity : -1;
                };
                std::unordered_set<uint32_t> culls;
                culls_.clear();
                for (const auto& [v, t] : taint)
                {
                    if (fn_.at(v).type != kB1) continue;
                    for (const Ored& o : oreds)
                    {
                        const int when_culled = isCull(v, o.ored);
                        if (when_culled < 0) continue;
                        culls.insert(v);
                        culls_.emplace(v, static_cast<uint32_t>(when_culled));
                        break;
                    }
                }
                if (culls.empty()) return fail("opacity read without any-hit code");
                // Nothing else observes the forced opacity: no branch, effect or value after the walk.
                std::vector<uint32_t> outside = traversalLiveOuts(fn_, t_);
                for (const uint32_t b : region_)
                {
                    if (fn_.blocks[b].cond != 0u) outside.push_back(fn_.blocks[b].cond);
                }
                std::sort(outside.begin(), outside.end());
                const auto rest = opacityTaint(reads, culls);
                if (rest.empty()) return fail("opacity read without any-hit code");
                for (const auto& [v, t] : rest)
                {
                    if (t == 0u || culls.count(v) != 0u) continue;
                    if (std::binary_search(outside.begin(), outside.end(), v) || hasSideEffects(fn_.at(v)))
                        return fail("opacity read without any-hit code");
                }
                opacity_cull_ = true;
                return true;
            }

            // With the leaf cull's decisions at their culled values, an iteration commits nothing: the commit block
            // is not reached from the header, or its select or edge does not commit.
            bool cullSkipsCommit() const
            {
                Subst sub;
                for (const auto& [d, v] : culls_) sub.emplace(d, v);
                // A condition with the decisions substituted; an OR (AND) settles on one true (false) operand.
                auto known = [&](auto&& self, uint32_t v, uint32_t depth) -> std::optional<bool> {
                    if (const auto c = full(bitsOf(v, &sub), 1u)) return *c != 0u;
                    const Inst& i = fn_.at(v);
                    if (depth > 8u || i.op != Op::spv) return std::nullopt;
                    if (i.a == spv::OpLogicalNot)
                    {
                        if (const auto x = self(self, i.operands[0], depth + 1u)) return !*x;
                        return std::nullopt;
                    }
                    if (i.a != spv::OpLogicalOr && i.a != spv::OpLogicalAnd) return std::nullopt;
                    const bool settles = i.a == spv::OpLogicalOr;
                    const auto x = self(self, i.operands[0], depth + 1u);
                    const auto y = self(self, i.operands[1], depth + 1u);
                    if (x == settles || y == settles) return settles;
                    if (x && y) return !settles;
                    return std::nullopt;
                };
                auto taken = [&](const Block& blk, uint32_t k) {
                    if (blk.succ[1] == kNone || blk.cond == 0u) return true;
                    const auto c = known(known, blk.cond, 0u);
                    return !c || *c == (k == 0u);
                };
                std::vector<uint8_t> seen(fn_.blocks.size(), 0u);
                std::vector<uint32_t> work{t_.header};
                while (!work.empty())
                {
                    const uint32_t b = work.back();
                    work.pop_back();
                    if (seen[b] != 0u) continue;
                    seen[b] = 1u;
                    const Block& blk = fn_.blocks[b];
                    for (uint32_t k = 0; k < 2u; ++k)
                    {
                        const uint32_t s = blk.succ[k];
                        if (s == kNone || s == t_.header || in_[s] == 0u || !taken(blk, k)) continue;
                        work.push_back(s);
                    }
                }
                if (commit_block_ != kNone)
                {
                    if (seen[commit_block_] == 0u) return true;
                    const auto c = known(known, commit_cond_, 0u);
                    return c && *c != commit_when_;
                }
                if (a_ == kNone || seen[a_] == 0u) return true;
                const Block& ab = fn_.blocks[a_];
                for (uint32_t k = 0; k < 2u; ++k)
                {
                    if (ab.succ[k] == j_ && taken(ab, k)) return false;
                }
                return true;
            }

            // The bits of `root` that anything can observe, following its uses forward through copies and bit
            // operations to a fixed point. Uses after the walk, branches and effects observe every bit.
            uint32_t demandedBits(uint32_t root) const
            {
                std::vector<uint32_t> vals{root};
                std::unordered_map<uint32_t, uint32_t> dem{{root, 0u}};
                for (size_t k = 0; k < vals.size(); ++k)
                {
                    for (const uint32_t u : users(vals[k]))
                    {
                        if (dem.emplace(u, 0u).second) vals.push_back(u);
                    }
                    if (vals.size() > 8192u) return ~0u;
                }
                std::vector<uint32_t> outside = traversalLiveOuts(fn_, t_);
                std::sort(outside.begin(), outside.end());
                for (const uint32_t b : region_)
                {
                    if (fn_.blocks[b].cond != 0u) outside.push_back(fn_.blocks[b].cond);
                }
                std::sort(outside.begin(), outside.end());
                for (bool changed = true; changed;)
                {
                    changed = false;
                    for (const uint32_t v : vals)
                    {
                        uint32_t d = std::binary_search(outside.begin(), outside.end(), v) ? ~0u : 0u;
                        for (const uint32_t u : users(v))
                        {
                            const Inst& ui = fn_.at(u);
                            for (size_t k = 0; k < ui.operands.size(); ++k)
                            {
                                if (ui.operands[k] == v) d |= demandOn(ui, k, dem[u]);
                            }
                        }
                        if (d != dem[v])
                        {
                            dem[v] = d;
                            changed = true;
                        }
                    }
                }
                return dem[root];
            }

            // The bits of operand k of `u` that the bits `du` of its result (or its effect) depend on.
            uint32_t demandOn(const Inst& u, size_t k, uint32_t du) const
            {
                if (hasSideEffects(u)) return ~0u;
                if (du == 0u) return 0u;
                if (u.op == Op::phi) return du;
                if (u.op != Op::spv) return ~0u;
                auto cst = [&](size_t j) { return j < u.operands.size() ? fn_.constBits(u.operands[j]) : std::nullopt; };
                auto field = [](uint32_t cnt) { return cnt >= 32u ? ~0u : (1u << cnt) - 1u; };
                switch (u.a)
                {
                case spv::OpBitcast:
                case spv::OpBitwiseOr:
                case spv::OpBitwiseXor:
                case spv::OpNot:
                    return du;
                case spv::OpSelect:
                    return k == 0u ? ~0u : du;
                case spv::OpBitwiseAnd:
                    if (const auto m = cst(1u - k)) return du & *m;
                    return du;
                case spv::OpShiftLeftLogical:
                case spv::OpShiftRightLogical:
                case spv::OpShiftRightArithmetic:
                {
                    const auto s = cst(1);
                    if (k != 0u || !s || *s >= 32u) return ~0u;
                    if (u.a == spv::OpShiftLeftLogical) return du >> *s;
                    uint32_t r = du << *s;
                    if (u.a == spv::OpShiftRightArithmetic && *s != 0u && (du >> (32u - *s)) != 0u) r |= 0x80000000u;
                    return r;
                }
                case spv::OpBitFieldUExtract:
                case spv::OpBitFieldSExtract:
                {
                    const auto off = cst(1), cnt = cst(2);
                    if (k != 0u || !off || !cnt || *cnt == 0u || *off + *cnt > 32u) return ~0u;
                    uint32_t r = (du & field(*cnt)) << *off;
                    if (u.a == spv::OpBitFieldSExtract && (du & ~field(*cnt)) != 0u) r |= 1u << (*off + *cnt - 1u);
                    return r;
                }
                case spv::OpBitFieldInsert:
                {
                    const auto off = cst(2), cnt = cst(3);
                    if (!off || !cnt || *off + *cnt > 32u || k > 1u) return ~0u;
                    const uint32_t f = field(*cnt) << *off;
                    return k == 0u ? du & ~f : (du & f) >> *off;
                }
                case spv::OpIAdd:
                case spv::OpISub:
                case spv::OpIMul:
                    // Carries only move up.
                    return (du >> 31) != 0u ? ~0u : (2u << (31u - static_cast<uint32_t>(std::countl_zero(du)))) - 1u;
                default:
                    return ~0u;
                }
            }

            // XDXR_CommitHit without any-hit code: the one point where the T variable takes the hit T, on a select
            // or a join, and ACCEPT_FIRST_HIT_AND_END_SEARCH as TRAVERSE_STEP_RESULT_BREAK (0) there instead of
            // ITERATE (3) in the walk's loop condition, or the one the run-time ray flags choose.
            bool findCommitWithoutAnyHit()
            {
                for (const auto& e : view_.entries(t_var_))
                {
                    if (isHitT(e.value)) commits_.push_back(e.key);
                }
                std::sort(commits_.begin(), commits_.end());
                commits_.erase(std::unique(commits_.begin(), commits_.end()), commits_.end());
                if (commits_.empty()) return fail("no commit");
                if (commits_.size() != 1u) return fail("several commits without any-hit code");
                const uint64_t k = commits_[0];
                std::optional<uint32_t> cond_at_commit;
                auto loopCondition = [&](uint32_t v, uint32_t at_commit) {
                    auto c = fn_.constBits(at_commit);
                    if (!c && fn_.at(v).type == kU32 && reachesIterateTest(v) && firstHitByFlags(at_commit)) c = kFirstHitByFlags;
                    if (!c || (*c != 0u && *c != 3u && *c != kFirstHitByFlags) || fn_.at(v).type != kU32 || !reachesIterateTest(v))
                        return true;
                    if (cond_at_commit && *cond_at_commit != *c) return false;
                    cond_at_commit = *c;
                    return true;
                };
                if ((k >> 63) != 0u)
                {
                    commit_cond_ = static_cast<uint32_t>(k >> 32) & 0x7FFFFFFFu;
                    commit_when_ = static_cast<uint32_t>(k) == 1u;
                    for (const uint32_t b : t_.blocks)
                    {
                        for (const uint32_t v : fn_.blocks[b].insts)
                        {
                            const Inst& i = fn_.at(v);
                            if (i.op != Op::spv || i.a != spv::OpSelect || i.operands[0] != commit_cond_) continue;
                            if (isHitT(i.operands[commit_when_ ? 1 : 2]) && tFamily(v)) commit_block_ = b;
                            if (!loopCondition(v, i.operands[commit_when_ ? 1 : 2]))
                                return fail("several loop conditions at the commit");
                        }
                    }
                    if (commit_block_ == kNone) return fail("commit select not found");
                }
                else
                {
                    j_ = static_cast<uint32_t>(k >> 32);
                    a_ = static_cast<uint32_t>(k);
                    const Block& jb = fn_.blocks[j_];
                    const auto ai = static_cast<size_t>(std::find(jb.preds.begin(), jb.preds.end(), a_) - jb.preds.begin());
                    for (const uint32_t v : jb.insts)
                    {
                        if (fn_.at(v).op == Op::nop) continue;
                        if (fn_.at(v).op != Op::phi) break;
                        if (!loopCondition(v, fn_.at(v).operands[ai])) return fail("several loop conditions at the commit");
                    }
                }
                if (!cond_at_commit)
                {
                    // Without ACCEPT_FIRST_HIT the commit leaves the loop condition alone: nothing the walk compares
                    // with ITERATE may depend on the commit's condition.
                    if (commit_block_ == kNone || loopConditionReads([&](uint32_t x) { return x == commit_cond_; }))
                        return fail("no loop condition at the commit");
                    cond_at_commit = 3u;
                }
                // ACCEPT_FIRST_HIT_AND_END_SEARCH (0x4) is Vulkan's TerminateOnFirstHit: the query traces with the
                // ray's own bit. Which hit ends such a walk is the traversal order's, the query's and not XDXR's,
                // whether the flag is compiled in or a run-time one.
                first_hit_by_flags_ = *cond_at_commit == kFirstHitByFlags;
                first_hit_ = *cond_at_commit == 0u;
                if (first_hit_ || first_hit_by_flags_) order_dependent_ = kOrderFirstHit;
                no_any_hit_ = true;
                return true;
            }

            // A loop condition at the commit that is BREAK (0) when the traced flags hold
            // ACCEPT_FIRST_HIT_AND_END_SEARCH and ITERATE (3) when not, whatever their other bits.
            static constexpr uint32_t kFirstHitByFlags = ~0u;
            bool firstHitByFlags(uint32_t v) const
            {
                if (ray_flags_ == 0u) return false;
                for (const uint32_t src : rayFlagSources())
                {
                    bool ok = true;
                    for (uint32_t n = 0; n < 4u && ok; ++n)
                    {
                        const uint32_t f = ((n & 1u) != 0u ? 0x4u : 0u) | ((n & 2u) != 0u ? 0xFFFFFFFBu : 0u);
                        const auto g = tracedFlags(src, f, 0x4u);
                        const Subst sub{{src, f}};
                        ok = g && full(bitsOf(v, &sub)) == (*g != 0u ? 0u : 3u);
                    }
                    if (ok) return true;
                }
                return false;
            }

            // Whether a value compared with TRAVERSE_STEP_RESULT_ITERATE (3) in the walk is computed within one
            // iteration from a value `hit` accepts.
            template <typename F>
            bool loopConditionReads(F hit) const
            {
                std::vector<uint32_t> work;
                for (const uint32_t b : t_.blocks)
                {
                    for (const uint32_t x : fn_.blocks[b].insts)
                    {
                        const Inst& i = fn_.at(x);
                        if (i.op != Op::spv || (i.a != spv::OpIEqual && i.a != spv::OpINotEqual)) continue;
                        if (fn_.constBits(i.operands[1]) == 3u) work.push_back(i.operands[0]);
                        else if (fn_.constBits(i.operands[0]) == 3u) work.push_back(i.operands[1]);
                    }
                }
                std::vector<uint8_t> seen(fn_.insts.size(), 0u);
                while (!work.empty())
                {
                    const uint32_t x = work.back();
                    work.pop_back();
                    if (x != 0u && hit(x)) return true;
                    if (x == 0u || seen[x] != 0u || !inRegion(x)) continue;
                    seen[x] = 1u;
                    if (view_.isVariable(x))
                    {
                        // The committed T changes at the commits, which the query makes itself; it decides the
                        // walk there as the console's does.
                        if (tFamily(x)) continue;
                        // A condition carried to the next iteration reads what the previous one set.
                        for (const auto& e : view_.entries(x))
                        {
                            if (!view_.isInitial(e.value)) work.push_back(e.value);
                        }
                        continue;
                    }
                    const Inst& i = fn_.at(x);
                    work.insert(work.end(), i.operands.begin(), i.operands.end());
                    if (i.op != Op::phi) continue;
                    // A join also reads the branches that chose between its differing operands, or, where the
                    // paths do not split cleanly, every branch on the way to its predecessors.
                    std::vector<size_t> idx(fn_.blocks[i.block].preds.size());
                    for (size_t k = 0; k < idx.size(); ++k) idx[k] = k;
                    std::vector<uint32_t> deciders;
                    if (phiDeciders(x, std::move(idx), kNone, deciders))
                    {
                        work.insert(work.end(), deciders.begin(), deciders.end());
                        continue;
                    }
                    const Dominators& dom = view_.dom;
                    for (const uint32_t p : fn_.blocks[i.block].preds)
                    {
                        for (uint32_t y = p; y != kNone && in_[y] != 0u; y = dom.idom[y])
                        {
                            if (fn_.blocks[y].cond != 0u) work.push_back(fn_.blocks[y].cond);
                            if (y == dom.idom[i.block] || y == dom.idom[y]) break;
                        }
                    }
                }
                return false;
            }

            // The branch conditions that decide which of phi v's differing operands (those at `idx`) it takes; false
            // where the paths to its predecessors do not split at two-way branches.
            bool phiDeciders(uint32_t v, std::vector<size_t> idx, uint32_t above, std::vector<uint32_t>& out) const
            {
                const Inst& src = fn_.at(v);
                const Block& bb = fn_.blocks[src.block];
                const Dominators& dom = view_.dom;
                bool same = true;
                for (const size_t k : idx) same = same && src.operands[k] == src.operands[idx[0]];
                if (same) return true;
                uint32_t d = bb.preds[idx[0]];
                for (const size_t k : idx) d = dom.intersect(d, bb.preds[k]);
                if (d == above || d == kNone || in_[d] == 0u) return false;
                const Block& db = fn_.blocks[d];
                if (db.succ[1] == kNone) return false;
                std::array<std::vector<size_t>, 2> side;
                for (const size_t k : idx)
                {
                    const uint32_t p = bb.preds[k];
                    int found = -1;
                    for (int s = 0; s < 2; ++s)
                    {
                        const uint32_t sb = db.succ[s];
                        const bool direct = p == d && sb == src.block;
                        const bool via = sb != src.block && fn_.blocks[sb].preds.size() == 1u && dom.dominates(sb, p);
                        if (direct || via)
                        {
                            if (found >= 0) return false;
                            found = s;
                        }
                    }
                    if (found < 0) return false;
                    side[static_cast<size_t>(found)].push_back(k);
                }
                if (!side[0].empty() && !side[1].empty()) out.push_back(db.cond);
                for (auto& sd : side)
                {
                    if (!sd.empty() && !phiDeciders(v, std::move(sd), d, out)) return false;
                }
                return true;
            }

            // The branch conditions that held where XDXR_CommitHit ran.
            void commitFacts(Ctx& c) const
            {
                if (j_ != kNone)
                {
                    addFacts(c, a_, j_);
                    return;
                }
                addFacts(c, commit_block_, kNone);
                addFact(c, commit_cond_, commit_when_);
                closeFacts(c);
            }

            // The operand of phi `v` that the facts of `c` select; 0 when they do not decide it.
            uint32_t pickArm(const Ctx& c, uint32_t v) const
            {
                const Inst& src = fn_.at(v);
                const Block& bb = fn_.blocks[src.block];
                const Dominators& dom = view_.dom;
                std::vector<size_t> idx(bb.preds.size());
                for (size_t k = 0; k < idx.size(); ++k) idx[k] = k;
                uint32_t above = kNone;
                while (!idx.empty())
                {
                    bool same = true;
                    for (const size_t k : idx) same = same && src.operands[k] == src.operands[idx[0]];
                    if (same) return src.operands[idx[0]];
                    uint32_t d = bb.preds[idx[0]];
                    for (const size_t k : idx) d = dom.intersect(d, bb.preds[k]);
                    if (d == above || d == kNone || in_[d] == 0u) return 0u;
                    const Block& db = fn_.blocks[d];
                    if (db.succ[1] == kNone) return 0u;
                    std::array<std::vector<size_t>, 2> side;
                    for (const size_t k : idx)
                    {
                        const uint32_t p = bb.preds[k];
                        int found = -1;
                        for (int s = 0; s < 2; ++s)
                        {
                            const uint32_t sb = db.succ[s];
                            const bool direct = p == d && sb == src.block;
                            const bool via = sb != src.block && fn_.blocks[sb].preds.size() == 1u && dom.dominates(sb, p);
                            if (direct || via)
                            {
                                if (found >= 0) return 0u;
                                found = s;
                            }
                        }
                        if (found < 0) return 0u;
                        side[static_cast<size_t>(found)].push_back(k);
                    }
                    if (side[0].empty()) idx = std::move(side[1]);
                    else if (side[1].empty()) idx = std::move(side[0]);
                    else if (const auto f = known(c, db.cond)) idx = std::move(side[*f ? 0 : 1]);
                    else if (const auto g = feasibleSide(c, d)) idx = std::move(side[*g ? 0 : 1]);
                    else return 0u;
                    above = d;
                }
                return 0u;
            }

            // ---- Infeasible paths ----

            // Bits of an integer value the facts of `c` and its arithmetic fix: (zeros, ones).
            std::pair<uint32_t, uint32_t> knownBits(const Ctx& c, uint32_t v, uint32_t depth = 0) const
            {
                if (const auto k = fn_.constBits(v)) return {~*k, *k};
                uint32_t zeros = 0u, ones = 0u;
                for (const auto& [key, eq] : c.equal)
                {
                    for (int s = 0; s < 2; ++s)
                    {
                        const uint32_t x = s == 0 ? key.first : key.second;
                        const auto k = fn_.constBits(s == 0 ? key.second : key.first);
                        if (!k) continue;
                        if (x == v && eq) return {~*k, *k};
                        // (v & m) == k, and (v & bit) != 0.
                        const Inst& a = fn_.at(x);
                        if (a.op != Op::spv || a.a != spv::OpBitwiseAnd) continue;
                        for (int o = 0; o < 2; ++o)
                        {
                            const auto m = fn_.constBits(a.operands[1 - o]);
                            if (!m || a.operands[o] != v) continue;
                            if (eq)
                            {
                                ones |= *k & *m;
                                zeros |= *m & ~*k;
                            }
                            else if (*k == 0u && std::has_single_bit(*m))
                            {
                                ones |= *m;
                            }
                        }
                    }
                }
                const Inst& i = fn_.at(v);
                if (depth > 24u || !inRegion(v) || i.type != kU32) return {zeros, ones};
                auto merge = [&](std::pair<uint32_t, uint32_t> r) { return std::pair{zeros | r.first, ones | r.second}; };
                if (i.op == Op::phi && !view_.isVariable(v))
                {
                    if (const uint32_t o = pickArm(c, v)) return merge(knownBits(c, o, depth + 1u));
                    uint32_t z = ~0u, n = ~0u;
                    const auto& preds = fn_.blocks[i.block].preds;
                    for (size_t k = 0; k < preds.size(); ++k)
                    {
                        Ctx ck{};
                        addFacts(ck, preds[k], i.block);
                        const auto r = knownBits(ck, i.operands[k], depth + 1u);
                        z &= r.first;
                        n &= r.second;
                    }
                    return merge({z, n});
                }
                if (i.op != Op::spv) return {zeros, ones};
                auto kb = [&](size_t k) { return knownBits(c, i.operands[k], depth + 1u); };
                switch (i.a)
                {
                case spv::OpBitcast: return merge(kb(0));
                case spv::OpBitwiseAnd:
                {
                    const auto x = kb(0), y = kb(1);
                    return merge({x.first | y.first, x.second & y.second});
                }
                case spv::OpBitwiseOr:
                {
                    const auto x = kb(0), y = kb(1);
                    return merge({x.first & y.first, x.second | y.second});
                }
                case spv::OpShiftLeftLogical:
                case spv::OpShiftRightLogical:
                {
                    const auto sh = fn_.constBits(i.operands[1]);
                    if (!sh || *sh == 0u || *sh >= 32u) break;
                    const auto x = kb(0);
                    if (i.a == spv::OpShiftLeftLogical) return merge({(x.first << *sh) | ((1u << *sh) - 1u), x.second << *sh});
                    return merge({(x.first >> *sh) | ~(~0u >> *sh), x.second >> *sh});
                }
                case spv::OpSelect:
                {
                    if (const auto f = known(c, i.operands[0])) return merge(kb(*f ? 1 : 2));
                    const auto x = kb(1), y = kb(2);
                    return merge({x.first & y.first, x.second & y.second});
                }
                default: break;
                }
                return {zeros, ones};
            }

            // The unsigned interval holding v: joins and selects take the union of their arms.
            std::pair<uint32_t, uint32_t> uRange(const Ctx& c, uint32_t v, uint32_t depth = 0) const
            {
                const Inst& i = fn_.at(v);
                if (depth < 8u && inRegion(v) && i.type == kU32 && !fn_.constBits(v))
                {
                    if (i.op == Op::phi && !view_.isVariable(v))
                    {
                        if (const uint32_t o = pickArm(c, v)) return uRange(c, o, depth + 1u);
                        std::pair<uint32_t, uint32_t> r{~0u, 0u};
                        const auto& preds = fn_.blocks[i.block].preds;
                        for (size_t k = 0; k < preds.size(); ++k)
                        {
                            Ctx ck{};
                            addFacts(ck, preds[k], i.block);
                            const auto x = uRange(ck, i.operands[k], depth + 1u);
                            r = {std::min(r.first, x.first), std::max(r.second, x.second)};
                        }
                        return r;
                    }
                    if (i.op == Op::spv && i.a == spv::OpSelect && !known(c, i.operands[0]))
                    {
                        const auto x = uRange(c, i.operands[1], depth + 1u), y = uRange(c, i.operands[2], depth + 1u);
                        return {std::min(x.first, y.first), std::max(x.second, y.second)};
                    }
                }
                const auto [zeros, ones] = knownBits(c, v);
                return {ones, ~zeros};
            }

            // An unsigned compare or (in)equality the intervals and known bits of its operands decide.
            std::optional<bool> evalCompare(const Ctx& c, uint32_t v) const
            {
                const Inst& i = fn_.at(v);
                if (i.op != Op::spv || i.operands.size() != 2u || fn_.at(i.operands[0]).type != kU32) return std::nullopt;
                const auto a = uRange(c, i.operands[0]), b = uRange(c, i.operands[1]);
                switch (i.a)
                {
                case spv::OpULessThan:
                case spv::OpUGreaterThan:
                {
                    const auto lo = i.a == spv::OpULessThan ? a : b, hi = i.a == spv::OpULessThan ? b : a;
                    if (lo.second < hi.first) return true;
                    if (lo.first >= hi.second) return false;
                    return std::nullopt;
                }
                case spv::OpULessThanEqual:
                case spv::OpUGreaterThanEqual:
                {
                    const auto lo = i.a == spv::OpULessThanEqual ? a : b, hi = i.a == spv::OpULessThanEqual ? b : a;
                    if (lo.second <= hi.first) return true;
                    if (lo.first > hi.second) return false;
                    return std::nullopt;
                }
                case spv::OpIEqual:
                case spv::OpINotEqual:
                {
                    const bool eq = i.a == spv::OpIEqual;
                    const auto x = knownBits(c, i.operands[0]), y = knownBits(c, i.operands[1]);
                    if ((x.first & y.second) != 0u || (x.second & y.first) != 0u || a.second < b.first || b.second < a.first)
                        return !eq;
                    if (a.first == a.second && b.first == b.second && a.first == b.first) return eq;
                    return std::nullopt;
                }
                default: return std::nullopt;
                }
            }

            // The value of branch block d's condition when only one of its sides agrees with the compares `c`
            // decided (a join's predecessor reached only through a branch whose path contradicts them).
            std::optional<bool> feasibleSide(const Ctx& c, uint32_t d) const
            {
                if (const auto it = c.sides.find(d); it != c.sides.end())
                    return it->second < 0 ? std::nullopt : std::optional<bool>(it->second == 0);
                if (feasibility_depth_ != 0u) return std::nullopt;
                ++feasibility_depth_;
                const uint32_t cond = fn_.blocks[d].cond;
                std::array<bool, 2> ok{true, true};
                for (int s = 0; s < 2; ++s)
                {
                    Ctx cs{};
                    cs.facts = c.facts;
                    cs.equal = c.equal;
                    addFact(cs, cond, s == 0);
                    closeFacts(cs);
                    for (const auto& [f, val] : c.facts)
                    {
                        if (const auto e = evalCompare(cs, f); e && *e != val)
                        {
                            ok[static_cast<size_t>(s)] = false;
                            break;
                        }
                    }
                }
                --feasibility_depth_;
                const int8_t r = ok[0] == ok[1] ? int8_t{-1} : ok[0] ? int8_t{0} : int8_t{1};
                c.sides.emplace(d, r);
                return r < 0 ? std::nullopt : std::optional<bool>(r == 0);
            }

            // ---- Ray flags ----

            // One bit of a value as the packed state's arithmetic determines it: a constant, bit `pos` of the
            // instance metadata's second word (InstanceContributionToHitGroupIndexAndFlags), or unknown.
            struct Bit
            {
                enum Kind : uint8_t
                {
                    zero,
                    one,
                    flags_word,
                    unknown,
                } kind;
                uint8_t pos;
                bool operator==(const Bit&) const = default;
            };
            using Bits = std::array<Bit, 32>;

            // Values fixed for a concrete evaluation (the ray flags candidate, the opaque test); inst_meta_ stands for
            // the instance flags word.
            using Subst = std::unordered_map<uint32_t, uint32_t>;

            // Integer and logic operations whose operands all evaluate to constants (b1 as 0 or 1).
            std::optional<uint32_t> evalConst(const Inst& i, const Subst& sub, uint32_t depth) const
            {
                switch (i.op == Op::glsl ? 0u : i.a)
                {
                case spv::OpIAdd:
                case spv::OpISub:
                case spv::OpIMul:
                case spv::OpIEqual:
                case spv::OpINotEqual:
                case spv::OpULessThan:
                case spv::OpULessThanEqual:
                case spv::OpUGreaterThan:
                case spv::OpUGreaterThanEqual:
                case spv::OpSLessThan:
                case spv::OpSLessThanEqual:
                case spv::OpSGreaterThan:
                case spv::OpSGreaterThanEqual:
                case spv::OpLogicalNot:
                case spv::OpLogicalAnd:
                case spv::OpLogicalOr:
                case spv::OpLogicalEqual:
                case spv::OpLogicalNotEqual:
                case spv::OpSelect:
                    break;
                case 0u:
                    if (i.a != GLSLstd450UMin && i.a != GLSLstd450SMin && i.a != GLSLstd450UMax && i.a != GLSLstd450SMax)
                        return std::nullopt;
                    break;
                default:
                    return std::nullopt;
                }
                std::array<uint32_t, 3> o{};
                if (i.operands.size() > o.size()) return std::nullopt;
                for (size_t k = 0; k < i.operands.size(); ++k)
                {
                    // A select only needs the arm its condition picks.
                    if (i.op == Op::spv && i.a == spv::OpSelect && k > 0u && (o[0] != 0u) != (k == 1u)) continue;
                    const auto x = full(bitsOf(i.operands[k], &sub, depth + 1u));
                    if (!x) return std::nullopt;
                    o[k] = *x;
                }
                const auto s0 = static_cast<int32_t>(o[0]), s1 = static_cast<int32_t>(o[1]);
                if (i.op == Op::glsl)
                {
                    switch (i.a)
                    {
                    case GLSLstd450UMin: return std::min(o[0], o[1]);
                    case GLSLstd450UMax: return std::max(o[0], o[1]);
                    case GLSLstd450SMin: return static_cast<uint32_t>(std::min(s0, s1));
                    default: return static_cast<uint32_t>(std::max(s0, s1));
                    }
                }
                switch (i.a)
                {
                case spv::OpIAdd: return o[0] + o[1];
                case spv::OpISub: return o[0] - o[1];
                case spv::OpIMul: return o[0] * o[1];
                case spv::OpIEqual:
                case spv::OpLogicalEqual: return o[0] == o[1] ? 1u : 0u;
                case spv::OpINotEqual:
                case spv::OpLogicalNotEqual: return o[0] != o[1] ? 1u : 0u;
                case spv::OpULessThan: return o[0] < o[1] ? 1u : 0u;
                case spv::OpULessThanEqual: return o[0] <= o[1] ? 1u : 0u;
                case spv::OpUGreaterThan: return o[0] > o[1] ? 1u : 0u;
                case spv::OpUGreaterThanEqual: return o[0] >= o[1] ? 1u : 0u;
                case spv::OpSLessThan: return s0 < s1 ? 1u : 0u;
                case spv::OpSLessThanEqual: return s0 <= s1 ? 1u : 0u;
                case spv::OpSGreaterThan: return s0 > s1 ? 1u : 0u;
                case spv::OpSGreaterThanEqual: return s0 >= s1 ? 1u : 0u;
                case spv::OpLogicalNot: return o[0] != 0u ? 0u : 1u;
                case spv::OpLogicalAnd: return (o[0] != 0u && o[1] != 0u) ? 1u : 0u;
                case spv::OpLogicalOr: return (o[0] != 0u || o[1] != 0u) ? 1u : 0u;
                default: return o[0] != 0u ? o[1] : o[2];
                }
            }

            static Bits constBitsOf(uint32_t k)
            {
                Bits r;
                for (uint32_t i = 0; i < 32u; ++i) r[i] = Bit{((k >> i) & 1u) != 0u ? Bit::one : Bit::zero, 0};
                return r;
            }

            // The bits of `mask` in x, when all of them are constant.
            static std::optional<uint32_t> full(const Bits& x, uint32_t mask = ~0u)
            {
                uint32_t k = 0u;
                for (uint32_t i = 0; i < 32u; ++i)
                {
                    if (((mask >> i) & 1u) == 0u) continue;
                    if (x[i].kind == Bit::one) k |= 1u << i;
                    else if (x[i].kind != Bit::zero) return std::nullopt;
                }
                return k;
            }

            Bits bitsOf(uint32_t v, const Subst* sub = nullptr, uint32_t depth = 0) const
            {
                Bits r;
                r.fill(Bit{Bit::unknown, 0});
                if (sub != nullptr)
                {
                    if (const auto it = sub->find(v); it != sub->end()) return constBitsOf(it->second);
                }
                if (const auto k = fn_.constBits(v)) return constBitsOf(*k);
                if (depth == 0u) bits_joins_ = 0u;
                if (depth > 32u) return r;
                if (const uint32_t x = firstLaneCopy(v)) return bitsOf(x, sub, depth + 1u);
                const Inst& i = fn_.at(v);
                if (bits_ctx_ != nullptr && i.type == kB1)
                {
                    if (const auto k = known(*bits_ctx_, v)) return constBitsOf(*k ? 1u : 0u);
                }
                if (sub != nullptr && (i.op == Op::spv || i.op == Op::glsl))
                {
                    if (const auto k = evalConst(i, *sub, depth)) return constBitsOf(*k);
                }
                if (i.op == Op::phi && bits_ctx_ != nullptr && inRegion(v) && !view_.isVariable(v))
                {
                    // A join within one iteration: the arm the branches decided, else the bits its arms agree on.
                    if (const uint32_t o = pickArm(*bits_ctx_, v)) return bitsOf(o, sub, depth + 1u);
                    if (++bits_joins_ > 4096u) return r;
                    for (size_t k = 0; k < i.operands.size(); ++k)
                    {
                        const Bits x = bitsOf(i.operands[k], sub, depth + 1u);
                        for (uint32_t b = 0; b < 32u; ++b)
                        {
                            if (k == 0u) r[b] = x[b];
                            else if (!(r[b] == x[b])) r[b] = Bit{Bit::unknown, 0};
                        }
                    }
                    return r;
                }
                if (i.op != Op::spv) return r;
                auto constOp = [&](size_t k) { return k < i.operands.size() ? fn_.constBits(i.operands[k]) : std::nullopt; };
                switch (i.a)
                {
                case spv::OpCompositeExtract:
                    if (isInstMeta(i.operands[0]) && i.lits.size() == 1u && i.lits[0] == 1u)
                    {
                        if (sub != nullptr && sub->count(inst_meta_) != 0u) return constBitsOf(sub->at(inst_meta_));
                        for (uint32_t b = 0; b < 32u; ++b) r[b] = Bit{Bit::flags_word, static_cast<uint8_t>(b)};
                    }
                    return r;
                case spv::OpBitcast:
                    return bitsOf(i.operands[0], sub, depth + 1u);
                case spv::OpBitwiseAnd:
                case spv::OpBitwiseOr:
                case spv::OpBitwiseXor:
                {
                    const Bits x = bitsOf(i.operands[0], sub, depth + 1u);
                    const Bits y = bitsOf(i.operands[1], sub, depth + 1u);
                    for (uint32_t b = 0; b < 32u; ++b)
                    {
                        const Bit p = x[b], q = y[b];
                        const bool pc = p.kind == Bit::zero || p.kind == Bit::one;
                        const bool qc = q.kind == Bit::zero || q.kind == Bit::one;
                        if (i.a == spv::OpBitwiseAnd)
                        {
                            if (p.kind == Bit::zero || q.kind == Bit::zero) r[b] = Bit{Bit::zero, 0};
                            else if (p.kind == Bit::one) r[b] = q;
                            else if (q.kind == Bit::one || p == q) r[b] = p;
                        }
                        else if (i.a == spv::OpBitwiseOr)
                        {
                            if (p.kind == Bit::one || q.kind == Bit::one) r[b] = Bit{Bit::one, 0};
                            else if (p.kind == Bit::zero) r[b] = q;
                            else if (q.kind == Bit::zero || p == q) r[b] = p;
                        }
                        else if (p.kind == Bit::zero) r[b] = q;
                        else if (q.kind == Bit::zero) r[b] = p;
                        else if (pc && qc) r[b] = Bit{p.kind == q.kind ? Bit::zero : Bit::one, 0};
                    }
                    return r;
                }
                case spv::OpShiftLeftLogical:
                case spv::OpShiftRightLogical:
                case spv::OpShiftRightArithmetic:
                {
                    const auto k = constOp(1);
                    if (!k || *k >= 32u) return r;
                    const Bits x = bitsOf(i.operands[0], sub, depth + 1u);
                    for (uint32_t b = 0; b < 32u; ++b)
                    {
                        if (i.a == spv::OpShiftLeftLogical) r[b] = b >= *k ? x[b - *k] : Bit{Bit::zero, 0};
                        else if (b + *k < 32u) r[b] = x[b + *k];
                        else r[b] = i.a == spv::OpShiftRightLogical ? Bit{Bit::zero, 0} : x[31];
                    }
                    return r;
                }
                case spv::OpBitFieldUExtract:
                case spv::OpBitFieldSExtract:
                {
                    const auto off = constOp(1), cnt = constOp(2);
                    if (!off || !cnt || *cnt == 0u || *off + *cnt > 32u) return r;
                    const Bits x = bitsOf(i.operands[0], sub, depth + 1u);
                    for (uint32_t b = 0; b < 32u; ++b)
                    {
                        if (b < *cnt) r[b] = x[*off + b];
                        else r[b] = i.a == spv::OpBitFieldUExtract ? Bit{Bit::zero, 0} : x[*off + *cnt - 1u];
                    }
                    return r;
                }
                case spv::OpBitFieldInsert:
                {
                    const auto off = constOp(2), cnt = constOp(3);
                    if (!off || !cnt || *off + *cnt > 32u) return r;
                    const Bits base = bitsOf(i.operands[0], sub, depth + 1u);
                    const Bits ins = bitsOf(i.operands[1], sub, depth + 1u);
                    for (uint32_t b = 0; b < 32u; ++b) r[b] = b >= *off && b < *off + *cnt ? ins[b - *off] : base[b];
                    return r;
                }
                case spv::OpIMul:
                    if (constOp(0) == 0u || constOp(1) == 0u) r.fill(Bit{Bit::zero, 0});
                    return r;
                case spv::OpSelect:
                {
                    if (bits_ctx_ != nullptr)
                    {
                        if (const auto k = known(*bits_ctx_, i.operands[0])) return bitsOf(i.operands[*k ? 1 : 2], sub, depth + 1u);
                    }
                    const Bits x = bitsOf(i.operands[1], sub, depth + 1u);
                    const Bits y = bitsOf(i.operands[2], sub, depth + 1u);
                    for (uint32_t b = 0; b < 32u; ++b)
                    {
                        if (x[b] == y[b]) r[b] = x[b];
                    }
                    return r;
                }
                default:
                    return r;
                }
            }

            // The header's packed state bits 1-5 for ray flags f and instance flags word w (UpdateFlagsForInstance).
            static uint32_t packedFlags(uint32_t f, uint32_t w)
            {
                const uint32_t inst = w >> 24;
                const int32_t ray_cull = std::max(-1, static_cast<int32_t>(f << 26) >> 30);
                const int32_t front = static_cast<int32_t>((inst ^ 1u) << 30) >> 30;
                const int32_t dir = front * (front & 1) * ray_cull;
                const uint32_t ray_force = (f << 2) & 0xCu;
                const uint32_t force = ray_force != 0u ? ray_force : inst & 0xCu;
                return (inst & 2u) | (((force | (static_cast<uint32_t>(dir) & 3u)) << 2) & 0x3Cu);
            }

            // Ray flags known only at run time: a value F computed before the traversal for which the packed state
            // equals the header's for every combination of F's opacity and face cull bits (1, 2, 0x10, 0x20) and
            // the instance's flags, whatever F's and the instance word's other bits; F | T (T the TraceRayInline
            // template flags folded in) is what the query traces with. Without such an F, flags the compiler folded
            // in whole: T alone, for every instance word.
            bool findRayFlags(uint32_t state)
            {
                std::vector<uint32_t> leaves;
                std::vector<uint32_t> work{state};
                std::vector<uint8_t> seen(fn_.insts.size(), 0u);
                while (!work.empty() && leaves.size() <= 16u)
                {
                    uint32_t v = work.back();
                    work.pop_back();
                    if (const uint32_t x = firstLaneCopy(v)) v = x;
                    if (seen[v] != 0u || fn_.isConstant(v)) continue;
                    seen[v] = 1u;
                    const Inst& i = fn_.at(v);
                    if (i.op == Op::spv && i.a == spv::OpCompositeExtract && isInstMeta(i.operands[0])) continue;
                    const uint32_t b = i.block;
                    if (b != kNone && in_[b] == 0u && view_.dom.dominates(b, t_.header)) leaves.push_back(v);
                    if ((i.op == Op::spv || i.op == Op::glsl) && b != kNone && in_[b] != 0u)
                    {
                        for (const uint32_t o : i.operands) work.push_back(o);
                    }
                }
                static constexpr uint32_t kVary[4] = {0x1u, 0x2u, 0x10u, 0x20u};
                static constexpr uint32_t kOtherF[2] = {0u, 0xFFFFFFCCu};
                static constexpr uint32_t kOtherW[2] = {0u, 0xF0FFFFFFu};
                auto spread = [](uint32_t n, uint32_t base) {
                    uint32_t r = 0u;
                    for (uint32_t k = 0; k < 4u; ++k)
                    {
                        if (((n >> k) & 1u) != 0u) r |= kVary[k] << base;
                    }
                    return r;
                };
                std::optional<uint32_t> found;
                uint32_t found_t = 0u;
                leaves.insert(leaves.begin(), 0u);
                for (const uint32_t cand : leaves)
                {
                    if (cand != 0u && fn_.at(cand).type != kU32) continue;
                    for (uint32_t tn = 0; tn < 16u; ++tn)
                    {
                        const uint32_t tf = spread(tn, 0u);
                        bool ok = true;
                        Subst sub;
                        for (uint32_t fn = 0; fn < (cand != 0u ? 16u : 1u) && ok; ++fn)
                        {
                            for (uint32_t wn = 0; wn < 16u && ok; ++wn)
                            {
                                for (uint32_t noise = 0; noise < 2u && ok; ++noise)
                                {
                                    const uint32_t f = cand != 0u ? spread(fn, 0u) | (kOtherF[noise] & ~0x33u) : 0u;
                                    const uint32_t w = (spread(wn, 0u) & 0xFu) << 24 | (kOtherW[noise] & ~0x0F000000u);
                                    if (cand != 0u) sub[cand] = f;
                                    sub[inst_meta_] = w;
                                    const auto got = full(bitsOf(state, &sub), 0x3Eu);
                                    ok = got && *got == packedFlags(f | tf, w);
                                }
                            }
                        }
                        if (!ok) continue;
                        // Flags the header packs alike (CULL_FRONT and CULL_FRONT | CULL_BACK) behave alike: the
                        // fewest bits, which Vulkan also accepts, are traced.
                        if (found && *found == cand) continue;
                        if (found) return fail("ambiguous run-time ray flags");
                        found = cand;
                        found_t = tf;
                    }
                }
                if (!found) return fail("ray flags not from the header's packing");
                ray_flags_ = *found;
                ray_flags_const_ = found_t;
                return true;
            }

            // A decision on the opaque test that is the leaf cull: (rayFlags & (isOpaque ? CULL_OPAQUE :
            // CULL_NON_OPAQUE)) != 0, or its negation, for every value of the run-time flags' cull bits.
            // `ored` is IsOpaque's (forceFlags | geometryFlags & 1), opaque when 1.
            bool cullsByOpacity(uint32_t d, uint32_t ored)
            {
                if (ray_flags_ == 0u) return false;
                int polarity = -1;
                for (uint32_t n = 0; n < 16u; ++n)
                {
                    const uint32_t f = ((n & 1u) != 0u ? 0x40u : 0u) | ((n & 2u) != 0u ? 0x80u : 0u);
                    const uint32_t o = n >> 2;
                    const bool opaque = o == 1u;
                    Subst sub{{ray_flags_, f}, {ored, o}};
                    const auto got = full(bitsOf(d, &sub));
                    if (!got) return false;
                    const bool culled = ((f | ray_flags_const_) & (opaque ? 0x40u : 0x80u)) != 0u;
                    const int p = (*got != 0u) == culled ? 1 : 0;
                    if (polarity >= 0 && polarity != p) return false;
                    polarity = p;
                }
                cull_by_opacity_ = true;
                return true;
            }

            // UpdateFlagsForInstance packs the ray's flags with the instance's: front-face winding (bit 1), face cull
            // direction (bits 2-3, the ray's CULL_*_FACING times the instance's TRIANGLE_CULL_DISABLE) and forced
            // opacity (bits 4-5, the ray's FORCE_* if any, else the instance's), and the leaf tests the ray's
            // CULL_OPAQUE / CULL_NON_OPAQUE against IsOpaque. A lifted query traces with none of these ray flags
            // and lets the native instance flags apply, so the packed state the opaque test reads must hold no
            // face culling and exactly the instance's winding and force flags, and the opaque test must decide
            // nothing but the commit at A.
            bool checkRayFlags()
            {
                if (inst_meta_ == 0u) return fail("no instance metadata load");
                OpaqueTest ot{};
                if (!opaqueTest(ot, fn_.blocks[a_].cond)) return false;
                // The facts of the opaque test settle EXEC selects of a wave-decided region around the walk.
                Ctx c{};
                addFacts(c, a_, kNone);
                bits_ctx_ = &c;
                const Bits s = bitsOf(ot.state);
                const Bit zero{Bit::zero, 0};
                // InstanceFlags sit at bits 24-31: TRIANGLE_FRONT_COUNTERCLOCKWISE is bit 25, FORCE_OPAQUE and
                // FORCE_NON_OPAQUE bits 26-27.
                const bool none = s[2] == zero && s[3] == zero && s[1] == Bit{Bit::flags_word, 25} &&
                                  s[4] == Bit{Bit::flags_word, 26} && s[5] == Bit{Bit::flags_word, 27};
                const bool flags = none || findRayFlags(ot.state);
                bits_ctx_ = nullptr;
                return flags && decidesOnlyCommit(ot);
            }

            struct OpaqueTest
            {
                std::vector<uint32_t> test{}; // the condition, its negations and the OR
                uint32_t cmp{0};              // the compare with 1
                uint32_t ored{0};             // IsOpaque's (forceFlags | geometryFlags & 1)
                uint32_t state{0};            // the packed state it shifts
            };

            // ShortStack: the opaque test reads the leaf iteration's packed state, the variable whose update
            // checkPackedState showed to be the header's for the ray flags found there.
            bool checkOpaqueTest()
            {
                OpaqueTest ot{};
                return opaqueTest(ot, fn_.blocks[a_].cond) && readsPackedVar(ot, a_) && decidesOnlyCommit(ot);
            }

            bool readsPackedVar(const OpaqueTest& ot, uint32_t block)
            {
                Ctx c{};
                addFacts(c, block, kNone);
                uint32_t x = ot.state;
                for (uint32_t n = 0; n < 64u && x != 0u && x != packed_var_; ++n)
                {
                    const Inst& i = fn_.at(x);
                    if (i.op == Op::spv && i.a == spv::OpBitcast) x = i.operands[0];
                    else if (i.op == Op::phi && !view_.isVariable(x)) x = pickArm(c, x);
                    else x = 0u;
                }
                if (x != packed_var_) return fail("opaque test without the packed ray state");
                return true;
            }

            bool opaqueTest(OpaqueTest& ot, uint32_t c)
            {
                if (!matchOpaqueTest(ot, c))
                    return fail(ot.ored != 0u ? "opaque test without the packed ray state" : "opaque test of an unknown form");
                return true;
            }

            // (geometryFlags & 1 | ((state >> 4) & 3)) == 1, or its negation, as `c`.
            bool matchOpaqueTest(OpaqueTest& ot, uint32_t c) const
            {
                ot = {};
                std::vector<uint32_t> test{c};
                while (fn_.at(c).op == Op::spv && fn_.at(c).a == spv::OpLogicalNot)
                {
                    c = fn_.at(c).operands[0];
                    test.push_back(c);
                }
                const Inst& cmp = fn_.at(c);
                if (cmp.op != Op::spv || (cmp.a != spv::OpIEqual && cmp.a != spv::OpINotEqual) || cmp.operands.size() != 2u)
                    return false;
                const int one = fn_.constBits(cmp.operands[1]) == 1u ? 1 : fn_.constBits(cmp.operands[0]) == 1u ? 0 : -1;
                if (one < 0) return false;
                const uint32_t ored = cmp.operands[1 - one];
                const Inst& orv = fn_.at(ored);
                if (orv.op != Op::spv || orv.a != spv::OpBitwiseOr) return false;
                test.push_back(ored);
                ot.ored = ored;
                for (const uint32_t o : orv.operands)
                {
                    const Inst& m = fn_.at(o);
                    if (m.op != Op::spv || m.a != spv::OpBitwiseAnd || fn_.constBits(m.operands[1]) != 3u) continue;
                    const Inst& sh = fn_.at(m.operands[0]);
                    if (sh.op == Op::spv && sh.a == spv::OpShiftRightLogical && fn_.constBits(sh.operands[1]) == 4u)
                        ot.state = sh.operands[0];
                }
                if (ot.state == 0u) return false;
                ot.test = std::move(test);
                ot.cmp = c;
                return true;
            }

            bool decidesOnlyCommit(const OpaqueTest& ot)
            {
                const std::vector<uint32_t>& test = ot.test;
                const uint32_t ored = ot.ored;
                // CULL_OPAQUE / CULL_NON_OPAQUE would make IsOpaque decide whether the leaf is tested at all. What
                // depends on the opaque test within one iteration (through join phis, not the loops' header phis,
                // where the register it sits in comes back as another variable) may decide only A's branch, and,
                // with run-time ray flags, the leaf cull on them.
                const Dominators& dom = view_.dom;
                auto headerPhi = [&](uint32_t x) {
                    const Inst& i = fn_.at(x);
                    if (i.op != Op::phi) return false;
                    for (const uint32_t p : fn_.blocks[i.block].preds)
                    {
                        if (dom.dominates(i.block, p)) return true;
                    }
                    return false;
                };
                std::vector<uint8_t> dep(fn_.insts.size(), 0u);
                std::vector<uint32_t> work(test.begin(), test.end());
                for (const uint32_t v : test) dep[v] = 1u;
                while (!work.empty())
                {
                    const uint32_t v = work.back();
                    work.pop_back();
                    for (const uint32_t u : users(v))
                    {
                        if (dep[u] != 0u || headerPhi(u)) continue;
                        // The leaf cull itself: what it decides is the header's.
                        if (fn_.at(u).type == kB1 && cullsByOpacity(u, ored)) continue;
                        const Inst& ui = fn_.at(u);
                        if (hasSideEffects(ui)) return fail("opaque test decides more than the commit (cull opaque ray flags)");
                        dep[u] = 1u;
                        work.push_back(u);
                    }
                }
                for (const uint32_t b : region_)
                {
                    const uint32_t cnd = fn_.blocks[b].cond;
                    if (b != a_ && cnd != 0u && dep[cnd] != 0u && !cullsByOpacity(cnd, ored))
                        return fail("opaque test decides more than the commit (cull opaque ray flags)");
                }
                return true;
            }

            // ---- Rebuilding values ----

            void addFact(Ctx& c, uint32_t v, bool val) const
            {
                if (v == 0u || fn_.isConstant(v) || c.facts.count(v) != 0u) return;
                c.facts.emplace(v, val);
                c.sides.clear();
                const Inst& i = fn_.at(v);
                if (i.op != Op::spv) return;
                if (i.a == spv::OpLogicalNot) addFact(c, i.operands[0], !val);
                else if (i.a == spv::OpLogicalAnd && val)
                {
                    addFact(c, i.operands[0], true);
                    addFact(c, i.operands[1], true);
                }
                else if (i.a == spv::OpLogicalOr && !val)
                {
                    addFact(c, i.operands[0], false);
                    addFact(c, i.operands[1], false);
                }
                else if ((i.a == spv::OpIEqual || i.a == spv::OpINotEqual) && i.operands.size() == 2u)
                {
                    c.equal.emplace(std::pair{i.operands[0], i.operands[1]}, val == (i.a == spv::OpIEqual));
                }
            }

            // What the facts decide about b1 value v: directly, through logic, or a compare whose complement held.
            std::optional<bool> known(const Ctx& c, uint32_t v, uint32_t depth = 0) const
            {
                if (const auto k = fn_.constBits(v); k && fn_.at(v).type == kB1) return *k != 0u;
                if (const auto f = c.facts.find(v); f != c.facts.end()) return f->second;
                const Inst& i = fn_.at(v);
                if (depth > 8u || i.op != Op::spv) return std::nullopt;
                switch (i.a)
                {
                case spv::OpLogicalNot:
                    if (const auto x = known(c, i.operands[0], depth + 1u)) return !*x;
                    return std::nullopt;
                case spv::OpLogicalAnd:
                case spv::OpLogicalOr:
                {
                    const bool is_and = i.a == spv::OpLogicalAnd;
                    const auto x = known(c, i.operands[0], depth + 1u);
                    const auto y = known(c, i.operands[1], depth + 1u);
                    if ((x && *x != is_and) || (y && *y != is_and)) return !is_and;
                    if (x && y) return is_and;
                    return std::nullopt;
                }
                case spv::OpSelect:
                {
                    if (i.type != kB1) return std::nullopt;
                    if (const auto s = known(c, i.operands[0], depth + 1u)) return known(c, i.operands[*s ? 1 : 2], depth + 1u);
                    const auto x = known(c, i.operands[1], depth + 1u);
                    if (x && known(c, i.operands[2], depth + 1u) == x) return x;
                    return std::nullopt;
                }
                case spv::OpIEqual:
                case spv::OpINotEqual:
                    // v_cmp_eq vX, vX: VCC = EXEC.
                    if (i.operands[0] == i.operands[1]) return i.a == spv::OpIEqual;
                    for (const auto& key : {std::pair{i.operands[0], i.operands[1]}, std::pair{i.operands[1], i.operands[0]}})
                    {
                        if (const auto e = c.equal.find(key); e != c.equal.end()) return e->second == (i.a == spv::OpIEqual);
                    }
                    // x == k held: x differs from every other constant.
                    for (int k = 0; k < 2; ++k)
                    {
                        const auto want = fn_.constBits(i.operands[1 - k]);
                        if (!want) continue;
                        for (const auto& [key, eq] : c.equal)
                        {
                            if (!eq) continue;
                            const uint32_t other = key.first == i.operands[k] ? key.second : key.second == i.operands[k] ? key.first : 0u;
                            const auto held = other != 0u ? fn_.constBits(other) : std::nullopt;
                            if (held && *held != *want) return i.a != spv::OpIEqual;
                        }
                    }
                    return std::nullopt;
                default:
                    return std::nullopt;
                }
            }

            // A conjunction known false with one side true has the other false (and the dual for a disjunction).
            void closeFacts(Ctx& c) const
            {
                for (bool changed = true; changed;)
                {
                    changed = false;
                    const std::vector<std::pair<uint32_t, bool>> now(c.facts.begin(), c.facts.end());
                    for (const auto& [v, val] : now)
                    {
                        const Inst& i = fn_.at(v);
                        if (i.op != Op::spv || i.operands.size() != 2u) continue;
                        const bool is_and = i.a == spv::OpLogicalAnd;
                        if ((!is_and && i.a != spv::OpLogicalOr) || val == is_and) continue;
                        for (int k = 0; k < 2; ++k)
                        {
                            const auto other = known(c, i.operands[1 - k]);
                            if (other && *other == is_and && !known(c, i.operands[k]))
                            {
                                addFact(c, i.operands[k], !is_and);
                                changed = true;
                            }
                        }
                    }
                }
            }

            // The branch conditions every path to block `b` (and on along its edge to `succ`, if given) decided.
            void addFacts(Ctx& c, uint32_t b, uint32_t succ) const
            {
                const Dominators& dom = view_.dom;
                const Block& bb = fn_.blocks[b];
                if (succ != kNone && bb.succ[1] != kNone) addFact(c, bb.cond, bb.succ[0] == succ);
                for (uint32_t y = b; y != t_.header && dom.idom[y] != kNone && dom.idom[y] != y;)
                {
                    const uint32_t d = dom.idom[y];
                    if (in_[d] == 0u) break;
                    const Block& db = fn_.blocks[d];
                    if (db.succ[1] != kNone)
                    {
                        for (uint32_t k = 0; k < 2u; ++k)
                        {
                            const uint32_t s = db.succ[k];
                            const auto& sp = fn_.blocks[s].preds;
                            if (sp.size() == 1u && (s == y || dom.dominates(s, y))) addFact(c, db.cond, k == 0u);
                        }
                    }
                    y = d;
                }
                // Every lane in the walk took the branches into it: what decides them is fixed while it runs (EXEC
                // selects of a wave-decided region around the walk pick the new value for the lanes that trace).
                if (in_[b] != 0u)
                {
                    for (uint32_t y = t_.header; dom.idom[y] != kNone && dom.idom[y] != y; y = dom.idom[y])
                    {
                        const uint32_t d = dom.idom[y];
                        const Block& db = fn_.blocks[d];
                        if (db.succ[1] == kNone || db.succ[0] == db.succ[1]) continue;
                        for (uint32_t k = 0; k < 2u; ++k)
                        {
                            const uint32_t s = db.succ[k];
                            if (fn_.blocks[s].preds.size() == 1u && (s == y || dom.dominates(s, y))) addFact(c, db.cond, k == 0u);
                        }
                    }
                    if (exec_ != 0u) addFact(c, exec_, true);
                    // The iteration limit is never reached.
                    for (const auto& [v, val] : limit_tests_) addFact(c, v, val);
                }
                closeFacts(c);
            }

            uint32_t emit(Ctx& c, Op op, Type ty, std::vector<uint32_t> ops, uint32_t a = 0, uint32_t b = 0, uint32_t cc = 0)
            {
                return fn_.add(op, ty, c.block, std::move(ops), a, b, cc);
            }
            uint32_t spvOp(Ctx& c, uint32_t opcode, Type ty, std::vector<uint32_t> ops)
            {
                return emit(c, Op::spv, ty, std::move(ops), opcode);
            }
            uint32_t retype(Ctx& c, uint32_t v, Type ty)
            {
                if (v == 0u || fn_.at(v).type == ty) return v;
                return spvOp(c, spv::OpBitcast, ty, {v});
            }
            uint32_t getter(Ctx& c, RqGet g, Type ty)
            {
                return emit(c, Op::rq_get, ty, {fn_.constB1(true)}, slot_, static_cast<uint32_t>(g), c.committed ? 1u : 0u);
            }
            uint32_t committedHit(Ctx& c)
            {
                const uint32_t type = emit(c, Op::rq_get, kU32, {fn_.constB1(true)}, slot_, static_cast<uint32_t>(RqGet::type), 1u);
                return spvOp(c, spv::OpINotEqual, kB1, {type, fn_.constU32(0u)});
            }
            uint32_t instancePointer(Ctx& c)
            {
                if (c.memo.count(tlas_node_) != 0u) return c.memo.at(tlas_node_);
                // xdxr_shadow::instanceNodePointer: ((64 + 128 * i) >> 6 << 3) | 6 == 16 * i + 14.
                const uint32_t idx = getter(c, RqGet::instance_id, kU32);
                const uint32_t r = spvOp(c, spv::OpIAdd, kU32, {spvOp(c, spv::OpShiftLeftLogical, kU32, {idx, fn_.constU32(4u)}),
                                                                 fn_.constU32(xdxr_shadow::instanceNodePointer(0u))});
                c.memo.emplace(tlas_node_, r);
                return r;
            }
            uint32_t guestLoad(Ctx& c, uint32_t lo, uint32_t hi, uint32_t offset)
            {
                return emit(c, Op::guest_load, kU32, {fn_.constB1(true), lo, hi, offset, fn_.constB1(true)}, 1u);
            }
            uint32_t leafPointer(Ctx& c)
            {
                if (c.memo.count(blas_node_) != 0u) return c.memo.at(blas_node_);
                const uint32_t idx = getter(c, RqGet::instance_id, kU32);
                const uint32_t inst_off = spvOp(c, spv::OpIAdd, kU32, {spvOp(c, spv::OpShiftLeftLogical, kU32, {idx, fn_.constU32(7u)}),
                                                                        fn_.constU32(xdxr_shadow::kHeaderBytes + xdxr_shadow::kInstanceBlasPointer)});
                const uint32_t blas = guestLoad(c, tlas_lo_, tlas_hi_, inst_off);
                const uint32_t blas_lo = spvOp(c, spv::OpShiftLeftLogical, kU32, {blas, fn_.constU32(8u)});
                const uint32_t blas_hi = spvOp(c, spv::OpShiftRightLogical, kU32, {blas, fn_.constU32(24u)});
                const uint32_t geom = getter(c, RqGet::geometry_index, kU32);
                const uint32_t prefix = guestLoad(c, blas_lo, blas_hi, spvOp(c, spv::OpIAdd, kU32, {spvOp(c, spv::OpShiftLeftLogical, kU32, {geom, fn_.constU32(2u)}), fn_.constU32(xdxr_shadow::kHeaderBytes)}));
                const uint32_t prim = getter(c, RqGet::primitive_index, kU32);
                const uint32_t off = spvOp(c, spv::OpIAdd, kU32, {prefix, spvOp(c, spv::OpShiftLeftLogical, kU32, {prim, fn_.constU32(6u)})});
                const uint32_t r = spvOp(c, spv::OpShiftRightLogical, kU32, {off, fn_.constU32(3u)});
                c.memo.emplace(blas_node_, r);
                return r;
            }
            // The committed T while the query runs: TMax until something is committed.
            uint32_t currentT(Ctx& c)
            {
                Ctx cc{c.block, true};
                const uint32_t t = getter(cc, RqGet::t, kF32);
                return spvOp(c, spv::OpSelect, kF32, {committedHit(cc), t, retype(c, materialized_tmax_, kF32)});
            }

            // XDXR's hit kind: (den > 0 ? FRONT_FACE : BACK_FACE) ^ frontFacesCCW, which Vulkan's front face includes.
            bool isHitKind(const Ctx& c, uint32_t v) const
            {
                const Inst& x = fn_.at(v);
                if (x.op != Op::spv || x.a != spv::OpBitwiseXor) return false;
                for (int k = 0; k < 2; ++k)
                {
                    const Inst& s = fn_.at(uncast(x.operands[k]));
                    if (s.op != Op::spv || s.a != spv::OpSelect || fn_.constBits(s.operands[1]) != 254u ||
                        fn_.constBits(s.operands[2]) != 255u)
                        continue;
                    // The compiler may fold the hit's own acceptance into the test.
                    uint32_t test = s.operands[0];
                    if (const Inst& a = fn_.at(test); a.op == Op::spv && a.a == spv::OpLogicalAnd)
                    {
                        if (known(c, a.operands[0]) == true) test = a.operands[1];
                        else if (known(c, a.operands[1]) == true) test = a.operands[0];
                    }
                    const Inst& cmp = fn_.at(test);
                    uint32_t r = 0u;
                    if (cmp.op == Op::spv && cmp.a == spv::OpFOrdLessThan && fn_.constBits(cmp.operands[0]) == 0u) r = cmp.operands[1];
                    else if (cmp.op == Op::spv && cmp.a == spv::OpFOrdGreaterThan && fn_.constBits(cmp.operands[1]) == 0u) r = cmp.operands[0];
                    const Inst& rcp = fn_.at(uncast(r));
                    if (r != 0u && rcp.op == Op::spv && rcp.a == spv::OpFDiv && fn_.constBits(rcp.operands[0]) == 0x3f800000u &&
                        view_.copiedResults(rcp.operands[1]) == 2u)
                        return true;
                }
                return false;
            }

            // The value `v` of the loop at the point `c` describes, rebuilt in c.block; 0 when the structure does not
            // settle it.
            uint32_t clone(Ctx& c, uint32_t v, uint32_t depth = 0)
            {
                if (v == 0u || fn_.isConstant(v) || !inRegion(v)) return v;
                if (const auto it = c.memo.find(v); it != c.memo.end()) return it->second;
                if (depth > 400u || inR(v)) return 0u;
                const Type ty = fn_.at(v).type;
                uint32_t r = 0u;
                if (const auto f = ty == kB1 ? known(c, v) : std::nullopt)
                {
                    r = fn_.constB1(*f);
                }
                else if (const LiveOutKind h = view_.hitValue(v); h != LiveOutKind::unknown)
                {
                    const RqGet g = h == LiveOutKind::hit_t ? RqGet::t : (h == LiveOutKind::bary_u ? RqGet::bary_u : RqGet::bary_v);
                    r = retype(c, getter(c, g, kF32), ty);
                }
                else if (const uint32_t x = firstLaneCopy(v))
                {
                    r = clone(c, x, depth + 1u);
                }
                else if (const uint32_t p = pendingCopy(v))
                {
                    r = retype(c, p == blas_node_ ? leafPointer(c) : instancePointer(c), ty);
                }
                else if (isHitKind(c, v))
                {
                    r = spvOp(c, spv::OpSelect, kU32, {getter(c, RqGet::front_face, kB1), fn_.constU32(254u), fn_.constU32(255u)});
                    r = retype(c, r, ty);
                }
                else if (view_.isVariable(v))
                {
                    r = variable(c, v, depth);
                }
                else
                {
                    r = cloneInst(c, v, depth);
                }
                if (r != 0u) c.memo[v] = r;
                return r;
            }

            uint32_t variable(Ctx& c, uint32_t v, uint32_t depth)
            {
                const Type ty = fn_.at(v).type;
                if (v == blas_node_) return retype(c, leafPointer(c), ty);
                if (v == tlas_node_) return retype(c, instancePointer(c), ty);
                if (tFamily(v)) return c.committed || c.final_values ? 0u : retype(c, currentT(c), ty);
                if (c.block != init_)
                {
                    if (const uint32_t sv = stateValue(v)) return retype(c, sv, ty);
                }
                if (c.final_values) return finalValue(c, v, depth);
                // Inside the BLAS loop a variable it never changes holds what the instance visit set; one the walk
                // never changes holds its entry value.
                const uint32_t blk = fn_.at(v).block;
                if (blk == blas_header_)
                {
                    if (const uint32_t s = invariantSource(v, in_blas_)) return clone(c, s, depth + 1u);
                }
                if (const uint32_t s = invariantSource(v, in_)) return s;
                return 0u;
            }

            uint32_t cloneInst(Ctx& c, uint32_t v, uint32_t depth)
            {
                const Inst src = fn_.at(v); // copied: emitting grows insts
                if (src.op == Op::phi) return clonePhi(c, v, depth);
                switch (src.op)
                {
                case Op::spv:
                    if (src.a != spv::OpSelect && !isPureSpvOp(src.a)) return 0u;
                    if (src.a == spv::OpSelect)
                    {
                        if (const auto f = known(c, src.operands[0]))
                            return clone(c, src.operands[*f ? 1 : 2], depth + 1u);
                    }
                    break;
                case Op::glsl:
                case Op::mul_legacy:
                case Op::rdna_f32:
                case Op::guest_load:
                case Op::buf_load:
                case Op::typed_load:
                case Op::user_data:
                case Op::code_word:
                case Op::local_id:
                case Op::workgroup_id:
                    break;
                case Op::lane_id:
                case Op::ballot:
                case Op::any:
                case Op::mask_bit:
                case Op::reduce:
                    // Wave operations see other lanes, which run other candidates once the query drives them.
                    if (fn_.subgroup) return 0u;
                    break;
                default:
                    return 0u;
                }
                std::vector<uint32_t> ops;
                ops.reserve(src.operands.size());
                for (const uint32_t o : src.operands)
                {
                    const uint32_t r = clone(c, o, depth + 1u);
                    if (r == 0u && o != 0u) return 0u;
                    ops.push_back(r);
                }
                const uint32_t r = fn_.add(src.op, src.type, c.block, std::move(ops), src.a, src.b, src.c);
                fn_.at(r).d = src.d;
                fn_.at(r).lits = src.lits;
                return r;
            }

            // A join on the way: the operand of the one predecessor the decided branches allow, or a select on the
            // branch that tells the predecessors apart.
            uint32_t clonePhi(Ctx& c, uint32_t v, uint32_t depth)
            {
                const uint32_t b = fn_.at(v).block;
                std::vector<size_t> idx(fn_.blocks[b].preds.size());
                for (size_t k = 0; k < idx.size(); ++k) idx[k] = k;
                return phiArms(c, v, std::move(idx), depth, kNone);
            }

            uint32_t phiArms(Ctx& c, uint32_t v, std::vector<size_t> idx, uint32_t depth, uint32_t above)
            {
                const Inst src = fn_.at(v);
                const Block& bb = fn_.blocks[src.block];
                const Dominators& dom = view_.dom;
                bool same = true;
                for (const size_t k : idx) same = same && src.operands[k] == src.operands[idx[0]];
                if (same) return clone(c, src.operands[idx[0]], depth + 1u);
                uint32_t d = bb.preds[idx[0]];
                for (const size_t k : idx) d = dom.intersect(d, bb.preds[k]);
                if (d == above || d == kNone || in_[d] == 0u) return 0u;
                const Block& db = fn_.blocks[d];
                if (db.succ[1] == kNone) return 0u;
                std::array<std::vector<size_t>, 2> side;
                for (const size_t k : idx)
                {
                    const uint32_t p = bb.preds[k];
                    int found = -1;
                    for (int s = 0; s < 2; ++s)
                    {
                        const uint32_t sb = db.succ[s];
                        const bool direct = p == d && sb == src.block;
                        const bool via = sb != src.block && fn_.blocks[sb].preds.size() == 1u && dom.dominates(sb, p);
                        if (direct || via)
                        {
                            if (found >= 0) return 0u;
                            found = s;
                        }
                    }
                    if (found < 0) return 0u;
                    side[static_cast<size_t>(found)].push_back(k);
                }
                if (auto f = known(c, db.cond); f || (f = feasibleSide(c, d)))
                {
                    auto& taken = side[*f ? 0 : 1];
                    return taken.empty() ? 0u : phiArms(c, v, taken, depth + 1u, d);
                }
                if (side[0].empty()) return phiArms(c, v, side[1], depth + 1u, d);
                if (side[1].empty()) return phiArms(c, v, side[0], depth + 1u, d);
                const uint32_t x = phiArms(c, v, side[0], depth + 1u, d);
                const uint32_t y = x != 0u ? phiArms(c, v, side[1], depth + 1u, d) : 0u;
                const uint32_t cond = y != 0u ? clone(c, db.cond, depth + 1u) : 0u;
                if (cond == 0u) return 0u;
                return spvOp(c, spv::OpSelect, src.type, {cond, x, y});
            }

            // ---- Exports ----

            // What a walk variable that no commit changes holds once the walk is done: the value it is reset to
            // (an empty stack, no live lanes, the world ray), else its entry value.
            uint32_t finalValue(Ctx& c, uint32_t var, uint32_t depth)
            {
                std::vector<uint32_t> entry;
                std::vector<uint32_t> resets;
                std::vector<uint32_t> computed;
                const auto& hp = fn_.blocks[t_.header].preds;
                for (const auto& e : view_.entries(var))
                {
                    // A select arm the facts rule out (the iteration limit's) never sets it.
                    if ((e.key >> 63) != 0u && known(c, static_cast<uint32_t>(e.key >> 32) & 0x7FFFFFFFu) == (static_cast<uint32_t>(e.key) != 1u))
                        continue;
                    const auto blk = static_cast<uint32_t>(e.key >> 32);
                    const auto pred = static_cast<uint32_t>(e.key);
                    const bool header_entry = (e.key >> 63) == 0u && blk == t_.header && in_[pred] == 0u &&
                                              std::find(hp.begin(), hp.end(), pred) != hp.end();
                    std::vector<uint32_t>& to = header_entry ? entry : (invariantExpr(e.value) ? resets : computed);
                    if (std::find(to.begin(), to.end(), e.value) == to.end()) to.push_back(e.value);
                }
                for (const uint32_t r : entry) resets.erase(std::remove(resets.begin(), resets.end(), r), resets.end());
                if (resets.size() == 1u) return clone(c, resets[0], depth + 1u);
                if (resets.empty() && entry.size() == 1u) return entry[0];
                return 0u;
            }

            // With EXEC a walk variable (execVariable), a variable that the lane's inactive iterations keep holds what
            // its last active one set: settled where that is a constant (the iteration limit's status, which the
            // limit never reached decides). `latch` is its value at the end of an iteration.
            uint32_t lastActiveValue(uint32_t var, uint32_t latch)
            {
                if (exec_var_ == 0u) return 0u;
                Ctx idle{};
                addFacts(idle, t_.header, kNone);
                addFact(idle, exec_var_, false);
                closeFacts(idle);
                for (uint32_t x = latch, n = 0u; x != var; ++n)
                {
                    const Inst& i = fn_.at(x);
                    if (n > 64u) return 0u;
                    if (i.op == Op::phi && !view_.isVariable(x))
                    {
                        x = pickArm(idle, x);
                    }
                    else if (i.op == Op::spv && i.a == spv::OpSelect)
                    {
                        const auto k = known(idle, i.operands[0]);
                        if (!k) return 0u;
                        x = i.operands[*k ? 1 : 2];
                    }
                    else if (i.op == Op::spv && i.a == spv::OpBitcast)
                    {
                        x = i.operands[0];
                    }
                    else
                    {
                        return 0u;
                    }
                    if (x == 0u) return 0u;
                }
                Ctx act{after_};
                addFacts(act, t_.header, kNone);
                addFact(act, exec_var_, true);
                closeFacts(act);
                const uint32_t v = clone(act, latch);
                return v != 0u && fn_.isConstant(v) ? v : 0u;
            }

            // Built from constants and values from outside the loop alone.
            bool invariantExpr(uint32_t v, uint32_t depth = 0) const
            {
                if (v == 0u || fn_.isConstant(v) || !inRegion(v)) return true;
                const Inst& i = fn_.at(v);
                if (depth > 32u || i.op == Op::phi || (i.op == Op::spv && !isPureSpvOp(i.a) && i.a != spv::OpSelect)) return false;
                if (i.op != Op::spv && i.op != Op::glsl && i.op != Op::lane_id && i.op != Op::local_id && i.op != Op::user_data)
                    return false;
                for (const uint32_t o : i.operands)
                {
                    if (!invariantExpr(o, depth + 1u)) return false;
                }
                return true;
            }

            bool commitKey(uint64_t k) const { return std::binary_search(commits_.begin(), commits_.end(), k); }

            // The value export `v` (kind `kind`) holds after the walk, rebuilt in the after-block; 0 when unsettled.
            uint32_t rebuildExport(uint32_t v, LiveOutKind kind)
            {
                const Type ty = fn_.at(v).type;
                std::vector<uint32_t> at_commit;
                std::vector<uint32_t> initial;
                bool elsewhere = false;
                for (const uint32_t r : view_.roots(v))
                {
                    for (const auto& e : view_.entries(r))
                    {
                        if (commitKey(e.key) && !view_.isInitial(e.value))
                        {
                            if (std::find(at_commit.begin(), at_commit.end(), uncast(e.value)) == at_commit.end())
                                at_commit.push_back(uncast(e.value));
                        }
                        else if (view_.isInitial(e.value))
                        {
                            if (std::find(initial.begin(), initial.end(), e.value) == initial.end()) initial.push_back(e.value);
                        }
                        else
                        {
                            elsewhere = true;
                        }
                    }
                }
                if (!at_commit.empty())
                {
                    // A pending field XDXR_CommitHit copied: its value at the commit, from the committed hit; the
                    // initial value when nothing was committed (TMax for the T).
                    if (elsewhere) return fail("export changes at commits and elsewhere"), 0u;
                    if (initial.size() != 1u) return fail("committed export without one initial value"), 0u;
                    Ctx cc{after_, true};
                    commitFacts(cc);
                    uint32_t val = 0u;
                    for (const uint32_t x : at_commit)
                    {
                        const uint32_t r = clone(cc, x);
                        if (r == 0u || (val != 0u && val != r)) return fail("committed export not rebuilt"), 0u;
                        val = r;
                    }
                    Ctx out{after_};
                    return spvOp(out, spv::OpSelect, ty, {committedHit(out), retype(out, val, ty), retype(out, initial[0], ty)});
                }
                switch (kind)
                {
                case LiveOutKind::counter:
                    // CurrentNumIterations(): the console walk's step count.
                    return fail("iteration count read after the walk"), 0u;
                case LiveOutKind::stack:
                case LiveOutKind::lane_mask:
                case LiveOutKind::derived:
                    break;
                default:
                    return fail("export of a pending or unknown value"), 0u;
                }
                Ctx fc{after_, true};
                fc.final_values = true;
                // What held when the walk ended: the loop's exit branch.
                if (exit_edges_from_.size() == 1u) addFacts(fc, exit_edges_from_[0].first, exit_edges_from_[0].second);
                const auto roots = view_.roots(v);
                uint32_t val = 0u;
                const Block& hb = fn_.blocks[t_.header];
                for (const uint32_t r : roots)
                {
                    // The loop leaves from its latch: a value the header's variable takes next is that variable's
                    // final value.
                    uint32_t var = 0u;
                    for (const uint32_t p : hb.insts)
                    {
                        const Inst& pi = fn_.at(p);
                        if (pi.op == Op::nop) continue;
                        if (pi.op != Op::phi) break;
                        for (size_t k = 0; k < hb.preds.size(); ++k)
                        {
                            if (in_[hb.preds[k]] != 0u && pi.operands[k] == r) var = var == 0u || var == p ? p : kNone;
                        }
                    }
                    uint32_t x = var != 0u && var != kNone ? lastActiveValue(var, r) : 0u;
                    if (x == 0u) x = var != 0u && var != kNone ? finalValue(fc, var, 0u) : clone(fc, r);
                    if (x == 0u || (val != 0u && val != x))
                    {
                        val = 0u;
                        break;
                    }
                    val = x;
                }
                if (val == 0u) return fail("walk state export not rebuilt"), 0u;
                return retype(fc, val, ty);
            }

            // ---- Building ----

            bool build(std::vector<Unread>& unread)
            {
                const uint32_t h = t_.header;
                Ctx entry{};
                addFacts(entry, h, kNone);
                const std::vector<std::pair<uint32_t, bool>> entry_facts(entry.facts.begin(), entry.facts.end());
                // A lane with EXEC clear took the same branches into the walk.
                std::vector<std::pair<uint32_t, bool>> kept_facts;
                if (exec_ != 0u)
                {
                    const uint32_t e = std::exchange(exec_, 0u);
                    Ctx k{};
                    addFacts(k, h, kNone);
                    addFact(k, e, false);
                    closeFacts(k);
                    exec_ = e;
                    kept_facts.assign(k.facts.begin(), k.facts.end());
                }
                init_ = newBlock(fn_, prog_);
                proceed_ = newBlock(fn_, prog_);
                cand_ = newBlock(fn_, prog_);
                const bool region = !no_any_hit_ && !select_any_hit_; // any-hit code in blocks of its own
                if (region) join_ = newBlock(fn_, prog_);
                after_ = newBlock(fn_, prog_);
                in_.resize(fn_.blocks.size(), 0u);
                in_r_.resize(fn_.blocks.size(), 0u);

                // Inputs, in the init block.
                Ctx ic{init_};
                auto input = [&](uint32_t v, Type ty) {
                    if (!inRegion(v)) return retype(ic, v, ty);
                    if (const auto e = entryValue(fn_, view_.dom, t_, v)) return retype(ic, *e, ty);
                    return invariantExpr(v) ? retype(ic, clone(ic, v), ty) : 0u;
                };
                const bool ss = t_.shape == TraversalShape::short_stack;
                const uint32_t w0 = input(ss ? tlas_in_[0] : tlas_words_[0], kU32);
                const uint32_t w1 = input(ss ? tlas_in_[1] : tlas_words_[1], kU32);
                materialized_tmax_ = input(tmax_, kF32);
                const uint32_t tmin = input(tmin_, kF32);
                const uint32_t mask = input(mask_, kU32);
                std::array<uint32_t, 3> org{};
                std::array<uint32_t, 3> dir{};
                for (uint32_t k = 0; k < 3u; ++k)
                {
                    org[k] = input(origin_[k], kF32);
                    dir[k] = input(dir_[k], kF32);
                    if (org[k] == 0u || dir[k] == 0u) return fail("world ray not settled");
                }
                if (w0 == 0u || w1 == 0u || materialized_tmax_ == 0u || tmin == 0u || mask == 0u)
                    return fail("ray inputs not settled");
                if (ss)
                {
                    // ShortStack reads the TLAS header at its address.
                    tlas_lo_ = w0;
                    tlas_hi_ = w1;
                }
                else
                {
                    // T# word 0 holds VA bits 8-39, word 1 bits 40-47.
                    tlas_lo_ = spvOp(ic, spv::OpShiftLeftLogical, kU32, {w0, fn_.constU32(8u)});
                    tlas_hi_ = spvOp(ic, spv::OpBitwiseOr, kU32, {spvOp(ic, spv::OpShiftRightLogical, kU32, {w0, fn_.constU32(24u)}),
                                                                  spvOp(ic, spv::OpShiftLeftLogical, kU32, {spvOp(ic, spv::OpBitwiseAnd, kU32, {w1, fn_.constU32(0xFFu)}), fn_.constU32(8u)})});
                }
                // The console accepts [TMin, TMax): a closed Vulkan interval up to the float below TMax is the same
                // set of hit distances (TMax > TMin >= 0 here; an empty interval traces nothing).
                const uint32_t tmax_below = spvOp(ic, spv::OpBitcast, kF32,
                                                  {spvOp(ic, spv::OpISub, kU32, {retype(ic, materialized_tmax_, kU32), fn_.constU32(1u)})});
                const uint32_t tmin0 = emit(ic, Op::glsl, kF32, {tmin, fn_.constF32(0.0f)}, GLSLstd450FMax);
                uint32_t live = spvOp(ic, spv::OpFOrdLessThanEqual, kB1, {tmin0, tmax_below});
                // A wave-decided branch around the walk brings lanes with EXEC clear into it: they trace nothing, and
                // their ray registers were never written. Not initialized, their query has no candidate, so the
                // any-hit region and its effects run only for lanes with EXEC set.
                if (!exec_settled_) return fail("EXEC at the walk's entry not settled");
                if (exec_ != 0u) live = spvOp(ic, spv::OpLogicalAnd, kB1, {exec_, live});
                // Without any-hit code every hit commits: traced opaque, the ray's own opacity flags do not apply
                // beyond the leaf cull they may decide (opacity_cull_).
                const bool opaque = no_any_hit_ && !opacity_cull_;
                const uint32_t const_flags = opaque ? (ray_flags_const_ & 0x30u) | spv::RayFlagsOpaqueKHRMask : ray_flags_const_;
                uint32_t flags = fn_.constU32(spv::RayFlagsSkipAABBsKHRMask | const_flags |
                                              (first_hit_ ? spv::RayFlagsTerminateOnFirstHitKHRMask : 0u));
                if (ray_flags_ != 0u)
                {
                    // D3D12 and Vulkan share these ray flag bits: force (non-)opaque, cull back / front facing, and
                    // cull (non-)opaque where the leaf test was shown to apply them.
                    const uint32_t mask = (opaque ? 0x30u : cull_by_opacity_ || opacity_cull_ ? 0xF3u : 0x33u) |
                                          (first_hit_by_flags_ ? spv::RayFlagsTerminateOnFirstHitKHRMask : 0u);
                    const uint32_t f = spvOp(ic, spv::OpBitwiseAnd, kU32, {ray_flags_, fn_.constU32(mask)});
                    flags = spvOp(ic, spv::OpBitwiseOr, kU32, {f, flags});
                }
                // Combinations Vulkan leaves undefined have a result in XDXR's leaf test; a ray it culls entirely
                // traces nothing.
                const QueryRayFlags qf = queryRayFlags(fn_, init_, flags);
                flags = qf.flags;
                if (fn_.constBits(qf.culled) != 0u)
                    live = spvOp(ic, spv::OpLogicalAnd, kB1, {live, spvOp(ic, spv::OpLogicalNot, kB1, {qf.culled})});
                // The forced opacity culls every candidate or none, and the hits it keeps all commit.
                if (no_any_hit_ && opacity_cull_)
                {
                    flags = spvOp(ic, spv::OpBitwiseOr, kU32,
                                  {spvOp(ic, spv::OpBitwiseAnd, kU32, {flags, fn_.constU32(~0xC3u)}), fn_.constU32(spv::RayFlagsOpaqueKHRMask)});
                }
                emit(ic, Op::rq_init, kVoid,
                     {live, tlas_lo_, tlas_hi_, flags, mask, org[0], org[1], org[2], tmin0, dir[0], dir[1], dir[2], tmax_below}, slot_);

                // The any-hit code's free values, for the candidate.
                Ctx cc{cand_};
                if (region) addFacts(cc, e_, kNone);
                if (select_any_hit_)
                {
                    addFacts(cc, commit_block_, kNone);
                    addFact(cc, opaque_cmp_, opaque_cmp_non_opaque_);
                    closeFacts(cc);
                }
                std::unordered_map<uint32_t, uint32_t> free;
                if (region) findAnyHitState();
                for (AnyHitState& s : ah_state_)
                {
                    // Entering the Proceed loop it holds the header phi's entry value; the join brings the rest.
                    s.value = fn_.add(Op::phi, fn_.at(s.var).type, proceed_, {s.var, 0u});
                    order_dependent_ = kOrderAnyHitState;
                }
                std::vector<uint32_t> needed;
                if (region && !neededInR(needed)) return false;
                // Join operands no feasible path passes on to a use: nothing reads them.
                for (const auto& [phi, k] : dead_operands_)
                {
                    const uint32_t u = fn_.add(Op::undef, fn_.at(phi).type, kNone);
                    fn_.at(phi).operands[k] = u;
                }
                for (const uint32_t v : needed)
                {
                    for (uint32_t o : fn_.at(v).operands)
                    {
                        o = resolve(o);
                        if (!inRegion(o) || inR(o) || free.count(o) != 0u) continue;
                        const uint32_t r = clone(cc, o);
                        if (r == 0u) return fail("any-hit input not rebuilt");
                        free.emplace(o, r);
                    }
                }
                for (const uint32_t b : r_)
                {
                    const uint32_t cnd = resolve(fn_.blocks[b].cond);
                    if (cnd != 0u && inRegion(cnd) && !inR(cnd) && free.count(cnd) == 0u)
                    {
                        const uint32_t r = clone(cc, cnd);
                        if (r == 0u) return fail("any-hit branch not rebuilt");
                        free.emplace(cnd, r);
                    }
                }

                if (exec_from_mask_ && !effectsUnderExec()) return fail("any-hit effect of lanes outside the walk's lane mask");

                // Exports, in the after block.
                std::unordered_map<uint32_t, uint32_t> repl;
                for (const LiveOut& lo : live_outs_)
                {
                    uint32_t r = 0u;
                    if (const uint32_t sv = stateValue(lo.value))
                    {
                        Ctx out{after_};
                        r = retype(out, sv, fn_.at(lo.value).type);
                    }
                    else if (lo.kind != LiveOutKind::dead)
                    {
                        const std::string before = why_ != nullptr ? *why_ : std::string{};
                        last_fail_ = "export not rebuilt";
                        r = rebuildExport(lo.value, lo.kind);
                        if (r == 0u && why_ != nullptr) *why_ = before;
                    }
                    if (r == 0u)
                    {
                        r = fn_.add(Op::undef, fn_.at(lo.value).type, kNone);
                        std::vector<std::pair<uint32_t, bool>> when;
                        const bool limited = limitedCount(lo, when);
                        unread.push_back({r, lo.kind == LiveOutKind::dead ? "export only other traversals read" : last_fail_, entry_facts,
                                          limited ? limit_ : 0u, limit_offset_, std::move(when)});
                    }
                    if (exec_ != 0u)
                    {
                        // A lane with EXEC clear keeps its registers: the loop's own value for it.
                        const Type ty = fn_.at(lo.value).type;
                        uint32_t kept = 0u;
                        if (const uint32_t e = keptValue(lo.value))
                        {
                            Ctx out{after_};
                            kept = retype(out, e, ty);
                        }
                        else
                        {
                            kept = fn_.add(Op::undef, ty, kNone);
                            unread.push_back({kept, "export of lanes with EXEC clear not settled", kept_facts});
                        }
                        r = fn_.add(Op::spv, ty, after_, {exec_, r, kept}, spv::OpSelect);
                    }
                    repl.emplace(lo.value, r);
                }

                // Exit phis: their operands from the loop become one from the after block.
                Block& xb = fn_.blocks[exit_];
                std::vector<std::pair<uint32_t, uint32_t>> exit_phis;
                std::vector<uint32_t> own_exit_phis;
                for (const uint32_t p : xb.insts)
                {
                    const Inst& pi = fn_.at(p);
                    if (pi.op == Op::nop) continue;
                    if (pi.op != Op::phi) break;
                    uint32_t from_loop = 0u;
                    for (size_t i = 0; i < xb.preds.size(); ++i)
                    {
                        if (in_[xb.preds[i]] == 0u) continue;
                        if (from_loop != 0u && from_loop != pi.operands[i]) from_loop = kNone;
                        else if (from_loop == 0u) from_loop = pi.operands[i];
                    }
                    uint32_t val = from_loop == kNone ? p : from_loop;
                    if (inRegion(val) || val == p)
                    {
                        const auto it = repl.find(val);
                        if (it == repl.end()) return fail("exit value not among the exports");
                        if (val == p) own_exit_phis.push_back(p);
                        val = it->second;
                    }
                    exit_phis.emplace_back(p, val);
                }
                // An exit phi that is itself the export stays: what follows reads it, and the after block brings
                // its operand.
                for (const uint32_t p : own_exit_phis) repl.erase(p);

                // Commit and end of the walk per any-hit exit, at the join.
                const auto first_new = static_cast<uint32_t>(fn_.insts.size()); // the commit negations stay
                std::vector<uint32_t> commit_ops;
                std::vector<uint32_t> end_ops;
                bool may_end = false;
                for (const ExitEdge& ee : exit_edges_)
                {
                    uint32_t c = ee.commit;
                    if (ee.negate) c = fn_.add(Op::spv, kB1, ee.block, {c}, spv::OpLogicalNot);
                    commit_ops.push_back(c);
                    end_ops.push_back(ee.loop_cond);
                    may_end = may_end || fn_.constBits(ee.loop_cond) != 3u;
                }
                // The any-hit state each exit passes on to the next candidate.
                std::vector<std::vector<uint32_t>> state_ops(ah_state_.size());
                // Folded into selects: the commit and the next state, for the candidate.
                uint32_t select_commit = 0u;
                if (select_any_hit_)
                {
                    select_commit = clone(cc, commit_cond_);
                    if (select_commit == 0u) return fail("any-hit commit not rebuilt");
                    for (size_t k = 0; k < ah_state_.size(); ++k)
                    {
                        const uint32_t x = clone(cc, ah_state_[k].join);
                        if (x == 0u) return fail("any-hit state not rebuilt");
                        state_ops[k].push_back(x);
                    }
                }
                for (size_t k = 0; k < ah_state_.size() && region; ++k)
                {
                    const AnyHitState& s = ah_state_[k];
                    const auto& jp = fn_.blocks[j_].preds;
                    for (const ExitEdge& ee : exit_edges_)
                    {
                        const auto at = static_cast<size_t>(std::find(jp.begin(), jp.end(), ee.block) - jp.begin());
                        uint32_t x = resolve(fn_.at(s.join).operands[at]);
                        if (copiesOnly(x, s.var, 0u)) x = s.value;
                        else if (const auto it = free.find(x); it != free.end()) x = it->second;
                        else if (inRegion(x) && !inR(x) && (x = clone(cc, x)) == 0u) return fail("any-hit state not rebuilt");
                        state_ops[k].push_back(x);
                    }
                }

                // ---- From here on the function changes ----
                // Detach the region; the header keeps its entry phis.
                for (const uint32_t b : region_)
                {
                    const std::array<uint32_t, 2> succ = fn_.blocks[b].succ;
                    for (const uint32_t s : succ)
                    {
                        if (s != kNone && in_[s] == 0u) fn_.removeEdge(b, s);
                    }
                }
                Block& hb = fn_.blocks[h];
                {
                    std::vector<uint32_t> outside;
                    for (const uint32_t p : hb.preds)
                    {
                        if (in_[p] == 0u) outside.push_back(p);
                    }
                    for (const uint32_t v : hb.insts)
                    {
                        Inst& pi = fn_.at(v);
                        if (pi.op == Op::nop) continue;
                        if (pi.op != Op::phi) break;
                        std::vector<uint32_t> ops;
                        for (size_t i = 0; i < hb.preds.size(); ++i)
                        {
                            if (in_[hb.preds[i]] == 0u) ops.push_back(pi.operands[i]);
                        }
                        pi.operands = std::move(ops);
                    }
                    hb.preds = std::move(outside);
                }
                std::vector<uint32_t> keep;
                for (const uint32_t v : hb.insts)
                {
                    if (fn_.at(v).op == Op::phi) keep.push_back(v);
                }
                std::vector<uint8_t> needed_set(fn_.insts.size(), 0u);
                for (const uint32_t v : needed) needed_set[v] = 1u;
                for (const uint32_t b : region_)
                {
                    Block& blk = fn_.blocks[b];
                    const bool any_hit = in_r_[b] != 0u;
                    for (const uint32_t v : blk.insts)
                    {
                        if (b == h && fn_.at(v).op == Op::phi) continue;
                        if (any_hit && (needed_set[v] != 0u || v >= first_new)) continue;
                        Inst& d = fn_.at(v);
                        d.op = Op::nop;
                        d.operands.clear();
                        d.block = kNone;
                    }
                    if (any_hit)
                    {
                        std::erase_if(blk.insts, [&](uint32_t v) { return fn_.at(v).op == Op::nop; });
                        continue;
                    }
                    if (b != h)
                    {
                        blk.insts.clear();
                        blk.preds.clear();
                        blk.succ = {kNone, kNone};
                        blk.cond = 0u;
                        blk.reachable = false;
                    }
                }
                hb.insts = std::move(keep);
                setJump(fn_, h, init_);
                setJump(fn_, init_, proceed_);
                // Under rq_init's guard: a candidate implies the query was initialized (the liveness proof's facts).
                const uint32_t more = fn_.add(Op::rq_proceed, kB1, proceed_, {live}, slot_);
                fn_.blocks[proceed_].succ = {cand_, after_};
                fn_.blocks[proceed_].cond = more;
                fn_.addEdge(proceed_, cand_);
                fn_.addEdge(proceed_, after_);
                if (select_any_hit_)
                {
                    fn_.add(Op::rq_confirm, kVoid, cand_, {select_commit}, slot_);
                    for (size_t k = 0; k < ah_state_.size(); ++k) fn_.at(ah_state_[k].value).operands[1] = state_ops[k][0];
                    setJump(fn_, cand_, proceed_);
                }
                else if (no_any_hit_)
                {
                    setJump(fn_, cand_, proceed_);
                }
                else
                {
                    setJump(fn_, cand_, e_);
                    fn_.blocks[e_].preds = {cand_};
                }
                // The any-hit region reads the rebuilt values.
                for (const uint32_t b : r_)
                {
                    Block& blk = fn_.blocks[b];
                    for (const uint32_t v : blk.insts)
                    {
                        for (uint32_t& o : fn_.at(v).operands)
                        {
                            o = resolve(o);
                            if (const auto it = free.find(o); it != free.end()) o = it->second;
                        }
                    }
                    blk.cond = resolve(blk.cond);
                    if (const auto it = free.find(blk.cond); it != free.end()) blk.cond = it->second;
                    for (uint32_t& s : blk.succ)
                    {
                        if (s == j_) s = join_;
                    }
                }
                for (const ExitEdge& ee : exit_edges_) fn_.addEdge(ee.block, join_);
                if (region)
                {
                    const uint32_t commit = fn_.add(Op::phi, kB1, join_, std::move(commit_ops));
                    fn_.add(Op::rq_confirm, kVoid, join_, {commit}, slot_);
                    for (size_t k = 0; k < ah_state_.size(); ++k)
                    {
                        fn_.at(ah_state_[k].value).operands[1] =
                            fn_.add(Op::phi, fn_.at(ah_state_[k].var).type, join_, std::move(state_ops[k]));
                    }
                    if (may_end)
                    {
                        const uint32_t cond = fn_.add(Op::phi, kU32, join_, std::move(end_ops));
                        const uint32_t brk = fn_.add(Op::spv, kB1, join_, {cond, fn_.constU32(0u)}, spv::OpIEqual);
                        fn_.add(Op::rq_terminate, kVoid, join_, {brk}, slot_);
                    }
                    // Phis first in the block.
                    auto& ji = fn_.blocks[join_].insts;
                    std::stable_partition(ji.begin(), ji.end(), [&](uint32_t v) { return fn_.at(v).op == Op::phi; });
                }
                if (region) setJump(fn_, join_, proceed_);
                // The region's edges into the exit (and their phi operands) are gone; the after block brings the
                // rebuilt values.
                setJump(fn_, after_, exit_);
                for (auto& [phi, val] : exit_phis) fn_.at(phi).operands.push_back(val);
                // Every other read of the loop's values after it.
                for (uint32_t b = 0; b < fn_.blocks.size(); ++b)
                {
                    if (b < in_.size() && in_[b] != 0u && in_r_[b] == 0u) continue;
                    Block& blk = fn_.blocks[b];
                    if (in_r_[b] != 0u || b == init_ || b == cand_ || b == proceed_ || b == join_ || b == after_) continue;
                    for (const uint32_t v : blk.insts)
                    {
                        if (b == exit_ && fn_.at(v).op == Op::phi) continue;
                        for (uint32_t& o : fn_.at(v).operands)
                        {
                            if (const auto it = repl.find(o); it != repl.end()) o = it->second;
                        }
                    }
                    if (const auto it = repl.find(blk.cond); it != repl.end()) blk.cond = it->second;
                }

                for (const uint32_t b : region_)
                {
                    if (in_r_[b] == 0u) syncProgBlock(fn_, prog_, b);
                }
                for (const ExitEdge& ee : exit_edges_) syncProgBlock(fn_, prog_, ee.block);
                for (const uint32_t b : {init_, proceed_, cand_, join_, after_})
                {
                    if (b != kNone) syncProgBlock(fn_, prog_, b);
                }
                return true;
            }

            // The any-hit region's instructions that matter once it runs for query candidates: effects, its
            // branches, and what decides the commit and the end of the walk (others fed the walk's registers).
            bool neededInR(std::vector<uint32_t>& out)
            {
                std::vector<uint8_t> mark(fn_.insts.size(), 0u);
                std::vector<uint32_t> work;
                for (const uint32_t b : r_)
                {
                    for (const uint32_t v : fn_.blocks[b].insts)
                    {
                        if (const uint32_t x = firstLaneCopy(v)) alias_.emplace(v, x);
                    }
                }
                auto need = [&](uint32_t v) {
                    v = resolve(v);
                    if (v != 0u && inR(v) && mark[v] == 0u)
                    {
                        mark[v] = 1u;
                        work.push_back(v);
                    }
                };
                for (const uint32_t b : r_)
                {
                    for (const uint32_t v : fn_.blocks[b].insts)
                    {
                        if (hasSideEffects(fn_.at(v))) need(v);
                    }
                    need(fn_.blocks[b].cond);
                }
                for (const ExitEdge& ee : exit_edges_)
                {
                    need(ee.commit);
                    need(ee.loop_cond);
                }
                for (const AnyHitState& s : ah_state_)
                {
                    for (const uint32_t o : fn_.at(s.join).operands) need(o);
                }
                while (!work.empty())
                {
                    const uint32_t v = work.back();
                    work.pop_back();
                    const Inst& vi = fn_.at(v);
                    // A ballot of a predicate no lane holds is 0 whichever lanes run the region together; any other
                    // wave operation reads them.
                    if (fn_.subgroup && isWaveOp(vi.op) && !(vi.op == Op::ballot && known(Ctx{}, vi.operands[0]) == false))
                        return fail(vi.op == Op::ballot ? "any-hit code reads which lanes run it" : "wave operation in the any-hit code");
                    for (size_t k = 0; k < vi.operands.size(); ++k)
                    {
                        if (vi.op == Op::phi && !operandLive(v, k)) dead_operands_.emplace_back(v, k);
                        else need(vi.operands[k]);
                    }
                }
                for (const uint32_t b : r_)
                {
                    for (const uint32_t v : fn_.blocks[b].insts)
                    {
                        if (mark[v] != 0u) out.push_back(v);
                    }
                }
                return true;
            }

            // Whether any-hit join `phi` can pass its operand k on to a use: followed through joins, select arms and
            // bitcasts with the branch facts of the edges on the way, a path ends where those facts contradict an
            // edge, where a select keeps its other arm, or at a value only the walk reads (outside the region).
            bool operandLive(uint32_t phi, size_t k)
            {
                struct Step
                {
                    uint32_t value;
                    Ctx c;
                };
                auto edge = [&](Ctx& c, uint32_t from, uint32_t to) {
                    const Block& fb = fn_.blocks[from];
                    if (fb.succ[1] == kNone || fb.succ[0] == fb.succ[1]) return true;
                    const bool val = fb.succ[0] == to;
                    if (const auto f = known(c, fb.cond)) return *f == val;
                    addFact(c, fb.cond, val);
                    closeFacts(c);
                    return true;
                };
                std::vector<Step> work;
                {
                    Step s{phi, Ctx{}};
                    if (!edge(s.c, fn_.blocks[fn_.at(phi).block].preds[k], fn_.at(phi).block)) return false;
                    work.push_back(std::move(s));
                }
                for (uint32_t steps = 0; !work.empty(); ++steps)
                {
                    if (steps > 256u) return true;
                    Step s = std::move(work.back());
                    work.pop_back();
                    for (const uint32_t u : users(s.value))
                    {
                        // The next candidate's any-hit state.
                        if (std::any_of(ah_state_.begin(), ah_state_.end(), [&](const AnyHitState& st) { return st.join == u; }))
                            return true;
                        if (!inR(u)) continue;
                        const Inst& ui = fn_.at(u);
                        if (ui.op == Op::phi)
                        {
                            const auto& preds = fn_.blocks[ui.block].preds;
                            for (size_t i = 0; i < ui.operands.size(); ++i)
                            {
                                if (ui.operands[i] != s.value) continue;
                                Step n{u, s.c};
                                if (edge(n.c, preds[i], ui.block)) work.push_back(std::move(n));
                            }
                        }
                        else if (ui.op == Op::spv && ui.a == spv::OpSelect && ui.operands[0] != s.value)
                        {
                            const auto f = known(s.c, ui.operands[0]);
                            if (!f || ui.operands[*f ? 1 : 2] == s.value) work.push_back(Step{u, s.c});
                        }
                        else if (ui.op == Op::spv && ui.a == spv::OpBitcast)
                        {
                            work.push_back(Step{u, s.c});
                        }
                        else
                        {
                            return true;
                        }
                    }
                }
                return false;
            }

            // State the any-hit code keeps across candidates (members of the InlineAHS lambda): a walk variable that
            // only the any-hit region changes. Its join phi takes the variable on the edges from outside the region
            // and what the region computed on the others, and the variable's next value copies only the two. The
            // lift carries it through the Proceed loop as HLSL's RayQuery would. The query presents candidates in
            // its own order (one beyond the closest hit can reach the region in one walk and not the other), so the
            // state, and what the walk's result reads of it, is the query's and not the console's: the lift is
            // order-dependent (CS_GatherAlphaVBuffer's min-T tracker).
            void findAnyHitState()
            {
                const Block& hb = fn_.blocks[t_.header];
                const Block& jb = fn_.blocks[j_];
                for (const uint32_t p : hb.insts)
                {
                    const Inst& pi = fn_.at(p);
                    if (pi.op == Op::nop) continue;
                    if (pi.op != Op::phi) break;
                    if (tFamily(p) || p == node_var_ || p == blas_node_ || p == tlas_node_) continue;
                    for (const uint32_t q : jb.insts)
                    {
                        const Inst& qi = fn_.at(q);
                        if (qi.op == Op::nop) continue;
                        if (qi.op != Op::phi) break;
                        bool outside_copies = true;
                        size_t from_r = 0u;
                        for (size_t i = 0; i < jb.preds.size(); ++i)
                        {
                            if (in_r_[jb.preds[i]] != 0u) ++from_r;
                            else outside_copies = outside_copies && copiesOnly(qi.operands[i], p, 0u);
                        }
                        if (!outside_copies || from_r != exit_edges_.size() || from_r == 0u) continue;
                        bool own = true;
                        for (size_t i = 0; i < hb.preds.size(); ++i)
                        {
                            if (in_[hb.preds[i]] != 0u) own = own && copiesOnly(pi.operands[i], p, q);
                        }
                        if (!own) continue;
                        ah_state_.push_back({p, q, 0u});
                        break;
                    }
                }
            }

            // The lifted value of the any-hit state that `v` copies at a point of the walk; 0 if none.
            uint32_t stateValue(uint32_t v) const
            {
                for (const AnyHitState& s : ah_state_)
                {
                    if (s.value != 0u && copiesOnly(v, s.var, s.join)) return s.value;
                }
                return 0u;
            }

            // EXEC at the walk's entry: the entry value of the intersect sites' predicate, or for HT sites run with EXEC
            // always set the walk's lane set (laneMaskSeed); 0 when always set. False when it does not settle.
            bool findEntryExec()
            {
                exec_ = 0u;
                bool always = false;
                for (const uint32_t s : t_.sites)
                {
                    const uint32_t pred = fn_.at(s).operands[0];
                    if (const auto k = fn_.constBits(pred); k && *k != 0u)
                    {
                        always = true;
                        continue;
                    }
                    // A nested loop's EXEC (the HT BLAS loop) starts from the outer walk's.
                    const auto e = entryValue(fn_, view_.dom, t_, pred);
                    if (e && fn_.isConstant(*e) && fn_.constBits(*e).value_or(0u) != 0u)
                    {
                        always = true;
                        continue;
                    }
                    if (!e || fn_.isConstant(*e) || (exec_ != 0u && exec_ != *e))
                    {
                        exec_ = 0u;
                        return false;
                    }
                    exec_ = *e;
                }
                if (always && exec_ != 0u)
                {
                    exec_ = 0u;
                    return false;
                }
                if (always && t_.shape != TraversalShape::short_stack) exec_ = laneMaskSeed();
                exec_from_mask_ = always && exec_ != 0u;
                if (always && exec_ == 0u) exec_ = execVariable();
                return true;
            }

            // EXEC as a header variable E of the walk: entering as P, ANDed each iteration with the lanes that walk
            // on, and holding at every intersect site. A lane with P clear never runs an iteration: P is EXEC at the
            // walk's entry. 0 when there is none, or P is constant (E is kept for P true).
            uint32_t execVariable()
            {
                const Block& hb = fn_.blocks[t_.header];
                uint32_t found = 0u;
                for (const uint32_t p : hb.insts)
                {
                    const Inst& pi = fn_.at(p);
                    if (pi.op == Op::nop) continue;
                    if (pi.op != Op::phi) break;
                    if (pi.type != kB1 || !view_.isVariable(p)) continue;
                    uint32_t entry = 0u;
                    bool narrows = true;
                    for (const auto& e : view_.entries(p))
                    {
                        if (view_.isInitial(e.value))
                        {
                            narrows = narrows && (entry == 0u || entry == e.value);
                            entry = e.value;
                            continue;
                        }
                        const Inst& a = fn_.at(e.value);
                        narrows = narrows && a.op == Op::spv && a.a == spv::OpLogicalAnd &&
                                  (copiesOnly(a.operands[0], p, 0u) || copiesOnly(a.operands[1], p, 0u));
                    }
                    if (!narrows || entry == 0u || fn_.constBits(entry) == 0u) continue;
                    bool at_sites = true;
                    for (const uint32_t s : t_.sites)
                    {
                        Ctx c{};
                        addFacts(c, fn_.at(s).block, kNone);
                        at_sites = at_sites && known(c, p) == true;
                    }
                    if (!at_sites) continue;
                    if (found != 0u)
                    {
                        exec_var_ = 0u;
                        return 0u;
                    }
                    found = p;
                    exec_var_ = p;
                }
                const uint32_t entry = found != 0u ? entryValue(fn_, view_.dom, t_, found).value_or(0u) : 0u;
                return fn_.isConstant(entry) ? 0u : entry;
            }

            // HT intersects with EXEC set for the whole wave; the lanes that take part are the walk's lane mask, a
            // header variable entering as an AND of ballots. A wave-decided branch on any(P) around the walk brings
            // lanes with P clear into it, outside the ballot of P that seeds the mask: P is the walk's lane set. 0
            // when no ballot of the mask has such a branch (the dispatch's lanes, the whole wave).
            uint32_t laneMaskSeed() const
            {
                Ctx c{};
                addFacts(c, t_.header, kNone);
                uint32_t seed = 0u;
                for (const uint32_t v : fn_.blocks[t_.header].insts)
                {
                    const Inst& i = fn_.at(v);
                    if (i.op == Op::nop) continue;
                    if (i.op != Op::phi) break;
                    const auto e = entryValue(fn_, view_.dom, t_, v);
                    if (!e) continue;
                    std::vector<uint32_t> work{*e};
                    for (size_t n = 0; !work.empty() && n < 64u; ++n)
                    {
                        const uint32_t x = work.back();
                        work.pop_back();
                        const Inst& xi = fn_.at(x);
                        if (xi.op == Op::ballot)
                        {
                            const uint32_t p = xi.operands[0];
                            if (fn_.isConstant(p) || seed == p) continue;
                            for (const uint32_t u : fn_.blocks[fn_.at(p).block].insts)
                            {
                                const Inst& ui = fn_.at(u);
                                if (ui.op != Op::any || ui.operands[0] != p || known(c, u) != true) continue;
                                // Two such ballots: the lane set is their AND, not one predicate.
                                if (seed != 0u && seed != p) return 0u;
                                seed = p;
                            }
                        }
                        else if (xi.op == Op::spv && xi.a == spv::OpBitwiseAnd)
                        {
                            work.insert(work.end(), xi.operands.begin(), xi.operands.end());
                        }
                        else if (xi.op == Op::spv && xi.a == spv::OpSelect && fn_.constBits(xi.operands[2]) == 0u)
                        {
                            work.push_back(xi.operands[1]);
                        }
                    }
                }
                return seed;
            }

            // Whether every effect of the any-hit region is predicated off for a lane with EXEC clear: on the console
            // it never ran there.
            bool effectsUnderExec() const
            {
                Ctx c{};
                addFact(c, exec_, false);
                closeFacts(c);
                for (const uint32_t b : r_)
                {
                    for (const uint32_t v : fn_.blocks[b].insts)
                    {
                        const Inst& i = fn_.at(v);
                        if (hasSideEffects(i) && (i.operands.empty() || known(c, i.operands[0]) != false)) return false;
                    }
                }
                return true;
            }

            // The value `v` of the loop has for a lane that entered with EXEC clear: its one source before the loop
            // through the loop's phis, copies and the select arms EXEC clear picks; 0 when not settled.
            uint32_t keptValue(uint32_t v) const
            {
                Ctx c{};
                addFact(c, exec_, false);
                addFact(c, exec_var_, false);
                closeFacts(c);
                uint32_t found = 0u;
                std::vector<uint32_t> work{v};
                std::vector<uint32_t> seen;
                // An exit phi that is the export: its operands from the walk.
                if (const Inst& p = fn_.at(v); p.op == Op::phi && p.block == exit_ && !inRegion(v))
                {
                    work.clear();
                    const auto& preds = fn_.blocks[exit_].preds;
                    for (size_t k = 0; k < preds.size(); ++k)
                    {
                        if (in_[preds[k]] != 0u) work.push_back(p.operands[k]);
                    }
                }
                while (!work.empty())
                {
                    const uint32_t x = work.back();
                    work.pop_back();
                    if (x == 0u || std::find(seen.begin(), seen.end(), x) != seen.end()) continue;
                    if (seen.size() > 4096u) return 0u;
                    seen.push_back(x);
                    if (!inRegion(x))
                    {
                        const uint32_t b = fn_.at(x).block;
                        if ((found != 0u && found != x) || (b != kNone && !view_.dom.dominates(b, t_.header))) return 0u;
                        found = x;
                        continue;
                    }
                    const Inst& i = fn_.at(x);
                    if (i.op == Op::phi)
                    {
                        // Within an iteration, the arm the lane's branches take.
                        if (const uint32_t o = view_.isVariable(x) ? 0u : pickArm(c, x)) work.push_back(o);
                        else work.insert(work.end(), i.operands.begin(), i.operands.end());
                    }
                    else if (i.op == Op::spv && i.a == spv::OpSelect)
                    {
                        const auto k = known(c, i.operands[0]);
                        if (!k) return 0u;
                        work.push_back(i.operands[*k ? 1 : 2]);
                    }
                    else if (i.op == Op::spv && i.a == spv::OpBitcast)
                    {
                        work.push_back(i.operands[0]);
                    }
                    else
                    {
                        return 0u;
                    }
                }
                return found;
            }

            // Whether a value computed from `p` in the loop (by any operation, through the loop's phis) is used past
            // the loop's blocks or decides a branch out of them.
            bool stateReadAfter(uint32_t p) const
            {
                auto inLoopBlock = [&](uint32_t b) { return std::binary_search(t_.blocks.begin(), t_.blocks.end(), b); };
                std::vector<std::vector<uint32_t>> users(fn_.insts.size());
                std::vector<uint8_t> leaves(fn_.insts.size(), 0u); // conditions of the loop's exiting branches
                for (uint32_t b = 0; b < fn_.blocks.size(); ++b)
                {
                    const Block& blk = fn_.blocks[b];
                    if (!blk.reachable) continue;
                    for (const uint32_t x : blk.insts)
                    {
                        for (const uint32_t o : fn_.at(x).operands)
                        {
                            if (o != 0u && o < users.size()) users[o].push_back(x);
                        }
                    }
                    if (blk.cond == 0u || blk.cond >= leaves.size() || !inLoopBlock(b)) continue;
                    for (const uint32_t s : blk.succ)
                    {
                        if (s != kNone && !inLoopBlock(s)) leaves[blk.cond] = 1u;
                    }
                }
                std::vector<uint8_t> seen(fn_.insts.size(), 0u);
                std::vector<uint32_t> work{p};
                seen[p] = 1u;
                while (!work.empty())
                {
                    const uint32_t x = work.back();
                    work.pop_back();
                    if (leaves[x] != 0u) return true;
                    for (const uint32_t u : users[x])
                    {
                        if (!view_.inLoop(u)) return true;
                        if (seen[u] == 0u)
                        {
                            seen[u] = 1u;
                            work.push_back(u);
                        }
                    }
                }
                return false;
            }

            // Whether export `lo` is the count the iteration limit tests: steps of 1 in the loop from 0 (copies,
            // other steps of the same walk, the constant 0 of a path that takes none). The limit never reached,
            // it stays within the loop's own bound, a step past the last test included. Where a lane's count
            // starts from 0 only under a condition (select(c, 0, register) before the walk), `when` gets it.
            bool limitedCount(const LiveOut& lo, std::vector<std::pair<uint32_t, bool>>& when) const
            {
                if (lo.kind != LiveOutKind::counter || limit_ == 0u) return false;
                std::vector<uint32_t> work{lo.value};
                // An exit phi that is the export: its operands from the walk.
                if (const Inst& p = fn_.at(lo.value); p.op == Op::phi && p.block == exit_ && !inRegion(lo.value))
                {
                    work.clear();
                    const auto& preds = fn_.blocks[exit_].preds;
                    for (size_t k = 0; k < preds.size(); ++k)
                    {
                        if (in_[preds[k]] != 0u) work.push_back(p.operands[k]);
                    }
                }
                std::unordered_set<uint32_t> seen;
                bool tested = false;
                while (!work.empty())
                {
                    const uint32_t x = work.back();
                    work.pop_back();
                    if (fn_.constBits(x) == 0u) continue;
                    if (x == 0u || seen.size() > 4096u || !seen.insert(x).second) continue;
                    const Inst& i = fn_.at(x);
                    // The export a lane with EXEC clear takes is its kept register (keptValue), not this one.
                    if (exec_ != 0u && i.op == Op::spv && i.a == spv::OpSelect && i.operands[0] == exec_)
                    {
                        work.push_back(i.operands[1]);
                        continue;
                    }
                    if (!view_.inLoop(x))
                    {
                        // The walk's reset: count = c ? 0 : register.
                        if (i.op != Op::spv || i.a != spv::OpSelect || when.size() > 4u) return false;
                        const bool reset_on = fn_.constBits(i.operands[1]) == 0u;
                        if (!reset_on && fn_.constBits(i.operands[2]) != 0u) return false;
                        when.emplace_back(i.operands[0], reset_on);
                        continue;
                    }
                    tested = tested || x == limit_count_[0] || x == limit_count_[1];
                    if (i.op == Op::spv && i.a == spv::OpIAdd && fn_.constBits(i.operands[1]) == 1u)
                    {
                        work.push_back(i.operands[0]);
                    }
                    else if (const Inst* c = i.op == Op::spv && i.a == spv::OpSelect ? &fn_.at(i.operands[0]) : nullptr;
                             c != nullptr && c->op == Op::phi && fn_.at(i.operands[2]).op == Op::phi && fn_.at(i.operands[2]).block == c->block)
                    {
                        // count = first ? step : count', both phis of one block: where `first` enters true, the
                        // count entering with it is never selected (an entry value before the first step).
                        work.push_back(i.operands[1]);
                        const Inst& b = fn_.at(i.operands[2]);
                        for (size_t k = 0; k < b.operands.size(); ++k)
                        {
                            if (fn_.constBits(c->operands[k]) != 1u) work.push_back(b.operands[k]);
                        }
                    }
                    else if (i.op != Op::first_lane && TraversalView::isCopy(i)) TraversalView::pushCopied(i, work);
                    else return false;
                }
                return tested;
            }

            // Whether `v` copies (phis, select arms, bitcasts in the loop) only `a` and `b`.
            bool copiesOnly(uint32_t v, uint32_t a, uint32_t b) const
            {
                std::vector<uint32_t> work{v};
                std::vector<uint32_t> seen;
                while (!work.empty())
                {
                    const uint32_t x = work.back();
                    work.pop_back();
                    if (x == a || (b != 0u && x == b)) continue;
                    if (x == 0u || !view_.inLoop(x) || seen.size() > 4096u) return false;
                    if (std::find(seen.begin(), seen.end(), x) != seen.end()) continue;
                    seen.push_back(x);
                    const Inst& i = fn_.at(x);
                    if (i.op == Op::first_lane || !TraversalView::isCopy(i)) return false;
                    TraversalView::pushCopied(i, work);
                }
                return true;
            }

            struct AnyHitState
            {
                uint32_t var{0};   // the walk's header phi
                uint32_t join{0};  // its phi at the any-hit join, or its next value in the any-hit selects
                uint32_t value{0}; // the lifted Proceed loop's phi
            };

            struct ExitEdge
            {
                uint32_t block{0};
                uint32_t commit{0};    // b1 at the end of `block`
                uint32_t loop_cond{0}; // TRAVERSE_STEP_RESULT_*
                bool negate{false};
            };

            Function& fn_;
            ir::Program& prog_;
            const Traversal& t_;
            std::span<const Traversal> all_;
            uint32_t slot_;
            TraversalView view_;
            std::string* why_{nullptr};
            const char* last_fail_{nullptr};
            const Ctx* bits_ctx_{nullptr};        // facts bitsOf decides joins with (ShortStack)
            mutable uint32_t bits_joins_{0};
            mutable uint32_t feasibility_depth_{0};
            mutable std::vector<std::vector<uint32_t>> users_{};
            std::unordered_map<uint32_t, uint32_t> alias_{}; // any-hit first-lane reads -> the lane's own value

            std::vector<uint32_t> region_{};
            std::vector<std::pair<uint32_t, uint32_t>> exit_edges_from_{};
            uint32_t exit_{kNone};
            std::vector<uint8_t> in_{};
            std::vector<uint8_t> in_blas_{};
            std::vector<uint8_t> in_r_{};
            uint32_t blas_header_{kNone};
            uint32_t blas_site_{0};
            uint32_t tlas_site_{0};
            uint32_t blas_node_{0};
            uint32_t tlas_node_{0};
            uint32_t t_var_{0};
            uint32_t node_var_{0};                 // ShortStack: m_nodePtr (blas_node_ / tlas_node_: the pending pointers)
            std::array<uint32_t, 2> tlas_in_{};    // ShortStack: the TLAS header address, low and high
            uint32_t commit_block_{kNone};         // a commit on a select: its block, condition and arm
            uint32_t commit_cond_{0};
            bool commit_when_{false};
            bool no_any_hit_{false};
            bool select_any_hit_{false};           // any-hit code folded into selects (findSelectAnyHit)
            uint32_t opaque_cmp_{0};               // its opaque test, which holds `opaque_cmp_non_opaque_` for candidates
            bool opaque_cmp_non_opaque_{false};
            uint32_t packed_var_{0};               // ShortStack: m_packedState
            uint32_t packed_update_{0};            // ShortStack: its UpdateFlagsForInstance value
            bool opacity_read_{false};             // ShortStack: IsOpaque reads its forced opacity bits
            bool opacity_cull_{false};             // without any-hit code: the forced opacity decides the leaf cull
            bool limit_assumed_{false};            // an iteration limit test, taken as never reached
            uint32_t limit_{0};                    // its limit L; the count the walk exports stays at most L + limit_offset_
            int32_t limit_offset_{0};
            std::array<uint32_t, 2> limit_count_{}; // the count it tests: its variable and step
            std::vector<std::pair<uint32_t, bool>> limit_tests_{}; // the limit tests, with the value they always take
            std::unordered_map<uint32_t, uint32_t> culls_{}; // its decisions, with their values when it culls
            std::vector<uint64_t> commits_{};
            std::vector<LiveOut> live_outs_{};
            uint32_t j_{kNone};
            uint32_t a_{kNone};
            uint32_t e_{kNone};
            std::vector<uint32_t> r_{};
            std::vector<uint32_t> r_exits_{};
            std::vector<std::pair<uint32_t, size_t>> dead_operands_{}; // any-hit join operands no path uses
            std::vector<ExitEdge> exit_edges_{};
            std::vector<AnyHitState> ah_state_{};
            const char* order_dependent_{nullptr}; // why the lift's results depend on the query's candidate order
            bool first_hit_{false};
            bool first_hit_by_flags_{false}; // ACCEPT_FIRST_HIT_AND_END_SEARCH from the run-time ray flags
            std::array<uint32_t, 3> origin_{};
            std::array<uint32_t, 3> dir_{};
            std::array<uint32_t, 2> tlas_words_{};
            uint32_t tmax_{0};
            uint32_t tmin_{0};
            uint32_t mask_{0};
            uint32_t inst_meta_{0}; // the TLAS leaf's instance metadata load (u32x4)
            uint32_t ray_flags_{0}; // run-time ray flags (0: none), traced as ray_flags_ | ray_flags_const_
            uint32_t ray_flags_const_{0};
            bool cull_by_opacity_{false};

            uint32_t init_{kNone};
            uint32_t proceed_{kNone};
            uint32_t cand_{kNone};
            uint32_t join_{kNone};
            uint32_t after_{kNone};
            uint32_t tlas_lo_{0};
            uint32_t tlas_hi_{0};
            uint32_t materialized_tmax_{0};
            uint32_t exec_{0}; // EXEC at the walk's entry, 0 when always set (findEntryExec)
            uint32_t exec_var_{0}; // the header variable that holds EXEC in the walk (execVariable)
            bool exec_settled_{true};
            bool exec_from_mask_{false}; // exec_ is the predicate whose ballot seeds HT's lane mask
        };
    } // namespace

    // IsOpaque's forced opacity is the ray's FORCE_OPAQUE / FORCE_NON_OPAQUE if either is set: opaque only for
    // FORCE_OPAQUE alone. The face cull direction is max(-1, the two CULL_*_FACING bits as a signed field), so both
    // cull front faces.
    QueryRayFlags queryRayFlags(Function& fn, uint32_t block, uint32_t flags)
    {
        constexpr uint32_t kOpaque = 0x1u;
        constexpr uint32_t kNoOpaque = 0x2u;
        constexpr uint32_t kCullFront = 0x20u;
        constexpr uint32_t kCullOpaque = 0x40u;
        constexpr uint32_t kCullNoOpaque = 0x80u;
        constexpr uint32_t kForce = kOpaque | kNoOpaque;
        constexpr uint32_t kCull = kCullOpaque | kCullNoOpaque;
        constexpr uint32_t kFace = 0x10u | kCullFront;
        if (const auto c = fn.constBits(flags))
        {
            const uint32_t g = *c;
            const uint32_t force = g & kForce;
            const uint32_t cull = g & kCull;
            const bool opaque = force == kOpaque;
            const bool culled = force != 0u ? (g & (opaque ? kCullOpaque : kCullNoOpaque)) != 0u
                                            : cull == kCull;
            const uint32_t opacity = force != 0u ? (opaque ? kOpaque : kNoOpaque)
                                                 : cull == kCull ? 0u : cull;
            const uint32_t face = (g & kFace) == kFace ? kCullFront : g & kFace;
            return {fn.constU32((g & ~(kForce | kCull | kFace)) | opacity | face), fn.constB1(culled)};
        }
        auto op = [&](uint32_t opcode, Type ty, std::vector<uint32_t> ops) { return fn.add(Op::spv, ty, block, std::move(ops), opcode); };
        auto bits = [&](uint32_t m) { return op(spv::OpBitwiseAnd, kU32, {flags, fn.constU32(m)}); };
        auto eq = [&](uint32_t v, uint32_t k) { return op(spv::OpIEqual, kB1, {v, fn.constU32(k)}); };
        auto pick = [&](uint32_t c, uint32_t a, uint32_t b) { return op(spv::OpSelect, fn.at(a).type, {c, a, b}); };
        const uint32_t force = bits(kForce);
        const uint32_t forced = op(spv::OpINotEqual, kB1, {force, fn.constU32(0u)});
        const uint32_t opaque = eq(force, kOpaque);
        const uint32_t cull = bits(kCull);
        const uint32_t both = eq(cull, kCull);
        const uint32_t forced_cull = pick(opaque, fn.constU32(kCullOpaque), fn.constU32(kCullNoOpaque));
        const uint32_t culled =
            pick(forced, op(spv::OpINotEqual, kB1, {op(spv::OpBitwiseAnd, kU32, {cull, forced_cull}), fn.constU32(0u)}), both);
        const uint32_t opacity = pick(forced, pick(opaque, fn.constU32(kOpaque), fn.constU32(kNoOpaque)),
                                      pick(both, fn.constU32(0u), cull));
        const uint32_t face = bits(kFace);
        const uint32_t one_face = pick(eq(face, kFace), fn.constU32(kCullFront), face);
        const uint32_t rest = bits(~(kForce | kCull | kFace));
        return {op(spv::OpBitwiseOr, kU32, {rest, op(spv::OpBitwiseOr, kU32, {opacity, one_face})}), culled};
    }

    namespace
    {
        // Whether a and b are one value: the same constant, or the same pure operation (or constant buffer load,
        // where the program writes no buffer) of the same operands.
        bool sameValue(const Function& fn, uint32_t a, uint32_t b, uint32_t depth = 0)
        {
            if (a == b) return true;
            const auto ka = fn.constBits(a), kb = fn.constBits(b);
            if (ka || kb) return ka && kb && *ka == *kb && fn.at(a).type == fn.at(b).type;
            const Inst& x = fn.at(a);
            const Inst& y = fn.at(b);
            if (depth > 4u || x.op != y.op || x.type != y.type || x.a != y.a || x.b != y.b || x.c != y.c || x.lits != y.lits ||
                x.operands.size() != y.operands.size())
                return false;
            if (x.op == Op::buf_load)
            {
                for (const Block& blk : fn.blocks)
                {
                    for (const uint32_t v : blk.insts)
                    {
                        const Op op = fn.at(v).op;
                        if (op == Op::buf_store || op == Op::buf_atomic || op == Op::typed_store) return false;
                    }
                }
            }
            else if (x.op != Op::spv && x.op != Op::user_data)
            {
                return false;
            }
            for (size_t k = 0; k < x.operands.size(); ++k)
            {
                if (!sameValue(fn, x.operands[k], y.operands[k], depth + 1u)) return false;
            }
            return true;
        }

        // The iteration count a walk exports never reaches its limit L (kIterationLimitAssumed): it stays at most
        // L + offset. Whether `i` is an unsigned compare of count `c` that this decides: count > T for T at least
        // that (a constant, or L or L - 1 itself), and its forms. Every such compare decides alike for the count 0.
        bool decidedLimitTest(const Function& fn, const Unread& u, const Inst& i, uint32_t c)
        {
            if (u.count_limit == 0u || i.op != Op::spv || i.operands.size() != 2u || i.operands[0] == i.operands[1]) return false;
            if (i.a != spv::OpUGreaterThan && i.a != spv::OpULessThan && i.a != spv::OpUGreaterThanEqual && i.a != spv::OpULessThanEqual)
                return false;
            const bool left = i.operands[0] == c;
            const uint32_t t = i.operands[left ? 1 : 0];
            // count > T or count <= T; one more for count >= T and count < T.
            const int64_t extra = (i.a == spv::OpUGreaterThanEqual || i.a == spv::OpULessThan) == left ? 1 : 0;
            const auto kt = fn.constBits(t);
            const auto kl = fn.constBits(u.count_limit);
            if (kt && kl) return *kt != 0xFFFFFFFFu && int64_t{*kt} - extra >= int64_t{*kl} + u.count_offset;
            if (kt || kl) return false;
            int64_t e = 0;
            uint32_t base = t;
            if (const Inst& ti = fn.at(t); ti.op == Op::spv && ti.operands.size() == 2u &&
                                           ((ti.a == spv::OpISub && fn.constBits(ti.operands[1]) == 1u) ||
                                            (ti.a == spv::OpIAdd && fn.constBits(ti.operands[1]) == 0xFFFFFFFFu)))
            {
                base = ti.operands[0];
                e = -1;
            }
            return sameValue(fn, base, u.count_limit) && e - extra >= u.count_offset;
        }
    } // namespace

    uint32_t liftTraversals(Function& fn, ir::Program& prog, std::string* why, bool* order_dependent)
    {
        const std::vector<Traversal> travs = findTraversals(fn);
        if (travs.empty()) return 0u;
        Function work = fn;
        ir::Program work_prog = prog;
        std::vector<Unread> unread;
        bool limit_assumed = false;
        std::vector<const char*> order;
        for (size_t i = 0; i < travs.size(); ++i)
        {
            TraversalLift lift(work, work_prog, travs[i], travs, static_cast<uint32_t>(i));
            std::string reason;
            if (!lift.run(&reason, unread))
            {
                if (why != nullptr) *why = reason;
                return 0u;
            }
            limit_assumed = limit_assumed || lift.limitAssumed();
            if (const char* o = lift.orderDependent(); o != nullptr && std::find(order.begin(), order.end(), o) == order.end())
                order.push_back(o);
        }
        bool count_folded = false;
        // Liveness over the lifted program: a placeholder may flow through copies (phis, select arms, bitcasts)
        // into values nothing reads, such as registers the next traversal's entry overwrites; any other use reads
        // a value the lift did not rebuild. A flow carries the branch decisions of the edges and select arms it
        // took: one that contradicts them never happens (a register the compiler shares between paths).
        std::vector<std::vector<uint32_t>> users(work.insts.size());
        std::vector<uint8_t> is_cond(work.insts.size(), 0u);
        for (const Block& blk : work.blocks)
        {
            if (!blk.reachable) continue;
            for (const uint32_t v : blk.insts)
            {
                for (const uint32_t o : work.at(v).operands)
                {
                    if (o != 0u && o < users.size()) users[o].push_back(v);
                }
            }
            if (blk.cond != 0u) is_cond[blk.cond] = 1u;
        }
        // A select arm its condition never picks: a compare of a value with itself.
        auto deadArm = [&](const Inst& i, size_t k) {
            if (i.op != Op::spv || i.a != spv::OpSelect || k == 0u) return false;
            const Inst& c = work.at(i.operands[0]);
            if (c.op != Op::spv || c.operands.size() != 2u || c.operands[0] != c.operands[1]) return false;
            switch (c.a)
            {
            case spv::OpIEqual:
            case spv::OpULessThanEqual:
            case spv::OpUGreaterThanEqual:
            case spv::OpSLessThanEqual:
            case spv::OpSGreaterThanEqual:
                return k == 2u;
            case spv::OpINotEqual:
            case spv::OpULessThan:
            case spv::OpUGreaterThan:
            case spv::OpSLessThan:
            case spv::OpSGreaterThan:
                return k == 1u;
            default:
                return false;
            }
        };
        using Facts = std::vector<std::pair<uint32_t, bool>>;
        // Records c == val; false when the facts contradict it. A conjunction that holds has both sides hold (a
        // disjunction that fails, both fail), and one that fails cannot have both sides known to hold.
        auto decide = [&](auto& self, Facts& facts, uint32_t c, bool val, uint32_t depth) -> bool {
            while (work.at(c).op == Op::spv && work.at(c).a == spv::OpLogicalNot)
            {
                c = work.at(c).operands[0];
                val = !val;
            }
            if (const auto k = work.constBits(c)) return (*k != 0u) == val;
            for (const auto& [fc, fv] : facts)
            {
                if (fc == c) return fv == val;
            }
            facts.emplace_back(c, val);
            const Inst& i = work.at(c);
            // Proceed is false where its predicate is.
            if (i.op == Op::rq_proceed && val) return self(self, facts, i.operands[0], true, depth + 1u);
            // lane_id == FindILsb(B) & 31 or select(B == 0, 0, FindILsb(B)), B an AND of masks with ballot(X): the lowest
            // lane of B, which holds X. With B 0 the lane read is 31 or 0, for a value no lane that traces uses: none
            // holds X, or (B ANDed with the dispatch's lanes) only helpers of WQM outside the dispatch hold it, which
            // the lift lets trace as before.
            if (i.op == Op::spv && i.a == spv::OpIEqual && val && !work.wave64_split)
            {
                for (uint32_t k = 0; k < 2u; ++k)
                {
                    if (work.at(i.operands[k]).op != Op::lane_id) continue;
                    uint32_t x = i.operands[1u - k];
                    if (const Inst& a = work.at(x); a.op == Op::spv && a.a == spv::OpBitwiseAnd && work.constBits(a.operands[1]) == 31u)
                        x = a.operands[0];
                    // select(B == 0, 0, FindILsb(B)): lane 0 for B 0.
                    if (const Inst& g = work.at(x); g.op == Op::spv && g.a == spv::OpSelect && work.constBits(g.operands[1]) == 0u)
                        x = g.operands[2];
                    const Inst& lsb = work.at(x);
                    if (lsb.op != Op::glsl || lsb.a != GLSLstd450FindILsb) continue;
                    std::vector<uint32_t> masks{lsb.operands[0]};
                    for (size_t n = 0; !masks.empty() && n < 16u; ++n)
                    {
                        const Inst& m = work.at(masks.back());
                        masks.pop_back();
                        if (m.op == Op::ballot && m.a == 0u && !self(self, facts, m.operands[0], true, depth + 1u)) return false;
                        if (m.op == Op::spv && m.a == spv::OpBitwiseAnd) masks.insert(masks.end(), m.operands.begin(), m.operands.end());
                    }
                }
            }
            if (depth > 16u || i.op != Op::spv || i.operands.size() != 2u) return true;
            const bool is_and = i.a == spv::OpLogicalAnd;
            if (!is_and && i.a != spv::OpLogicalOr) return true;
            if (val == is_and)
                return self(self, facts, i.operands[0], val, depth + 1u) && self(self, facts, i.operands[1], val, depth + 1u);
            auto held = [&](uint32_t x) {
                for (const auto& [fc, fv] : facts)
                {
                    if (fc == x) return fv == is_and;
                }
                return false;
            };
            return !(held(i.operands[0]) && held(i.operands[1]));
        };
        auto decideFact = [&](Facts& facts, uint32_t c, bool val) { return decide(decide, facts, c, val, 0u); };
        auto predicated = [](Op op) {
            switch (op)
            {
            case Op::buf_load:
            case Op::buf_store:
            case Op::buf_atomic:
            case Op::typed_load:
            case Op::typed_store:
            case Op::image:
            case Op::guest_load:
            case Op::guest_store:
            case Op::lds_load:
            case Op::lds_store:
            case Op::lds_atomic:
            case Op::output:
            case Op::bvh:
            case Op::rq_init:
                return true;
            default:
                return false;
            }
        };
        // What the facts decide about b1 value c, through logic.
        auto knownIn = [&](auto& self, const Facts& facts, uint32_t c, uint32_t depth) -> std::optional<bool> {
            if (const auto k = work.constBits(c); k && work.at(c).type == kB1) return *k != 0u;
            for (const auto& [fc, fv] : facts)
            {
                if (fc == c) return fv;
            }
            const Inst& i = work.at(c);
            if (depth > 16u || i.op != Op::spv) return std::nullopt;
            if (i.a == spv::OpLogicalNot)
            {
                if (const auto x = self(self, facts, i.operands[0], depth + 1u)) return !*x;
                return std::nullopt;
            }
            if (i.a != spv::OpLogicalAnd && i.a != spv::OpLogicalOr) return std::nullopt;
            const bool is_and = i.a == spv::OpLogicalAnd;
            const auto x = self(self, facts, i.operands[0], depth + 1u);
            const auto y = self(self, facts, i.operands[1], depth + 1u);
            if ((x && *x != is_and) || (y && *y != is_and)) return !is_and;
            if (x && y) return is_and;
            return std::nullopt;
        };
        // The edge from -> to, and those of the single-predecessor chain above it: every path there takes them.
        auto reach = [&](Facts& facts, uint32_t to, uint32_t from) {
            for (uint32_t depth = 0; depth < 64u; ++depth)
            {
                const Block& pb = work.blocks[from];
                if (pb.cond != 0u && pb.succ[1] != kNone && pb.succ[0] != pb.succ[1] && !decideFact(facts, pb.cond, pb.succ[0] == to))
                    return false;
                if (pb.preds.size() != 1u) break;
                to = from;
                from = pb.preds[0];
            }
            return true;
        };
        auto phiEdgeFacts = [&](Facts& facts, uint32_t b, size_t k) {
            for (const uint32_t q : work.blocks[b].insts)
            {
                const Inst& qi = work.at(q);
                if (qi.op == Op::nop) continue;
                if (qi.op != Op::phi) break;
                if (qi.type != kB1 || k >= qi.operands.size()) continue;
                if (const auto c = work.constBits(qi.operands[k]); c && !decideFact(facts, q, *c != 0u)) return false;
            }
            return true;
        };
        struct Flow
        {
            uint32_t value;
            Facts facts;
            bool derived{false}; // computed from the placeholder, not only copied
        };
        const Dominators wdom(work);
        // The branches every path to block b takes (an edge to a successor of one predecessor that dominates b).
        auto dominated = [&](Facts& facts, uint32_t b) {
            for (uint32_t y = b; wdom.idom[y] != kNone && wdom.idom[y] != y; y = wdom.idom[y])
            {
                const uint32_t d = wdom.idom[y];
                const Block& db = work.blocks[d];
                if (db.cond == 0u || db.succ[1] == kNone || db.succ[0] == db.succ[1]) continue;
                for (uint32_t k = 0; k < 2u; ++k)
                {
                    const uint32_t s = db.succ[k];
                    if (work.blocks[s].preds.size() == 1u && (s == y || wdom.dominates(s, y)) && !decideFact(facts, db.cond, k == 0u))
                        return false;
                }
            }
            return true;
        };
        for (const Unread& u : unread)
        {
            std::vector<Flow> flows{{u.value, {}}};
            for (const auto& [c, val] : u.entry) decideFact(flows[0].facts, c, val);
            // A flow with more facts than one already followed from the same value reaches no more uses.
            std::unordered_map<uint32_t, std::vector<Facts>> seen;
            size_t followed = 0u;
            while (!flows.empty())
            {
                Flow f = std::move(flows.back());
                flows.pop_back();
                Facts key = f.facts;
                std::sort(key.begin(), key.end());
                std::vector<Facts>& before = seen[f.value | (f.derived ? 0x80000000u : 0u)];
                if (std::any_of(before.begin(), before.end(),
                                [&](const Facts& g) { return std::includes(key.begin(), key.end(), g.begin(), g.end()); }))
                    continue;
                // Paths through many joins: follow on with the facts they share, which covers every one of them.
                if (before.size() >= 16u)
                {
                    for (const Facts& g : before)
                    {
                        Facts common;
                        std::set_intersection(key.begin(), key.end(), g.begin(), g.end(), std::back_inserter(common));
                        key = std::move(common);
                    }
                    f.facts = key;
                }
                before.push_back(std::move(key));
                bool read = is_cond[f.value] != 0u || ++followed > 65536u;
                for (const uint32_t x : users[f.value])
                {
                    const Inst& i = work.at(x);
                    for (size_t k = 0; k < i.operands.size() && !read; ++k)
                    {
                        if (i.operands[k] != f.value || deadArm(i, k)) continue;
                        Flow n{x, f.facts, f.derived};
                        if (i.op == Op::phi)
                        {
                            const uint32_t pred = work.blocks[i.block].preds[k];
                            if (!reach(n.facts, i.block, pred)) continue;
                            // Around a loop the values its body defines are new: what decided them no longer holds.
                            if (wdom.dominates(i.block, pred))
                            {
                                std::erase_if(n.facts, [&](const std::pair<uint32_t, bool>& f) {
                                    const uint32_t b = work.at(f.first).block;
                                    return b != kNone && wdom.dominates(i.block, b);
                                });
                            }
                            // On this edge the block's other b1 phis take their operands from it: a loop's lane flag
                            // is still set on the way in, so what its select keeps for cleared lanes is not this.
                            if (!phiEdgeFacts(n.facts, i.block, k)) continue;
                        }
                        else if (i.op == Op::spv && i.a == spv::OpSelect && k != 0u)
                        {
                            if (!decideFact(n.facts, i.operands[0], k == 1u)) continue;
                        }
                        else if (!(i.op == Op::spv && i.a == spv::OpBitcast))
                        {
                            const auto& preds = work.blocks[i.block].preds;
                            if ((preds.size() == 1u && !reach(n.facts, i.block, preds[0])) || !dominated(n.facts, i.block)) continue;
                            // Arithmetic on an undefined value is as undefined; a predicate the facts decide whatever
                            // the value (ANDed with one known false) carries none of it.
                            // Loads too: one at an undefined address reads an undefined value, as the console register it stands for did.
                            const bool pure = i.op == Op::spv || i.op == Op::glsl || i.op == Op::rdna_f32 || i.op == Op::mul_legacy ||
                                              i.op == Op::guest_load || i.op == Op::buf_load || i.op == Op::typed_load ||
                                              i.op == Op::lds_load || i.op == Op::code_word || (i.op == Op::image && (i.d & kWritesMemory) == 0u);
                            if (pure && i.type == kB1 && knownIn(knownIn, n.facts, x, 0u)) continue;
                            // A limit test of the iteration count, which the count 0 decides as it does.
                            if (!f.derived && decidedLimitTest(work, u, i, f.value))
                            {
                                // Where the count is not bounded the compare is data like any arithmetic on it.
                                for (const auto& [c, val] : u.count_when)
                                {
                                    Flow m{x, n.facts, true};
                                    if (decideFact(m.facts, c, !val)) flows.push_back(std::move(m));
                                }
                                continue;
                            }
                            if (pure)
                            {
                                n.derived = true;
                                flows.push_back(std::move(n));
                                continue;
                            }
                            // An access or query whose predicate the facts clear reads none of its other operands.
                            if (k != 0u && predicated(i.op) && knownIn(knownIn, n.facts, i.operands[0], 0u) == false) continue;
                            read = true;
                            break;
                        }
                        flows.push_back(std::move(n));
                    }
                }
                if (read)
                {
                    if (why != nullptr) *why = u.reason;
                    return 0u;
                }
            }
            if (u.count_limit != 0u && work.at(u.value).type == kU32)
            {
                work.replaceAllUses(u.value, work.constU32(0u));
                count_folded = true;
            }
        }
        fn = std::move(work);
        prog = std::move(work_prog);
        if (why != nullptr)
        {
            *why = limit_assumed ? kIterationLimitAssumed : "";
            if (count_folded) *why += std::string{"; "} + kIterationCountFolded;
            for (const char* o : order) *why += (why->empty() ? "" : "; ") + std::string{o};
        }
        if (order_dependent != nullptr) *order_dependent = !order.empty();
        return static_cast<uint32_t>(travs.size());
    }
} // namespace ame::shader::tir
