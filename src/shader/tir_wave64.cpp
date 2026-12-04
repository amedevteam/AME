#include "shader/tir.hpp"

#include "shader/lane_analysis.hpp"

#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

// Wave64 on 32-wide subgroups. The lowering keeps the hardware's control flow for such a program (every branch is
// decided for the whole wave, so both subgroups of the wave run the same blocks the same number of times) and its
// wave operations with their wave64 meaning. Here each becomes the operation on its own subgroup, completed with the
// other subgroup's part through xchg: every lane publishes a value in workgroup memory, a workgroup barrier, then
// each lane reads the slot of the lane it wants. The barrier needs workgroup-uniform control flow: with one wave per
// workgroup that is the wave's, otherwise every branch must be decided alike in all the waves.

namespace ame::shader::tir
{
    namespace
    {
        class Splitter
        {
        public:
            Splitter(Function& fn, uint32_t invocations)
                : fn_(fn), has_hi_(invocations > 32u), several_(invocations > 64u)
            {
            }

            bool run(const Wave64Hints& hints, std::string* why)
            {
                for (const Wave64Hints::FirstLane& f : hints.first_lanes)
                {
                    if (live(f.value) && fn_.at(f.value).op == Op::reduce) first_lanes_.emplace(f.value, f.exec_nonzero);
                }
                findRacyLoads();
                findOwnHalfWords();
                if (!wavesAgree(hints, why)) return false;
                prepareEntry();
                for (uint32_t b = 0; b < fn_.blocks.size(); ++b)
                {
                    if (!fn_.blocks[b].reachable) continue;
                    if (!splitBlock(b, why)) return false;
                }
                // The replacements never are wave operations themselves, so one lookup resolves a use.
                std::vector<uint32_t> to(fn_.insts.size(), 0u);
                for (const auto& [from, r] : replaced_) to[from] = r;
                auto resolve = [&](uint32_t& o) {
                    if (o < to.size() && to[o] != 0u) o = to[o];
                };
                for (Inst& in : fn_.insts)
                {
                    for (uint32_t& o : in.operands) resolve(o);
                }
                for (Block& blk : fn_.blocks)
                {
                    if (blk.cond != 0u) resolve(blk.cond);
                }
                if (has_hi_) groupExchanges();
                return true;
            }

            // Instructions that may move up within their block: pure ones, and subgroup operations (the block's
            // invocations run all of it).
            bool movable(const Inst& in) const
            {
                switch (in.op)
                {
                case Op::spv: return isPureSpvOp(in.a);
                case Op::glsl:
                case Op::mul_legacy:
                case Op::rdna_f32:
                case Op::lane_id:
                case Op::mask_bit:
                case Op::ballot:
                case Op::any:
                case Op::first_lane:
                case Op::shuffle:
                case Op::reduce:
                    return true;
                default: return false;
                }
            }

            // The exchanges of a stretch of a block that only computes (no memory access, no effect) and that do not
            // depend on one another come together, with what they read moved up ahead of them: the backend
            // publishes adjacent exchanges at once, around one barrier.
            void groupExchanges()
            {
                std::vector<uint8_t> late(fn_.insts.size(), 0u);
                for (Block& blk : fn_.blocks)
                {
                    if (!blk.reachable) continue;
                    std::vector<uint32_t> list;
                    list.swap(blk.insts);
                    size_t i = 0;
                    while (i < list.size())
                    {
                        if (fn_.at(list[i]).op != Op::xchg)
                        {
                            blk.insts.push_back(list[i++]);
                            continue;
                        }
                        size_t end = i;
                        while (end < list.size() && (fn_.at(list[end]).op == Op::xchg || movable(fn_.at(list[end])))) ++end;
                        std::vector<uint32_t> xchgs;
                        std::vector<uint32_t> rest;
                        for (size_t k = i; k < end; ++k)
                        {
                            const uint32_t w = list[k];
                            const Inst& in = fn_.at(w);
                            const bool dep = std::any_of(in.operands.begin(), in.operands.end(),
                                                         [&](uint32_t o) { return late[o] != 0u; });
                            if (in.op == Op::xchg) late[w] = 1u;
                            if (dep)
                            {
                                late[w] = 1u;
                                rest.push_back(w);
                            }
                            else if (in.op == Op::xchg)
                            {
                                xchgs.push_back(w);
                            }
                            else
                            {
                                blk.insts.push_back(w);
                            }
                        }
                        blk.insts.insert(blk.insts.end(), xchgs.begin(), xchgs.end());
                        for (size_t k = i; k < end; ++k) late[list[k]] = 0u;
                        // The rest may hold the next group.
                        list.erase(list.begin() + static_cast<std::ptrdiff_t>(i), list.begin() + static_cast<std::ptrdiff_t>(end));
                        list.insert(list.begin() + static_cast<std::ptrdiff_t>(i), rest.begin(), rest.end());
                    }
                }
            }

        private:
            bool live(uint32_t v) const { return v != 0u && v < fn_.insts.size() && fn_.at(v).op != Op::nop; }

            // ---- A value with EXEC taken as set ----
            //
            // In a lane where EXEC is set, a per-lane function of EXEC has the value it takes with EXEC replaced by
            // true (x = x[exec := true] there), and so does every mask EXEC lies within. Followed through pure
            // operations and loads, through any(mask) of a mask within EXEC (the same in every lane where EXEC has
            // one), and into the value a first lane read takes (its lane is in its EXEC); not through phis, whose
            // operands may be other instances of EXEC.

            bool isLoad(const Inst& in) const
            {
                if (in.op == Op::image)
                {
                    const ImageInfo& info = fn_.images[in.a];
                    return !info.writes && !info.atomic && !info.implicit_lod;
                }
                return in.op == Op::buf_load || in.op == Op::typed_load || in.op == Op::guest_load || in.op == Op::lds_load;
            }

            bool passes(const Inst& in) const
            {
                switch (in.op)
                {
                case Op::spv: return isPureSpvOp(in.a);
                case Op::glsl:
                case Op::retype:
                case Op::mul_legacy:
                case Op::rdna_f32:
                    return true;
                default: return isLoad(in);
                }
            }

            // v with an EXEC taken as set, planned: an existing value it comes to (a constant, or an operand that a
            // select or a logical operation picks), another value to build in its place (`forward`, with
            // `forward_exec` taken as set, bitcast to v's type with `cast`), or a copy of v itself; and whether that
            // may differ between the lanes.
            struct Sub
            {
                uint32_t existing{kNone};
                bool varies{true};
                uint32_t forward{kNone};
                uint32_t forward_exec{kNone};
                bool cast{false};
            };

            // Every lane of `mask` is in `of`: the same value, or a conjunction with it.
            bool within(uint32_t mask, uint32_t of, uint32_t depth) const
            {
                if (mask == of) return true;
                if (mask == kNone || depth == kMaxDepth) return false;
                const Inst& in = fn_.at(mask);
                return isSpv(in, spv::OpLogicalAnd) &&
                       (within(in.operands[0], of, depth + 1u) || within(in.operands[1], of, depth + 1u));
            }

            // A first lane read of x (`read_exec` its EXEC) that may be taken as x with that EXEC set where `exec`
            // is: always where the hardware never runs the read with EXEC=0; else only within a test of an EXEC with
            // no lane outside the read's, where a wave with a lane had one at the read and one without may take
            // either way.
            bool firstLane(uint32_t v, uint32_t exec, uint32_t& x, bool& cast, uint32_t& read_exec) const
            {
                const auto it = first_lanes_.find(v);
                if (it == first_lanes_.end() || !laneValueOf(fn_.at(v), x, &cast, &read_exec) || read_exec == kNone) return false;
                return it->second || within(exec, read_exec, 0u);
            }

            // The EXEC whose first lane `lane` is, as v_readfirstlane_b32 lowers it, kNone otherwise:
            // select(w0 == 0, select(w1 == 0, k, FindILsb(w1) + 32), FindILsb(w0)), w0 and w1 the words of its ballot.
            uint32_t firstLaneExec(uint32_t lane) const
            {
                // select(word == 0, other, f(word)): the word (a ballot), and `other` and f(word).
                auto onWord = [&](uint32_t v, uint32_t& other, uint32_t& nonzero) {
                    const Inst& s = fn_.at(v);
                    if (!isSpv(s, spv::OpSelect)) return kNone;
                    const Inst& c = fn_.at(s.operands[0]);
                    if (!isSpv(c, spv::OpIEqual) || fn_.constBits(c.operands[1]) != 0u || fn_.at(c.operands[0]).op != Op::ballot)
                    {
                        return kNone;
                    }
                    other = s.operands[1];
                    nonzero = s.operands[2];
                    return c.operands[0];
                };
                auto lsbOf = [&](uint32_t v, uint32_t word) {
                    const Inst& in = fn_.at(v);
                    return in.op == Op::glsl && in.a == GLSLstd450FindILsb && in.operands[0] == word;
                };
                uint32_t other = kNone, low = kNone, k = kNone, high = kNone;
                const uint32_t w0 = onWord(lane, other, low);
                if (w0 == kNone || fn_.at(w0).a != 0u || !lsbOf(low, w0)) return kNone;
                const uint32_t w1 = onWord(other, k, high);
                if (w1 == kNone || fn_.at(w1).a != 1u || !isSpv(fn_.at(high), spv::OpIAdd)) return kNone;
                const Inst& add = fn_.at(high);
                if (fn_.constBits(add.operands[1]) != 32u || !lsbOf(add.operands[0], w1)) return kNone;
                const uint32_t exec = fn_.at(w0).operands[0];
                return fn_.at(w1).operands[0] == exec ? exec : kNone;
            }

            Sub sub(uint32_t v, uint32_t exec, uint32_t depth)
            {
                if (within(exec, v, 0u)) return {fn_.constB1(true), false};
                const uint64_t key = (uint64_t{exec} << 32) | v;
                if (const auto it = subs_.find(key); it != subs_.end()) return it->second;
                const Inst in = fn_.at(v);
                // In place of `to` (with `to_exec` set), which itself comes to `s`.
                auto instead = [](uint32_t to, uint32_t to_exec, const Sub& s) {
                    return s.existing != kNone || s.forward != kNone ? s : Sub{kNone, s.varies, to, to_exec};
                };
                Sub r{v, varying_[v] != 0u};
                uint32_t x = 0u;
                bool cast = false;
                uint32_t read_exec = kNone;
                if (depth < kMaxDepth && firstLane(v, exec, x, cast, read_exec))
                {
                    const Sub s = sub(x, read_exec, depth + 1u);
                    r = cast ? Sub{kNone, s.varies, x, read_exec, true} : instead(x, read_exec, s);
                }
                else if (depth < kMaxDepth && in.op == Op::any && within(in.operands[0], exec, 0u))
                {
                    // any(EXEC & c) is c where EXEC has a lane and c is the same in all of them.
                    const Sub s = sub(in.operands[0], exec, depth + 1u);
                    if (!s.varies) r = instead(in.operands[0], exec, s);
                }
                else if (depth < kMaxDepth && passes(in))
                {
                    std::vector<Sub> ops;
                    ops.reserve(in.operands.size());
                    bool same = true;
                    for (const uint32_t o : in.operands)
                    {
                        ops.push_back(sub(o, exec, depth + 1u));
                        same = same && ops.back().existing == o;
                    }
                    auto known = [&](size_t i) {
                        return ops[i].existing != kNone ? fn_.constBits(ops[i].existing) : std::nullopt;
                    };
                    const bool select = isSpv(in, spv::OpSelect);
                    const bool logic = isSpv(in, spv::OpLogicalAnd) || isSpv(in, spv::OpLogicalOr);
                    if (!same && select && known(0))
                    {
                        const size_t i = *known(0) != 0u ? 1u : 2u;
                        r = instead(in.operands[i], exec, ops[i]);
                    }
                    else if (!same && logic && (known(0) || known(1)))
                    {
                        const uint32_t absorb = isSpv(in, spv::OpLogicalAnd) ? 0u : 1u;
                        const size_t k = known(0) ? 0u : 1u;
                        r = *known(k) == absorb ? Sub{fn_.constB1(absorb != 0u), false}
                                                : instead(in.operands[1u - k], exec, ops[1u - k]);
                    }
                    else if (!same)
                    {
                        r = {kNone, false};
                        for (const Sub& o : ops) r.varies = r.varies || o.varies;
                    }
                }
                subs_.emplace(key, r);
                return r;
            }

            // Builds what sub planned, new instructions before `anchor` in block `at` (kNone: at its end); a load is
            // read again right after itself, as memory may change later, its operands built before it. The copy may
            // run where no lane had EXEC (its predicate taken as set); it is the same instruction, so it reaches
            // memory through the same unguarded access (bufPtr) as every buf_load and its bounds are what they get.
            uint32_t withExecSet(uint32_t v, uint32_t exec, uint32_t at, uint32_t anchor)
            {
                const Sub plan = sub(v, exec, 0u);
                if (plan.existing != kNone) return plan.existing;
                if (plan.forward != kNone && !plan.cast) return withExecSet(plan.forward, plan.forward_exec, at, anchor);
                const bool load = plan.forward == kNone && isLoad(fn_.at(v));
                const std::tuple<uint32_t, uint32_t, uint32_t, uint32_t> key{exec, v, load ? kNone : at, load ? kNone : anchor};
                if (const auto it = built_.find(key); it != built_.end()) return it->second;
                uint32_t id = 0u;
                if (plan.cast)
                {
                    const uint32_t y = withExecSet(plan.forward, plan.forward_exec, at, anchor);
                    id = fn_.add(Op::spv, fn_.at(v).type, kNone, {y}, spv::OpBitcast);
                    place(id, at, anchor);
                }
                else
                {
                    Inst made = fn_.at(v);
                    const uint32_t block = made.block;
                    for (uint32_t& o : made.operands) o = load ? withExecSet(o, exec, block, v) : withExecSet(o, exec, at, anchor);
                    id = fn_.add(made.op, made.type, kNone, {}, made.a);
                    fn_.at(id) = std::move(made);
                    if (load)
                    {
                        auto& list = fn_.blocks[block].insts;
                        list.insert(std::find(list.begin(), list.end(), v) + 1, id);
                    }
                    else
                    {
                        place(id, at, anchor);
                    }
                }
                built_.emplace(key, id);
                return id;
            }

            // Into block `at` before `anchor` (kNone: at its end).
            void place(uint32_t id, uint32_t at, uint32_t anchor)
            {
                fn_.at(id).block = at;
                auto& list = fn_.blocks[at].insts;
                if (anchor == kNone) list.push_back(id);
                else list.insert(std::find(list.begin(), list.end(), anchor), id);
            }

            static bool isSpv(const Inst& in, uint32_t opcode) { return in.op == Op::spv && in.a == opcode; }

            // Whether a value may differ between the lanes of the wave (with several waves, between the lanes of
            // the workgroup), over the program's dependencies: control flow is uniform once every branch condition
            // is, so a phi of uniform values is uniform too.
            bool wavesAgree(const Wave64Hints& hints, std::string* why)
            {
                // Within each wave first (the lane a wave operation reads), then across the workgroup.
                across_ = false;
                fixVarying();
                wave_varying_ = varying_;
                across_ = several_;
                if (several_)
                {
                    fixVarying();
                    // A rewritten value may make another hint's value the same in every lane.
                    for (uint32_t round = 0; round < 8u && withHints(hints); ++round)
                    {
                        across_ = false;
                        fixVarying();
                        wave_varying_ = varying_;
                        across_ = true;
                        fixVarying();
                    }
                }
                for (uint32_t b = 0; b < fn_.blocks.size(); ++b)
                {
                    const Block& blk = fn_.blocks[b];
                    if (!blk.reachable || blk.succ[1] == kNone || varying_[blk.cond] == 0u) continue;
                    if (why != nullptr)
                    {
                        *why = several_ ? "wave64 branch that may differ between the waves of the workgroup"
                                        : "wave64 branch on a value that may differ between lanes";
                    }
                    return false;
                }
                return true;
            }

            // Branch conditions that would otherwise differ between the waves, with EXEC taken as set: under a lane
            // test's EXEC, which a wave with EXEC=0 may take either way (findNeutralExecSkips); elsewhere only
            // through the first lane reads the hardware never runs with EXEC=0. Whether any changed.
            bool withHints(const Wave64Hints& hints)
            {
                bool changed = false;
                for (uint32_t b = 0; b < fn_.blocks.size(); ++b)
                {
                    Block& blk = fn_.blocks[b];
                    if (!blk.reachable || blk.succ[1] == kNone || varying_[blk.cond] == 0u) continue;
                    const uint32_t exec = b < hints.lane_tests.size() && live(hints.lane_tests[b]) ? hints.lane_tests[b] : kNone;
                    if (sub(blk.cond, exec, 0u).varies) continue;
                    blk.cond = withExecSet(blk.cond, exec, b, kNone);
                    changed = true;
                }
                return changed;
            }

            void fixVarying()
            {
                subs_.clear();
                varying_.assign(fn_.insts.size(), 0u);
                for (bool changed = true; changed;)
                {
                    changed = false;
                    for (uint32_t v = 1; v < fn_.insts.size(); ++v)
                    {
                        if (varying_[v] == 0u && varies(v))
                        {
                            varying_[v] = 1u;
                            changed = true;
                        }
                    }
                }
            }

            // Value v is a lane of the wave, 0-63, the same in all its lanes; `nonzero` is a value known not to be
            // 0 there.
            bool waveLane(uint32_t v, uint32_t nonzero, uint32_t depth) const
            {
                if (depth > 8u || wave_varying_[v] != 0u) return false;
                if (const auto k = fn_.constBits(v)) return *k < 64u;
                const Inst& in = fn_.at(v);
                if (in.op == Op::glsl && in.a == GLSLstd450FindILsb) return in.operands[0] == nonzero && in.type == kU32;
                if (in.op != Op::spv) return false;
                switch (in.a)
                {
                case spv::OpBitwiseAnd:
                {
                    const auto k = fn_.constBits(in.operands[1]);
                    return k && *k < 64u;
                }
                case spv::OpIAdd:
                {
                    // FindILsb of a 32-bit word plus 32: the high half's lanes.
                    const auto k = fn_.constBits(in.operands[1]);
                    const Inst& a = fn_.at(in.operands[0]);
                    return k && *k == 32u && a.op == Op::glsl && a.a == GLSLstd450FindILsb && a.operands[0] == nonzero;
                }
                case spv::OpSelect:
                {
                    // select(w == 0, x, y): y may count on w != 0.
                    const Inst& c = fn_.at(in.operands[0]);
                    const bool zero_test = c.op == Op::spv && c.a == spv::OpIEqual && fn_.constBits(c.operands[1]) == 0u;
                    const uint32_t nz = zero_test ? c.operands[0] : kNone;
                    return waveLane(in.operands[1], nonzero, depth + 1u) && waveLane(in.operands[2], nz, depth + 1u);
                }
                default: return false;
                }
            }

            // x of one lane of the wave, every lane running (v_readlane_b32 and v_readfirstlane_b32 lower to the
            // bitwise-or reduction of select(lane_id == l, x, 0)): x itself where that is the same in every lane.
            bool laneValueOf(const Inst& in, uint32_t& x, bool* cast = nullptr, uint32_t* exec = nullptr,
                             uint32_t* lane_out = nullptr) const
            {
                if (in.op != Op::reduce || in.a != spv::OpGroupNonUniformBitwiseOr) return false;
                // The select may be of x's own type, bitcast after it.
                uint32_t sel = in.operands[0];
                const bool bitcast = isSpv(fn_.at(sel), spv::OpBitcast);
                if (bitcast) sel = fn_.at(sel).operands[0];
                if (cast != nullptr) *cast = bitcast;
                const Inst& s = fn_.at(sel);
                if (s.op != Op::spv || s.a != spv::OpSelect || fn_.constBits(s.operands[2]) != 0u) return false;
                const Inst& c = fn_.at(s.operands[0]);
                if (c.op != Op::spv || c.a != spv::OpIEqual) return false;
                uint32_t lane = kNone;
                if (fn_.at(c.operands[0]).op == Op::lane_id) lane = c.operands[1];
                else if (fn_.at(c.operands[1]).op == Op::lane_id) lane = c.operands[0];
                if (lane == kNone || !waveLane(lane, kNone, 0u)) return false;
                if (exec != nullptr) *exec = firstLaneExec(lane);
                if (lane_out != nullptr) *lane_out = lane;
                x = s.operands[1];
                return true;
            }

            bool anyVarying(const Inst& in) const
            {
                return std::any_of(in.operands.begin(), in.operands.end(), [&](uint32_t o) { return varying_[o] != 0u; });
            }

            // Loads of memory the program itself writes (a coherent guest load counts as one): each subgroup or
            // wave reads it on its own, before or after another one's stores, where the hardware wave reads it once.
            void findRacyLoads()
            {
                std::vector<uint32_t> written;
                bool guest_written = false;
                for (const Inst& in : fn_.insts)
                {
                    if (in.op == Op::buf_store || in.op == Op::buf_atomic || in.op == Op::typed_store) written.push_back(in.a);
                    guest_written = guest_written || in.op == Op::guest_store;
                }
                const bool any_written = guest_written || !written.empty();
                racy_.assign(fn_.insts.size(), 0u);
                for (uint32_t v = 1; v < fn_.insts.size(); ++v)
                {
                    const Inst& in = fn_.at(v);
                    bool racy = false;
                    if (in.op == Op::buf_load || in.op == Op::typed_load)
                    {
                        racy = guest_written || std::find(written.begin(), written.end(), in.a) != written.end();
                    }
                    else if (in.op == Op::guest_load)
                    {
                        racy = any_written || (in.b & kGuestCoherent) != 0u;
                    }
                    racy_[v] = racy ? 1u : 0u;
                }
            }

            // lane_id >= 32.
            bool isHighTest(uint32_t c) const
            {
                const Inst& in = fn_.at(c);
                return isSpv(in, spv::OpUGreaterThanEqual) && fn_.at(in.operands[0]).op == Op::lane_id &&
                       fn_.constBits(in.operands[1]) == 32u;
            }

            // select(lane_id >= 32, ballot word 1, ballot word 0) of one value in one block: the word of the lane's
            // own half, which its subgroup's ballot is. own_half_[v] is the select's ballot operand; a ballot read
            // by such selects only needs no exchange at all.
            void findOwnHalfWords()
            {
                own_half_.assign(fn_.insts.size(), 0u);
                std::vector<uint32_t> uses(fn_.insts.size(), 0u);
                std::vector<uint32_t> own_uses(fn_.insts.size(), 0u);
                for (const Block& blk : fn_.blocks)
                {
                    if (blk.cond < uses.size()) ++uses[blk.cond];
                }
                for (uint32_t v = 1; v < fn_.insts.size(); ++v)
                {
                    const Inst& in = fn_.at(v);
                    if (in.op == Op::nop) continue;
                    for (const uint32_t o : in.operands)
                    {
                        if (o < uses.size()) ++uses[o];
                    }
                    if (!isSpv(in, spv::OpSelect) || !isHighTest(in.operands[0])) continue;
                    const Inst& w1 = fn_.at(in.operands[1]);
                    const Inst& w0 = fn_.at(in.operands[2]);
                    if (w1.op != Op::ballot || w0.op != Op::ballot || w1.a != 1u || w0.a != 0u ||
                        w1.operands[0] != w0.operands[0] || w1.block != in.block || w0.block != in.block)
                    {
                        continue;
                    }
                    own_half_[v] = w0.operands[0];
                    ++own_uses[in.operands[1]];
                    ++own_uses[in.operands[2]];
                }
                own_only_.assign(fn_.insts.size(), 0u);
                for (uint32_t v = 1; v < fn_.insts.size(); ++v)
                {
                    if (own_uses[v] != 0u && own_uses[v] == uses[v]) own_only_[v] = 1u;
                }
            }

            bool varies(uint32_t v) const
            {
                const Inst& in = fn_.at(v);
                switch (in.op)
                {
                case Op::nop:
                case Op::constant:
                case Op::composite:
                case Op::undef:
                case Op::user_data:
                case Op::workgroup_id:
                    return false;
                // The same in the lanes of a wave; with every lane of the wave running, a value that is the same
                // in all of them gives the same result in every wave.
                case Op::ballot:
                case Op::any:
                case Op::first_lane:
                    return across_ && anyVarying(in);
                case Op::reduce:
                {
                    if (!across_) return false;
                    uint32_t x = 0u;
                    if (laneValueOf(in, x)) return varying_[x] != 0u;
                    switch (in.a)
                    {
                    case spv::OpGroupNonUniformIAdd:
                    case spv::OpGroupNonUniformBitwiseAnd:
                    case spv::OpGroupNonUniformBitwiseOr:
                    case spv::OpGroupNonUniformBitwiseXor:
                    case spv::OpGroupNonUniformUMin:
                    case spv::OpGroupNonUniformUMax:
                    case spv::OpGroupNonUniformSMin:
                    case spv::OpGroupNonUniformSMax:
                        return anyVarying(in);
                    default: return true;
                    }
                }
                case Op::shuffle: return varying_[in.operands[1]] != 0u || (across_ && varying_[in.operands[0]] != 0u);
                case Op::spv: return !isPureSpvOp(in.a) || anyVarying(in);
                case Op::phi:
                case Op::retype:
                case Op::glsl:
                case Op::mul_legacy:
                case Op::rdna_f32:
                case Op::code_word:
                // The same address read by every lane.
                case Op::buf_load:
                case Op::guest_load:
                case Op::typed_load:
                    return racy_[v] != 0u || anyVarying(in);
                case Op::lds_load:
                    return anyVarying(in);
                case Op::image: return !isLoad(in) || anyVarying(in);
                default:
                    return in.type != kVoid;
                }
            }

            // Ahead of everything in the entry block: the lane, whether it is in the high subgroup, and the first lane
            // of the other subgroup.
            void prepareEntry()
            {
                std::vector<uint32_t> head;
                cur_ = 0u;
                out_ = &head;
                lane_ = make(Op::lane_id, kU32, {});
                hi_ = make(Op::spv, kB1, {lane_, fn_.constU32(32u)}, spv::OpUGreaterThanEqual);
                other_ = make(Op::spv, kU32, {hi_, fn_.constU32(0u), fn_.constU32(32u)}, spv::OpSelect);
                auto& list = fn_.blocks[0].insts;
                list.insert(list.begin(), head.begin(), head.end());
            }

            uint32_t make(Op op, Type type, std::vector<uint32_t> operands, uint32_t a = 0u)
            {
                const uint32_t id = fn_.add(op, type, kNone, std::move(operands), a);
                fn_.at(id).block = cur_;
                out_->push_back(id);
                return id;
            }

            uint32_t bitcast(uint32_t v, Type to)
            {
                if (fn_.at(v).type == to) return v;
                return make(Op::spv, to, {v}, spv::OpBitcast);
            }

            // The other subgroup's value of x, which is the same in all lanes of each subgroup.
            uint32_t fromOther(uint32_t x)
            {
                const Type t = fn_.at(x).type;
                return bitcast(make(Op::xchg, kU32, {bitcast(x, kU32), other_}), t);
            }

            // The wave's value from each subgroup's part (the low subgroup's first) under a reduction's operation.
            uint32_t combine(uint32_t opcode, Type t, uint32_t lo, uint32_t hi)
            {
                auto glsl = [&](uint32_t inst) { return make(Op::glsl, t, {lo, hi}, inst); };
                switch (opcode)
                {
                case spv::OpGroupNonUniformIAdd: return make(Op::spv, t, {lo, hi}, spv::OpIAdd);
                case spv::OpGroupNonUniformFAdd: return make(Op::spv, t, {lo, hi}, spv::OpFAdd);
                case spv::OpGroupNonUniformBitwiseAnd: return make(Op::spv, t, {lo, hi}, spv::OpBitwiseAnd);
                case spv::OpGroupNonUniformBitwiseOr: return make(Op::spv, t, {lo, hi}, spv::OpBitwiseOr);
                case spv::OpGroupNonUniformBitwiseXor: return make(Op::spv, t, {lo, hi}, spv::OpBitwiseXor);
                case spv::OpGroupNonUniformUMin: return glsl(GLSLstd450UMin);
                case spv::OpGroupNonUniformUMax: return glsl(GLSLstd450UMax);
                case spv::OpGroupNonUniformSMin: return glsl(GLSLstd450SMin);
                case spv::OpGroupNonUniformSMax: return glsl(GLSLstd450SMax);
                case spv::OpGroupNonUniformFMin: return glsl(GLSLstd450NMin);
                case spv::OpGroupNonUniformFMax: return glsl(GLSLstd450NMax);
                default: return 0u;
                }
            }

            bool splitBlock(uint32_t b, std::string* why)
            {
                cur_ = b;
                std::vector<uint32_t> list;
                list.swap(fn_.blocks[b].insts);
                std::vector<uint32_t> out;
                out.reserve(list.size());
                out_ = &out;
                // ballot / any of one operand in this block: the subgroup's part and the other subgroup's.
                struct Part
                {
                    Op op;
                    uint32_t operand;
                    uint32_t local;
                    uint32_t other;
                };
                std::vector<Part> parts;
                // The other part is exchanged where first read.
                auto part = [&](Op op, uint32_t operand, bool need_other) -> const Part& {
                    Part* found = nullptr;
                    for (Part& p : parts)
                    {
                        if (p.op == op && p.operand == operand) found = &p;
                    }
                    if (found == nullptr)
                    {
                        parts.push_back({op, operand, make(op, op == Op::ballot ? kU32 : kB1, {operand}), 0u});
                        found = &parts.back();
                    }
                    if (need_other && has_hi_ && found->other == 0u)
                    {
                        const uint32_t local = found->local;
                        found->other = op == Op::ballot ? fromOther(local)
                                                        : make(Op::spv, kB1, {fromOther(make(Op::spv, kU32, {local, fn_.constU32(1u), fn_.constU32(0u)}, spv::OpSelect)), fn_.constU32(0u)},
                                                               spv::OpINotEqual);
                    }
                    return *found;
                };
                // A reduction of one half's lanes (the other half giving the identity): that subgroup's reduction,
                // shared by the reductions of either half of the same value.
                struct HalfPart
                {
                    uint32_t value;
                    uint32_t opcode;
                    uint32_t local;
                    uint32_t other;
                };
                std::vector<HalfPart> half_parts;
                for (const uint32_t v : list)
                {
                    const Inst in = fn_.at(v);
                    uint32_t r = 0u;
                    switch (in.op)
                    {
                    case Op::ballot:
                    {
                        if (v < own_only_.size() && own_only_[v] != 0u)
                        {
                            r = fn_.constU32(0u);
                            break;
                        }
                        const Part& p = part(Op::ballot, in.operands[0], true);
                        if (!has_hi_) r = in.a == 0u ? p.local : fn_.constU32(0u);
                        else if (in.a == 0u) r = make(Op::spv, kU32, {hi_, p.other, p.local}, spv::OpSelect);
                        else r = make(Op::spv, kU32, {hi_, p.local, p.other}, spv::OpSelect);
                        break;
                    }
                    case Op::any:
                    {
                        const Part& p = part(Op::any, in.operands[0], true);
                        r = has_hi_ ? make(Op::spv, kB1, {p.local, p.other}, spv::OpLogicalOr) : p.local;
                        break;
                    }
                    case Op::first_lane:
                        // Every lane of the wave runs: the first is lane 0.
                        r = has_hi_ ? bitcast(make(Op::xchg, kU32, {bitcast(in.operands[0], kU32), fn_.constU32(0u)}), in.type)
                                    : make(Op::first_lane, in.type, {in.operands[0]});
                        break;
                    case Op::shuffle:
                    {
                        // The lane is in the reader's half (Lowerer::emitShuffle), so in its own subgroup; without a
                        // high subgroup, lanes 32-63 were never launched and their registers are not defined.
                        const uint32_t lane = make(Op::spv, kU32, {in.operands[1], fn_.constU32(31u)}, spv::OpBitwiseAnd);
                        r = make(Op::shuffle, in.type, {in.operands[0], lane});
                        break;
                    }
                    case Op::reduce:
                    {
                        uint32_t x = 0u;
                        uint32_t lane = 0u;
                        bool cast = false;
                        // One lane's value: read it from the lane.
                        if (has_hi_ && laneValueOf(in, x, &cast, nullptr, &lane) && fn_.at(x).type.is32())
                        {
                            r = bitcast(make(Op::xchg, kU32, {bitcast(x, kU32), lane}), in.type);
                            break;
                        }
                        const Inst& sel = fn_.at(in.operands[0]);
                        if (has_hi_ && in.type.is32() && isSpv(sel, spv::OpSelect) && isHighTest(sel.operands[0]))
                        {
                            const uint32_t ident = reduceIdentity(in.a);
                            const bool lo_half = fn_.constBits(sel.operands[1]) == ident;
                            if (lo_half || fn_.constBits(sel.operands[2]) == ident)
                            {
                                const uint32_t value = sel.operands[lo_half ? 2 : 1];
                                const HalfPart* h = nullptr;
                                for (const HalfPart& p : half_parts)
                                {
                                    if (p.value == value && p.opcode == in.a && fn_.at(p.local).type == in.type) h = &p;
                                }
                                if (h == nullptr)
                                {
                                    const uint32_t local = make(Op::reduce, in.type, {value}, in.a);
                                    half_parts.push_back({value, in.a, local, fromOther(local)});
                                    h = &half_parts.back();
                                }
                                r = lo_half ? make(Op::spv, in.type, {hi_, h->other, h->local}, spv::OpSelect)
                                            : make(Op::spv, in.type, {hi_, h->local, h->other}, spv::OpSelect);
                                break;
                            }
                        }
                        const uint32_t local = make(Op::reduce, in.type, {in.operands[0]}, in.a);
                        if (!has_hi_)
                        {
                            r = local;
                            break;
                        }
                        if (!in.type.is32()) return fail(why, "wave64 reduction of a value that is not 32-bit");
                        const uint32_t other = fromOther(local);
                        const uint32_t lo = make(Op::spv, in.type, {hi_, other, local}, spv::OpSelect);
                        const uint32_t hi = make(Op::spv, in.type, {hi_, local, other}, spv::OpSelect);
                        r = combine(in.a, in.type, lo, hi);
                        if (r == 0u) return fail(why, "wave64 reduction operation " + std::to_string(in.a));
                        break;
                    }
                    default:
                        if (v < own_half_.size() && own_half_[v] != 0u)
                        {
                            r = part(Op::ballot, own_half_[v], false).local;
                            break;
                        }
                        out.push_back(v);
                        continue;
                    }
                    replaced_.emplace_back(v, r);
                    Inst& dead = fn_.at(v);
                    dead.op = Op::nop;
                    dead.operands.clear();
                }
                fn_.blocks[b].insts = std::move(out);
                return true;
            }

            static bool fail(std::string* why, std::string msg)
            {
                if (why != nullptr) *why = std::move(msg);
                return false;
            }

            Function& fn_;
            bool has_hi_{true}; // the workgroup has lanes 32-63
            bool several_{false}; // several waves per workgroup
            static constexpr uint32_t kMaxDepth = 32u;
            std::unordered_map<uint32_t, bool> first_lanes_{}; // Wave64Hints::first_lanes: exec_nonzero
            std::unordered_map<uint64_t, Sub> subs_{}; // of the current varying_
            std::map<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>, uint32_t> built_{}; // (exec, value, block, anchor)
            bool across_{false};  // varying_ is across the workgroup's waves (else within one wave)
            std::vector<uint8_t> varying_{};
            std::vector<uint8_t> wave_varying_{};
            std::vector<uint8_t> racy_{};
            std::vector<uint32_t> own_half_{}; // findOwnHalfWords
            std::vector<uint8_t> own_only_{};
            uint32_t cur_{0};
            std::vector<uint32_t>* out_{nullptr};
            uint32_t lane_{0};
            uint32_t hi_{0};
            uint32_t other_{0};
            std::vector<std::pair<uint32_t, uint32_t>> replaced_{};
        };

        // Scalar state slots of the EXEC=0 analysis: SGPRs 0-105, then VCC, EXEC (each one per-lane mask in the
        // lowering, both halves together), M0 and SCC.
        constexpr uint32_t kSlotVcc = 106u;
        constexpr uint32_t kSlotExec = 107u;
        constexpr uint32_t kSlotM0 = 108u;
        constexpr uint32_t kSlotScc = 109u;
        constexpr uint32_t kSlots = 110u;
        using SlotSet = std::bitset<kSlots>;

        // What a slot holds in the region relative to the branch: its value there, zero (SCC: false), or unknown.
        enum class Abs : uint8_t
        {
            same,
            zero,
            unknown,
        };

        Abs meet(Abs a, Abs b) { return a == b ? a : Abs::unknown; }

        class ExecSkips
        {
        public:
            ExecSkips(const ir::Program& prog, bool derivatives) : prog_(prog), derivatives_(derivatives)
            {
                for (uint32_t b = 0; b < prog_.blocks.size(); ++b) index_.emplace(prog_.blocks[b].id, b);
            }

            std::vector<uint8_t> run(std::vector<size_t>* exec_nonzero_reads)
            {
                const uint32_t n = static_cast<uint32_t>(prog_.blocks.size());
                std::vector<uint8_t> neutral(n, 0u);
                if (exec_nonzero_reads != nullptr) *exec_nonzero_reads = execNonzeroReads();
                bool any = false;
                for (uint32_t b = 0; b < n; ++b) any = any || isSkip(b) || isLaneTest(b);
                if (!any) return neutral;
                liveness();
                postDominators();
                for (uint32_t b = 0; b < n; ++b)
                {
                    if (isSkip(b) && regionNeutral(b)) neutral[b] = kNeutralSkip;
                    else if (isLaneTest(b) && regionNeutral(b)) neutral[b] = kNeutralLaneTest;
                }
                return neutral;
            }

        private:
            using Op = ir::OpKind;
            using K = ir::ValueRef::Kind;

            std::optional<uint32_t> blockIndex(const std::optional<uint32_t>& id) const
            {
                if (!id) return std::nullopt;
                const auto it = index_.find(*id);
                if (it == index_.end()) return std::nullopt;
                return it->second;
            }

            static bool isSaveexec(Op op) { return op >= Op::s_and_saveexec && op <= Op::s_orn1_saveexec; }

            // A forward s_cbranch_execz, or s_cbranch_scc0 on the SCC of the s_*_saveexec that set EXEC (SCC is
            // "EXEC != 0" then): taken exactly when the wave has no lane left for the code up to the target. newbe
            // adds them in LLVM's SIInsertSkips: over divergent code of amdgpu-skip-threshold (12) instructions or
            // more, or holding one that SIInstrInfo::hasUnwantedEffectsWhenEXECEmpty names (messages, exports,
            // v_readlane / v_readfirstlane): step declines those that act on the wave and takes a lane read as an
            // unknown value.
            bool isSkip(uint32_t b) const
            {
                const auto& bb = prog_.blocks[b];
                if (bb.insts.empty() || !bb.branch_target_block || !bb.fallthrough_block) return false;
                const ir::Instruction& br = bb.insts.back();
                if (br.target_offset <= br.source_offset) return false;
                if (br.op == Op::cbranch_execz) return true;
                if (br.op != Op::cbranch_scc0) return false;
                for (size_t i = bb.insts.size() - 1u; i-- > 0;)
                {
                    const ir::Instruction& in = bb.insts[i];
                    if (isSaveexec(in.op)) return true;
                    if (writesExec(in) || writesScc(in)) return false;
                }
                return false;
            }

            // A forward branch on VCC or SCC, which the lowering may take for a test of whether a lane of EXEC is set in
            // a mask (VCC = EXEC & x, SCC from such a mask); with EXEC=0 that mask is zero.
            bool isLaneTest(uint32_t b) const
            {
                const auto& bb = prog_.blocks[b];
                if (bb.insts.empty() || !bb.branch_target_block || !bb.fallthrough_block) return false;
                const ir::Instruction& br = bb.insts.back();
                if (br.target_offset <= br.source_offset) return false;
                return br.op == Op::cbranch_vccz || br.op == Op::cbranch_vccnz || br.op == Op::cbranch_scc0 ||
                       br.op == Op::cbranch_scc1;
            }

            static bool writesScc(const ir::Instruction& in)
            {
                return (isScalarOp(in.op) && !keepsScc(in.op)) || in.dst.type == K::scc || in.sdst.type == K::scc;
            }

            // Slots of a register operand, an SGPR one at least `min_dwords` wide.
            static void slotsOf(const ir::ValueRef& r, uint32_t min_dwords, SlotSet& out)
            {
                switch (r.type)
                {
                case K::sgpr:
                    for (uint32_t d = 0; d < std::max<uint32_t>({1u, r.dwords, min_dwords}); ++d)
                    {
                        if (r.reg + d < kSlotVcc) out.set(r.reg + d);
                    }
                    break;
                case K::vcc_lo:
                case K::vcc_hi:
                case K::vccz: out.set(kSlotVcc); break;
                case K::exec_lo:
                case K::exec_hi:
                case K::execz: out.set(kSlotExec); break;
                case K::m0: out.set(kSlotM0); break;
                case K::scc: out.set(kSlotScc); break;
                default: break;
                }
            }

            static void sgprRange(uint32_t first, uint32_t count, SlotSet& out)
            {
                for (uint32_t d = 0; d < count && first + d < kSlotVcc; ++d) out.set(first + d);
            }

            // Operand i may be read as a 64-bit value (a wave64 mask or a 64-bit number), whatever its width says.
            static bool readsPair(const ir::Instruction& in, uint8_t i)
            {
                switch (in.op)
                {
                case Op::v_cndmask:
                case Op::v_add_co_ci_u32:
                case Op::v_sub_co_ci_u32:
                case Op::v_subrev_co_ci_u32:
                    return i == 2u;
                case Op::v_mad_u64_u32:
                case Op::v_mad_i64_i32:
                case Op::v_lshlrev_b64:
                case Op::v_lshrrev_b64:
                case Op::v_ashrrev_i64:
                    return true;
                default:
                    break;
                }
                // Scalar operands carry their width (the decoder's per-opcode table).
                return in.op >= Op::v_add_f64 && in.op <= Op::v_trig_preop_f64;
            }

            // Every scalar slot the instruction may read (EXEC aside).
            static SlotSet reads(const ir::Instruction& in)
            {
                SlotSet r;
                for (uint8_t i = 0; i < in.src_count; ++i) slotsOf(in.src[i], readsPair(in, i) ? 2u : 1u, r);
                switch (in.op)
                {
                case Op::s_cmov:
                case Op::s_bitset0_b32:
                case Op::s_bitset1_b32:
                    slotsOf(in.dst, 1u, r);
                    break;
                default: break;
                }
                switch (in.op)
                {
                case Op::s_cmov:
                case Op::s_cselect:
                case Op::s_addc_u32:
                case Op::s_subb_u32:
                case Op::cbranch_scc0:
                case Op::cbranch_scc1:
                    r.set(kSlotScc);
                    break;
                case Op::cbranch_vccz:
                case Op::cbranch_vccnz:
                case Op::v_div_fmas_f64:
                    r.set(kSlotVcc);
                    break;
                case Op::v_movrels_b32:
                case Op::v_movreld_b32:
                case Op::v_movrelsd_b32:
                case Op::s_sendmsg:
                    r.set(kSlotM0);
                    break;
                default: break;
                }
                if (in.op == Op::s_load || in.op == Op::s_buffer_load) sgprRange(in.sbase, in.op == Op::s_load ? 2u : 4u, r);
                if (isBufferMemOp(in.op)) sgprRange(in.srsrc, 4u, r);
                if (isImageMemOp(in.op))
                {
                    sgprRange(in.srsrc, 8u, r);
                    if (in.op == Op::image_sample || in.op == Op::image_gather4 || in.op == Op::image_get_lod)
                    {
                        sgprRange(in.mimg_ssamp, 4u, r);
                    }
                }
                if (isGlobalMemOp(in.op) && in.saddr < kSlotVcc) sgprRange(in.saddr, 2u, r);
                r.reset(kSlotExec);
                return r;
            }

            // Slots the instruction certainly overwrites whole (EXEC aside).
            static SlotSet kills(const ir::Instruction& in)
            {
                SlotSet k;
                if (in.op == Op::s_cmov || in.op == Op::s_bitset0_b32 || in.op == Op::s_bitset1_b32) return k;
                for (const ir::ValueRef* r : {&in.dst, &in.sdst})
                {
                    // A compare or carry-out mask in an SGPR is a pair in a wave64, whatever the operand says.
                    const bool mask = r == &in.sdst || in.op == Op::v_cmp || in.op == Op::v_cmp_class;
                    if (r->type == K::sgpr) sgprRange(r->reg, std::max<uint32_t>(in.op >= Op::v_mov && mask ? 2u : 1u, r->dwords), k);
                    else if (r->type == K::m0) k.set(kSlotM0);
                    // VCC is one mask: whole only from a 64-bit write or a compare / carry-out.
                    else if ((r->type == K::vcc_lo) && (r->dwords >= 2u || in.op >= Op::v_mov)) k.set(kSlotVcc);
                }
                if (in.op == Op::s_load || in.op == Op::s_buffer_load) sgprRange(in.sdata, std::max<uint32_t>(1u, in.data_dwords), k);
                if (writesScc(in)) k.set(kSlotScc);
                k.reset(kSlotExec);
                return k;
            }

            void liveness()
            {
                const size_t n = prog_.blocks.size();
                std::vector<SlotSet> gen(n), kill(n);
                for (size_t b = 0; b < n; ++b)
                {
                    const auto& insts = prog_.blocks[b].insts;
                    for (size_t i = insts.size(); i-- > 0;)
                    {
                        const SlotSet k = kills(insts[i]);
                        gen[b] = (gen[b] & ~k) | reads(insts[i]);
                        kill[b] |= k;
                    }
                }
                live_in_.assign(n, SlotSet{});
                for (bool changed = true; changed;)
                {
                    changed = false;
                    for (size_t b = n; b-- > 0;)
                    {
                        SlotSet out;
                        for (const auto& s : {prog_.blocks[b].fallthrough_block, prog_.blocks[b].branch_target_block})
                        {
                            if (const auto i = blockIndex(s)) out |= live_in_[*i];
                        }
                        const SlotSet in = gen[b] | (out & ~kill[b]);
                        if (in != live_in_[b])
                        {
                            live_in_[b] = in;
                            changed = true;
                        }
                    }
                }
            }

            // Where EXEC has a lane, per block start, and which SGPRs hold such an EXEC (saved by s_*_saveexec).
            struct NonzeroState
            {
                bool reached{false};
                bool exec{false};
                std::bitset<kSlotVcc> copies{};
            };

            static void meetInto(NonzeroState& to, const NonzeroState& from)
            {
                if (!to.reached) to = from;
                else
                {
                    to.exec = to.exec && from.exec;
                    to.copies &= from.copies;
                }
            }

            static bool holdsCopy(const NonzeroState& st, const ir::ValueRef& r)
            {
                return r.type == K::sgpr && r.reg + 1u < kSlotVcc && st.copies.test(r.reg) &&
                       st.copies.test(r.reg + 1u);
            }

            void stepNonzero(NonzeroState& st, const ir::Instruction& in) const
            {
                const bool had = st.exec;
                if (isSaveexec(in.op))
                {
                    // sD = EXEC; EXEC = f(src, EXEC), which keeps EXEC's lanes for the or forms.
                    for (const uint32_t slot : {0u, 1u})
                    {
                        if (in.dst.type == K::sgpr && in.dst.reg + slot < kSlotVcc) st.copies.set(in.dst.reg + slot, had);
                    }
                    st.exec = had && (in.op == Op::s_or_saveexec || in.op == Op::s_orn1_saveexec);
                    return;
                }
                const SlotSet k = kills(in);
                for (uint32_t slot = 0; slot < kSlotVcc; ++slot)
                {
                    if (k.test(slot)) st.copies.reset(slot);
                }
                if (in.op == Op::s_mov_b64 && in.dst.type == K::sgpr && in.src[0].isExec() &&
                    in.dst.reg + 1u < kSlotVcc)
                {
                    st.copies.set(in.dst.reg, had);
                    st.copies.set(in.dst.reg + 1u, had);
                }
                if (!writesExec(in)) return;
                if (in.op == Op::s_mov_b64) st.exec = holdsCopy(st, in.src[0]);
                else if (in.op == Op::s_or && in.dst.dwords >= 2u)
                {
                    st.exec = (had && (in.src[0].isExec() || in.src[1].isExec())) || holdsCopy(st, in.src[0]) ||
                              holdsCopy(st, in.src[1]);
                }
                else st.exec = false;
            }

            // The v_readfirstlane_b32 the hardware never runs with EXEC=0: a wave starts with a lane in EXEC, keeps
            // one past an EXEC-skip that did not jump, and gets one back from an EXEC that s_*_saveexec saved.
            std::vector<size_t> execNonzeroReads() const
            {
                const uint32_t n = static_cast<uint32_t>(prog_.blocks.size());
                std::vector<NonzeroState> in(n);
                if (n == 0u) return {};
                in[0] = {true, true, {}};
                std::vector<size_t> reads;
                for (bool changed = true; changed;)
                {
                    changed = false;
                    std::vector<NonzeroState> next(n);
                    next[0] = {true, true, {}};
                    for (uint32_t b = 0; b < n; ++b)
                    {
                        if (!in[b].reached) continue;
                        NonzeroState st = in[b];
                        for (const ir::Instruction& ins : prog_.blocks[b].insts) stepNonzero(st, ins);
                        const auto& bb = prog_.blocks[b];
                        const auto fall = blockIndex(bb.fallthrough_block);
                        const auto taken = blockIndex(bb.branch_target_block);
                        if (fall)
                        {
                            NonzeroState out = st;
                            out.exec = out.exec || isSkip(b);
                            meetInto(next[*fall], out);
                        }
                        if (taken && taken != fall)
                        {
                            NonzeroState out = st;
                            out.exec = out.exec && !isSkip(b);
                            meetInto(next[*taken], out);
                        }
                    }
                    // Edges from blocks not reached yet do not count, so a loop that keeps EXEC keeps it.
                    for (uint32_t b = 0; b < n; ++b)
                    {
                        if (next[b].reached != in[b].reached || next[b].exec != in[b].exec || next[b].copies != in[b].copies)
                        {
                            in[b] = next[b];
                            changed = true;
                        }
                    }
                }
                for (uint32_t b = 0; b < n; ++b)
                {
                    if (!in[b].reached) continue;
                    NonzeroState st = in[b];
                    for (const ir::Instruction& ins : prog_.blocks[b].insts)
                    {
                        if (ins.op == Op::v_readfirstlane_b32 && st.exec) reads.push_back(ins.source_offset);
                        stepNonzero(st, ins);
                    }
                }
                std::sort(reads.begin(), reads.end());
                return reads;
            }

            // Immediate post-dominator of each block (kNone where that is the program's end or no end is reached),
            // Cooper, Harvey and Kennedy over the reversed CFG.
            void postDominators()
            {
                const uint32_t n = static_cast<uint32_t>(prog_.blocks.size());
                const uint32_t exit = n;
                std::vector<std::vector<uint32_t>> succ(n + 1u), pred(n + 1u);
                for (uint32_t b = 0; b < n; ++b)
                {
                    for (const auto& s : {prog_.blocks[b].fallthrough_block, prog_.blocks[b].branch_target_block})
                    {
                        if (const auto i = blockIndex(s)) succ[b].push_back(*i);
                    }
                    if (succ[b].empty()) succ[b].push_back(exit);
                    for (const uint32_t s : succ[b]) pred[s].push_back(b);
                }
                // Postorder of the reversed CFG from the end.
                std::vector<uint32_t> order, number(n + 1u, kNone);
                std::vector<std::pair<uint32_t, size_t>> stack{{exit, 0u}};
                number[exit] = 0u;
                while (!stack.empty())
                {
                    auto& [v, k] = stack.back();
                    if (k < pred[v].size())
                    {
                        const uint32_t p = pred[v][k++];
                        if (number[p] == kNone)
                        {
                            number[p] = 0u;
                            stack.emplace_back(p, 0u);
                        }
                        continue;
                    }
                    number[v] = static_cast<uint32_t>(order.size());
                    order.push_back(v);
                    stack.pop_back();
                }
                std::vector<uint32_t> idom(n + 1u, kNone);
                idom[exit] = exit;
                auto intersect = [&](uint32_t a, uint32_t b) {
                    while (a != b)
                    {
                        while (number[a] < number[b]) a = idom[a];
                        while (number[b] < number[a]) b = idom[b];
                    }
                    return a;
                };
                for (bool changed = true; changed;)
                {
                    changed = false;
                    for (size_t i = order.size(); i-- > 0;)
                    {
                        const uint32_t v = order[i];
                        if (v == exit) continue;
                        uint32_t d = kNone;
                        for (const uint32_t s : succ[v])
                        {
                            if (idom[s] == kNone) continue;
                            d = d == kNone ? s : intersect(s, d);
                        }
                        if (d != idom[v])
                        {
                            idom[v] = d;
                            changed = true;
                        }
                    }
                }
                ipdom_.assign(n, kNone);
                for (uint32_t b = 0; b < n; ++b) ipdom_[b] = idom[b] == exit ? kNone : idom[b];
            }

            using State = std::array<Abs, kSlots>;

            static Abs readAbs(const State& st, const ir::ValueRef& r, uint32_t half)
            {
                switch (r.type)
                {
                case K::imm_u32: return r.imm == 0u ? Abs::zero : Abs::unknown;
                case K::sgpr: return r.reg + half < kSlotVcc ? st[r.reg + half] : Abs::unknown;
                case K::vcc_lo:
                case K::vcc_hi: return st[kSlotVcc];
                case K::exec_lo:
                case K::exec_hi: return st[kSlotExec];
                case K::m0: return st[kSlotM0];
                case K::scc: return st[kSlotScc];
                default: return Abs::unknown;
                }
            }

            // Writes `v` (per half for an SGPR pair) to a destination; false for one outside the tracked slots.
            static bool writeAbs(State& st, const ir::ValueRef& r, uint32_t halves, const std::array<Abs, 2>& v)
            {
                switch (r.type)
                {
                case K::sgpr:
                    for (uint32_t h = 0; h < halves; ++h)
                    {
                        if (r.reg + h >= kSlotVcc) return false;
                        st[r.reg + h] = v[std::min<uint32_t>(h, 1u)];
                    }
                    return true;
                case K::vcc_lo:
                case K::vcc_hi: st[kSlotVcc] = halves > 1u ? meet(v[0], v[1]) : Abs::unknown; return true;
                case K::exec_lo:
                case K::exec_hi: st[kSlotExec] = halves > 1u ? meet(v[0], v[1]) : Abs::unknown; return true;
                case K::m0: st[kSlotM0] = Abs::unknown; return true;
                case K::scc: st[kSlotScc] = Abs::unknown; return true;
                case K::none:
                case K::null_reg: return true;
                default: return false;
                }
            }

            // One instruction run with EXEC=0. Vector results, LDS / buffer / image / global stores and atomics
            // are all EXEC-masked on the hardware (and guarded by the lane's EXEC bit in the lowering), so with no
            // lane left they do nothing; what remains are the scalar results, tracked in `st`, and the
            // instructions that act on the wave whatever EXEC holds, which decline.
            bool step(State& st, const ir::Instruction& in) const
            {
                switch (in.op)
                {
                case Op::endpgm:
                case Op::barrier:
                case Op::s_sendmsg:
                case Op::exp_export:
                case Op::s_swappc_b64:
                case Op::s_setpc_b64:
                case Op::v_writelane_b32:
                    return false;
                // Implicit-LOD sampling is not guarded by the lane's EXEC bit (its quad needs all four lanes).
                case Op::image_sample:
                case Op::image_gather4:
                case Op::image_get_lod:
                    if (derivatives_) return false;
                    break;
                default: break;
                }
                auto src = [&](uint32_t i, uint32_t half) { return i < in.src_count ? readAbs(st, in.src[i], half) : Abs::unknown; };
                const uint32_t halves = std::max<uint32_t>(1u, in.dst.dwords);
                std::array<Abs, 2> res{Abs::unknown, Abs::unknown};
                auto logic = [&](auto f) {
                    for (uint32_t h = 0; h < 2u; ++h) res[h] = f(src(0, h), src(1, h));
                };
                auto zeroScc = [&]() {
                    const bool zero = res[0] == Abs::zero && (halves < 2u || res[1] == Abs::zero);
                    st[kSlotScc] = zero ? Abs::zero : Abs::unknown;
                };
                const Abs z = Abs::zero;
                const Abs x = Abs::unknown;
                switch (in.op)
                {
                case Op::s_mov:
                case Op::s_mov_b64:
                case Op::s_wqm:
                    res = {src(0, 0), src(0, 1)};
                    if (!writeAbs(st, in.dst, halves, res)) return false;
                    if (in.op == Op::s_wqm) zeroScc();
                    return st[kSlotExec] == z;
                case Op::s_and: logic([&](Abs a, Abs b) { return a == z || b == z ? z : x; }); break;
                case Op::s_andn2: logic([&](Abs a, Abs b) { return a == z ? z : b == z ? a : x; }); break;
                case Op::s_or:
                case Op::s_xor: logic([&](Abs a, Abs b) { return a == z ? b : b == z ? a : x; }); break;
                case Op::s_orn2:
                case Op::s_nand:
                case Op::s_nor:
                case Op::s_xnor: break;
                case Op::s_bcnt1_i32_b64:
                {
                    const bool zero = src(0, 0) == z && src(0, 1) == z;
                    res = {zero ? z : x, zero ? z : x};
                    if (!writeAbs(st, in.dst, halves, res)) return false;
                    st[kSlotScc] = zero ? z : x;
                    return st[kSlotExec] == z;
                }
                case Op::s_andn2_wrexec:
                case Op::s_andn1_wrexec:
                {
                    // d = s & ~EXEC (andn2) or ~s & EXEC (andn1), then EXEC = d; EXEC is zero.
                    for (uint32_t h = 0; h < 2u; ++h) res[h] = in.op == Op::s_andn2_wrexec ? src(0, h) : z;
                    if (!writeAbs(st, in.dst, halves, res)) return false;
                    st[kSlotExec] = meet(res[0], res[1]) == z ? z : x;
                    zeroScc();
                    return st[kSlotExec] == z;
                }
                default:
                    if (isSaveexec(in.op))
                    {
                        // d = EXEC (zero), EXEC = f(s, 0), SCC = EXEC != 0.
                        for (uint32_t h = 0; h < 2u; ++h)
                        {
                            const Abs s = src(0, h);
                            switch (in.op)
                            {
                            case Op::s_and_saveexec:
                            case Op::s_andn1_saveexec: res[h] = z; break;
                            case Op::s_or_saveexec:
                            case Op::s_xor_saveexec:
                            case Op::s_andn2_saveexec: res[h] = s; break;
                            default: res[h] = x; break;
                            }
                        }
                        if (!writeAbs(st, in.dst, halves, {z, z})) return false;
                        st[kSlotExec] = meet(res[0], res[1]) == z ? z : x;
                        st[kSlotScc] = st[kSlotExec] == z ? z : x;
                        return st[kSlotExec] == z;
                    }
                    if (in.op == Op::v_cmp || in.op == Op::v_cmp_class || (in.op >= Op::v_mov && in.sdst.type != K::none))
                    {
                        // Compare results and carry-outs are 0 in the lanes EXEC leaves out: all of them.
                        if (in.op == Op::v_cmp || in.op == Op::v_cmp_class)
                        {
                            if (in.dst.type != K::vgpr && !writeAbs(st, in.dst, 2u, {z, z})) return false;
                        }
                        else if (in.dst.type != K::vgpr && in.dst.type != K::none && !writeAbs(st, in.dst, halves, {x, x}))
                        {
                            return false;
                        }
                        if (!writeAbs(st, in.sdst, 2u, {z, z})) return false;
                        return st[kSlotExec] == z;
                    }
                    if (in.op == Op::s_load || in.op == Op::s_buffer_load)
                    {
                        for (uint32_t d = 0; d < std::max<uint32_t>(1u, in.data_dwords); ++d)
                        {
                            if (in.sdata + d >= kSlotVcc) return false;
                            st[in.sdata + d] = x;
                        }
                        return true;
                    }
                    // Any other scalar result (readfirstlane / readlane read a lane whatever EXEC holds) is unknown.
                    if (in.dst.type != K::vgpr && !writeAbs(st, in.dst, halves, {x, x})) return false;
                    if (in.sdst.type != K::vgpr && !writeAbs(st, in.sdst, std::max<uint32_t>(1u, in.sdst.dwords), {x, x})) return false;
                    if (writesScc(in)) st[kSlotScc] = x;
                    return st[kSlotExec] == z;
                }
                if (!writeAbs(st, in.dst, halves, res)) return false;
                zeroScc();
                return st[kSlotExec] == z;
            }

            // The paths EXEC=0 can take from `first` until `stop` (kNone: none) or s_endpgm: every way the analysis
            // cannot rule out, and both ways at every EXEC-skip, which may be dropped itself.
            struct Paths
            {
                std::vector<std::vector<uint32_t>> edges{};
                State at_stop{};
                bool reaches_stop{false};
                bool reaches_end{false};
                bool barrier{false}; // an s_barrier on some path
            };

            bool explore(uint32_t first, uint32_t stop, uint32_t avoid, const State& entry, Paths& p)
            {
                const uint32_t n = static_cast<uint32_t>(prog_.blocks.size());
                std::vector<State> in(n);
                std::vector<uint8_t> seen(n, 0u);
                p.edges.assign(n, {});
                std::vector<uint32_t> work{first};
                in[first] = entry;
                seen[first] = 1u;
                auto flow = [&](uint32_t to, const State& st) {
                    if (to == stop)
                    {
                        if (!p.reaches_stop) p.at_stop = st;
                        else for (uint32_t s = 0; s < kSlots; ++s) p.at_stop[s] = meet(p.at_stop[s], st[s]);
                        p.reaches_stop = true;
                        return;
                    }
                    if (seen[to] == 0u)
                    {
                        seen[to] = 1u;
                        in[to] = st;
                        work.push_back(to);
                        return;
                    }
                    bool changed = false;
                    for (uint32_t s = 0; s < kSlots; ++s)
                    {
                        const Abs m = meet(in[to][s], st[s]);
                        changed = changed || m != in[to][s];
                        in[to][s] = m;
                    }
                    if (changed) work.push_back(to);
                };
                while (!work.empty())
                {
                    const uint32_t c = work.back();
                    work.pop_back();
                    if (c == avoid) return false;
                    const auto& cb = prog_.blocks[c];
                    State st = in[c];
                    bool ends = false;
                    for (const ir::Instruction& ins : cb.insts)
                    {
                        if (ins.op == Op::endpgm)
                        {
                            ends = true;
                            break;
                        }
                        if (ins.op == Op::barrier)
                        {
                            p.barrier = true;
                            continue;
                        }
                        if (!step(st, ins)) return false;
                    }
                    const auto taken = blockIndex(cb.branch_target_block);
                    const auto fall = blockIndex(cb.fallthrough_block);
                    bool go_taken = !ends && taken.has_value();
                    bool go_fall = !ends && fall.has_value();
                    if (go_taken && go_fall)
                    {
                        const Abs scc = st[kSlotScc];
                        const Abs vcc = st[kSlotVcc];
                        switch (cb.insts.back().op)
                        {
                        case Op::cbranch_execz: go_fall = isSkip(c); break;
                        case Op::cbranch_execnz: go_taken = false; break;
                        case Op::cbranch_scc0: go_fall = scc != Abs::zero || isSkip(c); break;
                        case Op::cbranch_scc1: go_taken = scc != Abs::zero; break;
                        case Op::cbranch_vccz: go_fall = vcc != Abs::zero; break;
                        case Op::cbranch_vccnz: go_taken = vcc != Abs::zero; break;
                        default: break;
                        }
                    }
                    if (!go_taken && !go_fall)
                    {
                        if (!ends && !cb.ends_with_endpgm) return false;
                        p.reaches_end = true;
                        continue;
                    }
                    if (go_taken) p.edges[c].push_back(*taken);
                    if (go_fall) p.edges[c].push_back(*fall);
                    for (const uint32_t s : p.edges[c]) flow(s, st);
                }
                return true;
            }

            bool acyclic(const Paths& p, uint32_t first, uint32_t stop) const
            {
                std::vector<uint8_t> mark(prog_.blocks.size(), 0u);
                std::function<bool(uint32_t)> visit = [&](uint32_t c) {
                    mark[c] = 1u;
                    for (const uint32_t s : p.edges[c])
                    {
                        if (s == stop) continue;
                        if (mark[s] == 1u || (mark[s] == 0u && !visit(s))) return false;
                    }
                    mark[c] = 2u;
                    return true;
                };
                return visit(first);
            }

            // LDS and memory writes, and what the hardware sends out of the wave.
            static bool writesShared(Op o)
            {
                switch (o)
                {
                case Op::global_store:
                case Op::global_store_sub:
                case Op::global_atomic:
                case Op::buffer_store:
                case Op::buffer_store_sub:
                case Op::buffer_store_format:
                case Op::image_store:
                case Op::image_store_mip:
                case Op::image_atomic:
                case Op::ds_write_b32:
                case Op::ds_write2_b32:
                case Op::ds_write2st64_b32:
                case Op::ds_write_b64:
                case Op::ds_write_b128:
                case Op::ds_add_u32:
                case Op::ds_add_rtn_u32:
                case Op::ds_atomic:
                case Op::ds_atomic_rtn:
                case Op::ds_write_b16:
                case Op::ds_write_b8:
                case Op::ds_write2_b64:
                case Op::ds_write2st64_b64:
                case Op::ds_cmpst_rtn_b32:
                case Op::exp_export:
                case Op::s_sendmsg:
                    return true;
                default: return o >= Op::buffer_atomic_add && o <= Op::buffer_atomic;
                }
            }

            // Whether some path from block `from` meets an s_barrier or a write of LDS or memory.
            bool barrierOrWriteFrom(uint32_t from) const
            {
                std::vector<uint8_t> seen(prog_.blocks.size(), 0u);
                std::vector<uint32_t> work{from};
                seen[from] = 1u;
                while (!work.empty())
                {
                    const uint32_t c = work.back();
                    work.pop_back();
                    const auto& cb = prog_.blocks[c];
                    for (const ir::Instruction& ins : cb.insts)
                    {
                        if (ins.op == Op::barrier || writesShared(ins.op)) return true;
                    }
                    for (const auto& s : {cb.fallthrough_block, cb.branch_target_block})
                    {
                        const auto i = blockIndex(s);
                        if (i && seen[*i] == 0u)
                        {
                            seen[*i] = 1u;
                            work.push_back(*i);
                        }
                    }
                }
                return false;
            }

            // With EXEC=0 at skip branch b, running the code up to its target instead of jumping must leave every
            // scalar slot the target reads as it was, and must get there (or end the program) on every path that
            // code can take, none of them a loop that EXEC=0 would not leave. Where it ends the program, what the
            // hardware runs from the target with EXEC=0 until it ends must have no effect either (a barrier there
            // would count a wave that the translation has ended).
            bool regionNeutral(uint32_t b)
            {
                const auto& bb = prog_.blocks[b];
                const auto target = blockIndex(bb.branch_target_block);
                const auto first = blockIndex(bb.fallthrough_block);
                if (!target || !first) return false;
                State entry;
                entry.fill(Abs::same);
                entry[kSlotExec] = Abs::zero;
                State branch_entry = entry;
                const Op br = bb.insts.back().op;
                if (br == Op::cbranch_scc0 || br == Op::cbranch_scc1) branch_entry[kSlotScc] = Abs::zero;
                if (br == Op::cbranch_vccz || br == Op::cbranch_vccnz) branch_entry[kSlotVcc] = Abs::zero;
                // A lane test may select one of two arms (if / else), each of which must then do nothing up to
                // where they meet.
                const uint32_t join = isLaneTest(b) && ipdom_[b] != kNone ? ipdom_[b] : *target;
                std::vector<uint32_t> arms{*first};
                if (join != *target) arms.push_back(*target);
                State at_join{};
                bool joins = false;
                bool ends = false;
                bool barrier = false;
                for (const uint32_t arm : arms)
                {
                    Paths region;
                    if (!explore(arm, join, b, branch_entry, region)) return false;
                    if (!acyclic(region, arm, join)) return false;
                    ends = ends || region.reaches_end;
                    barrier = barrier || region.barrier;
                    if (!region.reaches_stop) continue;
                    if (!joins) at_join = region.at_stop;
                    else for (uint32_t s = 0; s < kSlots; ++s) at_join[s] = meet(at_join[s], region.at_stop[s]);
                    joins = true;
                }
                // A wave that skips an s_barrier releases the waves waiting there only when it ends, so they see
                // everything it does after the target; running the barrier with EXEC=0 releases them at once. Alike
                // only where it neither writes LDS or memory nor meets another barrier (which would pair off
                // differently) from the target on.
                if (barrier && (ends || barrierOrWriteFrom(join))) return false;
                if (ends)
                {
                    Paths rest;
                    if (!explore(join, kNone, kNone, entry, rest) || rest.reaches_stop || rest.barrier) return false;
                }
                if (!joins) return true;
                for (uint32_t s = 0; s < kSlots; ++s)
                {
                    if (s == kSlotExec) continue;
                    if (live_in_[join].test(s) && at_join[s] != Abs::same) return false;
                }
                return at_join[kSlotExec] == Abs::zero;
            }

            const ir::Program& prog_;
            bool derivatives_{false};
            std::unordered_map<uint32_t, uint32_t> index_{};
            std::vector<SlotSet> live_in_{};
            std::vector<uint32_t> ipdom_{};
        };
    } // namespace

    std::vector<uint8_t> findNeutralExecSkips(const ir::Program& prog, bool derivatives,
                                              std::vector<size_t>* exec_nonzero_reads)
    {
        return ExecSkips(prog, derivatives).run(exec_nonzero_reads);
    }

    bool splitWave64(Function& fn, uint32_t invocations, const Wave64Hints& hints, std::string* why)
    {
        if (invocations > 64u && invocations % 64u != 0u)
        {
            if (why != nullptr) *why = "wave64 split with several waves per workgroup, the last one partial";
            return false;
        }
        return Splitter(fn, invocations).run(hints, why);
    }
} // namespace ame::shader::tir
