#include "shader/tir.hpp"

#include "common/hash.hpp"

#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ame::shader::tir
{
    namespace
    {
        bool isSpv(const Inst& in, uint32_t opcode) noexcept { return in.op == Op::spv && in.a == opcode; }

        bool isInteger(Type t) noexcept { return t.lanes == 1u && (t.scalar == Scalar::u32 || t.scalar == Scalar::i32); }

        // Constant floats that every device compares exactly like the host does (no NaN, no denormal).
        bool plainFloat(uint32_t bits) noexcept
        {
            const uint32_t exp = (bits >> 23) & 0xFFu;
            return exp != 0xFFu && (exp != 0u || (bits & 0x7FFFFFu) == 0u);
        }

        // Folds a pure SPIR-V op on 32-bit / b1 constants; nullopt when it does not (or may not) fold.
        std::optional<uint32_t> foldConst(uint32_t opcode, Type type, const std::vector<uint32_t>& k)
        {
            auto i = [&](size_t n) { return static_cast<int32_t>(k[n]); };
            auto f = [&](size_t n) { return std::bit_cast<float>(k[n]); };
            const bool fcmp_ok = k.size() == 2u && plainFloat(k[0]) && plainFloat(k[1]);
            switch (opcode)
            {
            case spv::OpIAdd: return k[0] + k[1];
            case spv::OpISub: return k[0] - k[1];
            case spv::OpIMul: return k[0] * k[1];
            case spv::OpBitwiseAnd: return k[0] & k[1];
            case spv::OpBitwiseOr: return k[0] | k[1];
            case spv::OpBitwiseXor: return k[0] ^ k[1];
            case spv::OpNot: return ~k[0];
            case spv::OpShiftLeftLogical: if (k[1] < 32u) return k[0] << k[1]; return std::nullopt;
            case spv::OpShiftRightLogical: if (k[1] < 32u) return k[0] >> k[1]; return std::nullopt;
            case spv::OpShiftRightArithmetic:
                if (k[1] < 32u) return static_cast<uint32_t>(i(0) >> k[1]);
                return std::nullopt;
            case spv::OpIEqual: return k[0] == k[1] ? 1u : 0u;
            case spv::OpINotEqual: return k[0] != k[1] ? 1u : 0u;
            case spv::OpULessThan: return k[0] < k[1] ? 1u : 0u;
            case spv::OpULessThanEqual: return k[0] <= k[1] ? 1u : 0u;
            case spv::OpUGreaterThan: return k[0] > k[1] ? 1u : 0u;
            case spv::OpUGreaterThanEqual: return k[0] >= k[1] ? 1u : 0u;
            case spv::OpSLessThan: return i(0) < i(1) ? 1u : 0u;
            case spv::OpSLessThanEqual: return i(0) <= i(1) ? 1u : 0u;
            case spv::OpSGreaterThan: return i(0) > i(1) ? 1u : 0u;
            case spv::OpSGreaterThanEqual: return i(0) >= i(1) ? 1u : 0u;
            case spv::OpLogicalAnd: return (k[0] & k[1]) & 1u;
            case spv::OpLogicalOr: return (k[0] | k[1]) & 1u;
            case spv::OpLogicalNot: return (k[0] ^ 1u) & 1u;
            case spv::OpLogicalEqual: return k[0] == k[1] ? 1u : 0u;
            case spv::OpLogicalNotEqual: return k[0] != k[1] ? 1u : 0u;
            case spv::OpBitcast: return k[0];
            case spv::OpFOrdEqual: if (fcmp_ok) return f(0) == f(1) ? 1u : 0u; return std::nullopt;
            case spv::OpFOrdNotEqual: if (fcmp_ok) return f(0) != f(1) ? 1u : 0u; return std::nullopt;
            case spv::OpFOrdLessThan: if (fcmp_ok) return f(0) < f(1) ? 1u : 0u; return std::nullopt;
            case spv::OpFOrdLessThanEqual: if (fcmp_ok) return f(0) <= f(1) ? 1u : 0u; return std::nullopt;
            case spv::OpFOrdGreaterThan: if (fcmp_ok) return f(0) > f(1) ? 1u : 0u; return std::nullopt;
            case spv::OpFOrdGreaterThanEqual: if (fcmp_ok) return f(0) >= f(1) ? 1u : 0u; return std::nullopt;
            default: break;
            }
            (void)type;
            return std::nullopt;
        }

        bool isCommutative(uint32_t opcode) noexcept
        {
            switch (opcode)
            {
            case spv::OpIAdd:
            case spv::OpIMul:
            case spv::OpBitwiseAnd:
            case spv::OpBitwiseOr:
            case spv::OpBitwiseXor:
            case spv::OpIEqual:
            case spv::OpINotEqual:
            case spv::OpLogicalAnd:
            case spv::OpLogicalOr:
            case spv::OpLogicalEqual:
            case spv::OpLogicalNotEqual:
                return true;
            default:
                return false;
            }
        }

        // Integer / bool ops a select of two constants distributes over (select(c, K1, K2) op K3).
        bool distributesOverSelect(uint32_t opcode) noexcept
        {
            switch (opcode)
            {
            case spv::OpIAdd:
            case spv::OpISub:
            case spv::OpIMul:
            case spv::OpBitwiseAnd:
            case spv::OpBitwiseOr:
            case spv::OpBitwiseXor:
            case spv::OpShiftLeftLogical:
            case spv::OpShiftRightLogical:
            case spv::OpShiftRightArithmetic:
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
            case spv::OpNot:
                return true;
            default:
                return false;
            }
        }

        class Simplifier
        {
        public:
            explicit Simplifier(Function& fn) : fn_(fn) {}

            bool run()
            {
                bool any = false;
                for (int round = 0; round < 16; ++round)
                {
                    changed_ = false;
                    for (uint32_t b = 0; b < fn_.blocks.size(); ++b)
                    {
                        if (!fn_.blocks[b].reachable) continue;
                        // Index loop: rules may append instructions to the block.
                        for (size_t k = 0; k < fn_.blocks[b].insts.size(); ++k)
                        {
                            visit(fn_.blocks[b].insts[k]);
                        }
                        if (fn_.blocks[b].cond != 0u) fn_.blocks[b].cond = resolve(fn_.blocks[b].cond);
                    }
                    if (retypePhis()) changed_ = true;
                    if (!changed_) break;
                    any = true;
                }
                for (Inst& in : fn_.insts)
                {
                    for (uint32_t& o : in.operands) o = resolve(o);
                }
                fn_.compact();
                return any;
            }

        private:
            uint32_t resolve(uint32_t v)
            {
                while (v < alias_.size() && alias_[v] != 0u) v = alias_[v];
                return v;
            }

            void replace(uint32_t v, uint32_t with)
            {
                if (alias_.size() <= v) alias_.resize(fn_.insts.size() + 256u, 0u);
                alias_[v] = with;
                fn_.at(v).op = Op::nop;
                fn_.at(v).operands.clear();
                changed_ = true;
            }

            std::optional<uint32_t> k(uint32_t v) const { return fn_.constBits(v); }

            // A new instruction placed right before `before` in its block.
            uint32_t insertBefore(uint32_t before, Op op, Type type, std::vector<uint32_t> operands, uint32_t a = 0)
            {
                const uint32_t block = fn_.at(before).block;
                const uint32_t id = fn_.add(op, type, kNone, std::move(operands), a);
                fn_.at(id).block = block;
                auto& list = fn_.blocks[block].insts;
                list.insert(std::find(list.begin(), list.end(), before), id);
                return id;
            }

            void visit(uint32_t v)
            {
                Inst& in = fn_.at(v);
                if (in.op == Op::nop) return;
                for (uint32_t& o : in.operands) o = resolve(o);
                if (in.op == Op::phi)
                {
                    visitPhi(v);
                    return;
                }
                if (in.op == Op::spv)
                {
                    visitSpv(v);
                    return;
                }
                if (in.op == Op::any || in.op == Op::first_lane || in.op == Op::shuffle || in.op == Op::mask_bit ||
                    in.op == Op::reduce)
                {
                    visitWave(v);
                    return;
                }
                if (in.op == Op::mul_legacy)
                {
                    // Canonical form: a constant operand second.
                    if (fn_.isConstant(in.operands[0]) && !fn_.isConstant(in.operands[1]))
                    {
                        std::swap(in.operands[0], in.operands[1]);
                    }
                }
            }

            // Wave-uniform: every running invocation of the subgroup holds the same value. Conservative: phis are
            // not (a join after a per-thread branch mixes values), nor anything derived from the lane or EXEC.
            bool isUniform(uint32_t v, int depth = 0)
            {
                if (v == 0u) return false;
                const Inst& in = fn_.at(v);
                switch (in.op)
                {
                case Op::constant:
                case Op::composite:
                case Op::user_data:
                case Op::workgroup_id:
                case Op::code_word:
                case Op::ballot:
                case Op::any:
                case Op::first_lane:
                case Op::reduce:
                    return true;
                default:
                    break;
                }
                if (depth > 48) return false;
                if (const auto it = uniform_.find(v); it != uniform_.end()) return it->second;
                bool u = false;
                switch (in.op)
                {
                case Op::spv:
                case Op::glsl:
                case Op::mul_legacy:
                case Op::rdna_f32:
                    u = in.op != Op::spv || isPureSpvOp(in.a);
                    for (const uint32_t o : in.operands) u = u && isUniform(o, depth + 1);
                    break;
                case Op::shuffle:
                    u = isUniform(in.operands[1], depth + 1);
                    break;
                case Op::buf_load:
                case Op::guest_load:
                case Op::typed_load:
                    // A scalar load: the same address read by every lane (its predicate is the constant true). A
                    // typed buffer read through a VGPR index that every lane holds (buffer_load_format_x of an
                    // SGPR copy, read back with v_readfirstlane_b32) is one too.
                    u = true;
                    for (const uint32_t o : in.operands) u = u && isUniform(o, depth + 1);
                    break;
                default:
                    break;
                }
                uniform_.emplace(v, u);
                return u;
            }

            // A ballot gives a lane its own condition only from the word of the lane's half (mask_bit's a).
            uint32_t maskBitOf(uint32_t before, uint32_t word, uint32_t lane, uint32_t half)
            {
                if (const auto kw = k(word))
                {
                    if (*kw == 0u) return fn_.constB1(false);
                    if (*kw == 0xFFFFFFFFu) return fn_.constB1(true);
                }
                if (fn_.at(word).op == Op::ballot && fn_.at(word).a == half) return fn_.at(word).operands[0];
                return insertBefore(before, Op::mask_bit, kB1, {word, lane}, half);
            }

            // This lane's bit of a mask word: a ballot's own condition, and bit logic becomes b1 logic.
            void visitMaskBit(uint32_t v)
            {
                const Inst& in = fn_.at(v);
                const uint32_t w = in.operands[0];
                const uint32_t lane = in.operands[1];
                const uint32_t half = in.a;
                if (const auto kw = k(w); kw && (*kw == 0u || *kw == 0xFFFFFFFFu))
                {
                    replace(v, fn_.constB1(*kw != 0u));
                    return;
                }
                const Inst& wi = fn_.at(w);
                if (wi.op == Op::ballot && wi.a == half)
                {
                    replace(v, wi.operands[0]);
                    return;
                }
                if (wi.op != Op::spv || wi.type != kU32) return;
                switch (wi.a)
                {
                case spv::OpBitwiseAnd:
                case spv::OpBitwiseOr:
                case spv::OpBitwiseXor:
                {
                    const uint32_t x = wi.operands[0];
                    const uint32_t y = wi.operands[1];
                    const uint32_t opc = wi.a == spv::OpBitwiseAnd ? spv::OpLogicalAnd
                                         : wi.a == spv::OpBitwiseOr ? spv::OpLogicalOr
                                                                    : spv::OpLogicalNotEqual;
                    const uint32_t bx = maskBitOf(v, x, lane, half);
                    const uint32_t by = maskBitOf(v, y, lane, half);
                    replace(v, insertBefore(v, Op::spv, kB1, {bx, by}, opc));
                    return;
                }
                case spv::OpNot:
                    replace(v, notOf(v, maskBitOf(v, wi.operands[0], lane, half)));
                    return;
                case spv::OpSelect:
                {
                    const uint32_t c = wi.operands[0];
                    const uint32_t bt = maskBitOf(v, wi.operands[1], lane, half);
                    const uint32_t bf = maskBitOf(v, wi.operands[2], lane, half);
                    replace(v, insertBefore(v, Op::spv, kB1, {c, bt, bf}, spv::OpSelect));
                    return;
                }
                default:
                    return;
                }
            }

            void visitWave(uint32_t v)
            {
                Inst& in = fn_.at(v);
                switch (in.op)
                {
                case Op::any:
                {
                    const uint32_t b = in.operands[0];
                    if (k(b) || isUniform(b))
                    {
                        replace(v, b);
                        return;
                    }
                    // any(a && u) with u uniform is any(a) && u.
                    const Inst& bi = fn_.at(b);
                    if (isSpv(bi, spv::OpLogicalAnd))
                    {
                        for (int s = 0; s < 2; ++s)
                        {
                            const uint32_t u = bi.operands[static_cast<size_t>(s)];
                            const uint32_t a = bi.operands[static_cast<size_t>(1 - s)];
                            if (!isUniform(u)) continue;
                            const uint32_t any_a = insertBefore(v, Op::any, kB1, {a});
                            replace(v, insertBefore(v, Op::spv, kB1, {any_a, u}, spv::OpLogicalAnd));
                            return;
                        }
                    }
                    return;
                }
                case Op::first_lane:
                case Op::shuffle:
                    if (isUniform(in.operands[0])) replace(v, in.operands[0]);
                    return;
                case Op::reduce:
                {
                    // One lane's value (or of select(lane == l, x, 0)) is x when x is the same in every lane.
                    const Inst& s = fn_.at(in.operands[0]);
                    if (in.a == spv::OpGroupNonUniformBitwiseOr && isSpv(s, spv::OpSelect) && k(s.operands[2]) == 0u &&
                        isUniform(s.operands[1]))
                    {
                        const Inst& c = fn_.at(s.operands[0]);
                        if (isSpv(c, spv::OpIEqual) && fn_.at(c.operands[0]).op == Op::lane_id) replace(v, s.operands[1]);
                    }
                    return;
                }
                case Op::mask_bit:
                    visitMaskBit(v);
                    return;
                default:
                    return;
                }
            }

            void visitPhi(uint32_t v)
            {
                Inst& in = fn_.at(v);
                uint32_t same = 0;
                bool trivial = true;
                for (const uint32_t o : in.operands)
                {
                    if (o == v || o == same) continue;
                    if (same != 0u)
                    {
                        trivial = false;
                        break;
                    }
                    same = o;
                }
                if (trivial && same != 0u)
                {
                    replace(v, same);
                    return;
                }
                // phi(select(c_i, K1, K2)) is select(phi(c_i), K1, K2): mask words through merges become b1 phis.
                if (in.operands.empty()) return;
                uint32_t k1 = 0;
                uint32_t k2 = 0;
                std::vector<uint32_t> conds;
                for (const uint32_t o : in.operands)
                {
                    const Inst& s = fn_.at(o);
                    if (!isSpv(s, spv::OpSelect) || !fn_.isConstant(s.operands[1]) || !fn_.isConstant(s.operands[2])) return;
                    if (k1 == 0u)
                    {
                        k1 = s.operands[1];
                        k2 = s.operands[2];
                    }
                    else if (s.operands[1] != k1 || s.operands[2] != k2)
                    {
                        return;
                    }
                    conds.push_back(s.operands[0]);
                }
                const Type t = in.type;
                const uint32_t block = in.block;
                const uint32_t phi = fn_.add(Op::phi, kB1, kNone, std::move(conds));
                fn_.at(phi).block = block;
                auto& list = fn_.blocks[block].insts;
                list.insert(list.begin(), phi);
                size_t at = 0;
                // Phis this pass already replaced stay in the list as nops until the sweep; the select goes after
                // all of them, since the backend's phi copies stop at the first non-phi.
                while (at < list.size() && (fn_.at(list[at]).op == Op::phi || fn_.at(list[at]).op == Op::nop)) ++at;
                const uint32_t sel = fn_.add(Op::spv, t, kNone, {phi, k1, k2}, spv::OpSelect);
                fn_.at(sel).block = block;
                list.insert(list.begin() + static_cast<std::ptrdiff_t>(at), sel);
                replace(v, sel);
            }

            uint32_t notOf(uint32_t before, uint32_t c)
            {
                if (const auto kc = k(c)) return fn_.constB1(*kc == 0u);
                const Inst& ci = fn_.at(c);
                if (isSpv(ci, spv::OpLogicalNot)) return ci.operands[0];
                return insertBefore(before, Op::spv, kB1, {c}, spv::OpLogicalNot);
            }

            static bool combinesSelects(uint32_t opc) noexcept
            {
                return opc == spv::OpBitwiseAnd || opc == spv::OpBitwiseOr || opc == spv::OpBitwiseXor ||
                       opc == spv::OpIEqual || opc == spv::OpINotEqual;
            }

            // A b1 function of (a, b) given by its truth table: bit ((a << 1) | b) is the value there.
            uint32_t booleanOf(uint32_t before, uint32_t tt, uint32_t a, uint32_t b)
            {
                auto mk = [&](uint32_t op, uint32_t x, uint32_t y) {
                    return insertBefore(before, Op::spv, kB1, {x, y}, op);
                };
                auto no = [&](uint32_t x) { return notOf(before, x); };
                switch (tt & 0xFu)
                {
                case 0x0: return fn_.constB1(false);
                case 0xF: return fn_.constB1(true);
                case 0x8: return mk(spv::OpLogicalAnd, a, b);
                case 0x4: return mk(spv::OpLogicalAnd, a, no(b));
                case 0x2: return mk(spv::OpLogicalAnd, no(a), b);
                case 0x1: return no(mk(spv::OpLogicalOr, a, b));
                case 0xC: return a;
                case 0xA: return b;
                case 0x3: return no(a);
                case 0x5: return no(b);
                case 0xE: return mk(spv::OpLogicalOr, a, b);
                case 0xD: return mk(spv::OpLogicalOr, a, no(b));
                case 0xB: return mk(spv::OpLogicalOr, no(a), b);
                case 0x7: return no(mk(spv::OpLogicalAnd, a, b));
                case 0x6: return mk(spv::OpLogicalNotEqual, a, b);
                case 0x9: return mk(spv::OpLogicalEqual, a, b);
                }
                return 0u;
            }

            // op(select(a, A1, A2), select(b, B1, B2)) with constant arms takes at most two values X, Y: it is
            // select(f(a, b), X, Y). Returns 0 when it does not fold.
            uint32_t foldSelectPair(uint32_t v)
            {
                const Inst& in = fn_.at(v);
                const uint32_t opc = in.a;
                const Type t = in.type;
                const Inst& x = fn_.at(in.operands[0]);
                const Inst& y = fn_.at(in.operands[1]);
                if (!isSpv(x, spv::OpSelect) || !isSpv(y, spv::OpSelect) || !isInteger(x.type) || x.type != y.type) return 0u;
                const auto a1 = k(x.operands[1]);
                const auto a2 = k(x.operands[2]);
                const auto b1 = k(y.operands[1]);
                const auto b2 = k(y.operands[2]);
                if (!a1 || !a2 || !b1 || !b2) return 0u;
                const uint32_t a = x.operands[0];
                const uint32_t b = y.operands[0];
                std::array<uint32_t, 4> r{};
                for (uint32_t i = 0; i < 4u; ++i)
                {
                    const bool av = (i & 2u) != 0u;
                    const bool bv = (i & 1u) != 0u;
                    const auto f = foldConst(opc, t, {av ? *a1 : *a2, bv ? *b1 : *b2});
                    if (!f) return 0u;
                    r[i] = t == kB1 ? (*f & 1u) : *f;
                }
                if (a == b)
                {
                    // Only the diagonal is reachable.
                    const uint32_t ct = fn_.constant(t, r[3]);
                    const uint32_t cf = fn_.constant(t, r[0]);
                    return ct == cf ? ct : insertBefore(v, Op::spv, t, {a, ct, cf}, spv::OpSelect);
                }
                uint32_t xv = r[3];
                uint32_t yv = xv;
                uint32_t tt = 0;
                for (uint32_t i = 0; i < 4u; ++i)
                {
                    if (r[i] == xv)
                    {
                        tt |= 1u << i;
                    }
                    else if (yv == xv || r[i] == yv)
                    {
                        yv = r[i];
                    }
                    else
                    {
                        return 0u;
                    }
                }
                if (tt == 0xFu) return fn_.constant(t, xv);
                // Select on the rarer outcome: a && !b reads better (and folds further) than !a || b.
                if (std::popcount(tt) > 2)
                {
                    std::swap(xv, yv);
                    tt = ~tt & 0xFu;
                }
                const uint32_t f = booleanOf(v, tt, a, b);
                return insertBefore(v, Op::spv, t, {f, fn_.constant(t, xv), fn_.constant(t, yv)}, spv::OpSelect);
            }

            void visitSpv(uint32_t v)
            {
                Inst& in = fn_.at(v);
                const uint32_t opc = in.a;
                if (!isPureSpvOp(opc) || !in.lits.empty())
                {
                    if (opc == spv::OpCompositeExtract && in.lits.size() == 1u)
                    {
                        const Inst& src = fn_.at(in.operands[0]);
                        if (isSpv(src, spv::OpCompositeConstruct) && in.lits[0] < src.operands.size() &&
                            fn_.at(src.operands[in.lits[0]]).type == in.type)
                        {
                            replace(v, src.operands[in.lits[0]]);
                        }
                        else if (isSpv(src, spv::OpIAddCarry) || isSpv(src, spv::OpISubBorrow))
                        {
                            if (const uint32_t r = carryPart(v)) replace(v, r);
                        }
                    }
                    return;
                }
                auto& ops = in.operands;

                // Constant folding.
                if (in.type.lanes == 1u && in.type.scalar != Scalar::u32pair &&
                    std::all_of(ops.begin(), ops.end(), [&](uint32_t o) { return fn_.isConstant(o); }))
                {
                    if (opc == spv::OpSelect)
                    {
                        replace(v, *k(ops[0]) != 0u ? ops[1] : ops[2]);
                        return;
                    }
                    std::vector<uint32_t> kv;
                    for (const uint32_t o : ops) kv.push_back(*k(o));
                    if (const auto r = foldConst(opc, in.type, kv))
                    {
                        replace(v, fn_.constant(in.type, in.type == kB1 ? (*r & 1u) : *r));
                        return;
                    }
                }

                switch (opc)
                {
                case spv::OpBitcast:
                {
                    const uint32_t x = ops[0];
                    if (fn_.at(x).type == in.type)
                    {
                        replace(v, x);
                        return;
                    }
                    const Inst& xi = fn_.at(x);
                    if (isSpv(xi, spv::OpBitcast))
                    {
                        const uint32_t inner = xi.operands[0];
                        if (fn_.at(inner).type == in.type)
                        {
                            replace(v, inner);
                            return;
                        }
                        ops[0] = inner;
                        changed_ = true;
                    }
                    return;
                }
                case spv::OpSelect:
                {
                    uint32_t c = ops[0];
                    if (const auto kc = k(c))
                    {
                        replace(v, *kc != 0u ? ops[1] : ops[2]);
                        return;
                    }
                    if (ops[1] == ops[2])
                    {
                        replace(v, ops[1]);
                        return;
                    }
                    const Inst& ci = fn_.at(c);
                    if (isSpv(ci, spv::OpLogicalNot))
                    {
                        ops[0] = ci.operands[0];
                        std::swap(ops[1], ops[2]);
                        changed_ = true;
                        c = ops[0];
                    }
                    if (in.type == kB1)
                    {
                        const auto t = k(ops[1]);
                        const auto f = k(ops[2]);
                        if (t && f)
                        {
                            if (*t != 0u && *f == 0u) replace(v, c);
                            else if (*t == 0u && *f != 0u) replace(v, notOf(v, c));
                            return;
                        }
                        // select(c, x, false) = c && x; select(c, true, x) = c || x.
                        if (f && *f == 0u)
                        {
                            in.a = spv::OpLogicalAnd;
                            ops = {c, ops[1]};
                            changed_ = true;
                            return;
                        }
                        if (t && *t != 0u)
                        {
                            in.a = spv::OpLogicalOr;
                            ops = {c, ops[2]};
                            changed_ = true;
                            return;
                        }
                    }
                    // select(c, bitcast(x), bitcast(y)) = bitcast(select(c, x, y)) (a constant arm is reinterpreted):
                    // the bitcast then meets its inverse at the uses.
                    if (in.type.is32())
                    {
                        const Inst& ti = fn_.at(ops[1]);
                        const Inst& fi = fn_.at(ops[2]);
                        const bool tb = isSpv(ti, spv::OpBitcast) && fn_.at(ti.operands[0]).type.is32();
                        const bool fb = isSpv(fi, spv::OpBitcast) && fn_.at(fi.operands[0]).type.is32();
                        const Type from = tb ? fn_.at(ti.operands[0]).type : (fb ? fn_.at(fi.operands[0]).type : kVoid);
                        const bool t_ok = tb ? fn_.at(ti.operands[0]).type == from : ti.op == Op::constant;
                        const bool f_ok = fb ? fn_.at(fi.operands[0]).type == from : fi.op == Op::constant;
                        if ((tb || fb) && t_ok && f_ok)
                        {
                            // Copies first: interning a constant may grow the instruction array.
                            const uint32_t t_src = tb ? ti.operands[0] : 0u;
                            const uint32_t f_src = fb ? fi.operands[0] : 0u;
                            const uint32_t t_bits = ti.a;
                            const uint32_t f_bits = fi.a;
                            const Type to = in.type;
                            const uint32_t tv = tb ? t_src : fn_.constant(from, t_bits);
                            const uint32_t fv = fb ? f_src : fn_.constant(from, f_bits);
                            const uint32_t sel = insertBefore(v, Op::spv, from, {c, tv, fv}, spv::OpSelect);
                            replace(v, insertBefore(v, Op::spv, to, {sel}, spv::OpBitcast));
                            return;
                        }
                    }
                    // select(c, x, select(c, y, z)) = select(c, x, z), and the mirror case.
                    if (const Inst& fi = fn_.at(ops[2]); isSpv(fi, spv::OpSelect) && fi.operands[0] == c)
                    {
                        ops[2] = fi.operands[2];
                        changed_ = true;
                    }
                    if (const Inst& ti = fn_.at(ops[1]); isSpv(ti, spv::OpSelect) && ti.operands[0] == c)
                    {
                        ops[1] = ti.operands[1];
                        changed_ = true;
                    }
                    return;
                }
                case spv::OpLogicalNot:
                {
                    const Inst& xi = fn_.at(ops[0]);
                    if (isSpv(xi, spv::OpLogicalNot))
                    {
                        replace(v, xi.operands[0]);
                        return;
                    }
                    return;
                }
                case spv::OpLogicalAnd:
                case spv::OpLogicalOr:
                {
                    const bool is_and = opc == spv::OpLogicalAnd;
                    for (int s = 0; s < 2; ++s)
                    {
                        const uint32_t a = ops[static_cast<size_t>(s)];
                        const uint32_t b = ops[static_cast<size_t>(1 - s)];
                        if (const auto ka = k(a))
                        {
                            // and(true, b) = b, and(false, b) = false; or(false, b) = b, or(true, b) = true.
                            replace(v, ((*ka != 0u) == is_and) ? b : a);
                            return;
                        }
                        // Absorption: a && (a || x) = a, a || (a && x) = a.
                        const Inst& bi = fn_.at(b);
                        if (isSpv(bi, is_and ? spv::OpLogicalOr : spv::OpLogicalAnd) &&
                            (bi.operands[0] == a || bi.operands[1] == a))
                        {
                            replace(v, a);
                            return;
                        }
                        // a && (a && x) = a && x.
                        if (isSpv(bi, opc) && (bi.operands[0] == a || bi.operands[1] == a))
                        {
                            replace(v, b);
                            return;
                        }
                        // a && !a = false, a || !a = true.
                        if (isSpv(bi, spv::OpLogicalNot) && bi.operands[0] == a)
                        {
                            replace(v, fn_.constB1(!is_and));
                            return;
                        }
                    }
                    if (ops[0] == ops[1])
                    {
                        replace(v, ops[0]);
                        return;
                    }
                    return;
                }
                case spv::OpLogicalEqual:
                case spv::OpLogicalNotEqual:
                {
                    for (int s = 0; s < 2; ++s)
                    {
                        const uint32_t a = ops[static_cast<size_t>(s)];
                        const uint32_t b = ops[static_cast<size_t>(1 - s)];
                        if (const auto ka = k(a))
                        {
                            const bool keep = (*ka != 0u) == (opc == spv::OpLogicalEqual);
                            replace(v, keep ? b : notOf(v, b));
                            return;
                        }
                    }
                    return;
                }
                default:
                    break;
                }

                if (isInteger(in.type) || in.type == kB1)
                {
                    if (ops.size() == 2u && isInteger(fn_.at(ops[0]).type))
                    {
                        // Identities.
                        const auto k1 = k(ops[1]);
                        if (k1)
                        {
                            const bool id = ((opc == spv::OpIAdd || opc == spv::OpISub || opc == spv::OpBitwiseOr ||
                                              opc == spv::OpBitwiseXor || opc == spv::OpShiftLeftLogical ||
                                              opc == spv::OpShiftRightLogical || opc == spv::OpShiftRightArithmetic) &&
                                             *k1 == 0u) ||
                                            (opc == spv::OpBitwiseAnd && *k1 == 0xFFFFFFFFu) ||
                                            (opc == spv::OpIMul && *k1 == 1u);
                            if (id && fn_.at(ops[0]).type == in.type)
                            {
                                replace(v, ops[0]);
                                return;
                            }
                            if (opc == spv::OpBitwiseAnd && *k1 == 0u)
                            {
                                replace(v, fn_.constant(in.type, 0u));
                                return;
                            }
                        }
                        if (isCommutative(opc) && fn_.isConstant(ops[0]) && !fn_.isConstant(ops[1]))
                        {
                            std::swap(ops[0], ops[1]);
                            changed_ = true;
                        }
                    }
                    // select(c, K1, K2) op K3 = select(c, K1 op K3, K2 op K3).
                    if (distributesOverSelect(opc) && !ops.empty())
                    {
                        const Inst& s = fn_.at(ops[0]);
                        const bool other_const = ops.size() == 1u || fn_.isConstant(ops[1]);
                        if (isSpv(s, spv::OpSelect) && fn_.isConstant(s.operands[1]) && fn_.isConstant(s.operands[2]) &&
                            other_const && isInteger(s.type))
                        {
                            std::vector<uint32_t> kt{*k(s.operands[1])};
                            std::vector<uint32_t> kf{*k(s.operands[2])};
                            if (ops.size() == 2u)
                            {
                                kt.push_back(*k(ops[1]));
                                kf.push_back(*k(ops[1]));
                            }
                            const auto rt = foldConst(opc, in.type, kt);
                            const auto rf = foldConst(opc, in.type, kf);
                            if (rt && rf)
                            {
                                const Type t = in.type;
                                const uint32_t c = s.operands[0];
                                const uint32_t ct = fn_.constant(t, t == kB1 ? (*rt & 1u) : *rt);
                                const uint32_t cf = fn_.constant(t, t == kB1 ? (*rf & 1u) : *rf);
                                replace(v, insertBefore(v, Op::spv, t, {c, ct, cf}, spv::OpSelect));
                                return;
                            }
                        }
                    }
                    // Two selects of constants combined: wave masks held as words (lane 0's bit and the bits around
                    // it) become a b1 function of the two conditions.
                    if (ops.size() == 2u && combinesSelects(opc))
                    {
                        if (const uint32_t r = foldSelectPair(v))
                        {
                            replace(v, r);
                            return;
                        }
                    }
                }
                if (opc == spv::OpFNegate)
                {
                    if (const Inst& xi = fn_.at(ops[0]); isSpv(xi, spv::OpFNegate))
                    {
                        replace(v, xi.operands[0]);
                    }
                }
            }

            // A component of OpIAddCarry / OpISubBorrow that folds: both operands constant, or a carry that bounds
            // on the operands rule out (the s_getpc_b64 + s_add_u32 + s_addc_u32 address of a code table, whose high
            // word then stays the code address constant). 0 when it does not fold.
            uint32_t carryPart(uint32_t v)
            {
                const Inst& in = fn_.at(v);
                const Inst& src = fn_.at(in.operands[0]);
                const bool add = isSpv(src, spv::OpIAddCarry);
                const uint32_t a = src.operands[0];
                const uint32_t b = src.operands[1];
                const bool high = in.lits[0] == 1u;
                if (const auto ka = k(a), kb = k(b); ka && kb)
                {
                    const uint32_t r = high ? ((add ? (*ka + *kb < *ka) : (*ka < *kb)) ? 1u : 0u)
                                            : (add ? *ka + *kb : *ka - *kb);
                    return fn_.constant(in.type, r);
                }
                const bool no_carry = add ? static_cast<uint64_t>(upperBound(a)) + upperBound(b) <= 0xFFFFFFFFull
                                          : k(b) == 0u;
                if (!no_carry) return 0u;
                if (high) return fn_.constant(in.type, 0u);
                if (k(b) == 0u) return a;
                if (add && k(a) == 0u) return b;
                // The pair goes away once its carry is folded.
                return insertBefore(v, Op::spv, in.type, {a, b}, add ? spv::OpIAdd : spv::OpISub);
            }

            // An upper bound of an integer value from the bits its operations can set.
            uint32_t upperBound(uint32_t v, int depth = 0)
            {
                const Inst& in = fn_.at(v);
                if (const auto kv = k(v)) return *kv;
                if (depth > 12 || !(in.op == Op::spv || in.op == Op::glsl) || in.operands.empty()) return 0xFFFFFFFFu;
                if (const auto it = bounds_.find(v); it != bounds_.end()) return it->second;
                auto ub = [&](size_t i) { return static_cast<uint64_t>(upperBound(in.operands[i], depth + 1)); };
                auto shift = [&]() -> std::optional<uint32_t> {
                    const auto s = in.operands.size() > 1u ? k(in.operands[1]) : std::nullopt;
                    return s && *s < 32u ? s : std::nullopt;
                };
                uint64_t r = 0xFFFFFFFFull;
                if (in.op == Op::glsl)
                {
                    if (in.a == GLSLstd450UMin && in.operands.size() == 2u) r = std::min(ub(0), ub(1));
                    else if (in.a == GLSLstd450UMax && in.operands.size() == 2u) r = std::max(ub(0), ub(1));
                }
                else
                {
                    switch (in.a)
                    {
                    case spv::OpBitwiseAnd: r = std::min(ub(0), ub(1)); break;
                    case spv::OpBitwiseOr:
                    case spv::OpBitwiseXor: r = std::bit_ceil(std::max(ub(0), ub(1)) + 1u) - 1u; break;
                    case spv::OpIAdd: r = ub(0) + ub(1); break;
                    case spv::OpIMul: r = ub(0) * ub(1); break;
                    case spv::OpShiftRightLogical:
                        if (const auto s = shift()) r = ub(0) >> *s;
                        break;
                    case spv::OpShiftLeftLogical:
                        if (const auto s = shift()) r = ub(0) << *s;
                        break;
                    case spv::OpBitFieldUExtract:
                        if (const auto c = k(in.operands[2]); c && *c < 32u) r = (1ull << *c) - 1u;
                        break;
                    case spv::OpSelect: r = std::max(ub(1), ub(2)); break;
                    case spv::OpCompositeExtract:
                    {
                        const Inst& src = fn_.at(in.operands[0]);
                        if (in.lits.size() == 1u && in.lits[0] == 1u &&
                            (isSpv(src, spv::OpIAddCarry) || isSpv(src, spv::OpISubBorrow)))
                        {
                            r = 1u;
                        }
                        break;
                    }
                    default: break;
                    }
                }
                const auto bound = static_cast<uint32_t>(std::min<uint64_t>(r, 0xFFFFFFFFull));
                bounds_.emplace(v, bound);
                return bound;
            }

            // Data-carrying operand positions of a web member: every phi operand, a select's two arms.
            bool isWebNode(const Inst& in) const { return (in.op == Op::phi || isSpv(in, spv::OpSelect)) && in.type.is32(); }
            static size_t firstData(const Inst& in) { return in.op == Op::phi ? 0u : 1u; }

            // Webs of phis and selects whose values only ever pass through as another type (an f32 that the u32
            // register default carried across a merge or a select on EXEC) take that type: the bitcasts around
            // them go away.
            bool retypePhis()
            {
                // Uses of web candidates: (user, operand index).
                std::unordered_map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>> uses;
                for (uint32_t b = 0; b < fn_.blocks.size(); ++b)
                {
                    if (!fn_.blocks[b].reachable) continue;
                    for (const uint32_t v : fn_.blocks[b].insts)
                    {
                        const auto& ops = fn_.at(v).operands;
                        for (uint32_t i = 0; i < ops.size(); ++i)
                        {
                            const uint32_t o = resolve(ops[i]);
                            if (isWebNode(fn_.at(o))) uses[o].emplace_back(v, i);
                        }
                    }
                }
                bool any = false;
                std::unordered_set<uint32_t> done;
                for (const auto& [start, _] : uses)
                {
                    if (done.contains(start) || fn_.at(start).op != Op::phi) continue;
                    const Type from = fn_.at(start).type;
                    std::vector<uint32_t> web{start};
                    std::unordered_set<uint32_t> in_web{start};
                    std::optional<Type> to;
                    bool ok = true;
                    auto want = [&](Type t) {
                        if (!to) to = t;
                        else if (*to != t) ok = false;
                    };
                    auto join = [&](uint32_t n) {
                        if (fn_.at(n).type != from) ok = false;
                        else if (in_web.insert(n).second) web.push_back(n);
                    };
                    for (size_t i = 0; i < web.size() && ok; ++i)
                    {
                        const uint32_t p = web[i];
                        done.insert(p);
                        const Inst& pi = fn_.at(p);
                        for (size_t j = firstData(pi); j < pi.operands.size(); ++j)
                        {
                            const uint32_t o = resolve(pi.operands[j]);
                            const Inst& oi = fn_.at(o);
                            if (isWebNode(oi))
                            {
                                join(o);
                                continue;
                            }
                            if (isSpv(oi, spv::OpBitcast)) want(fn_.at(oi.operands[0]).type);
                            else if (oi.op != Op::constant && oi.op != Op::undef) ok = false;
                        }
                        const auto it = uses.find(p);
                        if (it == uses.end()) continue;
                        for (const auto& [u, idx] : it->second)
                        {
                            const Inst& ui = fn_.at(u);
                            if (isWebNode(ui) && idx >= firstData(ui))
                            {
                                join(u);
                                continue;
                            }
                            if (isSpv(ui, spv::OpBitcast)) want(ui.type);
                            else ok = false;
                        }
                    }
                    if (!ok || !to || !to->is32() || *to == from) continue;
                    // Retype: operands lose their bitcast (or become the constant of the new type), uses lose theirs.
                    for (const uint32_t p : web)
                    {
                        fn_.at(p).type = *to;
                        const size_t n = fn_.at(p).operands.size();
                        for (size_t i = firstData(fn_.at(p)); i < n; ++i)
                        {
                            const uint32_t o = resolve(fn_.at(p).operands[i]);
                            uint32_t r = o;
                            if (!in_web.contains(o))
                            {
                                const Op oop = fn_.at(o).op;
                                if (isSpv(fn_.at(o), spv::OpBitcast)) r = fn_.at(o).operands[0];
                                else if (oop == Op::constant) r = fn_.constant(*to, fn_.at(o).a);
                                else r = fn_.add(Op::undef, *to, kNone);
                            }
                            fn_.at(p).operands[i] = r;
                        }
                    }
                    for (const uint32_t p : web)
                    {
                        const auto it = uses.find(p);
                        if (it == uses.end()) continue;
                        for (const auto& [u, idx] : it->second)
                        {
                            if (!in_web.contains(u) && isSpv(fn_.at(u), spv::OpBitcast)) replace(u, p);
                        }
                    }
                    any = true;
                }
                return any;
            }

            Function& fn_;
            std::vector<uint32_t> alias_{};
            std::unordered_map<uint32_t, bool> uniform_{};
            std::unordered_map<uint32_t, uint32_t> bounds_{};
            bool changed_{false};
        };

        void collectFacts(const Function& fn, uint32_t v, bool value, std::unordered_map<uint32_t, bool>& facts)
        {
            if (fn.isConstant(v) || facts.contains(v)) return;
            facts.emplace(v, value);
            const Inst& in = fn.at(v);
            if (in.op != Op::spv) return;
            if (in.a == spv::OpLogicalNot) collectFacts(fn, in.operands[0], !value, facts);
            else if (in.a == spv::OpLogicalAnd && value)
            {
                collectFacts(fn, in.operands[0], true, facts);
                collectFacts(fn, in.operands[1], true, facts);
            }
            else if (in.a == spv::OpLogicalOr && !value)
            {
                collectFacts(fn, in.operands[0], false, facts);
                collectFacts(fn, in.operands[1], false, facts);
            }
        }

        void markReachable(Function& fn)
        {
            std::vector<uint8_t> seen(fn.blocks.size(), 0u);
            std::vector<uint32_t> stack{0u};
            seen[0] = 1u;
            while (!stack.empty())
            {
                const uint32_t b = stack.back();
                stack.pop_back();
                for (const uint32_t s : fn.blocks[b].succ)
                {
                    if (s != kNone && seen[s] == 0u)
                    {
                        seen[s] = 1u;
                        stack.push_back(s);
                    }
                }
            }
            for (uint32_t b = 0; b < fn.blocks.size(); ++b)
            {
                Block& blk = fn.blocks[b];
                if (seen[b] != 0u || !blk.reachable) continue;
                blk.reachable = false;
                const auto succ = blk.succ;
                for (const uint32_t s : succ)
                {
                    if (s != kNone) fn.removeEdge(b, s);
                }
                for (const uint32_t v : blk.insts) fn.at(v).op = Op::nop;
                blk.insts.clear();
                blk.cond = 0;
            }
        }
    } // namespace

    bool simplify(Function& fn) { return Simplifier(fn).run(); }

    bool propagateBranchFacts(Function& fn)
    {
        const Dominators dom(fn);
        bool any = false;
        for (const uint32_t b : dom.rpo)
        {
            const Block& blk = fn.blocks[b];
            if (blk.succ[1] == kNone || blk.cond == 0u || fn.isConstant(blk.cond)) continue;
            for (int side = 0; side < 2; ++side)
            {
                const uint32_t s = blk.succ[static_cast<size_t>(side)];
                if (fn.blocks[s].preds.size() != 1u) continue;
                std::unordered_map<uint32_t, bool> facts;
                collectFacts(fn, blk.cond, side == 0, facts);
                std::vector<uint32_t> stack{s};
                while (!stack.empty())
                {
                    const uint32_t d = stack.back();
                    stack.pop_back();
                    Block& db = fn.blocks[d];
                    for (const uint32_t v : db.insts)
                    {
                        for (uint32_t& o : fn.at(v).operands)
                        {
                            if (const auto it = facts.find(o); it != facts.end())
                            {
                                o = fn.constB1(it->second);
                                any = true;
                            }
                        }
                    }
                    if (const auto it = facts.find(db.cond); db.cond != 0u && it != facts.end())
                    {
                        db.cond = fn.constB1(it->second);
                        any = true;
                    }
                    // Phi operands flowing out of the region are read at the end of its blocks.
                    for (const uint32_t j : db.succ)
                    {
                        if (j == kNone) continue;
                        const auto& preds = fn.blocks[j].preds;
                        for (size_t i = 0; i < preds.size(); ++i)
                        {
                            if (preds[i] != d) continue;
                            for (const uint32_t v : fn.blocks[j].insts)
                            {
                                Inst& in = fn.at(v);
                                if (in.op != Op::phi) continue;
                                if (const auto it = facts.find(in.operands[i]); it != facts.end())
                                {
                                    in.operands[i] = fn.constB1(it->second);
                                    any = true;
                                }
                            }
                        }
                    }
                    for (const uint32_t c : dom.children[d]) stack.push_back(c);
                }
            }
        }
        return any;
    }

    bool foldBranches(Function& fn)
    {
        bool any = false;
        for (uint32_t b = 0; b < fn.blocks.size(); ++b)
        {
            Block& blk = fn.blocks[b];
            if (!blk.reachable || blk.succ[1] == kNone) continue;
            const auto kc = fn.constBits(blk.cond);
            if (!kc) continue;
            const uint32_t dead = (*kc != 0u) ? blk.succ[1] : blk.succ[0];
            fn.removeEdge(b, dead);
            // removeEdge keeps the other successor in succ[0].
            any = true;
        }
        if (any) markReachable(fn);
        return any;
    }

    namespace
    {
        bool isMemoryRead(Op op) noexcept { return op == Op::guest_load || op == Op::buf_load || op == Op::typed_load; }

        // Instructions after which a load of buffer, guest or image memory may read something else.
        bool writesMemory(const Inst& in) noexcept
        {
            switch (in.op)
            {
            case Op::buf_store:
            case Op::buf_atomic:
            case Op::typed_store:
            case Op::guest_store:
            case Op::memory_barrier:
            case Op::barrier:
                return true;
            case Op::image: return (in.d & kWritesMemory) != 0u;
            default: return false;
            }
        }

        // Memory state numbers: two loads of the same address with the same number read the same value, because
        // no write of this invocation (and no barrier) can lie between them. A block starts with the number its
        // predecessors agree on (found optimistically over loops), or with one of its own where they differ; each
        // write starts a new number.
        class MemoryVersions
        {
        public:
            MemoryVersions(const Function& fn, const Dominators& dom)
            {
                const auto n = static_cast<uint32_t>(fn.blocks.size());
                std::vector<uint32_t> in(n, kUnknown);
                out_.assign(n, kUnknown);
                bool changed = true;
                while (changed)
                {
                    changed = false;
                    for (const uint32_t b : dom.rpo)
                    {
                        uint32_t v = b == 0u ? 0u : kUnknown;
                        for (const uint32_t p : fn.blocks[b].preds)
                        {
                            const uint32_t o = out_[p];
                            if (o == kUnknown) continue;
                            v = (v == kUnknown || v == o) ? o : kJoin | b;
                        }
                        if (v == kUnknown || v == in[b]) continue;
                        // A number never comes back from a join: the iteration only moves up the lattice.
                        if (in[b] != kUnknown) v = kJoin | b;
                        if (v == in[b]) continue;
                        in[b] = v;
                        for (const uint32_t i : fn.blocks[b].insts)
                        {
                            if (writesMemory(fn.at(i))) v = i;
                        }
                        out_[b] = v;
                        changed = true;
                    }
                }
                // Per instruction: the number in effect where it runs.
                at_.assign(fn.insts.size(), kUnknown);
                for (const uint32_t b : dom.rpo)
                {
                    uint32_t v = in[b];
                    for (const uint32_t i : fn.blocks[b].insts)
                    {
                        at_[i] = v;
                        if (writesMemory(fn.at(i))) v = i;
                    }
                }
            }

            uint32_t at(uint32_t v) const noexcept { return v < at_.size() ? at_[v] : kUnknown; }

        private:
            static constexpr uint32_t kUnknown = UINT32_MAX;
            static constexpr uint32_t kJoin = 0x80000000u; // | block: the number a join of differing ones starts
            std::vector<uint32_t> out_{};
            std::vector<uint32_t> at_{};
        };
    } // namespace

    bool valueNumber(Function& fn)
    {
        const Dominators dom(fn);
        const MemoryVersions memory(fn, dom);
        auto movable = [&](const Inst& in) {
            switch (in.op)
            {
            case Op::spv: return isPureSpvOp(in.a);
            case Op::glsl:
            case Op::mul_legacy:
            case Op::rdna_f32:
            case Op::user_data:
            case Op::vertex_id:
            case Op::instance_id:
            case Op::vertex_attr:
            case Op::frag_coord:
            case Op::front_facing:
            case Op::helper:
            case Op::sample_id:
            case Op::sample_mask_in:
            case Op::bary:
            case Op::attr:
            case Op::attr_vertex:
            case Op::code_word:
            case Op::local_id:
            case Op::workgroup_id:
            case Op::lane_id:
            case Op::mask_bit:
                return true;
            case Op::ballot:
            case Op::any:
            case Op::first_lane:
            case Op::shuffle:
            case Op::reduce:
                return true; // keyed by block below: the invocations active in one block are the same
            case Op::guest_load: return (in.b & kGuestCoherent) == 0u; // keyed by memory version below
            case Op::buf_load:
            case Op::typed_load: return (in.d & kCoherentRead) == 0u;
            default:
                return false;
            }
        };
        struct Key
        {
            Op op;
            Type type;
            uint32_t a, b, c, d;
            std::vector<uint32_t> operands;
            std::vector<uint32_t> lits;
            bool operator==(const Key&) const = default;
        };
        struct Hash
        {
            size_t operator()(const Key& k) const noexcept
            {
                // The operand count keeps operands and literals apart.
                const std::array<uint32_t, 7> head{static_cast<uint32_t>(k.op),
                                                   static_cast<uint32_t>(k.type.scalar) | (static_cast<uint32_t>(k.type.lanes) << 8),
                                                   k.a, k.b, k.c, k.d, static_cast<uint32_t>(k.operands.size())};
                const uint64_t h = fnv1a(k.operands, fnv1a(head));
                return static_cast<size_t>(fnv1a(k.lits, h));
            }
        };
        std::unordered_map<Key, uint32_t, Hash> table;
        std::vector<uint32_t> alias(fn.insts.size(), 0u);
        auto res = [&](uint32_t v) {
            while (v < alias.size() && alias[v] != 0u) v = alias[v];
            return v;
        };
        bool any = false;
        // Iterative dominator-tree walk with scoped insertions.
        struct Frame
        {
            uint32_t block;
            size_t child;
            std::vector<const Key*> added;
        };
        std::vector<Frame> stack;
        std::vector<std::vector<Key>> keys_of(fn.blocks.size());
        auto enter = [&](uint32_t b) {
            Frame f{b, 0u, {}};
            for (const uint32_t v : fn.blocks[b].insts)
            {
                Inst& in = fn.at(v);
                if (in.op == Op::nop) continue;
                for (uint32_t& o : in.operands) o = res(o);
                if (!movable(in)) continue;
                Key k{in.op, in.type, in.a, in.b, in.c, in.d, in.operands, in.lits};
                if (isWaveOp(in.op)) k.lits.assign(1u, in.block);
                if (isMemoryRead(in.op)) k.lits.assign(1u, memory.at(v));
                if (in.op == Op::spv && isCommutative(in.a) && k.operands.size() == 2u && k.operands[0] > k.operands[1])
                {
                    std::swap(k.operands[0], k.operands[1]);
                }
                if (const auto it = table.find(k); it != table.end())
                {
                    alias[v] = it->second;
                    in.op = Op::nop;
                    in.operands.clear();
                    any = true;
                    continue;
                }
                const auto [it, ok] = table.emplace(std::move(k), v);
                f.added.push_back(&it->first);
            }
            stack.push_back(std::move(f));
        };
        if (!fn.blocks.empty()) enter(0u);
        while (!stack.empty())
        {
            Frame& f = stack.back();
            if (f.child < dom.children[f.block].size())
            {
                const uint32_t c = dom.children[f.block][f.child++];
                enter(c);
                continue;
            }
            for (const Key* k : f.added) table.erase(table.find(*k));
            stack.pop_back();
        }
        for (Inst& in : fn.insts)
        {
            for (uint32_t& o : in.operands) o = res(o);
        }
        for (Block& b : fn.blocks)
        {
            if (b.cond != 0u) b.cond = res(b.cond);
        }
        fn.compact();
        return any;
    }

    namespace
    {
        // Operand 0 of these is the predicate: their access or effect, and any operand they read, is only where it
        // holds (the backend branches around them).
        bool guardedAccess(Op op) noexcept
        {
            switch (op)
            {
            case Op::buf_load:
            case Op::lds_load:
            case Op::guest_load:
            case Op::bvh:
            case Op::buf_store:
            case Op::buf_atomic:
            case Op::image:
            case Op::output:
            case Op::lds_store:
            case Op::lds_atomic:
            case Op::guest_store:
                return true;
            default:
                return false;
            }
        }

        // Operand i of `in` is (part of) the address of its memory access.
        bool addressOperand(const Inst& in, uint32_t i) noexcept
        {
            const size_t n = in.operands.size();
            switch (in.op)
            {
            case Op::buf_load: return i == 1u || i == 2u;
            case Op::buf_store: return i == 1u || i == 3u;
            case Op::buf_atomic: return i == 1u || i == 4u;
            case Op::lds_load:
            case Op::lds_store:
            case Op::lds_atomic: return i == 1u;
            case Op::guest_load:
            case Op::guest_store: return i >= 1u && i <= 4u;
            case Op::typed_load: return i >= 1u && i < n;
            case Op::typed_store: return (i >= 1u && i <= 3u) || (n > 8u && i == 8u);
            default: return false;
            }
        }

        // Where a value is read: in no execution (never), in any, or only in executions where each of a few b1
        // values holds, the instances of them current where the value is defined.
        struct Demand
        {
            static constexpr size_t kMax = 6u;
            bool never{true};
            uint8_t n{0};
            std::array<uint32_t, kMax> facts{};

            static Demand always() noexcept { return Demand{false, 0u, {}}; }
            bool isAlways() const noexcept { return !never && n == 0u; }
            bool operator==(const Demand& o) const noexcept
            {
                return never == o.never && n == o.n && std::equal(facts.begin(), facts.begin() + n, o.facts.begin());
            }
            void add(uint32_t f) noexcept
            {
                if (n == kMax || std::find(facts.begin(), facts.begin() + n, f) != facts.begin() + n) return;
                facts[n++] = f;
            }
        };

        // A select whose result is read only where its condition holds is its true side there. Demand follows uses
        // back from effects, branch conditions and wave operations, which read their operands wherever they run:
        // where the conditions of the branches into their block hold. The false side of a select is not read where
        // the condition holds, the true side only there, and an effect reads its operands where its predicate
        // holds.
        class SelectDemand
        {
        public:
            explicit SelectDemand(Function& fn) : fn_(fn), dom_(fn)
            {
                pos_.assign(fn.insts.size(), 0u);
                block_.assign(fn.insts.size(), kNone);
                block_facts_.assign(fn.blocks.size(), {});
                for (const uint32_t b : dom_.rpo)
                {
                    uint32_t i = 0;
                    for (const uint32_t v : fn.blocks[b].insts)
                    {
                        pos_[v] = i++;
                        block_[v] = b;
                    }
                    // The branch into a block with one predecessor decides its condition for every block the
                    // block dominates (nearest first).
                    if (b == 0u) continue;
                    auto& facts = block_facts_[b];
                    const auto& preds = fn.blocks[b].preds;
                    if (preds.size() == 1u)
                    {
                        const Block& p = fn.blocks[preds[0]];
                        if (p.succ[1] != kNone && p.succ[0] != p.succ[1] && !fn.isConstant(p.cond))
                        {
                            if (p.succ[0] == b) facts.push_back(p.cond);
                            else if (const Inst& c = fn.at(p.cond); isSpv(c, spv::OpLogicalNot)) facts.push_back(c.operands[0]);
                        }
                    }
                    for (const uint32_t f : block_facts_[dom_.idom[b]])
                    {
                        if (facts.size() == Demand::kMax) break;
                        facts.push_back(f);
                    }
                }
            }

            bool run()
            {
                const size_t n = fn_.insts.size();
                std::vector<std::vector<std::pair<uint32_t, uint32_t>>> uses(n);
                std::unordered_map<uint32_t, std::vector<uint32_t>> cond_of;
                std::vector<uint32_t> work;
                bool selects = false;
                for (const uint32_t b : dom_.rpo)
                {
                    const Block& blk = fn_.blocks[b];
                    if (blk.succ[1] != kNone && blk.cond != 0u && block_[blk.cond] != kNone) cond_of[blk.cond].push_back(b);
                    for (const uint32_t v : blk.insts)
                    {
                        const Inst& in = fn_.at(v);
                        selects = selects || isSpv(in, spv::OpSelect);
                        for (uint32_t i = 0; i < in.operands.size(); ++i)
                        {
                            if (block_[in.operands[i]] != kNone) uses[in.operands[i]].emplace_back(v, i);
                        }
                        work.push_back(v);
                    }
                }
                if (!selects) return false;
                demand_.assign(n, Demand{});
                std::vector<uint8_t> queued(n, 1u);
                // Each update weakens a demand; the bound only guards against a cycle of equivalent fact lists.
                size_t budget = 64u * work.size() + 1024u;
                while (!work.empty())
                {
                    if (budget-- == 0u) return false;
                    const uint32_t x = work.back();
                    work.pop_back();
                    queued[x] = 0u;
                    Demand d = demand_[x];
                    if (const auto it = cond_of.find(x); it != cond_of.end())
                    {
                        for (const uint32_t b : it->second) d = join(d, transfer(Demand::always(), x, b));
                    }
                    for (const auto& [u, i] : uses[x])
                    {
                        if (d.isAlways()) break;
                        d = join(d, contribution(x, u, i));
                    }
                    if (d == demand_[x]) continue;
                    demand_[x] = d;
                    for (const uint32_t o : fn_.at(x).operands)
                    {
                        if (block_[o] != kNone && queued[o] == 0u)
                        {
                            queued[o] = 1u;
                            work.push_back(o);
                        }
                    }
                }
                const std::vector<uint8_t> address = fn_.keep_address_selects ? addressValues() : std::vector<uint8_t>{};
                std::unordered_map<uint32_t, uint32_t> to;
                for (const uint32_t b : dom_.rpo)
                {
                    for (const uint32_t v : fn_.blocks[b].insts)
                    {
                        const Inst& in = fn_.at(v);
                        const Demand& d = demand_[v];
                        if (isSpv(in, spv::OpSelect) && fn_.at(in.operands[0]).type == kB1 && !d.never &&
                            (address.empty() || address[v] == 0u) && holds(d, in.operands[0]))
                        {
                            to.emplace(v, in.operands[1]);
                        }
                    }
                }
                if (to.empty()) return false;
                auto resolve = [&](uint32_t v) {
                    for (auto it = to.find(v); it != to.end(); it = to.find(v)) v = it->second;
                    return v;
                };
                for (const uint32_t b : dom_.rpo)
                {
                    for (const uint32_t v : fn_.blocks[b].insts)
                    {
                        for (uint32_t& o : fn_.at(v).operands) o = resolve(o);
                    }
                    if (fn_.blocks[b].cond != 0u) fn_.blocks[b].cond = resolve(fn_.blocks[b].cond);
                }
                for (const auto& [v, _] : to)
                {
                    fn_.at(v).op = Op::nop;
                    fn_.at(v).operands.clear();
                }
                fn_.compact();
                return true;
            }

        private:
            static constexpr int kDepth = 8;

            // Values a memory access computes its address from (Function::keep_address_selects): its address
            // operands and the pure instructions that compute them.
            std::vector<uint8_t> addressValues() const
            {
                std::vector<uint8_t> address(fn_.insts.size(), 0u);
                std::vector<uint32_t> work;
                auto mark = [&](uint32_t v) {
                    if (block_[v] == kNone || address[v] != 0u) return;
                    address[v] = 1u;
                    work.push_back(v);
                };
                for (const uint32_t b : dom_.rpo)
                {
                    for (const uint32_t v : fn_.blocks[b].insts)
                    {
                        const Inst& in = fn_.at(v);
                        for (uint32_t i = 0; i < in.operands.size(); ++i)
                        {
                            if (addressOperand(in, i)) mark(in.operands[i]);
                        }
                    }
                }
                while (!work.empty())
                {
                    const Inst& in = fn_.at(work.back());
                    work.pop_back();
                    if (in.op == Op::phi || hasSideEffects(in)) continue;
                    if (in.op == Op::spv && !isPureSpvOp(in.a)) continue;
                    for (const uint32_t o : in.operands) mark(o);
                }
                return address;
            }

            // `a` holding means `b` holds.
            bool implies(uint32_t a, uint32_t b, int depth = 0) const
            {
                if (a == b) return true;
                if (const auto k = fn_.constBits(b); k && *k != 0u) return true;
                if (const auto k = fn_.constBits(a); k && *k == 0u) return true;
                if (depth > kDepth) return false;
                const Inst& ia = fn_.at(a);
                const Inst& ib = fn_.at(b);
                if (isSpv(ib, spv::OpLogicalAnd))
                {
                    return implies(a, ib.operands[0], depth + 1) && implies(a, ib.operands[1], depth + 1);
                }
                if (isSpv(ia, spv::OpLogicalAnd))
                {
                    return implies(ia.operands[0], b, depth + 1) || implies(ia.operands[1], b, depth + 1);
                }
                if (isSpv(ia, spv::OpLogicalOr))
                {
                    return implies(ia.operands[0], b, depth + 1) && implies(ia.operands[1], b, depth + 1);
                }
                if (isSpv(ib, spv::OpLogicalOr))
                {
                    return implies(a, ib.operands[0], depth + 1) || implies(a, ib.operands[1], depth + 1);
                }
                return false;
            }

            // Wherever `d` reads, `c` holds.
            bool holds(const Demand& d, uint32_t c, int depth = 0) const
            {
                if (d.never) return true;
                if (const Inst& ic = fn_.at(c); depth < kDepth && isSpv(ic, spv::OpLogicalAnd))
                {
                    return holds(d, ic.operands[0], depth + 1) && holds(d, ic.operands[1], depth + 1);
                }
                for (uint8_t k = 0; k < d.n; ++k)
                {
                    if (implies(d.facts[k], c)) return true;
                }
                return false;
            }

            // The facts both demands have.
            Demand join(const Demand& a, const Demand& b) const
            {
                if (a.never || a == b) return b;
                if (b.never) return a;
                Demand r = Demand::always();
                for (uint8_t k = 0; k < a.n; ++k)
                {
                    if (holds(b, a.facts[k])) r.add(a.facts[k]);
                }
                for (uint8_t k = 0; k < b.n; ++k)
                {
                    if (holds(a, b.facts[k])) r.add(b.facts[k]);
                }
                return r;
            }

            // The instance of condition `c` current at `x` is the one current at every use of `x` when its
            // definition dominates x's: a path from x through c to a use that does not pass x again would reach
            // the use without passing x.
            bool dominatesDef(uint32_t c, uint32_t x) const
            {
                const uint32_t bc = block_[c];
                if (bc == kNone) return false;
                const uint32_t bx = block_[x];
                if (bc != bx) return dom_.dominates(bc, bx);
                return pos_[c] < pos_[x] || (fn_.at(c).op == Op::phi && fn_.at(x).op == Op::phi);
            }

            // Fact `c` of a use, as facts of `x`: itself, or the parts of an `and` defined before x (EXEC narrowed
            // by a later compare holds only where the EXEC x was written under holds).
            void addFact(Demand& d, uint32_t c, uint32_t x, int depth = 0) const
            {
                if (const auto k = fn_.constBits(c))
                {
                    if (*k == 0u) d = Demand{};
                    return;
                }
                if (dominatesDef(c, x))
                {
                    d.add(c);
                    return;
                }
                if (const Inst& in = fn_.at(c); depth < kDepth && isSpv(in, spv::OpLogicalAnd))
                {
                    addFact(d, in.operands[0], x, depth + 1);
                    if (!d.never) addFact(d, in.operands[1], x, depth + 1);
                }
            }

            // Demand `d` of a use in block `at` (with `extra` holding there too, if nonzero), as a demand of `x`.
            Demand transfer(const Demand& d, uint32_t x, uint32_t at, uint32_t extra = 0u) const
            {
                if (d.never) return d;
                Demand r = Demand::always();
                if (extra != 0u) addFact(r, extra, x);
                for (uint8_t k = 0; k < d.n && !r.never; ++k) addFact(r, d.facts[k], x);
                for (const uint32_t f : block_facts_[at])
                {
                    if (r.never) break;
                    addFact(r, f, x);
                }
                return r;
            }

            Demand contribution(uint32_t x, uint32_t u, uint32_t i) const
            {
                const Inst& in = fn_.at(u);
                const Demand& d = demand_[u];
                if (d.never && !hasSideEffects(in)) return d;
                const uint32_t at = block_[u];
                switch (in.op)
                {
                case Op::phi:
                {
                    // Read at the end of the predecessor. A b1 phi of the phi's block holds the instance its block
                    // entry makes, not the one current where the predecessor branches.
                    Demand r = d;
                    r.n = 0;
                    for (uint8_t k = 0; k < d.n; ++k)
                    {
                        if (block_[d.facts[k]] != at) r.add(d.facts[k]);
                    }
                    return transfer(r, x, fn_.blocks[at].preds[i]);
                }
                case Op::glsl:
                case Op::mul_legacy:
                case Op::rdna_f32:
                case Op::retype:
                case Op::composite:
                case Op::mask_bit:
                    return transfer(d, x, at);
                case Op::spv:
                    if (in.a == spv::OpSelect && i != 0u && fn_.at(in.operands[0]).type == kB1)
                    {
                        // The false side is read only where the condition does not hold.
                        if (i == 2u) return holds(d, in.operands[0]) ? Demand{} : transfer(d, x, at);
                        return transfer(d, x, at, in.operands[0]);
                    }
                    if (isPureSpvOp(in.a)) return transfer(d, x, at);
                    break;
                case Op::image:
                    // Implicit derivatives read the coordinates of the other invocations of the quad (which run
                    // the block as well).
                    if (fn_.images[in.a].implicit_lod || fn_.derivatives) return transfer(Demand::always(), x, at);
                    break;
                default:
                    break;
                }
                // A memory access is made wherever it runs and its predicate holds, whether its result is read or
                // not: an address is read there (a select may keep it in bounds where the result is not used).
                if (guardedAccess(in.op) && i != 0u) return transfer(Demand::always(), x, at, in.operands[0]);
                // Wave operations read the operand of every invocation running them, which reached the block too.
                return transfer(Demand::always(), x, at);
            }

            Function& fn_;
            const Dominators dom_;
            std::vector<uint32_t> pos_{};
            std::vector<uint32_t> block_{};
            std::vector<std::vector<uint32_t>> block_facts_{};
            std::vector<Demand> demand_{};
        };
    } // namespace

    bool foldUnreadSelectSides(Function& fn) { return SelectDemand(fn).run(); }

    bool eliminateDeadCode(Function& fn)
    {
        std::vector<uint8_t> live(fn.insts.size(), 0u);
        std::vector<uint32_t> work;
        auto mark = [&](uint32_t v) {
            if (v != 0u && live[v] == 0u)
            {
                live[v] = 1u;
                work.push_back(v);
            }
        };
        for (const Block& b : fn.blocks)
        {
            if (!b.reachable) continue;
            for (const uint32_t v : b.insts)
            {
                if (hasSideEffects(fn.at(v))) mark(v);
            }
            if (b.succ[1] != kNone) mark(b.cond);
        }
        while (!work.empty())
        {
            const uint32_t v = work.back();
            work.pop_back();
            for (const uint32_t o : fn.at(v).operands) mark(o);
        }
        bool any = false;
        for (Block& b : fn.blocks)
        {
            for (const uint32_t v : b.insts)
            {
                if (live[v] == 0u && fn.at(v).op != Op::nop)
                {
                    fn.at(v).op = Op::nop;
                    fn.at(v).operands.clear();
                    any = true;
                }
            }
        }
        fn.compact();
        return any;
    }

    bool foldCodeChecks(Function& fn)
    {
        bool any = false;
        std::vector<uint32_t> stack;
        std::vector<uint8_t> seen;
        for (const Block& b : fn.blocks)
        {
            if (!b.reachable) continue;
            for (const uint32_t v : b.insts)
            {
                Inst& in = fn.at(v);
                if (in.op != Op::spv || (in.d & kCodeCheck) == 0u) continue;
                // Does the word reach the code address constant through any chain of operands?
                seen.assign(fn.insts.size(), 0u);
                stack.assign(1u, in.operands[0]);
                bool maybe = false;
                size_t budget = 4096;
                while (!stack.empty())
                {
                    const uint32_t x = stack.back();
                    stack.pop_back();
                    if (x == 0u || seen[x] != 0u) continue;
                    seen[x] = 1u;
                    // Only integer data carries an address word (not the conditions of selects).
                    if (fn.at(x).type != kU32 && fn.at(x).type != kI32 && fn.at(x).type.scalar != Scalar::u32pair) continue;
                    if (--budget == 0u || fn.constBits(x) == kCodeAddrHi)
                    {
                        maybe = true;
                        break;
                    }
                    // Arithmetic and merges carry the word along; a loaded value does not derive from its address.
                    const Inst& xi = fn.at(x);
                    const bool carries = xi.op == Op::spv || xi.op == Op::glsl || xi.op == Op::phi ||
                                         xi.op == Op::first_lane || xi.op == Op::shuffle;
                    if (!carries) continue;
                    const size_t n = (xi.op == Op::first_lane || xi.op == Op::shuffle) ? 1u : xi.operands.size();
                    for (size_t i = 0; i < n; ++i) stack.push_back(xi.operands[i]);
                }
                if (maybe) continue;
                in.op = Op::constant;
                in.type = kB1;
                in.a = 0u;
                in.d = 0u;
                in.operands.clear();
                any = true;
            }
        }
        if (any)
        {
            // The folded compares are block-less constants now.
            for (Block& b : fn.blocks)
            {
                std::erase_if(b.insts, [&](uint32_t v) { return fn.at(v).op == Op::constant; });
            }
        }
        return any;
    }

    void optimize(Function& fn)
    {
        foldCodeChecks(fn);
        simplify(fn);
        for (int round = 0; round < 8; ++round)
        {
            bool changed = propagateBranchFacts(fn);
            changed |= simplify(fn);
            changed |= foldBranches(fn);
            if (changed) simplify(fn);
            if (!changed) break;
        }
        if (foldUnreadSelectSides(fn)) simplify(fn);
        valueNumber(fn);
        simplify(fn);
        eliminateDeadCode(fn);
    }
} // namespace ame::shader::tir
