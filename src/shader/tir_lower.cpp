#include "shader/lane_analysis.hpp"
#include "shader/spirv_module.hpp"
#include "shader/tir.hpp"

#include <spirv/unified1/GLSL.std.450.h>
#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <map>
#include <string>
#include <utility>
#include <vector>

// ir::Program -> TIR. The guest instruction semantics are those of the SPIR-V emitter (spirv_emit.cpp) in its
// per-thread mode, built here from the same SPIR-V operations through a helper layer with the emitter's names
// (readU32, writeVgprU32, emitBinop, ...), so a case can be compared with its emitter counterpart line by line.
// What differs is underneath those helpers: a register read is the SSA value the location holds (as the type the
// instruction wants), a write defines a new value, and EXEC is the b1 the VALU writes are selected on.
// TODO(M6): the instruction cases below duplicate the emitter's. The module around them is shared (SpirvModule); the
// emitter's per-thread path should lower through here instead of keeping its own copy.
namespace ame::shader::tir
{
    namespace
    {
        // Guest locations during construction.
        constexpr uint32_t kLocVgpr = 0;
        constexpr uint32_t kVgprCount = 256;
        constexpr uint32_t kLocSgpr = kLocVgpr + kVgprCount;
        constexpr uint32_t kSgprCount = 128;
        constexpr uint32_t kLocExec = kLocSgpr + kSgprCount;
        constexpr uint32_t kLocVcc = kLocExec + 1u;
        constexpr uint32_t kLocScc = kLocVcc + 1u;
        constexpr uint32_t kLocM0 = kLocScc + 1u;
        constexpr uint32_t kLocAlive = kLocM0 + 1u; // PS: a `done` export ran with EXEC set
        constexpr uint32_t kLocCount = kLocAlive + 1u;


        constexpr uint32_t typeCode(Type t) noexcept
        {
            return (static_cast<uint32_t>(t.lanes) << 8) | static_cast<uint32_t>(t.scalar);
        }
        constexpr Type typeOf(uint32_t code) noexcept
        {
            return {static_cast<Scalar>(code & 0xFFu), static_cast<uint8_t>(code >> 8)};
        }

        inline constexpr Type kPair{Scalar::u32pair, 1u};

        struct RegFile
        {
            uint32_t base{0};
            constexpr uint32_t operator[](uint32_t i) const noexcept { return base + i; }
        };

        struct BodyTag
        {
        };

        bool isCbranch(ir::OpKind op) noexcept
        {
            using Op = ir::OpKind;
            return op == Op::cbranch_scc0 || op == Op::cbranch_scc1 || op == Op::cbranch_vccz ||
                   op == Op::cbranch_vccnz || op == Op::cbranch_execz || op == Op::cbranch_execnz;
        }

        // Instructions whose effect is wholly selected on (or guarded by) EXEC: a source read under them may take
        // the value a select on that same EXEC holds where it is set. Cross-lane reads, derivatives and implicit-LOD
        // sampling look at what the lane holds whether or not it runs, so they read the register as it is.
        bool readsUnderExec(const ir::Instruction& ins) noexcept
        {
            using Op = ir::OpKind;
            if (ins.has_dpp16 || ins.has_dpp8) return false;
            switch (ins.op)
            {
            case Op::v_readfirstlane_b32:
            case Op::v_readlane_b32:
            case Op::v_writelane_b32:
            case Op::v_permlane16_b32:
            case Op::v_permlanex16_b32:
            case Op::ds_swizzle_b32:
            case Op::image_sample:
            case Op::image_gather4:
            case Op::image_get_lod:
                return false;
            default:
                break;
            }
            return ins.op >= Op::v_mov && ins.op <= Op::v_fma_mixhi_f16;
        }

        class Lowerer
        {
        public:
            Lowerer(const ir::Program& prog, const LowerConfig& cfg, Decline* decline)
                : prog_(prog), opts_(*cfg.opts), plan_(*cfg.plan), decline_(decline)
            {
            }

            std::optional<Function> run();

        private:
            // ---- Type codes and module objects under the emitter's names ----
            static constexpr uint32_t ty_bool_ = typeCode(kB1);
            static constexpr uint32_t ty_u32_ = typeCode(kU32);
            static constexpr uint32_t ty_i32_ = typeCode(kI32);
            static constexpr uint32_t ty_f32_ = typeCode(kF32);
            static constexpr uint32_t ty_f16_ = typeCode(kF16);
            static constexpr uint32_t ty_v2f16_ = typeCode(vec(kF16, 2));
            static constexpr uint32_t ty_vec2_f32_ = typeCode(vec(kF32, 2));
            static constexpr uint32_t ty_u32_pair_ = typeCode(kPair);
            static constexpr RegFile v_regs_{kLocVgpr};
            static constexpr RegFile s_regs_{kLocSgpr};
            static constexpr uint32_t exec_var_ = kLocExec;
            static constexpr uint32_t vcc_var_ = kLocVcc;
            static constexpr uint32_t scc_var_ = kLocScc;
            static constexpr uint32_t m0_var_ = kLocM0;
            BodyTag body_{};
            uint32_t const_true_{0};
            uint32_t const_false_{0};

            static uint32_t tyF16() noexcept { return ty_f16_; }

            // ---- SSA construction (Braun et al., "Simple and Efficient Construction of SSA Form") ----

            Type locType(uint32_t loc) const noexcept
            {
                return (loc == kLocExec || loc == kLocVcc || loc == kLocScc || loc == kLocAlive) ? kB1 : kU32;
            }

            uint32_t resolve(uint32_t v)
            {
                uint32_t r = v;
                while (r < forward_.size() && forward_[r] != 0u) r = forward_[r];
                while (v < forward_.size() && forward_[v] != 0u && forward_[v] != r)
                {
                    const uint32_t next = forward_[v];
                    forward_[v] = r;
                    v = next;
                }
                return r;
            }

            void forward(uint32_t from, uint32_t to)
            {
                if (forward_.size() <= from) forward_.resize(fn_.insts.size() + 1024u, 0u);
                forward_[from] = to;
            }

            uint32_t& def(uint32_t block, uint32_t loc) { return defs_[static_cast<size_t>(block) * loc_count_ + loc]; }

            uint32_t initialValue(uint32_t loc)
            {
                if (loc == kLocExec) return const_true_;
                if (locType(loc) == kB1) return const_false_;
                return fn_.constU32(0u);
            }

            uint32_t newPhi(uint32_t block, uint32_t loc)
            {
                const uint32_t phi = fn_.add(Op::phi, locType(loc), kNone);
                fn_.at(phi).block = block;
                fn_.at(phi).c = loc;
                auto& list = fn_.blocks[block].insts;
                // Phis lead their block, in creation order.
                size_t at = 0;
                while (at < list.size() && fn_.at(list[at]).op == Op::phi) ++at;
                list.insert(list.begin() + static_cast<std::ptrdiff_t>(at), phi);
                return phi;
            }

            uint32_t readVariable(uint32_t loc, uint32_t block)
            {
                if (const uint32_t v = def(block, loc); v != 0u) return resolve(v);
                return readVariableRecursive(loc, block);
            }

            uint32_t readVariableRecursive(uint32_t loc, uint32_t block)
            {
                const auto& preds = fn_.blocks[block].preds;
                uint32_t val = 0;
                if (!sealed_[block])
                {
                    val = newPhi(block, loc);
                    incomplete_[block].emplace_back(loc, val);
                }
                else if (preds.empty())
                {
                    val = initialValue(loc);
                }
                else if (preds.size() == 1u)
                {
                    val = readVariable(loc, preds[0]);
                }
                else
                {
                    const uint32_t phi = newPhi(block, loc);
                    def(block, loc) = phi;
                    val = addPhiOperands(loc, phi);
                }
                def(block, loc) = val;
                return val;
            }

            uint32_t addPhiOperands(uint32_t loc, uint32_t phi)
            {
                const uint32_t block = fn_.at(phi).block;
                const std::vector<uint32_t> preds = fn_.blocks[block].preds;
                for (const uint32_t p : preds)
                {
                    const uint32_t v = readVariable(loc, p);
                    fn_.at(phi).operands.push_back(v);
                    if (fn_.at(v).op == Op::phi) phi_users_[v].push_back(phi);
                }
                return tryRemoveTrivialPhi(phi);
            }

            uint32_t tryRemoveTrivialPhi(uint32_t phi)
            {
                uint32_t same = 0;
                for (const uint32_t o : fn_.at(phi).operands)
                {
                    const uint32_t r = resolve(o);
                    if (r == same || r == phi) continue;
                    if (same != 0u) return phi;
                    same = r;
                }
                if (same == 0u) same = fn_.add(Op::undef, fn_.at(phi).type, kNone);
                forward(phi, same);
                fn_.at(phi).op = Op::nop;
                fn_.at(phi).operands.clear();
                if (const auto it = phi_users_.find(phi); it != phi_users_.end())
                {
                    const std::vector<uint32_t> users = std::move(it->second);
                    phi_users_.erase(it);
                    for (const uint32_t u : users)
                    {
                        if (fn_.at(u).op == Op::phi && resolve(u) == u) tryRemoveTrivialPhi(u);
                    }
                }
                return same;
            }

            void sealBlock(uint32_t block)
            {
                if (sealed_[block]) return;
                for (const auto& [loc, phi] : incomplete_[block])
                {
                    addPhiOperands(loc, phi);
                }
                incomplete_[block].clear();
                sealed_[block] = true;
            }

            // A value as `type`: itself when it has that type, else a retype the finishing pass turns into a
            // bitcast (or drops, if a phi it reads resolves to a value of that type after all).
            uint32_t asType(uint32_t raw, Type type)
            {
                const Inst& in = fn_.at(raw);
                if (in.op != Op::phi && in.type == type) return raw;
                return fn_.add(Op::retype, type, cur_, {raw});
            }

            // Location read for an instruction. Under readsUnderExec, a select on the current EXEC yields the value
            // it takes where EXEC is set.
            uint32_t readLoc(uint32_t loc, Type type)
            {
                uint32_t raw = readVariable(loc, cur_);
                if (under_exec_ != 0u && loc < kLocExec)
                {
                    const Inst& in = fn_.at(raw);
                    if (in.op == Op::spv && in.a == spv::OpSelect && in.operands[0] == under_exec_)
                    {
                        raw = in.operands[1];
                    }
                }
                return asType(raw, type);
            }

            void writeLoc(uint32_t loc, uint32_t v) { def(cur_, loc) = v; }

            uint32_t execValue() { return readVariable(kLocExec, cur_); }

            // ---- Emitter-compatible helpers ----

            uint32_t allocId() { return fn_.add(Op::nop, kVoid, kNone); }

            void pushInst(BodyTag&, uint32_t opcode, std::initializer_list<uint32_t> words)
            {
                std::vector<uint32_t> w(words);
                Inst& in = fn_.at(w[1]);
                in.op = Op::spv;
                in.a = opcode;
                in.type = typeOf(w[0]);
                in.block = cur_;
                if (opcode == spv::OpCompositeExtract)
                {
                    in.operands = {w[2]};
                    in.lits.assign(w.begin() + 3, w.end());
                }
                else
                {
                    in.operands.assign(w.begin() + 2, w.end());
                }
                fn_.blocks[cur_].insts.push_back(w[1]);
            }

            uint32_t emitBinop(uint32_t op, uint32_t ty, uint32_t a, uint32_t b)
            {
                return fn_.add(Op::spv, typeOf(ty), cur_, {a, b}, op);
            }
            uint32_t emitUnop(uint32_t op, uint32_t ty, uint32_t a) { return fn_.add(Op::spv, typeOf(ty), cur_, {a}, op); }
            uint32_t emitSelect(uint32_t ty, uint32_t c, uint32_t t, uint32_t f)
            {
                return fn_.add(Op::spv, typeOf(ty), cur_, {c, t, f}, spv::OpSelect);
            }
            uint32_t emitGlsl1(uint32_t op, uint32_t ty, uint32_t a) { return fn_.add(Op::glsl, typeOf(ty), cur_, {a}, op); }
            uint32_t emitGlsl2(uint32_t op, uint32_t ty, uint32_t a, uint32_t b)
            {
                return fn_.add(Op::glsl, typeOf(ty), cur_, {a, b}, op);
            }
            uint32_t emitGlsl3(uint32_t op, uint32_t ty, uint32_t a, uint32_t b, uint32_t c)
            {
                return fn_.add(Op::glsl, typeOf(ty), cur_, {a, b, c}, op);
            }
            uint32_t extract(uint32_t ty, uint32_t composite, uint32_t index)
            {
                const uint32_t id = fn_.add(Op::spv, typeOf(ty), cur_, {composite}, spv::OpCompositeExtract);
                fn_.at(id).lits = {index};
                return id;
            }
            uint32_t makeVector(uint32_t scalar_ty, const std::vector<uint32_t>& comps)
            {
                if (comps.size() == 1u) return comps[0];
                const Type t = vec(typeOf(scalar_ty), static_cast<uint8_t>(comps.size()));
                return fn_.add(Op::spv, t, cur_, comps, spv::OpCompositeConstruct);
            }
            uint32_t constU32(uint32_t v) { return fn_.constU32(v); }
            uint32_t constF32(float f) { return fn_.constF32(f); }
            uint32_t constF16(uint16_t bits) { return fn_.constant(kF16, bits); }
            uint32_t constI32(int32_t v) { return fn_.constant(kI32, static_cast<uint32_t>(v)); }
            uint32_t constIvec(const std::vector<int32_t>& v)
            {
                if (v.size() == 1u) return constI32(v[0]);
                std::vector<uint32_t> comps;
                for (const int32_t c : v) comps.push_back(constI32(c));
                return fn_.add(Op::composite, vec(kI32, static_cast<uint8_t>(v.size())), kNone, comps);
            }
            uint32_t bitcastU32ToF32(uint32_t v) { return emitUnop(spv::OpBitcast, ty_f32_, v); }
            uint32_t bitcastF32ToU32(uint32_t v) { return emitUnop(spv::OpBitcast, ty_u32_, v); }
            uint32_t laneAnd(uint32_t lane, uint32_t mask) { return emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(mask)); }

            uint32_t emitLoad(uint32_t ty, uint32_t loc) { return readLoc(loc, typeOf(ty)); }
            void emitStore(uint32_t loc, uint32_t v) { writeLoc(loc, v); }

            static bool failMsg(std::string* error, const std::string& msg)
            {
                if (error != nullptr) *error = msg;
                return false;
            }
            bool fail(const ir::Instruction& ins, std::string reason)
            {
                if (decline_ != nullptr && decline_->reason.empty())
                {
                    decline_->reason = std::move(reason);
                    decline_->source_offset = ins.source_offset;
                }
                return false;
            }

            // Per thread, the lane is alone in its wave at lane 0 (the emitter's per-thread form). In the subgroup
            // class every lane is an invocation and the wave is its subgroup: masks held as numbers are ballots of the
            // running invocations, and a mask read back is this lane's bit of the number.
            uint32_t emitWaveLaneId()
            {
                if (!subgroup_) return constU32(0u);
                if (lane_id_ == 0u) lane_id_ = fn_.add(Op::lane_id, kU32, 0u);
                return lane_id_;
            }
            uint32_t emitAny(uint32_t b)
            {
                if (!subgroup_ || fn_.isConstant(b)) return b;
                return fn_.add(Op::any, kB1, cur_, {b});
            }
            void storeSccAny(uint32_t b) { emitStore(scc_var_, emitAny(b)); }
            // This lane's bit of a mask held as (lo, hi) dwords.
            uint32_t maskBitFromWords(uint32_t lo, uint32_t)
            {
                if (subgroup_) return fn_.add(Op::mask_bit, kB1, cur_, {lo, emitWaveLaneId()});
                return emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty_u32_, lo, constU32(1u)),
                                 constU32(0u));
            }
            uint32_t emitBallotWord(uint32_t b, uint32_t word)
            {
                if (subgroup_)
                {
                    if (word != 0u) return constU32(0u);
                    if (const auto k = fn_.constBits(b); k && *k == 0u) return constU32(0u);
                    return fn_.add(Op::ballot, kU32, cur_, {b});
                }
                return word == 0u ? emitSelect(ty_u32_, b, constU32(1u), constU32(0u)) : constU32(0u);
            }
            uint32_t emitShuffle(uint32_t x, uint32_t lane) { return fn_.add(Op::shuffle, fn_.at(x).type, cur_, {x, lane}); }
            // Bit `lane` (below 32) of a mask word.
            uint32_t laneBit(uint32_t mask, uint32_t lane)
            {
                const uint32_t bit = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                               emitBinop(spv::OpShiftRightLogical, ty_u32_, mask, laneAnd(lane, 31u)),
                                               constU32(1u));
                return emitBinop(spv::OpINotEqual, ty_bool_, bit, constU32(0u));
            }
            // u32 x of wave lane `lane` (the same in every invocation), which must be running. A bitwise-or
            // reduction of the one lane's value rather than a shuffle: the RTX driver crashed compiling one such
            // shuffle in ScreenProbes_ActivateRays (and the same as OpGroupNonUniformBroadcast).
            uint32_t emitLaneValue(uint32_t x, uint32_t lane)
            {
                const uint32_t mine = emitBinop(spv::OpIEqual, ty_bool_, emitWaveLaneId(), lane);
                return fn_.add(Op::reduce, kU32, cur_, {emitSelect(ty_u32_, mine, x, constU32(0u))},
                               spv::OpGroupNonUniformBitwiseOr);
            }

            // v_readfirstlane: x of the lowest lane with EXEC set (lane 0 when there is none).
            uint32_t emitReadFirstLane(uint32_t x)
            {
                const uint32_t ex = execValue();
                if (ex == const_true_) return fn_.add(Op::first_lane, fn_.at(x).type, cur_, {x});
                const uint32_t mask = emitBallotWord(ex, 0u);
                const uint32_t lsb = emitGlsl1(GLSLstd450FindILsb, ty_u32_, mask);
                const uint32_t none = emitBinop(spv::OpIEqual, ty_bool_, mask, constU32(0u));
                return emitLaneValue(x, emitSelect(ty_u32_, none, constU32(0u), lsb));
            }
            // Every mask view derives from the low dword, so there is no per-lane shadow to refresh.
            static void refreshSgprMask(uint32_t) {}
            static bool needsSgprMask(uint32_t) { return false; }

            uint32_t readU32(const ir::ValueRef& ref)
            {
                if (&ref == dpp_src_ref_) return dpp_src_val_;
                switch (ref.type)
                {
                case ir::ValueRef::Kind::vgpr: return emitLoad(ty_u32_, v_regs_[ref.reg]);
                case ir::ValueRef::Kind::sgpr:
                    return ref.reg < kSgprCount ? emitLoad(ty_u32_, s_regs_[ref.reg]) : constU32(0u);
                case ir::ValueRef::Kind::imm_u32: return constU32(ref.imm);
                case ir::ValueRef::Kind::vcc_lo: return emitBallotWord(emitLoad(ty_bool_, vcc_var_), 0u);
                case ir::ValueRef::Kind::exec_lo: return emitBallotWord(emitLoad(ty_bool_, exec_var_), 0u);
                case ir::ValueRef::Kind::vcc_hi:
                case ir::ValueRef::Kind::exec_hi: return constU32(0u);
                case ir::ValueRef::Kind::scc:
                    return emitSelect(ty_u32_, emitLoad(ty_bool_, scc_var_), constU32(1u), constU32(0u));
                case ir::ValueRef::Kind::vccz:
                    return emitSelect(ty_u32_, emitLoad(ty_bool_, vcc_var_), constU32(0u), constU32(1u));
                case ir::ValueRef::Kind::execz:
                    return emitSelect(ty_u32_, emitLoad(ty_bool_, exec_var_), constU32(0u), constU32(1u));
                case ir::ValueRef::Kind::m0: return emitLoad(ty_u32_, m0_var_);
                case ir::ValueRef::Kind::null_reg:
                case ir::ValueRef::Kind::none: return constU32(0u);
                }
                return constU32(0u);
            }

            // A source as `ty` (f32 sources keep their float values, no u32 round trip).
            uint32_t readTyped(const ir::ValueRef& ref, uint32_t ty)
            {
                if (&ref != dpp_src_ref_)
                {
                    if (ref.type == ir::ValueRef::Kind::vgpr) return emitLoad(ty, v_regs_[ref.reg]);
                    if (ref.type == ir::ValueRef::Kind::sgpr && ref.reg < kSgprCount) return emitLoad(ty, s_regs_[ref.reg]);
                    if (ref.type == ir::ValueRef::Kind::imm_u32) return fn_.constant(typeOf(ty), ref.imm);
                }
                return emitUnop(spv::OpBitcast, ty, readU32(ref));
            }

            uint32_t readU32Hi(const ir::ValueRef& ref)
            {
                switch (ref.type)
                {
                case ir::ValueRef::Kind::sgpr:
                    return (ref.reg + 1u < num_sgprs_) ? emitLoad(ty_u32_, s_regs_[ref.reg + 1u]) : constU32(0u);
                case ir::ValueRef::Kind::imm_u32:
                    // 64-bit operands sign-extend inline integer constants.
                    return constU32((!ref.is_inline_flt && static_cast<int32_t>(ref.imm) < 0 &&
                                     static_cast<int32_t>(ref.imm) >= -16)
                                        ? 0xFFFFFFFFu
                                        : 0u);
                default:
                    return constU32(0u);
                }
            }

            uint32_t readMask(const ir::ValueRef& ref)
            {
                switch (ref.type)
                {
                case ir::ValueRef::Kind::exec_lo: return emitLoad(ty_bool_, exec_var_);
                case ir::ValueRef::Kind::vcc_lo: return emitLoad(ty_bool_, vcc_var_);
                case ir::ValueRef::Kind::sgpr: return maskBitFromWords(readU32(ref), 0u);
                case ir::ValueRef::Kind::scc: return emitLoad(ty_bool_, scc_var_);
                case ir::ValueRef::Kind::vccz: return emitUnop(spv::OpLogicalNot, ty_bool_, emitLoad(ty_bool_, vcc_var_));
                case ir::ValueRef::Kind::execz: return emitUnop(spv::OpLogicalNot, ty_bool_, emitLoad(ty_bool_, exec_var_));
                case ir::ValueRef::Kind::imm_u32:
                    if (ref.imm == 0u || ref.imm == 0xFFFFFFFFu) return ref.imm != 0u ? const_true_ : const_false_;
                    return (ref.imm & 1u) != 0u ? const_true_ : const_false_;
                default: return const_false_;
                }
            }

            void writeMaskDst(const ir::ValueRef& dst, uint32_t bval)
            {
                if (dst.type == ir::ValueRef::Kind::exec_lo)
                {
                    emitStore(exec_var_, bval);
                }
                else if (dst.type == ir::ValueRef::Kind::vcc_lo)
                {
                    emitStore(vcc_var_, bval);
                }
                else if (dst.type == ir::ValueRef::Kind::sgpr && dst.reg < kSgprCount)
                {
                    emitStore(s_regs_[dst.reg], emitBallotWord(bval, 0u));
                    if (!opts_.wave32 && dst.reg + 1u < num_sgprs_) emitStore(s_regs_[dst.reg + 1u], constU32(0u));
                }
            }

            void writeMaskWords(const ir::ValueRef& dst, uint32_t lo, uint32_t hi)
            {
                if (dst.type == ir::ValueRef::Kind::sgpr && dst.reg < kSgprCount)
                {
                    emitStore(s_regs_[dst.reg], lo);
                    if (!opts_.wave32 && dst.dwords >= 2u && dst.reg + 1u < num_sgprs_) emitStore(s_regs_[dst.reg + 1u], hi);
                }
                else if (dst.type == ir::ValueRef::Kind::exec_lo)
                {
                    emitStore(exec_var_, maskBitFromWords(lo, hi));
                }
                else if (dst.type == ir::ValueRef::Kind::vcc_lo)
                {
                    emitStore(vcc_var_, maskBitFromWords(lo, hi));
                }
            }

            void writeSgprU32(const ir::ValueRef& dst, uint32_t val, uint32_t mask_override = 0)
            {
                if (dst.type == ir::ValueRef::Kind::sgpr)
                {
                    if (dst.reg < num_sgprs_) emitStore(s_regs_[dst.reg], val);
                }
                else if (dst.type == ir::ValueRef::Kind::exec_lo || dst.type == ir::ValueRef::Kind::vcc_lo)
                {
                    const uint32_t var = (dst.type == ir::ValueRef::Kind::exec_lo) ? exec_var_ : vcc_var_;
                    emitStore(var, mask_override != 0u ? mask_override : maskBitFromWords(val, 0u));
                }
                else if (dst.type == ir::ValueRef::Kind::m0)
                {
                    emitStore(m0_var_, val);
                }
                // exec_hi / vcc_hi: lanes 32-63, none of which is this one.
            }

            // A VALU result: where EXEC (or the DPP write enable) is clear the register keeps its value.
            void writeVgprU32(uint16_t idx, uint32_t new_val)
            {
                if (idx >= num_vgprs_) return;
                const uint32_t active = (dpp_write_en_ != 0u) ? dpp_write_en_ : execValue();
                if (active == const_true_)
                {
                    emitStore(v_regs_[idx], new_val);
                    return;
                }
                const Type t = fn_.at(new_val).type;
                uint32_t old_raw = readVariable(v_regs_[idx], cur_);
                // select(c, x, select(c, y, z)) is select(c, x, z).
                if (const Inst& in = fn_.at(old_raw); in.op == Op::spv && in.a == spv::OpSelect && in.operands[0] == active)
                {
                    old_raw = in.operands[2];
                }
                emitStore(v_regs_[idx], emitSelect(typeCode(t), active, new_val, asType(old_raw, t)));
            }

            uint32_t applySdwaSrc(uint32_t val, uint8_t sel, bool sext)
            {
                if (sel == 6u)
                {
                    return val;
                }
                if (sel <= 3u)
                {
                    const uint32_t shift = static_cast<uint32_t>(sel) * 8u;
                    uint32_t v = (shift == 0u) ? val
                                               : emitBinop(spv::OpShiftRightLogical, ty_u32_, val, constU32(shift));
                    if (sext)
                    {
                        const uint32_t c24 = constU32(24u);
                        v = emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, c24);
                        v = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, v, c24);
                    }
                    else
                    {
                        v = emitBinop(spv::OpBitwiseAnd, ty_u32_, v, constU32(0xFFu));
                    }
                    return v;
                }
                if (sel == 4u || sel == 5u)
                {
                    const uint32_t shift = static_cast<uint32_t>(sel - 4u) * 16u;
                    uint32_t v = (shift == 0u) ? val
                                               : emitBinop(spv::OpShiftRightLogical, ty_u32_, val, constU32(shift));
                    if (sext)
                    {
                        const uint32_t c16 = constU32(16u);
                        v = emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, c16);
                        v = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, v, c16);
                    }
                    else
                    {
                        v = emitBinop(spv::OpBitwiseAnd, ty_u32_, v, constU32(0xFFFFu));
                    }
                    return v;
                }
                return val;
            }

            uint32_t applySdwaDst(uint16_t dst_reg, uint32_t val, uint8_t dst_sel, uint8_t dst_unused)
            {
                if (dst_sel == 6u)
                {
                    return val;
                }
                const bool is_byte = (dst_sel <= 3u);
                const bool is_word = (dst_sel == 4u || dst_sel == 5u);
                if (!is_byte && !is_word)
                {
                    return val;
                }
                const uint32_t shift = is_byte ? (static_cast<uint32_t>(dst_sel) * 8u)
                                               : (static_cast<uint32_t>(dst_sel - 4u) * 16u);
                const uint32_t low_mask = is_byte ? 0xFFu : 0xFFFFu;

                if (dst_unused == 1u)
                {
                    // SEXT: sign-extend upper unused bits, zero-fill lower unused bits
                    const uint32_t sext_sh = constU32(is_byte ? 24u : 16u);
                    uint32_t s = emitBinop(spv::OpShiftLeftLogical, ty_u32_, val, sext_sh);
                    s = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, s, sext_sh);
                    if (shift != 0u)
                    {
                        s = emitBinop(spv::OpShiftLeftLogical, ty_u32_, s, constU32(shift));
                    }
                    return s;
                }

                uint32_t extracted = emitBinop(spv::OpBitwiseAnd, ty_u32_, val, constU32(low_mask));
                if (shift != 0u)
                {
                    extracted = emitBinop(spv::OpShiftLeftLogical, ty_u32_, extracted, constU32(shift));
                }

                if (dst_unused == 2u)
                {
                    // PRESERVE: merge into old VGPR register bits
                    const uint32_t old_val = emitLoad(ty_u32_, v_regs_[dst_reg]);
                    const uint32_t keep_mask = ~(low_mask << shift);
                    const uint32_t preserved = emitBinop(spv::OpBitwiseAnd, ty_u32_, old_val, constU32(keep_mask));
                    return emitBinop(spv::OpBitwiseOr, ty_u32_, preserved, extracted);
                }

                // dst_unused == 0: PAD (zero-fill unused bits)
                return extracted;
            }

            uint32_t readSrcU32(const ir::Instruction& ins, uint8_t idx)
            {
                uint32_t u = readU32(ins.src[idx]);
                if (ins.has_sdwa && idx < 2u)
                {
                    u = applySdwaSrc(u, ins.sdwa_src_sel[idx], ins.sdwa_src_sext[idx]);
                }
                return u;
            }

            uint32_t readSrcF32(const ir::Instruction& ins, uint8_t idx)
            {
                const auto& ref = ins.src[idx];
                uint32_t f = 0;
                if (ins.has_sdwa && idx < 2u && ins.sdwa_src_sel[idx] != 6u)
                {
                    uint32_t u = applySdwaSrc(readU32(ref), ins.sdwa_src_sel[idx], false);
                    f = bitcastU32ToF32(u);
                }
                else
                {
                    f = (ref.type == ir::ValueRef::Kind::imm_u32)
                            ? constF32(std::bit_cast<float>(ref.imm))
                            : bitcastU32ToF32(readU32(ref));
                }
                if (ref.abs)
                {
                    f = emitGlsl1(GLSLstd450FAbs, ty_f32_, f);
                }
                if (ref.neg)
                {
                    f = emitUnop(spv::OpFNegate, ty_f32_, f);
                }
                return f;
            }

            void writeVgprU32Inst(const ir::Instruction& ins, uint32_t new_u32)
            {
                if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                {
                    return;
                }
                uint32_t v = new_u32;
                if (ins.has_sdwa && ins.sdwa_dst_sel != 6u)
                {
                    v = applySdwaDst(ins.dst.reg, v, ins.sdwa_dst_sel, ins.sdwa_dst_unused);
                }
                writeVgprU32(ins.dst.reg, v);
            }

            uint32_t applyFloatOutMods(uint32_t fval, uint8_t omod, bool clamp)
            {
                if (omod == 1)
                {
                    fval = emitBinop(spv::OpFMul, ty_f32_, fval, constF32(2.0f));
                }
                else if (omod == 2)
                {
                    fval = emitBinop(spv::OpFMul, ty_f32_, fval, constF32(4.0f));
                }
                else if (omod == 3)
                {
                    fval = emitBinop(spv::OpFMul, ty_f32_, fval, constF32(0.5f));
                }
                if (clamp)
                {
                    fval = emitGlsl3(GLSLstd450FClamp, ty_f32_, fval, constF32(0.0f), constF32(1.0f));
                }
                return fval;
            }

            void writeVgprF32(const ir::Instruction& ins, uint32_t fval)
            {
                if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                {
                    return;
                }
                fval = applyFloatOutMods(fval, ins.omod, ins.clamp);
                writeVgprU32Inst(ins, bitcastF32ToU32(fval));
            }

            uint32_t emitMulLegacyF32(uint32_t a, uint32_t b)
            {
                // One instruction until the backend: (a == 0 || b == 0) ? +0 : a * b.
                return fn_.add(Op::mul_legacy, kF32, cur_, {a, b});
            }

            // packHalf2x16 rounds toward zero on RADV (v_cvt_pkrtz_f16_f32), which suits v_cvt_pkrtz; f16 ALU
            // results use emitPackF16Rne.
            uint32_t emitPackHalf2x16(uint32_t lo_f32, uint32_t hi_f32)
            {
                const uint32_t vec = allocId();
                pushInst(body_, spv::OpCompositeConstruct, {ty_vec2_f32_, vec, lo_f32, hi_f32});
                return emitGlsl1(GLSLstd450PackHalf2x16, ty_u32_, vec);
            }

            // Two f32 values rounded to nearest even f16 (OpFConvert), packed low / high: the rounding of every
            // GFX10.3 f16 ALU result and of v_cvt_f16_f32.
            uint32_t emitPackF16Rne(uint32_t lo_f32, uint32_t hi_f32)
            {
                const uint32_t t = tyF16();
                const uint32_t vec = allocId();
                pushInst(body_, spv::OpCompositeConstruct,
                          {ty_v2f16_, vec, emitUnop(spv::OpFConvert, t, lo_f32), emitUnop(spv::OpFConvert, t, hi_f32)});
                return emitUnop(spv::OpBitcast, ty_u32_, vec);
            }

            // fma of three f16 values held as f32 (exactly), rounded once in native f16; the result is returned as
            // f32 again (exact) for writeVop3pF16.
            uint32_t emitFmaF16OfF32(uint32_t a, uint32_t b, uint32_t c)
            {
                const uint32_t t = tyF16();
                const uint32_t r = emitGlsl3(GLSLstd450Fma, t, emitUnop(spv::OpFConvert, t, a),
                                              emitUnop(spv::OpFConvert, t, b), emitUnop(spv::OpFConvert, t, c));
                return emitUnop(spv::OpFConvert, ty_f32_, r);
            }

            // CLAMP on an f16 result is a non-IEEE output modifier: [0, 1], with NaN and -0 becoming +0.
            uint32_t clampF16Result(uint32_t f, uint32_t ty)
            {
                const uint32_t zero = (ty == ty_f32_) ? constF32(0.0f) : constF16(0u);
                const uint32_t one = (ty == ty_f32_) ? constF32(1.0f) : constF16(0x3C00u);
                const uint32_t is_nan = emitUnop(spv::OpIsNan, ty_bool_, f);
                const uint32_t c = emitGlsl3(GLSLstd450FClamp, ty, f, zero, one);
                const uint32_t to_zero =
                    emitBinop(spv::OpLogicalOr, ty_bool_, is_nan, emitBinop(spv::OpFOrdEqual, ty_bool_, c, zero));
                return emitSelect(ty, to_zero, zero, c);
            }

            std::pair<uint32_t, uint32_t> emitUnpackHalf2x16(uint32_t packed_u32)
            {
                const uint32_t vec = emitGlsl1(GLSLstd450UnpackHalf2x16, ty_vec2_f32_, packed_u32);
                const uint32_t lo = allocId();
                const uint32_t hi = allocId();
                pushInst(body_, spv::OpCompositeExtract, {ty_f32_, lo, vec, 0u});
                pushInst(body_, spv::OpCompositeExtract, {ty_f32_, hi, vec, 1u});
                return {lo, hi};
            }

            uint32_t readF16AsF32(const ir::Instruction& ins, uint8_t idx)
            {
                const auto& ref = ins.src[idx];
                uint32_t f = 0;
                if (ref.type == ir::ValueRef::Kind::imm_u32 && ref.is_inline_flt)
                {
                    // An f16 operand sees 1/(2*pi) as f16 0x3118, not the f32 constant.
                    f = constF32(ref.imm == 0x3E22F983u ? 0.1591796875f : std::bit_cast<float>(ref.imm));
                }
                else
                {
                    const uint32_t u = readSrcU32(ins, idx);
                    const auto [lo, hi] = emitUnpackHalf2x16(u);
                    f = (!ins.has_sdwa && (((ins.vop3_opsel >> idx) & 1u) != 0u)) ? hi : lo;
                }
                if (ref.abs)
                {
                    f = emitGlsl1(GLSLstd450FAbs, ty_f32_, f);
                }
                if (ref.neg)
                {
                    f = emitUnop(spv::OpFNegate, ty_f32_, f);
                }
                return f;
            }

            void writeVgprF16(const ir::Instruction& ins, uint32_t fval)
            {
                if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                {
                    return;
                }
                // OMOD is ignored while f16 output denormals are enabled (ISA 6.2.1; the MODE the title runs with,
                // verified on the Radeon).
                if (ins.clamp)
                {
                    fval = clampF16Result(fval, ty_f32_);
                }
                writeVgprHalf(ins, emitPackF16Rne(fval, constF32(0.0f)));
            }

            // A 16-bit VALU result replaces one half of the destination VGPR (op_sel[3] selects the high half) and
            // preserves the other, on GFX10.3 for VOP1/VOP2/VOP3 alike (rdna2_oracle verified); SDWA forms follow
            // dst_sel instead. `bits` must have its upper 16 bits clear.
            void writeVgprHalf(const ir::Instruction& ins, uint32_t bits)
            {
                if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                {
                    return;
                }
                if (ins.has_sdwa)
                {
                    writeVgprU32Inst(ins, bits);
                    return;
                }
                const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.dst.reg]);
                if ((ins.vop3_opsel & 8u) != 0u)
                {
                    const uint32_t lo_keep = emitBinop(spv::OpBitwiseAnd, ty_u32_, old_val, constU32(0xFFFFu));
                    const uint32_t hi_new = emitBinop(spv::OpShiftLeftLogical, ty_u32_, bits, constU32(16u));
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpBitwiseOr, ty_u32_, lo_keep, hi_new));
                    return;
                }
                const uint32_t hi_keep = emitBinop(spv::OpBitwiseAnd, ty_u32_, old_val, constU32(0xFFFF0000u));
                writeVgprU32(ins.dst.reg, emitBinop(spv::OpBitwiseOr, ty_u32_, hi_keep, bits));
            }

            // Native f16 (Float16) values: the f16 transcendentals then map 1:1 onto the hardware instruction,
            // which is correctly rounded on GFX10.3. Types are declared on first use so modules without them are
            // unchanged.
            static uint16_t inlineF32ToF16(uint32_t f32) noexcept
            {
                const uint32_t sign = (f32 >> 16) & 0x8000u;
                const int32_t exp = static_cast<int32_t>((f32 >> 23) & 0xFFu) - 127 + 15;
                const uint32_t mant = f32 & 0x7FFFFFu;
                if ((f32 & 0x7FFFFFFFu) == 0u || exp <= 0 || exp >= 31)
                {
                    return static_cast<uint16_t>(sign);
                }
                uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
                const uint32_t rem = mant & 0x1FFFu;
                if (rem > 0x1000u || (rem == 0x1000u && (h & 1u) != 0u))
                {
                    ++h;
                }
                return static_cast<uint16_t>(sign | h);
            }

            // Raw 16 bits of a 16-bit integer source operand (op_sel picks the high half), in the low half of a u32.
            // An inline float constant supplies the low half of its f32 pattern here, unlike f16 operands.
            uint32_t readSrcB16(const ir::Instruction& ins, uint8_t idx)
            {
                const auto& ref = ins.src[idx];
                if (ref.type == ir::ValueRef::Kind::imm_u32)
                {
                    return constU32(ref.imm & 0xFFFFu);
                }
                uint32_t u = readSrcU32(ins, idx);
                if (!ins.has_sdwa && (((ins.vop3_opsel >> idx) & 1u) != 0u))
                {
                    u = emitBinop(spv::OpShiftRightLogical, ty_u32_, u, constU32(16u));
                }
                return emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(0xFFFFu));
            }

            // 16-bit integer source widened to 32 bits (zero- or sign-extended).
            uint32_t readSrcI16(const ir::Instruction& ins, uint8_t idx, bool is_signed)
            {
                const uint32_t b = readSrcB16(ins, idx);
                if (!is_signed)
                {
                    return b;
                }
                const uint32_t c16 = constU32(16u);
                return emitBinop(spv::OpShiftRightArithmetic, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, b, c16),
                                  c16);
            }

            uint32_t readSrcF16(const ir::Instruction& ins, uint8_t idx)
            {
                const auto& ref = ins.src[idx];
                uint32_t h = 0;
                if (ref.type == ir::ValueRef::Kind::imm_u32)
                {
                    h = constF16(static_cast<uint16_t>(ref.is_inline_flt ? inlineF32ToF16(ref.imm) : (ref.imm & 0xFFFFu)));
                }
                else
                {
                    const uint32_t u = readSrcU32(ins, idx);
                    tyF16();
                    const uint32_t pair = emitUnop(spv::OpBitcast, ty_v2f16_, u);
                    const uint32_t half = (!ins.has_sdwa && (((ins.vop3_opsel >> idx) & 1u) != 0u)) ? 1u : 0u;
                    h = extract(ty_f16_, pair, half);
                }
                if (ref.abs)
                {
                    h = emitGlsl1(GLSLstd450FAbs, ty_f16_, h);
                }
                if (ref.neg)
                {
                    h = emitUnop(spv::OpFNegate, ty_f16_, h);
                }
                return h;
            }

            // f16 value as 16 raw bits in the low half of a u32.
            uint32_t f16ToBits(uint32_t h)
            {
                const uint32_t pair = allocId();
                pushInst(body_, spv::OpCompositeConstruct, {ty_v2f16_, pair, h, constF16(0u)});
                return emitUnop(spv::OpBitcast, ty_u32_, pair);
            }

            void writeVgprF16Native(const ir::Instruction& ins, uint32_t h)
            {
                if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                {
                    return;
                }
                // OMOD is ignored for f16 results (see writeVgprF16).
                if (ins.clamp)
                {
                    h = clampF16Result(h, ty_f16_);
                }
                writeVgprHalf(ins, f16ToBits(h));
            }

            std::pair<uint32_t, uint32_t> readVop3pF16(const ir::Instruction& ins, uint8_t idx)
            {
                const auto& ref = ins.src[idx];
                uint32_t raw_lo = 0;
                uint32_t raw_hi = 0;
                if (ref.type == ir::ValueRef::Kind::imm_u32 && ref.is_inline_flt)
                {
                    raw_lo = constF32(std::bit_cast<float>(ref.imm));
                    raw_hi = constF32(0.0f);
                }
                else
                {
                    const auto [u_lo, u_hi] = emitUnpackHalf2x16(readU32(ref));
                    raw_lo = u_lo;
                    raw_hi = u_hi;
                }
                uint32_t lo = (((ins.vop3p_opsel >> idx) & 1u) != 0u) ? raw_hi : raw_lo;
                uint32_t hi = (((ins.vop3p_opsel_hi >> idx) & 1u) != 0u) ? raw_hi : raw_lo;
                if (((ins.vop3p_neg_lo >> idx) & 1u) != 0u)
                {
                    lo = emitUnop(spv::OpFNegate, ty_f32_, lo);
                }
                if (((ins.vop3p_neg_hi >> idx) & 1u) != 0u)
                {
                    hi = emitUnop(spv::OpFNegate, ty_f32_, hi);
                }
                return {lo, hi};
            }

            void writeVop3pF16(const ir::Instruction& ins, uint32_t lo_f32, uint32_t hi_f32)
            {
                if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                {
                    return;
                }
                if (ins.clamp)
                {
                    lo_f32 = clampF16Result(lo_f32, ty_f32_);
                    hi_f32 = clampF16Result(hi_f32, ty_f32_);
                }
                writeVgprU32(ins.dst.reg, emitPackF16Rne(lo_f32, hi_f32));
            }

            // Integer dot products: D = S2 (or D for v_dot4c) + sum of the lane products of S0 and S1, exact for 4 x i8,
            // 4 x u8 and 8 x 4-bit lanes. CLAMP saturates the final accumulation to the 32-bit range instead of
            // wrapping (verified on the RDNA2 oracle).
            uint32_t readDotSrc(const ir::Instruction& ins, uint8_t idx)
            {
                const uint32_t raw = readU32(ins.src[idx]);
                const bool sel_lo = ((ins.vop3p_opsel >> idx) & 1u) != 0u;
                const bool sel_hi = ((ins.vop3p_opsel_hi >> idx) & 1u) != 0u;
                if (!sel_lo && sel_hi)
                {
                    return raw;
                }
                const uint32_t lo = emitBinop(spv::OpBitwiseAnd, ty_u32_, raw, constU32(0xFFFFu));
                const uint32_t hi = emitBinop(spv::OpShiftRightLogical, ty_u32_, raw, constU32(16u));
                return packU16x2(sel_lo ? hi : lo, sel_hi ? hi : lo);
            }

            uint32_t emitUaddSat(uint32_t a, uint32_t b)
            {
                const uint32_t r = emitBinop(spv::OpIAdd, ty_u32_, a, b);
                return emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, r, a), constU32(0xFFFFFFFFu), r);
            }

            uint32_t emitSaddSat(uint32_t a, uint32_t b)
            {
                const uint32_t r = emitBinop(spv::OpIAdd, ty_u32_, a, b);
                // Overflow iff a and b share a sign that r does not; the result then saturates towards a's sign.
                const uint32_t ovf = emitBinop(spv::OpBitwiseAnd, ty_u32_, emitBinop(spv::OpBitwiseXor, ty_u32_, a, r),
                                                emitBinop(spv::OpBitwiseXor, ty_u32_, b, r));
                const uint32_t sat = emitBinop(spv::OpBitwiseXor, ty_u32_,
                                                emitBinop(spv::OpShiftRightArithmetic, ty_u32_, a, constU32(31u)),
                                                constU32(0x7FFFFFFFu));
                return emitSelect(ty_u32_, emitBinop(spv::OpSLessThan, ty_bool_, ovf, constU32(0u)), sat, r);
            }

            std::pair<uint32_t, uint32_t> readVop3pI16(const ir::Instruction& ins, uint8_t idx, bool is_signed)
            {
                const uint32_t raw = readU32(ins.src[idx]);
                uint32_t raw_lo = 0;
                uint32_t raw_hi = 0;
                if (is_signed)
                {
                    const uint32_t c16 = constU32(16u);
                    raw_lo = emitBinop(spv::OpShiftRightArithmetic, ty_u32_,
                                        emitBinop(spv::OpShiftLeftLogical, ty_u32_, raw, c16), c16);
                    raw_hi = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, raw, c16);
                }
                else
                {
                    raw_lo = emitBinop(spv::OpBitwiseAnd, ty_u32_, raw, constU32(0xFFFFu));
                    raw_hi = emitBinop(spv::OpShiftRightLogical, ty_u32_, raw, constU32(16u));
                }
                const uint32_t lo = (((ins.vop3p_opsel >> idx) & 1u) != 0u) ? raw_hi : raw_lo;
                const uint32_t hi = (((ins.vop3p_opsel_hi >> idx) & 1u) != 0u) ? raw_hi : raw_lo;
                return {lo, hi};
            }

            uint32_t packU16x2(uint32_t lo, uint32_t hi)
            {
                const uint32_t m16 = constU32(0xFFFFu);
                const uint32_t lo16 = emitBinop(spv::OpBitwiseAnd, ty_u32_, lo, m16);
                const uint32_t hi16 = emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                                 emitBinop(spv::OpBitwiseAnd, ty_u32_, hi, m16),
                                                 constU32(16u));
                return emitBinop(spv::OpBitwiseOr, ty_u32_, lo16, hi16);
            }

            uint32_t emitCmpFloat(ir::CmpPred pred, uint32_t a, uint32_t b)
            {
                switch (pred)
                {
                case ir::CmpPred::f: return const_false_;
                case ir::CmpPred::tru: return const_true_;
                case ir::CmpPred::lt: return emitBinop(spv::OpFOrdLessThan, ty_bool_, a, b);
                case ir::CmpPred::eq: return emitBinop(spv::OpFOrdEqual, ty_bool_, a, b);
                case ir::CmpPred::le: return emitBinop(spv::OpFOrdLessThanEqual, ty_bool_, a, b);
                case ir::CmpPred::gt: return emitBinop(spv::OpFOrdGreaterThan, ty_bool_, a, b);
                case ir::CmpPred::lg: return emitBinop(spv::OpFOrdNotEqual, ty_bool_, a, b);
                case ir::CmpPred::ge: return emitBinop(spv::OpFOrdGreaterThanEqual, ty_bool_, a, b);
                case ir::CmpPred::o:
                {
                    const uint32_t na = emitUnop(spv::OpLogicalNot, ty_bool_, emitUnop(spv::OpIsNan, ty_bool_, a));
                    const uint32_t nb = emitUnop(spv::OpLogicalNot, ty_bool_, emitUnop(spv::OpIsNan, ty_bool_, b));
                    return emitBinop(spv::OpLogicalAnd, ty_bool_, na, nb);
                }
                case ir::CmpPred::u:
                {
                    const uint32_t na = emitUnop(spv::OpIsNan, ty_bool_, a);
                    const uint32_t nb = emitUnop(spv::OpIsNan, ty_bool_, b);
                    return emitBinop(spv::OpLogicalOr, ty_bool_, na, nb);
                }
                case ir::CmpPred::nge: return emitBinop(spv::OpFUnordLessThan, ty_bool_, a, b);
                case ir::CmpPred::nlg: return emitBinop(spv::OpFUnordEqual, ty_bool_, a, b);
                case ir::CmpPred::ngt: return emitBinop(spv::OpFUnordLessThanEqual, ty_bool_, a, b);
                case ir::CmpPred::nle: return emitBinop(spv::OpFUnordGreaterThan, ty_bool_, a, b);
                case ir::CmpPred::neq: return emitBinop(spv::OpFUnordNotEqual, ty_bool_, a, b);
                case ir::CmpPred::nlt: return emitBinop(spv::OpFUnordGreaterThanEqual, ty_bool_, a, b);
                }
                return const_false_;
            }

            // 64-bit integer operand as (lo, hi). Constants expand per ISA 6.2.1: inline integers and i64 literals
            // sign-extend, u64 literals zero-extend, and inline float constants are the f64 value (verified on the
            // Radeon).
            static uint64_t immU64(const ir::ValueRef& ref, bool is_signed) noexcept
            {
                if (ref.is_inline_flt)
                {
                    // 1/(2*pi) has its own f64 encoding; the others are exact in f32.
                    return (ref.imm == 0x3E22F983u) ? 0x3FC45F306DC9C882ull
                                                    : std::bit_cast<uint64_t>(static_cast<double>(std::bit_cast<float>(ref.imm)));
                }
                const bool negative = static_cast<int32_t>(ref.imm) < 0;
                const bool inline_int = static_cast<int32_t>(ref.imm) >= -16 && static_cast<int32_t>(ref.imm) <= 64;
                const bool sext = negative && (inline_int || is_signed);
                return uint64_t{ref.imm} | (sext ? 0xFFFFFFFF00000000ull : 0ull);
            }

            std::pair<uint32_t, uint32_t> readSrcU64(const ir::ValueRef& ref, bool is_signed)
            {
                switch (ref.type)
                {
                case ir::ValueRef::Kind::vgpr:
                    return {emitLoad(ty_u32_, v_regs_[ref.reg]),
                            emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(ref.reg + 1u, num_vgprs_ - 1u)])};
                case ir::ValueRef::Kind::imm_u32:
                {
                    const uint64_t bits = immU64(ref, is_signed);
                    return {constU32(static_cast<uint32_t>(bits)), constU32(static_cast<uint32_t>(bits >> 32))};
                }
                default:
                    return {readU32(ref), readU32Hi(ref)};
                }
            }

            uint32_t emitCmpInt64(ir::CmpPred pred, bool is_signed, std::pair<uint32_t, uint32_t> a,
                                    std::pair<uint32_t, uint32_t> b)
            {
                const uint32_t hi_eq = emitBinop(spv::OpIEqual, ty_bool_, a.second, b.second);
                const uint32_t lo_eq = emitBinop(spv::OpIEqual, ty_bool_, a.first, b.first);
                auto ordered = [&](ir::CmpPred p) {
                    // hi decides unless equal, then the unsigned lo comparison.
                    const uint32_t hi_cmp = emitCmpInt(p, is_signed, a.second, b.second);
                    const uint32_t lo_cmp = emitCmpInt(p, false, a.first, b.first);
                    return emitSelect(ty_bool_, hi_eq, lo_cmp, hi_cmp);
                };
                switch (pred)
                {
                case ir::CmpPred::f: return const_false_;
                case ir::CmpPred::tru: return const_true_;
                case ir::CmpPred::eq: return emitBinop(spv::OpLogicalAnd, ty_bool_, hi_eq, lo_eq);
                case ir::CmpPred::lg:
                case ir::CmpPred::neq:
                    return emitUnop(spv::OpLogicalNot, ty_bool_, emitBinop(spv::OpLogicalAnd, ty_bool_, hi_eq, lo_eq));
                case ir::CmpPred::lt:
                case ir::CmpPred::le:
                case ir::CmpPred::gt:
                case ir::CmpPred::ge: return ordered(pred);
                default: return const_false_;
                }
            }


            uint32_t emitCmpInt(ir::CmpPred pred, bool is_signed, uint32_t a, uint32_t b)
            {
                switch (pred)
                {
                case ir::CmpPred::f: return const_false_;
                case ir::CmpPred::tru: return const_true_;
                case ir::CmpPred::eq: return emitBinop(spv::OpIEqual, ty_bool_, a, b);
                case ir::CmpPred::lg:
                case ir::CmpPred::neq: return emitBinop(spv::OpINotEqual, ty_bool_, a, b);
                case ir::CmpPred::lt:
                    return emitBinop(is_signed ? spv::OpSLessThan : spv::OpULessThan, ty_bool_, a, b);
                case ir::CmpPred::le:
                    return emitBinop(is_signed ? spv::OpSLessThanEqual : spv::OpULessThanEqual, ty_bool_, a, b);
                case ir::CmpPred::gt:
                    return emitBinop(is_signed ? spv::OpSGreaterThan : spv::OpUGreaterThan, ty_bool_, a, b);
                case ir::CmpPred::ge:
                    return emitBinop(is_signed ? spv::OpSGreaterThanEqual : spv::OpUGreaterThanEqual, ty_bool_, a, b);
                default:
                    return const_false_;
                }
            }

            uint32_t emitBfe(uint32_t src, uint32_t offset_raw, uint32_t width_raw, bool is_signed)
            {
                const uint32_t c0 = constU32(0u);
                const uint32_t c31 = constU32(31u);
                const uint32_t c32 = constU32(32u);
                const uint32_t offset = emitBinop(spv::OpBitwiseAnd, ty_u32_, offset_raw, c31);
                const uint32_t width = emitBinop(spv::OpBitwiseAnd, ty_u32_, width_raw, constU32(0x7Fu));
                const uint32_t w_zero = emitBinop(spv::OpIEqual, ty_bool_, width, c0);
                const uint32_t w_ge32 = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, width, c32);
                const uint32_t w_safe = emitSelect(ty_u32_, w_ge32, c31, width);

                if (!is_signed)
                {
                    const uint32_t shifted = emitBinop(spv::OpShiftRightLogical, ty_u32_, src, offset);
                    const uint32_t mask =
                        emitBinop(spv::OpISub, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), w_safe),
                                   constU32(1u));
                    const uint32_t masked = emitBinop(spv::OpBitwiseAnd, ty_u32_, shifted, mask);
                    const uint32_t full_or_part = emitSelect(ty_u32_, w_ge32, shifted, masked);
                    return emitSelect(ty_u32_, w_zero, c0, full_or_part);
                }
                else
                {
                    const uint32_t shifted = emitBinop(spv::OpShiftRightLogical, ty_u32_, src, offset);
                    const uint32_t shl_amt = emitBinop(spv::OpISub, ty_u32_, c32, w_safe);
                    const uint32_t shl_safe = emitBinop(spv::OpBitwiseAnd, ty_u32_, shl_amt, c31);
                    const uint32_t sext = emitBinop(
                        spv::OpShiftRightArithmetic, ty_u32_,
                        emitBinop(spv::OpShiftLeftLogical, ty_u32_, shifted, shl_safe), shl_safe);
                    const uint32_t full = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, src, offset);
                    const uint32_t full_or_part = emitSelect(ty_u32_, w_ge32, full, sext);
                    return emitSelect(ty_u32_, w_zero, c0, full_or_part);
                }
            }

            uint32_t emitBoolCombine(ir::OpKind op, uint32_t a, uint32_t b)
            {
                switch (op)
                {
                case ir::OpKind::s_and:
                case ir::OpKind::s_and_saveexec:
                    return emitBinop(spv::OpLogicalAnd, ty_bool_, a, b);
                case ir::OpKind::s_or:
                case ir::OpKind::s_or_saveexec:
                    return emitBinop(spv::OpLogicalOr, ty_bool_, a, b);
                case ir::OpKind::s_xor:
                case ir::OpKind::s_xor_saveexec:
                    return emitBinop(spv::OpLogicalNotEqual, ty_bool_, a, b);
                case ir::OpKind::s_andn2:
                case ir::OpKind::s_andn2_saveexec:
                    return emitBinop(spv::OpLogicalAnd, ty_bool_, a, emitUnop(spv::OpLogicalNot, ty_bool_, b));
                case ir::OpKind::s_orn2:
                case ir::OpKind::s_orn2_saveexec:
                    return emitBinop(spv::OpLogicalOr, ty_bool_, a, emitUnop(spv::OpLogicalNot, ty_bool_, b));
                case ir::OpKind::s_nand:
                case ir::OpKind::s_nand_saveexec:
                    return emitUnop(spv::OpLogicalNot, ty_bool_, emitBinop(spv::OpLogicalAnd, ty_bool_, a, b));
                case ir::OpKind::s_nor:
                case ir::OpKind::s_nor_saveexec:
                    return emitUnop(spv::OpLogicalNot, ty_bool_, emitBinop(spv::OpLogicalOr, ty_bool_, a, b));
                case ir::OpKind::s_xnor:
                case ir::OpKind::s_xnor_saveexec:
                    return emitBinop(spv::OpLogicalEqual, ty_bool_, a, b);
                case ir::OpKind::s_andn1_saveexec:
                    return emitBinop(spv::OpLogicalAnd, ty_bool_, emitUnop(spv::OpLogicalNot, ty_bool_, a), b);
                case ir::OpKind::s_orn1_saveexec:
                    return emitBinop(spv::OpLogicalOr, ty_bool_, emitUnop(spv::OpLogicalNot, ty_bool_, a), b);
                default:
                    return a;
                }
            }

            uint32_t emitU32BitwiseCombine(ir::OpKind op, uint32_t a, uint32_t b)
            {
                switch (op)
                {
                case ir::OpKind::s_and: return emitBinop(spv::OpBitwiseAnd, ty_u32_, a, b);
                case ir::OpKind::s_or: return emitBinop(spv::OpBitwiseOr, ty_u32_, a, b);
                case ir::OpKind::s_xor: return emitBinop(spv::OpBitwiseXor, ty_u32_, a, b);
                case ir::OpKind::s_andn2:
                    return emitBinop(spv::OpBitwiseAnd, ty_u32_, a, emitUnop(spv::OpNot, ty_u32_, b));
                case ir::OpKind::s_orn2:
                    return emitBinop(spv::OpBitwiseOr, ty_u32_, a, emitUnop(spv::OpNot, ty_u32_, b));
                case ir::OpKind::s_nand:
                    return emitUnop(spv::OpNot, ty_u32_, emitBinop(spv::OpBitwiseAnd, ty_u32_, a, b));
                case ir::OpKind::s_nor:
                    return emitUnop(spv::OpNot, ty_u32_, emitBinop(spv::OpBitwiseOr, ty_u32_, a, b));
                case ir::OpKind::s_xnor:
                    return emitUnop(spv::OpNot, ty_u32_, emitBinop(spv::OpBitwiseXor, ty_u32_, a, b));
                default:
                    return a;
                }
            }

            // The runtime's user-data dwords, read as the SGPRs' initial values (ResourcePlan::userData):
            uint32_t mimgComp(const ir::Instruction& ins, uint32_t whole, uint32_t j, bool as_float)
            {
                if (!ins.mimg_a16)
                {
                    return mimgAddr(ins, whole + j);
                }
                const uint32_t w = mimgAddr(ins, whole + j / 2u);
                if (as_float)
                {
                    const auto [lo, hi] = emitUnpackHalf2x16(w);
                    return bitcastF32ToU32(((j & 1u) != 0u) ? hi : lo);
                }
                return laneAnd(((j & 1u) != 0u) ? emitBinop(spv::OpShiftRightLogical, ty_u32_, w, constU32(16u)) : w,
                                0xFFFFu);
            }

            // GFX10 cube sampling takes face-projected (s, t, face) as produced by v_cube{sc,tc,ma,id}_f32
            // (s, t in [1, 2]); Vulkan wants a direction vector, so invert the projection per face.
            uint32_t emitCubeDirection(const std::vector<uint32_t>& stf)
            {
                const uint32_t u = emitBinop(spv::OpFMul, ty_f32_, emitBinop(spv::OpFSub, ty_f32_, stf[0], constF32(1.5f)),
                                              constF32(2.0f));
                const uint32_t v = emitBinop(spv::OpFMul, ty_f32_, emitBinop(spv::OpFSub, ty_f32_, stf[1], constF32(1.5f)),
                                              constF32(2.0f));
                // Cube arrays encode slice * 8 + face; the array slice is dropped (non-arrayed cube view).
                const uint32_t face =
                    laneAnd(emitUnop(spv::OpConvertFToU, ty_u32_, emitGlsl1(GLSLstd450RoundEven, ty_f32_, stf[2])), 7u);
                const uint32_t nu = emitUnop(spv::OpFNegate, ty_f32_, u);
                const uint32_t nv = emitUnop(spv::OpFNegate, ty_f32_, v);
                const uint32_t one = constF32(1.0f);
                const uint32_t mone = constF32(-1.0f);
                // Rows: +X, -X, +Y, -Y, +Z, -Z.
                const std::array<std::array<uint32_t, 3>, 6> dirs{{
                    {one, nv, nu}, {mone, nv, u}, {u, one, v}, {u, mone, nv}, {u, nv, one}, {nu, nv, mone},
                }};
                std::array<uint32_t, 3> c{dirs[5][0], dirs[5][1], dirs[5][2]};
                for (int f = 4; f >= 0; --f)
                {
                    const uint32_t is_f = emitBinop(spv::OpIEqual, ty_bool_, face, constU32(static_cast<uint32_t>(f)));
                    for (size_t k = 0; k < 3; ++k)
                    {
                        c[k] = emitSelect(ty_f32_, is_f, dirs[static_cast<size_t>(f)][k], c[k]);
                    }
                }
                return makeVector(ty_f32_, {c[0], c[1], c[2]});
            }

            // Direction-space gradient of a cube sample whose face-space (s, t) derivatives are (ds, dt). The direction
            // from emitCubeDirection has a unit major axis, so the in-face components move by 2 * ds / 2 * dt and
            // the major one not at all; the driver's projection back to face space (Mesa ac_nir prepare_cube_coords:
            // deriv_sc / |2 ma|, deriv_ma = 0) then recovers ds / dt exactly.
            uint32_t emitCubeGradient(uint32_t face_coord, uint32_t ds, uint32_t dt)
            {
                const uint32_t du = emitBinop(spv::OpFMul, ty_f32_, ds, constF32(2.0f));
                const uint32_t dv = emitBinop(spv::OpFMul, ty_f32_, dt, constF32(2.0f));
                const uint32_t face =
                    laneAnd(emitUnop(spv::OpConvertFToU, ty_u32_, emitGlsl1(GLSLstd450RoundEven, ty_f32_, face_coord)), 7u);
                const uint32_t ndu = emitUnop(spv::OpFNegate, ty_f32_, du);
                const uint32_t ndv = emitUnop(spv::OpFNegate, ty_f32_, dv);
                const uint32_t zero = constF32(0.0f);
                // Rows: +X, -X, +Y, -Y, +Z, -Z (the derivatives of emitCubeDirection's rows).
                const std::array<std::array<uint32_t, 3>, 6> rows{{
                    {zero, ndv, ndu}, {zero, ndv, du}, {du, zero, dv}, {du, zero, ndv}, {du, ndv, zero}, {ndu, ndv, zero},
                }};
                std::array<uint32_t, 3> c{rows[5][0], rows[5][1], rows[5][2]};
                for (int f = 4; f >= 0; --f)
                {
                    const uint32_t is_f = emitBinop(spv::OpIEqual, ty_bool_, face, constU32(static_cast<uint32_t>(f)));
                    for (size_t k = 0; k < 3; ++k)
                    {
                        c[k] = emitSelect(ty_f32_, is_f, rows[static_cast<size_t>(f)][k], c[k]);
                    }
                }
                return makeVector(ty_f32_, {c[0], c[1], c[2]});
            }

            std::vector<uint32_t> unpackTexelOffsetLanes(uint32_t offset_dw, uint32_t n)
            {
                std::vector<uint32_t> oc;
                for (uint32_t i = 0; i < n; ++i)
                {
                    uint32_t f = emitBinop(spv::OpShiftLeftLogical, ty_u32_, offset_dw, constU32(26u - 8u * i));
                    f = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, f, constU32(26u));
                    oc.push_back(emitUnop(spv::OpBitcast, ty_i32_, f));
                }
                return oc;
            }

            uint32_t unpackTexelOffsets(uint32_t offset_dw, uint32_t n)
            {
                return makeVector(ty_i32_, unpackTexelOffsetLanes(offset_dw, n));
            }

            // The value `reg` holds at `at` when a v_mov_b32 of an immediate in the same block sets it and nothing in
            // between may overwrite it (sample offsets must be constants in Vulkan; the compiler materializes them so).
            std::optional<uint32_t> constantVgprBefore(const ir::Instruction& at, uint32_t reg) const
            {
                for (const auto& bb : prog_.blocks)
                {
                    const auto it = std::find_if(bb.insts.begin(), bb.insts.end(), [&](const ir::Instruction& i) {
                        return i.source_offset == at.source_offset;
                    });
                    if (it == bb.insts.end())
                    {
                        continue;
                    }
                    for (auto p = std::make_reverse_iterator(it); p != bb.insts.rend(); ++p)
                    {
                        if (p->op == ir::OpKind::v_mov && p->dst.type == ir::ValueRef::Kind::vgpr && p->dst.reg == reg &&
                            p->src[0].type == ir::ValueRef::Kind::imm_u32 && !p->has_dpp16 && !p->has_dpp8 &&
                            !p->has_sdwa && !p->src[0].neg && !p->src[0].abs)
                        {
                            return p->src[0].imm;
                        }
                        if (ir::mayWriteVgpr(*p, reg))
                        {
                            return std::nullopt;
                        }
                    }
                    return std::nullopt;
                }
                return std::nullopt;
            }
            uint32_t mimgAddr(const ir::Instruction& ins, uint32_t slot)
            {
                const uint32_t reg = (slot < ins.mimg_addr_regs.size()) ? ins.mimg_addr_regs[slot] : 0u;
                return emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(reg, num_vgprs_ - 1u)]);
            }

            void storeTexelReg(uint32_t reg, uint32_t val)
            {
                const uint16_t r = static_cast<uint16_t>(std::min<uint32_t>(reg, num_vgprs_ - 1u));
                if (texel_write_masked_)
                {
                    writeVgprU32(r, val);
                }
                else
                {
                    emitStore(v_regs_[r], val);
                }
            }

            void writeTexelResult(const ir::Instruction& ins, const std::array<uint32_t, 4>& comps_u32, bool is_float)
            {
                std::vector<uint32_t> vals;
                const uint8_t dmask = (ins.mimg_dmask != 0u) ? ins.mimg_dmask : 0x1u;
                for (uint32_t ch = 0; ch < 4u; ++ch)
                {
                    if (((dmask >> ch) & 1u) != 0u)
                    {
                        vals.push_back(comps_u32[ch]);
                    }
                }
                uint32_t reg = ins.vdata;
                if (!ins.mimg_d16)
                {
                    for (const uint32_t v : vals)
                    {
                        storeTexelReg(reg++, v);
                    }
                }
                else
                {
                    for (size_t i = 0; i < vals.size(); i += 2)
                    {
                        const uint32_t lo = vals[i];
                        const uint32_t hi = (i + 1 < vals.size()) ? vals[i + 1] : constU32(0u);
                        uint32_t packed = 0;
                        if (is_float)
                        {
                            packed = emitPackHalf2x16(bitcastU32ToF32(lo), bitcastU32ToF32(hi));
                        }
                        else
                        {
                            packed = packU16x2(lo, hi);
                        }
                        storeTexelReg(reg++, packed);
                    }
                }
                // TFE/LWE status dword: report "resident" (0).
                const uint32_t channel_regs = ins.mimg_d16 ? static_cast<uint32_t>((vals.size() + 1u) / 2u)
                                                           : static_cast<uint32_t>(vals.size());
                if (ins.data_dwords > channel_regs)
                {
                    storeTexelReg(reg, constU32(0u));
                }
            }

            // Reads the dmask-selected store data channels (missing channels are 0) as raw u32 bits.
            std::array<uint32_t, 4> readTexelData(const ir::Instruction& ins)
            {
                std::array<uint32_t, 4> comps{constU32(0u), constU32(0u), constU32(0u), constU32(0u)};
                const uint8_t dmask = (ins.mimg_dmask != 0u) ? ins.mimg_dmask : 0x1u;
                uint32_t reg = ins.vdata;
                uint32_t half = 0;
                uint32_t cur = 0;
                for (uint32_t ch = 0; ch < 4u; ++ch)
                {
                    if (((dmask >> ch) & 1u) == 0u)
                    {
                        continue;
                    }
                    if (!ins.mimg_d16)
                    {
                        comps[ch] = emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(reg++, num_vgprs_ - 1u)]);
                        continue;
                    }
                    if (half == 0u)
                    {
                        cur = emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(reg++, num_vgprs_ - 1u)]);
                    }
                    const auto [lo, hi] = emitUnpackHalf2x16(cur);
                    comps[ch] = bitcastF32ToU32(half == 0u ? lo : hi);
                    half ^= 1u;
                }
                return comps;
            }

            // MIMG lowering. Address dwords follow the GFX10 layout: [offset] [bias] [z-compare] coords... [lod].
            uint32_t smemByteOffset(const ir::Instruction& ins)
            {
                uint32_t byte_addr = constU32(0u);
                bool has_term = false;
                if (ins.src_count >= 2u && ins.src[1].type != ir::ValueRef::Kind::none &&
                    ins.src[1].type != ir::ValueRef::Kind::null_reg &&
                    !(ins.src[1].type == ir::ValueRef::Kind::imm_u32 && ins.src[1].imm == 0u))
                {
                    byte_addr = readU32(ins.src[1]);
                    has_term = true;
                }
                if (ins.simm != 0)
                {
                    const uint32_t c_off = constU32(static_cast<uint32_t>(ins.simm));
                    byte_addr = has_term ? emitBinop(spv::OpIAdd, ty_u32_, byte_addr, c_off) : c_off;
                }
                return byte_addr;
            }
            uint32_t emitMubufByteAddr(const ir::Instruction& ins, uint32_t stride_bytes, uint32_t stride_id = 0u)
            {
                uint32_t byte_addr = constU32(0u);
                bool has_term = false;
                auto scale = [&](uint32_t idx_val) {
                    if (stride_id != 0u)
                    {
                        return emitBinop(spv::OpIMul, ty_u32_, idx_val, stride_id);
                    }
                    const uint32_t stride = (stride_bytes > 0u) ? stride_bytes : 4u;
                    return (stride == 1u) ? idx_val : emitBinop(spv::OpIMul, ty_u32_, idx_val, constU32(stride));
                };

                if (ins.mubuf_idxen && ins.mubuf_offen)
                {
                    const uint32_t idx_val = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
                    const uint32_t off_val = emitLoad(ty_u32_, v_regs_[ins.vaddr + 1u]);
                    byte_addr = emitBinop(spv::OpIAdd, ty_u32_, scale(idx_val), off_val);
                    has_term = true;
                }
                else if (ins.mubuf_idxen)
                {
                    byte_addr = scale(emitLoad(ty_u32_, v_regs_[ins.vaddr]));
                    has_term = true;
                }
                else if (ins.mubuf_offen)
                {
                    byte_addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
                    has_term = true;
                }

                if (ins.mubuf_offset != 0u)
                {
                    const uint32_t c_off = constU32(ins.mubuf_offset);
                    byte_addr = has_term ? emitBinop(spv::OpIAdd, ty_u32_, byte_addr, c_off) : c_off;
                    has_term = true;
                }

                if (ins.src_count >= 3u && ins.src[2].type != ir::ValueRef::Kind::none &&
                    ins.src[2].type != ir::ValueRef::Kind::null_reg &&
                    !(ins.src[2].type == ir::ValueRef::Kind::imm_u32 && ins.src[2].imm == 0u))
                {
                    const uint32_t soff = readU32(ins.src[2]);
                    byte_addr = has_term ? emitBinop(spv::OpIAdd, ty_u32_, byte_addr, soff) : soff;
                }
                return byte_addr;
            }

            // ---- Graphics I/O ----

            const GraphicsEmitConfig& gfx() const noexcept { return *opts_.graphics; }

            uint32_t input(Op op, uint32_t ty, uint32_t a = 0, uint32_t b = 0, uint32_t c = 0)
            {
                return fn_.add(op, typeOf(ty), cur_, {}, a, b, c);
            }

            void output(OutputKind kind, uint32_t slot, uint32_t comp, uint32_t value, uint32_t active,
                        uint32_t high = 0u)
            {
                const uint32_t id = fn_.add(Op::output, kVoid, cur_, {active, value}, static_cast<uint32_t>(kind), slot, comp);
                fn_.at(id).d = high;
            }

            void storeVgprInit(uint32_t reg, uint32_t value)
            {
                if (reg < num_vgprs_) emitStore(v_regs_[reg], value);
            }

            void storeSgprInit(uint32_t reg, uint32_t value)
            {
                if (reg < num_sgprs_) emitStore(s_regs_[reg], value);
            }

            void gfxFetchAttributes()
            {
                const auto& g = gfx();
                for (size_t i = 0; i < g.vertex_attributes.size(); ++i)
                {
                    const auto& a = g.vertex_attributes[i];
                    for (uint32_t c = 0; c < std::min<uint32_t>(a.channels, 4u); ++c)
                    {
                        const uint32_t ty = a.type == IoType::u32 ? ty_u32_ : (a.type == IoType::i32 ? ty_i32_ : ty_f32_);
                        const uint32_t comp = input(Op::vertex_attr, ty, static_cast<uint32_t>(i), c);
                        if (a.vgpr + c < num_vgprs_) writeVgprU32(static_cast<uint16_t>(a.vgpr + c), comp);
                    }
                }
            }

            void prolog()
            {
                for (const auto& u : plan_.user_data)
                {
                    if (u.sgpr >= num_sgprs_) continue;
                    writeSgprU32(ir::ValueRef::makeSgpr(u.sgpr, 1u), input(Op::user_data, ty_u32_, u.dword));
                }
                if (opts_.stage == ShaderStage::compute)
                {
                    prologCompute();
                    return;
                }
                const auto& g = gfx();
                if (opts_.stage == ShaderStage::vertex)
                {
                    storeVgprInit(0u, input(Op::vertex_id, ty_u32_));
                    storeVgprInit(3u, input(Op::instance_id, ty_u32_));
                    if (!prog_.uses_swappc) gfxFetchAttributes();
                    return;
                }
                // EXEC starts as the covered (non-helper) lanes; s_wqm re-enables the helpers.
                emitStore(exec_var_, emitUnop(spv::OpLogicalNot, ty_bool_, input(Op::helper, ty_bool_)));
                static constexpr uint8_t kVgprs[16] = {2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1};
                uint32_t reg = 0;
                for (uint32_t bit = 0; bit < 16u; ++bit)
                {
                    if (((g.spi_ps_input_addr >> bit) & 1u) == 0u) continue;
                    uint32_t value = 0;
                    if (bit >= 8u && bit <= 11u)
                    {
                        value = input(Op::frag_coord, ty_f32_, bit - 8u);
                    }
                    else if (bit == 12u)
                    {
                        value = emitSelect(ty_f32_, input(Op::front_facing, ty_bool_), constF32(1.0f), constF32(-1.0f));
                    }
                    else if (bit == 13u)
                    {
                        value = g.uses_sample_id
                                    ? emitBinop(spv::OpShiftLeftLogical, ty_u32_, input(Op::sample_id, ty_u32_), constU32(8u))
                                    : constU32(0u);
                    }
                    else if (bit == 14u)
                    {
                        value = input(Op::sample_mask_in, ty_u32_);
                    }
                    else if (bit == 15u)
                    {
                        const uint32_t x = emitUnop(spv::OpConvertFToU, ty_u32_, input(Op::frag_coord, ty_f32_, 0u));
                        const uint32_t y = emitUnop(spv::OpConvertFToU, ty_u32_, input(Op::frag_coord, ty_f32_, 1u));
                        value = packU16x2(x, y);
                    }
                    if (bit < 7u && bit != 3u && g.barycentric_fallback)
                    {
                        // Hardware I/J weight vertices 1 and 2 against P0 = vertex 0.
                        storeVgprInit(reg, input(Op::bary, ty_f32_, bit, 1u));
                        storeVgprInit(reg + 1u, input(Op::bary, ty_f32_, bit, 2u));
                        reg += kVgprs[bit];
                        continue;
                    }
                    for (uint32_t k = 0; k < kVgprs[bit]; ++k)
                    {
                        storeVgprInit(reg + k, (bit < 8u) ? constU32(0u) : value);
                    }
                    reg += kVgprs[bit];
                }
            }

            // Component c of an export as raw u32 bits; compressed exports carry f16 pairs (expanded to f32).
            uint32_t exportComponent(const ir::Instruction& ins, uint32_t c, bool as_f32_from_f16)
            {
                if (!ins.exp_compr)
                {
                    return emitLoad(ty_u32_, v_regs_[ins.exp_vsrc[c]]);
                }
                const uint32_t packed = emitLoad(ty_u32_, v_regs_[ins.exp_vsrc[c / 2u]]);
                if (as_f32_from_f16)
                {
                    const auto [lo, hi] = emitUnpackHalf2x16(packed);
                    return bitcastF32ToU32((c & 1u) != 0u ? hi : lo);
                }
                return (c & 1u) != 0u ? emitBinop(spv::OpShiftRightLogical, ty_u32_, packed, constU32(16u))
                                      : emitBinop(spv::OpBitwiseAnd, ty_u32_, packed, constU32(0xFFFFu));
            }

            uint32_t u32As(IoType t, uint32_t u)
            {
                const uint32_t ty = (t == IoType::u32) ? ty_u32_ : ((t == IoType::i32) ? ty_i32_ : ty_f32_);
                return (t == IoType::u32) ? u : emitUnop(spv::OpBitcast, ty, u);
            }

            bool gfxExport(const ir::Instruction& ins)
            {
                const auto& g = gfx();
                const uint32_t active = execValue();
                const uint8_t tgt = ins.exp_tgt;
                auto enabled = [&](uint32_t c) { return ((ins.exp_en >> c) & 1u) != 0u; };
                if (opts_.stage == ShaderStage::pixel)
                {
                    if (tgt <= ir::exp_target::mrt7)
                    {
                        const IoType t = g.rt_types[tgt];
                        const bool alpha_only = ((g.rt_alpha_only >> tgt) & 1u) != 0u;
                        for (uint32_t c = 0; c < 4u; ++c)
                        {
                            if (!enabled(c) || (alpha_only && c != 3u)) continue;
                            const uint32_t raw = exportComponent(ins, c, t == IoType::f32);
                            uint32_t v = raw;
                            if (ins.exp_compr && t == IoType::i32)
                            {
                                v = emitBinop(spv::OpShiftRightArithmetic, ty_u32_,
                                              emitBinop(spv::OpShiftLeftLogical, ty_u32_, raw, constU32(16u)), constU32(16u));
                            }
                            output(OutputKind::mrt, tgt, c, u32As(t, v), active);
                            if (alpha_only)
                            {
                                // Alpha stays in .a too, for blend factors that read the source alpha.
                                output(OutputKind::mrt, tgt, 0u, u32As(t, v), active);
                            }
                        }
                    }
                    else if (tgt == ir::exp_target::mrtz)
                    {
                        // 32-bit Z export layout: x = depth, y = stencil reference, z = sample mask.
                        if (enabled(0) && (g.mrtz_components & 1u) != 0u && (g.db_shader_control & 1u) != 0u)
                        {
                            output(OutputKind::frag_depth, 0u, 0u, bitcastU32ToF32(exportComponent(ins, 0u, true)), active);
                        }
                        if (enabled(1) && (g.mrtz_components & 2u) != 0u && (g.db_shader_control & 2u) != 0u)
                        {
                            output(OutputKind::stencil, 0u, 0u, emitUnop(spv::OpBitcast, ty_i32_, exportComponent(ins, 1u, false)),
                                   active);
                        }
                        if (enabled(2) && (g.mrtz_components & 4u) != 0u && ((g.db_shader_control >> 8) & 1u) != 0u)
                        {
                            output(OutputKind::sample_mask, 0u, 0u,
                                   emitUnop(spv::OpBitcast, ty_i32_, exportComponent(ins, 2u, false)), active);
                        }
                    }
                    else if (tgt != ir::exp_target::null_target)
                    {
                        return fail(ins, "exp target in a pixel shader");
                    }
                    if (ins.exp_done && g.has_done_export)
                    {
                        emitStore(kLocAlive,
                                  emitBinop(spv::OpLogicalOr, ty_bool_, readVariable(kLocAlive, cur_), active));
                    }
                    return true;
                }

                // VS: under an EXEC guard in the emitter; here each store carries EXEC as its predicate.
                if (tgt == ir::exp_target::pos0)
                {
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        if (!enabled(c)) continue;
                        output(OutputKind::position, 0u, c, bitcastU32ToF32(exportComponent(ins, c, true)), active);
                    }
                    return true;
                }
                if (tgt > ir::exp_target::pos0 && tgt <= ir::exp_target::pos3)
                {
                    if (((g.pa_cl_vs_out_cntl >> 21) & 1u) != 0u)
                    {
                        return fail(ins, "VS misc export vector");
                    }
                    const uint32_t clip_mask = g.pa_cl_vs_out_cntl & 0xFFu;
                    const uint32_t cull_mask = (g.pa_cl_vs_out_cntl >> 8) & 0xFFu;
                    const uint32_t base = (tgt - ir::exp_target::pos0 - 1u) * 4u;
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        const uint32_t d = base + c;
                        if (!enabled(c) || d >= 8u) continue;
                        const uint32_t value = bitcastU32ToF32(exportComponent(ins, c, true));
                        if (((clip_mask >> d) & 1u) != 0u)
                        {
                            output(OutputKind::clip, 0u, static_cast<uint32_t>(std::popcount(clip_mask & ((1u << d) - 1u))),
                                   value, active);
                        }
                        if (((cull_mask >> d) & 1u) != 0u)
                        {
                            output(OutputKind::cull, 0u, static_cast<uint32_t>(std::popcount(cull_mask & ((1u << d) - 1u))),
                                   value, active);
                        }
                    }
                    return true;
                }
                if (tgt >= ir::exp_target::param0 && tgt <= ir::exp_target::param31)
                {
                    const uint32_t p = tgt - ir::exp_target::param0;
                    const uint8_t fp16 = g.param_fp16[p];
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        if (!enabled(c)) continue;
                        const uint32_t raw = exportComponent(ins, c, fp16 == 0u);
                        if (fp16 == 0u)
                        {
                            output(OutputKind::param, p, c, bitcastU32ToF32(raw), active);
                            continue;
                        }
                        // f16 parameters travel as f32 so the rasterizer interpolates them; packed pairs split the
                        // high halves into a second location.
                        const auto [lo, hi] = emitUnpackHalf2x16(raw);
                        output(OutputKind::param, p, c, lo, active);
                        if (fp16 == 2u) output(OutputKind::param, p, c, hi, active, 1u);
                    }
                    return true;
                }
                return fail(ins, "exp target not supported in this stage");
            }

            uint32_t psAttrComponent(uint32_t attr, uint32_t chan, bool high)
            {
                if (gfx().barycentric_fallback && gfx().attributes[attr].mode != InterpMode::flat)
                {
                    return psVertexComponent(attr, chan, high, 0u);
                }
                return input(Op::attr, ty_f32_, attr, chan, high ? 1u : 0u);
            }

            uint32_t psVertexComponent(uint32_t attr, uint32_t chan, bool high, uint32_t vertex)
            {
                return input(Op::attr_vertex, ty_f32_, attr, chan, (high ? 1u : 0u) | (vertex << 1));
            }

            // Barycentric fallback: P0 + P10 * I (p1) and P20 * J + D (p2), as the hardware evaluates them.
            uint32_t psInterpArith(const ir::Instruction& ins, bool second)
            {
                const uint32_t a = ins.interp_attr;
                const uint32_t p0 = psVertexComponent(a, ins.interp_chan, ins.interp_high, 0u);
                const uint32_t pk = psVertexComponent(a, ins.interp_chan, ins.interp_high, second ? 2u : 1u);
                const uint32_t delta = emitBinop(spv::OpFSub, ty_f32_, pk, p0);
                const uint32_t w = bitcastU32ToF32(readU32(ins.src[0]));
                uint32_t acc = p0;
                if (second)
                {
                    acc = (ins.op == ir::OpKind::interp_p2_f32) ? bitcastU32ToF32(readU32(ins.dst))
                                                                 : bitcastU32ToF32(readU32(ins.src[1]));
                }
                return emitGlsl3(GLSLstd450Fma, ty_f32_, delta, w, acc);
            }

            bool gfxInterp(const ir::Instruction& ins)
            {
                if (opts_.stage != ShaderStage::pixel) return fail(ins, "v_interp_* outside a pixel shader");
                const auto& g = gfx();
                const uint32_t attr = ins.interp_attr;
                if (attr >= GraphicsEmitConfig::kMaxParams ||
                    !(ins.interp_high ? g.attributes[attr].high_used : g.attributes[attr].used))
                {
                    return fail(ins, "v_interp_* attribute has no input");
                }
                using Op = ir::OpKind;
                switch (ins.op)
                {
                case Op::interp_p1_f32:
                case Op::interp_p2_f32:
                case Op::interp_p1ll_f16:
                case Op::interp_p1lv_f16:
                    if (g.barycentric_fallback && g.attributes[attr].mode != InterpMode::flat)
                    {
                        writeVgprF32(ins, psInterpArith(ins, ins.op == Op::interp_p2_f32));
                        return true;
                    }
                    // The P1/P2 pair yields the attribute interpolated at the barycentric the pre-scan mapped to the
                    // input's decoration; both halves write the final value.
                    writeVgprF32(ins, psAttrComponent(attr, ins.interp_chan, ins.interp_high));
                    return true;
                case Op::interp_p2_f16:
                    if (g.barycentric_fallback && g.attributes[attr].mode != InterpMode::flat)
                    {
                        writeVgprF16(ins, psInterpArith(ins, true));
                        return true;
                    }
                    writeVgprF16(ins, psAttrComponent(attr, ins.interp_chan, ins.interp_high));
                    return true;
                case Op::interp_mov_f32:
                {
                    if (ins.src[0].imm != 2u)
                    {
                        if (!g.barycentric_fallback || g.attributes[attr].mode == InterpMode::flat || ins.src[0].imm > 2u)
                        {
                            return fail(ins, "v_interp_mov_f32 P10/P20");
                        }
                        const uint32_t p0 = psVertexComponent(attr, ins.interp_chan, false, 0u);
                        const uint32_t pk = psVertexComponent(attr, ins.interp_chan, false, ins.src[0].imm + 1u);
                        writeVgprU32Inst(ins, bitcastF32ToU32(emitBinop(spv::OpFSub, ty_f32_, pk, p0)));
                        return true;
                    }
                    const uint32_t lo = psAttrComponent(attr, ins.interp_chan, false);
                    uint32_t raw = 0;
                    if (g.attr_fp16[attr] == 0u)
                    {
                        raw = bitcastF32ToU32(lo);
                    }
                    else
                    {
                        const uint32_t hi = (g.attr_fp16[attr] == 2u && g.attributes[attr].high_used)
                                                ? psAttrComponent(attr, ins.interp_chan, true)
                                                : constF32(0.0f);
                        raw = emitPackHalf2x16(lo, hi);
                    }
                    writeVgprU32Inst(ins, raw);
                    return true;
                }
                default:
                    break;
                }
                return fail(ins, "unexpected interpolation op");
            }

            // Per-thread fragments: the value `val` has in the quad lane `perm` selects (the emitter's
            // emitQuadNeighbor): the own value, or the own value stepped by the fine derivatives.
            uint32_t emitQuadNeighbor(uint32_t val, uint32_t perm)
            {
                const uint32_t px = laneAnd(emitUnop(spv::OpConvertFToU, ty_u32_, input(Op::frag_coord, ty_f32_, 0u)), 1u);
                const uint32_t py = laneAnd(emitUnop(spv::OpConvertFToU, ty_u32_, input(Op::frag_coord, ty_f32_, 1u)), 1u);
                const uint32_t own2 = emitBinop(
                    spv::OpShiftLeftLogical, ty_u32_,
                    emitBinop(spv::OpBitwiseOr, ty_u32_, px, emitBinop(spv::OpShiftLeftLogical, ty_u32_, py, constU32(1u))),
                    constU32(1u));
                const uint32_t k = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(perm & 0xFFu), own2), 3u);
                const uint32_t kx = laneAnd(k, 1u);
                const uint32_t ky = emitBinop(spv::OpShiftRightLogical, ty_u32_, k, constU32(1u));
                auto step = [&](uint32_t to, uint32_t from) {
                    return emitUnop(spv::OpConvertSToF, ty_f32_,
                                    emitUnop(spv::OpBitcast, ty_i32_, emitBinop(spv::OpISub, ty_u32_, to, from)));
                };
                const uint32_t f = bitcastU32ToF32(val);
                const uint32_t dx = emitBinop(spv::OpFMul, ty_f32_, step(kx, px), emitUnop(spv::OpDPdxFine, ty_f32_, f));
                const uint32_t dy = emitBinop(spv::OpFMul, ty_f32_, step(ky, py), emitUnop(spv::OpDPdyFine, ty_f32_, f));
                const uint32_t there = emitBinop(spv::OpFAdd, ty_f32_, emitBinop(spv::OpFAdd, ty_f32_, f, dx), dy);
                const uint32_t same = emitBinop(spv::OpLogicalAnd, ty_bool_, emitBinop(spv::OpIEqual, ty_bool_, kx, px),
                                                emitBinop(spv::OpIEqual, ty_bool_, ky, py));
                return emitSelect(ty_u32_, same, val, bitcastF32ToU32(there));
            }

            // ---- Memory ----

            uint32_t bufLoad(uint32_t binding, uint32_t dword_idx, uint32_t pred, uint32_t array_index = 0u,
                             bool non_uniform = false)
            {
                std::vector<uint32_t> ops{pred, dword_idx};
                if (array_index != 0u) ops.push_back(array_index);
                const uint32_t id = fn_.add(Op::buf_load, kU32, cur_, std::move(ops), binding);
                fn_.at(id).d = non_uniform ? kNonUniform : 0u;
                return id;
            }

            void bufStore(uint32_t binding, uint32_t dword_idx, uint32_t value, uint32_t pred, uint32_t array_index = 0u,
                          bool non_uniform = false)
            {
                std::vector<uint32_t> ops{pred, dword_idx, value};
                if (array_index != 0u) ops.push_back(array_index);
                const uint32_t id = fn_.add(Op::buf_store, kVoid, cur_, std::move(ops), binding);
                fn_.at(id).d = non_uniform ? kNonUniform : 0u;
            }

            uint32_t indirWord(bool is_sampler, uint32_t word)
            {
                const auto* b = is_sampler ? plan_.bindlessSamplerIndir() : plan_.bindlessResourceIndir();
                return bufLoad(b->binding, word, const_true_);
            }

            // Bindless interned pool slot (the emitter's descriptorArrayIndex): the SGPR's slot, clamped to the
            // pool's max index from the indirection header.
            uint32_t descriptorArrayIndex(uint8_t head_sgpr, bool non_uniform, bool is_sampler)
            {
                const auto* indir = is_sampler ? plan_.bindlessSamplerIndir() : plan_.bindlessResourceIndir();
                uint32_t idx = constU32(0u);
                if (head_sgpr < num_sgprs_ && indir != nullptr)
                {
                    idx = emitGlsl2(GLSLstd450UMin, ty_u32_, emitLoad(ty_u32_, s_regs_[head_sgpr]),
                                    indirWord(is_sampler, constU32(2u)));
                }
                if (non_uniform) fn_.at(idx).d |= kNonUniform;
                return idx;
            }

            struct BufRef
            {
                uint32_t binding{0};
                bool valid{false};
                uint32_t array_index{0};
                bool non_uniform{false};
            };

            BufRef resolveBuffer(const ir::Instruction& ins, uint32_t fallback_binding)
            {
                uint32_t binding = fallback_binding;
                const auto* info = plan_.findInst(ins.source_offset);
                if (info != nullptr)
                {
                    if (!info->resolved) return {};
                    binding = info->binding;
                }
                const auto* rb = plan_.findBinding(binding);
                if (rb == nullptr ||
                    (rb->kind != ResourceKind::ssbo_ro && rb->kind != ResourceKind::ssbo_rw && rb->kind != ResourceKind::unknown))
                {
                    return {};
                }
                BufRef r{};
                r.binding = binding;
                r.valid = true;
                if (rb->is_array && info != nullptr)
                {
                    r.non_uniform = info->index_non_uniform;
                    const uint8_t head_sgpr =
                        (ins.op == ir::OpKind::s_buffer_load || ins.op == ir::OpKind::s_load) ? ins.sbase : ins.srsrc;
                    r.array_index = descriptorArrayIndex(head_sgpr, r.non_uniform, false);
                }
                return r;
            }

            bool lowerSmem(const ir::Instruction& ins)
            {
                const auto* info = plan_.findInst(ins.source_offset);
                if (info != nullptr && info->is_descriptor_fetch)
                {
                    if (info->indexed && ins.sdata < num_sgprs_)
                    {
                        const auto* b = plan_.findBinding(info->binding);
                        const bool is_sampler = b != nullptr && b->kind == ResourceKind::sampler;
                        const auto* indir = is_sampler ? plan_.bindlessSamplerIndir() : plan_.bindlessResourceIndir();
                        if (b != nullptr && indir != nullptr)
                        {
                            const uint32_t rel_byte_off = emitBinop(spv::OpIAdd, ty_u32_, readU32(ins.src[0]), smemByteOffset(ins));
                            const uint32_t table_va = input(Op::user_data, ty_u32_, b->user_data_dword);
                            const uint32_t heap_base = indirWord(is_sampler, constU32(0u));
                            const uint32_t heap_count = indirWord(is_sampler, constU32(1u));
                            const uint32_t guest_va = emitBinop(spv::OpIAdd, ty_u32_, table_va, rel_byte_off);
                            const uint32_t heap_byte_off = emitBinop(spv::OpISub, ty_u32_, guest_va, heap_base);
                            const uint32_t slot_shift =
                                is_sampler ? bindless_layout::kSamplerSlotShift : bindless_layout::kResourceSlotShift;
                            const uint32_t slot = emitBinop(spv::OpShiftRightLogical, ty_u32_, heap_byte_off, constU32(slot_shift));
                            const uint32_t has_table = emitBinop(spv::OpINotEqual, ty_bool_, table_va, constU32(0u));
                            const uint32_t slot_ok = emitBinop(spv::OpULessThan, ty_bool_, slot, heap_count);
                            const uint32_t in_bounds = emitBinop(spv::OpLogicalAnd, ty_bool_, has_table, slot_ok);
                            const uint32_t word_idx =
                                emitSelect(ty_u32_, in_bounds,
                                           emitBinop(spv::OpIAdd, ty_u32_, slot, constU32(bindless_layout::kIndirHeaderWords)),
                                           constU32(0u));
                            const uint32_t raw_pool_slot = indirWord(is_sampler, word_idx);
                            emitStore(s_regs_[ins.sdata], emitSelect(ty_u32_, in_bounds, raw_pool_slot, constU32(0u)));
                        }
                        else
                        {
                            emitStore(s_regs_[ins.sdata], constU32(0u));
                        }
                    }
                    else if (info->loads_descriptor_words)
                    {
                        return lowerSmemGuest(ins, smemByteOffset(ins));
                    }
                    return true;
                }
                if (info != nullptr && info->raw_address) return lowerSmemGuest(ins, smemByteOffset(ins));
                const BufRef buf = resolveBuffer(ins, 0u);
                if (!buf.valid) return fail(ins, "unresolved SMEM buffer");
                const uint32_t byte_addr = smemByteOffset(ins);
                // A pointer derived from s_getpc_b64 reads the constant table embedded in the program (the emitter
                // branches on the base's high word; here both sides are values and the data load is guarded).
                uint32_t is_code = 0u;
                uint32_t code_idx = 0u;
                if (ins.op == ir::OpKind::s_load && prog_.uses_getpc && !prog_.code_words.empty() &&
                    ins.sbase + 1u < num_sgprs_)
                {
                    is_code = codeCheck(emitLoad(ty_u32_, s_regs_[ins.sbase + 1u]));
                    const uint32_t code_addr = emitBinop(spv::OpIAdd, ty_u32_, emitLoad(ty_u32_, s_regs_[ins.sbase]), byte_addr);
                    code_idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, code_addr, constU32(2u));
                }
                const uint32_t base_idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, byte_addr, constU32(2u));
                const uint32_t data_pred = is_code != 0u ? emitUnop(spv::OpLogicalNot, ty_bool_, is_code) : const_true_;
                for (uint32_t k = 0; k < ins.data_dwords; ++k)
                {
                    const uint32_t idx = (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
                    uint32_t val = bufLoad(buf.binding, idx, data_pred, buf.array_index, buf.non_uniform);
                    if (is_code != 0u)
                    {
                        const uint32_t word = emitBinop(spv::OpIAdd, ty_u32_, code_idx, constU32(k));
                        val = emitSelect(ty_u32_, is_code, fn_.add(tir::Op::code_word, kU32, cur_, {word}), val);
                    }
                    writeSgprU32(ir::ValueRef::makeSgpr(static_cast<uint16_t>(ins.sdata + k), 1u), val);
                }
                return true;
            }

            bool lowerMubuf(const ir::Instruction& ins, bool store)
            {
                const auto* info = plan_.findInst(ins.source_offset);
                if (info != nullptr && info->raw_address) return lowerMubufGuest(ins, store);
                const uint32_t stride = (info != nullptr) ? info->stride_bytes : 0u;
                const BufRef buf = resolveBuffer(ins, store ? 1u : 0u);
                if (!buf.valid) return fail(ins, "unresolved MUBUF buffer");
                // An idxen access without a traced stride to a runtime-stride binding scales the index by the stride
                // in its V# word 1, from the typed buffer table (the emitter's emitMubufByteAddr with a BufRef).
                uint32_t stride_id = 0u;
                if (const auto* rb = plan_.findBinding(buf.binding); rb != nullptr && rb->runtime_stride && ins.mubuf_idxen &&
                                                                     stride == 0u)
                {
                    uint32_t table = kNone;
                    uint32_t entry = 0u;
                    if (rb->uses_heap_typed_table && plan_.usesHeapTypedTable())
                    {
                        table = kHeapTypedTableBinding;
                        entry = buf.array_index != 0u ? buf.array_index : constU32(0u);
                    }
                    else if (rb->typed_table_slot != UINT32_MAX && plan_.typedBufferTable() != nullptr)
                    {
                        table = plan_.typedBufferTable()->binding;
                        entry = constU32(rb->typed_table_slot);
                    }
                    if (table != kNone)
                    {
                        const uint32_t vw1 = bufLoad(
                            table, emitBinop(spv::OpIMul, ty_u32_, entry, constU32(typed_buffer_table_layout::kEntryWords)),
                            const_true_);
                        stride_id = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw1, constU32(16u)), 0x3FFFu);
                    }
                }
                const uint32_t active = execValue();
                const uint32_t base_idx =
                    emitBinop(spv::OpShiftRightLogical, ty_u32_, emitMubufByteAddr(ins, stride, stride_id), constU32(2u));
                for (uint32_t k = 0; k < ins.data_dwords; ++k)
                {
                    const uint32_t idx = (k == 0u) ? base_idx : emitBinop(spv::OpIAdd, ty_u32_, base_idx, constU32(k));
                    if (store)
                    {
                        bufStore(buf.binding, idx, emitLoad(ty_u32_, v_regs_[ins.vdata + k]), active, buf.array_index,
                                 buf.non_uniform);
                    }
                    else
                    {
                        writeVgprU32(static_cast<uint16_t>(ins.vdata + k),
                                     bufLoad(buf.binding, idx, active, buf.array_index, buf.non_uniform));
                    }
                }
                return true;
            }


            // Exactly rounded x / d for integer-valued x (|x| < 2^24): reciprocal estimate plus one FMA
            // Newton step, which is correctly rounded for these operand ranges.
            uint32_t emitExactDiv(uint32_t x, float d)
            {
                const uint32_t r = constF32(1.0f / d);
                const uint32_t q = emitBinop(spv::OpFMul, ty_f32_, x, r);
                const uint32_t nq = emitUnop(spv::OpFNegate, ty_f32_, q);
                const uint32_t e = emitGlsl3(GLSLstd450Fma, ty_f32_, nq, constF32(d), x);
                const uint32_t res = emitGlsl3(GLSLstd450Fma, ty_f32_, e, r, q);
                // Keep drivers from re-associating the Newton step.
                for (const uint32_t id : {q, nq, e, res})
                {
                    fn_.at(id).d |= kNoContraction;
                }
                return res;
            }

            // Decodes an unsigned small float (5-bit exponent, `mbits` mantissa) or IEEE half to f32 bits.
            uint32_t emitSmallFloatToF32(uint32_t raw, uint32_t mbits, bool has_sign)
            {
                const uint32_t mant = laneAnd(raw, (1u << mbits) - 1u);
                const uint32_t exp = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, raw, constU32(mbits)), 0x1Fu);
                const uint32_t norm = emitBinop(spv::OpBitwiseOr, ty_u32_,
                                                 emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                                            emitBinop(spv::OpIAdd, ty_u32_, exp, constU32(112u)),
                                                            constU32(23u)),
                                                 emitBinop(spv::OpShiftLeftLogical, ty_u32_, mant, constU32(23u - mbits)));
                const uint32_t special = emitBinop(spv::OpBitwiseOr, ty_u32_, constU32(0x7F800000u),
                                                    emitBinop(spv::OpShiftLeftLogical, ty_u32_, mant, constU32(23u - mbits)));
                // Denormal: mant * 2^(-14 - mbits), exact in f32.
                const uint32_t denorm = bitcastF32ToU32(
                    emitBinop(spv::OpFMul, ty_f32_, emitUnop(spv::OpConvertUToF, ty_f32_, mant),
                               constF32(std::ldexp(1.0f, -14 - static_cast<int>(mbits)))));
                uint32_t r = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, exp, constU32(31u)), special, norm);
                r = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, exp, constU32(0u)), denorm, r);
                if (has_sign)
                {
                    const uint32_t sign = emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                                     laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, raw,
                                                                         constU32(mbits + 5u)),
                                                              1u),
                                                     constU32(31u));
                    r = emitBinop(spv::OpBitwiseOr, ty_u32_, r, sign);
                }
                return r;
            }

            // Converts one raw channel (already shifted down, `bits` wide) to the 32-bit register value.
            uint32_t emitChannelToReg(uint32_t raw, uint32_t bits, NumKind k)
            {
                auto sext = [&](uint32_t v) {
                    if (bits >= 32u) return v;
                    const uint32_t sh = constU32(32u - bits);
                    return emitBinop(spv::OpShiftRightArithmetic, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, sh), sh);
                };
                switch (k)
                {
                case NumKind::uint: return raw;
                case NumKind::sint: return sext(raw);
                case NumKind::uscaled: return bitcastF32ToU32(emitUnop(spv::OpConvertUToF, ty_f32_, raw));
                case NumKind::sscaled: return bitcastF32ToU32(emitUnop(spv::OpConvertSToF, ty_f32_, sext(raw)));
                case NumKind::unorm:
                {
                    if (bits >= 32u) return bitcastF32ToU32(emitUnop(spv::OpConvertUToF, ty_f32_, raw));
                    const float maxv = static_cast<float>((1u << bits) - 1u);
                    return bitcastF32ToU32(emitExactDiv(emitUnop(spv::OpConvertUToF, ty_f32_, raw), maxv));
                }
                case NumKind::snorm:
                {
                    const float maxv = static_cast<float>((1u << (bits - 1u)) - 1u);
                    const uint32_t q = emitExactDiv(emitUnop(spv::OpConvertSToF, ty_f32_, sext(raw)), maxv);
                    return bitcastF32ToU32(emitGlsl2(GLSLstd450FMax, ty_f32_, q, constF32(-1.0f)));
                }
                case NumKind::flt:
                    if (bits == 32u) return raw;
                    if (bits == 16u) return emitSmallFloatToF32(raw, 10u, true);
                    return emitSmallFloatToF32(raw, bits - 5u, false);
                }
                return raw;
            }
            // A typed access whose format is only in the V# at run time, on a texel buffer lowered to a storage
            // buffer: the emitter's emitBufferTypedRuntime, through the same SpirvModule code (a load is one call of
            // the typed_load helper, a store typed_encode and the bounded stores). D16 forms are not lowered yet.
            bool lowerTypedRuntime(const ir::Instruction& ins, const ResourceBinding& rb)
            {
                if (ins.mem_d16) return fail(ins, "runtime-format D16 typed buffer access");
                const bool is_load = ins.op == ir::OpKind::buffer_load_format;
                const BufRef buf = resolveBuffer(ins, is_load ? 0u : 1u);
                if (!buf.valid) return fail(ins, "unresolved typed buffer");
                const uint32_t active = execValue();
                // An inactive lane's descriptor index may be anything: it reads entry and element 0 instead.
                const uint32_t array_index =
                    buf.array_index != 0u ? emitSelect(ty_u32_, active, buf.array_index, constU32(0u)) : 0u;
                uint32_t entry = 0u;
                if (rb.uses_heap_typed_table)
                {
                    if (!plan_.usesHeapTypedTable()) return fail(ins, "unresolved typed buffer");
                    entry = array_index != 0u ? array_index : constU32(0u);
                }
                else
                {
                    if (plan_.typedBufferTable() == nullptr) return fail(ins, "unresolved typed buffer");
                    entry = constU32(rb.typed_table_slot);
                }
                // The element's byte offset without the index term, which the helper scales by the V#'s stride.
                ir::Instruction rest = ins;
                if (ins.mubuf_idxen)
                {
                    rest.mubuf_idxen = false;
                    rest.vaddr = static_cast<uint8_t>(ins.vaddr + (ins.mubuf_offen ? 1u : 0u));
                }
                const uint32_t off = emitMubufByteAddr(rest, 1u);
                const uint32_t index = ins.mubuf_idxen ? emitLoad(ty_u32_, v_regs_[ins.vaddr]) : constU32(0u);
                std::vector<uint32_t> ops{active, entry, index, off};
                if (!is_load)
                {
                    for (uint32_t c = 0; c < 4u; ++c)
                    {
                        ops.push_back(c < ins.fmt_channels ? emitLoad(ty_u32_, v_regs_[ins.vdata + c]) : constU32(0u));
                    }
                    if (array_index != 0u) ops.push_back(array_index);
                    const uint32_t st = fn_.add(Op::typed_store, kVoid, cur_, std::move(ops), buf.binding,
                                                rb.uses_heap_typed_table ? 1u : 0u);
                    fn_.at(st).d = buf.non_uniform ? kNonUniform : 0u;
                    return true;
                }
                if (array_index != 0u) ops.push_back(array_index);
                const uint32_t texel = fn_.add(Op::typed_load, vec(kU32, 4), cur_, std::move(ops), buf.binding,
                                               rb.uses_heap_typed_table ? 1u : 0u);
                fn_.at(texel).d = buf.non_uniform ? kNonUniform : 0u;
                for (uint32_t c = 0; c < ins.fmt_channels; ++c)
                {
                    writeVgprU32(static_cast<uint16_t>(ins.vdata + c), extract(ty_u32_, texel, c));
                }
                return true;
            }

            // [t]buffer_{load,store}_format_*: a texel buffer view or, for a static format (MTBUF, or a V# word 3
            // known at compile time), software conversion; runtime formats without texel buffers go through
            // lowerTypedRuntime.
            bool lowerTyped(const ir::Instruction& ins)
            {
                const bool is_load = (ins.op == ir::OpKind::buffer_load_format);
                const auto* info = plan_.findInst(ins.source_offset);
                if (info == nullptr || !info->resolved) return fail(ins, "unresolved typed buffer");
                const auto* rb = plan_.findBinding(info->binding);
                if (rb == nullptr) return fail(ins, "unresolved typed buffer");
                const uint32_t channels = ins.fmt_channels;
                std::array<uint32_t, 4> sel{4u, 5u, 6u, 7u};
                if (info->buf_word3_known)
                {
                    for (uint32_t c = 0; c < 4u; ++c) sel[c] = (info->buf_word3 >> (3u * c)) & 7u;
                }
                auto write_channels = [&](const std::array<uint32_t, 4>& vals, bool float_kind) {
                    if (!ins.mem_d16)
                    {
                        for (uint32_t c = 0; c < channels; ++c) writeVgprU32(static_cast<uint16_t>(ins.vdata + c), vals[c]);
                        return;
                    }
                    for (uint32_t c = 0; c < channels; c += 2)
                    {
                        const uint32_t lo = vals[c];
                        const uint32_t hi = (c + 1u < channels) ? vals[c + 1u] : constU32(0u);
                        uint32_t packed =
                            float_kind ? emitPackHalf2x16(bitcastU32ToF32(lo), bitcastU32ToF32(hi)) : packU16x2(lo, hi);
                        if (ins.mem_d16_hi)
                        {
                            const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                            packed = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(old_val, 0xFFFFu),
                                               emitBinop(spv::OpShiftLeftLogical, ty_u32_, packed, constU32(16u)));
                        }
                        writeVgprU32(static_cast<uint16_t>(ins.vdata + c / 2u), packed);
                    }
                };
                auto read_channels = [&](bool float_kind) {
                    std::array<uint32_t, 4> vals{constU32(0u), constU32(0u), constU32(0u), constU32(0u)};
                    for (uint32_t c = 0; c < channels; ++c)
                    {
                        if (!ins.mem_d16)
                        {
                            vals[c] = emitLoad(ty_u32_, v_regs_[ins.vdata + c]);
                            continue;
                        }
                        const uint32_t word = emitLoad(ty_u32_, v_regs_[ins.vdata + c / 2u]);
                        const bool use_hi = ins.mem_d16_hi || ((c & 1u) != 0u);
                        if (float_kind)
                        {
                            const auto [lo, hi] = emitUnpackHalf2x16(word);
                            vals[c] = bitcastF32ToU32(use_hi ? hi : lo);
                        }
                        else
                        {
                            vals[c] = laneAnd(use_hi ? emitBinop(spv::OpShiftRightLogical, ty_u32_, word, constU32(16u)) : word,
                                              0xFFFFu);
                        }
                    }
                    return vals;
                };
                if (!ins.buf_fmt_static && !info->buf_word3_known &&
                    (rb->typed_table_slot != UINT32_MAX || rb->uses_heap_typed_table))
                {
                    return lowerTypedRuntime(ins, *rb);
                }
                if (isTexelBufferKind(rb->kind))
                {
                    if (ins.mubuf_offen || ins.mubuf_offset != 0u ||
                        !(ins.src[2].type == ir::ValueRef::Kind::null_reg ||
                          (ins.src[2].type == ir::ValueRef::Kind::imm_u32 && ins.src[2].imm == 0u)))
                    {
                        return fail(ins, "byte offset on a texel buffer access");
                    }
                    const SampledType st = rb->stype;
                    const uint32_t sty = st == SampledType::u32 ? ty_u32_ : (st == SampledType::i32 ? ty_i32_ : ty_f32_);
                    ImageInfo ii{};
                    ii.binding = info->binding;
                    ii.non_uniform = info->index_non_uniform;
                    uint32_t res_index = 0;
                    if (rb->is_array)
                    {
                        ii.indexed = true;
                        res_index =
                            info->indexed ? descriptorArrayIndex(ins.srsrc, info->index_non_uniform, false) : constU32(0u);
                    }
                    const uint32_t index = ins.mubuf_idxen ? emitLoad(ty_u32_, v_regs_[ins.vaddr]) : constU32(0u);
                    if (is_load)
                    {
                        ii.opcode = rb->kind == ResourceKind::storage_texel_buffer ? spv::OpImageRead : spv::OpImageFetch;
                        const uint32_t texel = emitImage(ii, vec(typeOf(sty), 4u), execValue(), res_index, 0u, {index}, {});
                        write_channels(texelToU32(texel, st), st == SampledType::f32);
                        return true;
                    }
                    if (rb->kind != ResourceKind::storage_texel_buffer) return fail(ins, "typed store to a read-only texel buffer");
                    const auto vals = read_channels(st == SampledType::f32);
                    std::vector<uint32_t> comps;
                    for (const uint32_t v : vals) comps.push_back(st == SampledType::u32 ? v : emitUnop(spv::OpBitcast, sty, v));
                    ii.opcode = spv::OpImageWrite;
                    ii.writes = true;
                    emitImage(ii, kVoid, execValue(), res_index, 0u, {index, makeVector(sty, comps)}, {});
                    return true;
                }
                if (!is_load) return fail(ins, "typed buffer store with a static format");
                const uint32_t fmt_id =
                    ins.buf_fmt_static ? ins.buf_fmt : (info->buf_word3_known ? ((info->buf_word3 >> 12) & 0x7Fu) : 0u);
                const auto fmt = decodeBufFormat(fmt_id);
                if (!fmt.has_value()) return fail(ins, "unknown buffer format");
                const BufRef buf = resolveBuffer(ins, 0u);
                if (!buf.valid) return fail(ins, "unresolved typed buffer");
                if (rb->runtime_stride && ins.mubuf_idxen && info->stride_bytes == 0u)
                {
                    return fail(ins, "typed buffer with a runtime V# stride");
                }
                const bool float_kind = !isIntKind(fmt->kind);
                const uint32_t active = execValue();
                const uint32_t byte_addr = emitMubufByteAddr(ins, info->stride_bytes);
                const uint32_t dw_idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, byte_addr, constU32(2u));
                const uint32_t elem_dwords = std::max<uint32_t>(1u, fmt->bytes / 4u);
                std::vector<uint32_t> words;
                for (uint32_t k = 0; k < elem_dwords; ++k)
                {
                    const uint32_t idx = (k == 0u) ? dw_idx : emitBinop(spv::OpIAdd, ty_u32_, dw_idx, constU32(k));
                    words.push_back(bufLoad(buf.binding, idx, active, buf.array_index, buf.non_uniform));
                }
                if (fmt->bytes < 4u)
                {
                    const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(byte_addr, 3u), constU32(3u));
                    words[0] = emitBinop(spv::OpShiftRightLogical, ty_u32_, words[0], sh);
                }
                const uint32_t one = float_kind ? constU32(0x3F800000u) : constU32(1u);
                // Channels missing from the format (including W) read as 0, as the emitter verified on RDNA2.
                std::array<uint32_t, 4> conv{constU32(0u), constU32(0u), constU32(0u), constU32(0u)};
                for (uint32_t c = 0; c < fmt->channels; ++c)
                {
                    const uint32_t w = fmt->bytes <= 4u ? words[0] : words[fmt->shift[c] / 32u];
                    const uint32_t sh = fmt->bytes <= 4u ? fmt->shift[c] : fmt->shift[c] % 32u;
                    uint32_t raw = (sh == 0u) ? w : emitBinop(spv::OpShiftRightLogical, ty_u32_, w, constU32(sh));
                    if (fmt->bits[c] < 32u) raw = laneAnd(raw, (1u << fmt->bits[c]) - 1u);
                    conv[c] = emitChannelToReg(raw, fmt->bits[c], fmt->kind);
                }
                std::array<uint32_t, 4> out{};
                for (uint32_t c = 0; c < 4u; ++c)
                {
                    switch (sel[c])
                    {
                    case 0u: out[c] = constU32(0u); break;
                    case 1u: out[c] = one; break;
                    case 4u:
                    case 5u:
                    case 6u:
                    case 7u: out[c] = conv[sel[c] - 4u]; break;
                    default: out[c] = constU32(0u); break;
                    }
                }
                write_channels(out, float_kind);
                return true;
            }

            // Atomic kinds that are one SPIR-V instruction (the emitter's emitAtomicRmw without its CAS loop).
            static bool simpleAtomic(ir::AtomicKind k) noexcept
            {
                switch (k)
                {
                case ir::AtomicKind::add:
                case ir::AtomicKind::sub:
                case ir::AtomicKind::and_:
                case ir::AtomicKind::or_:
                case ir::AtomicKind::xor_:
                case ir::AtomicKind::umin:
                case ir::AtomicKind::umax:
                case ir::AtomicKind::smin:
                case ir::AtomicKind::smax:
                case ir::AtomicKind::swap:
                case ir::AtomicKind::cmpswap:
                    return true;
                default:
                    return false;
                }
            }

            bool lowerBufferAtomic(const ir::Instruction& ins)
            {
                using Op = ir::OpKind;
                ir::AtomicKind kind = ir::AtomicKind::add;
                switch (ins.op)
                {
                case Op::buffer_atomic_add: kind = ir::AtomicKind::add; break;
                case Op::buffer_atomic_sub: kind = ir::AtomicKind::sub; break;
                case Op::buffer_atomic_and: kind = ir::AtomicKind::and_; break;
                case Op::buffer_atomic_or: kind = ir::AtomicKind::or_; break;
                case Op::buffer_atomic_xor: kind = ir::AtomicKind::xor_; break;
                case Op::buffer_atomic_umin: kind = ir::AtomicKind::umin; break;
                case Op::buffer_atomic_umax: kind = ir::AtomicKind::umax; break;
                case Op::buffer_atomic_smin: kind = ir::AtomicKind::smin; break;
                case Op::buffer_atomic_smax: kind = ir::AtomicKind::smax; break;
                case Op::buffer_atomic_swap: kind = ir::AtomicKind::swap; break;
                case Op::buffer_atomic_cmpswap: kind = ir::AtomicKind::cmpswap; break;
                case Op::buffer_atomic_inc: kind = ir::AtomicKind::inc; break;
                case Op::buffer_atomic_dec: kind = ir::AtomicKind::dec; break;
                default: break;
                }
                if (!simpleAtomic(kind)) return fail(ins, "buffer atomic kind without a single SPIR-V instruction");
                const auto* info = plan_.findInst(ins.source_offset);
                if (info != nullptr && info->raw_address) return fail(ins, "MUBUF through the address table");
                const uint32_t stride = (info != nullptr) ? info->stride_bytes : 0u;
                const BufRef buf = resolveBuffer(ins, 1u);
                if (!buf.valid) return fail(ins, "unresolved MUBUF buffer");
                if (const auto* rb = plan_.findBinding(buf.binding); rb != nullptr && rb->runtime_stride && ins.mubuf_idxen &&
                                                                     stride == 0u)
                {
                    return fail(ins, "buffer atomic with a runtime V# stride");
                }
                const uint32_t idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, emitMubufByteAddr(ins, stride), constU32(2u));
                const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                const uint32_t cmp = (kind == ir::AtomicKind::cmpswap) ? emitLoad(ty_u32_, v_regs_[ins.vdata + 1u]) : val;
                std::vector<uint32_t> ops{execValue(), idx, val, cmp};
                if (buf.array_index != 0u) ops.push_back(buf.array_index);
                const uint32_t old_val =
                    fn_.add(tir::Op::buf_atomic, kU32, cur_, std::move(ops), buf.binding, static_cast<uint32_t>(kind));
                fn_.at(old_val).d = buf.non_uniform ? kNonUniform : 0u;
                if (ins.glc) writeVgprU32(ins.vdata, old_val);
                return true;
            }

            struct ImageShape
            {
                uint32_t spv_dim{spv::Dim2D};
                uint32_t coords{2};
                bool arrayed{false};
                bool ms{false};
            };

            static ImageShape shapeOf(ImageDim d) noexcept
            {
                switch (d)
                {
                case ImageDim::d1: return {spv::Dim1D, 1u, false, false};
                case ImageDim::d2: return {spv::Dim2D, 2u, false, false};
                case ImageDim::d3: return {spv::Dim3D, 3u, false, false};
                case ImageDim::cube: return {spv::DimCube, 3u, false, false};
                case ImageDim::d1_array: return {spv::Dim1D, 2u, true, false};
                case ImageDim::d2_array: return {spv::Dim2D, 3u, true, false};
                case ImageDim::d2_msaa: return {spv::Dim2D, 2u, false, true};
                case ImageDim::d2_msaa_array: return {spv::Dim2D, 3u, true, true};
                }
                return {};
            }

            static uint32_t sext6(uint32_t v) noexcept
            {
                return static_cast<uint32_t>(static_cast<int32_t>((v & 0x3Fu) << 26) >> 26);
            }

            uint32_t emitImage(ImageInfo info, Type result, uint32_t pred, uint32_t res_index, uint32_t smp_index,
                               const std::vector<uint32_t>& direct, const std::map<uint32_t, std::vector<uint32_t>>& extra)
            {
                std::vector<uint32_t> ops{pred};
                if (info.indexed) ops.push_back(res_index);
                if (info.sampler_indexed) ops.push_back(smp_index);
                ops.insert(ops.end(), direct.begin(), direct.end());
                info.direct_operands = static_cast<uint8_t>(direct.size());
                info.operand_mask = 0u;
                for (const auto& [bit, ids] : extra)
                {
                    info.operand_mask |= bit;
                    ops.insert(ops.end(), ids.begin(), ids.end());
                }
                fn_.images.push_back(info);
                const uint32_t id = fn_.add(Op::image, result, cur_, std::move(ops), static_cast<uint32_t>(fn_.images.size() - 1u));
                if (info.writes || info.atomic) fn_.at(id).d |= kWritesMemory;
                return id;
            }

            bool lowerImage(const ir::Instruction& ins)
            {
                using Op = ir::OpKind;
                if (ins.op == Op::image_bvh_intersect_ray && opts_.stage == ShaderStage::compute) return lowerBvh(ins);
                const auto* info = plan_.findInst(ins.source_offset);
                const ResourceBinding* rb = info != nullptr && info->resolved ? plan_.findBinding(info->binding) : nullptr;
                if (rb == nullptr) return fail(ins, "unresolved MIMG descriptor");
                if (!isImageKind(rb->kind)) return fail(ins, "MIMG resource is not an image");
                if (ins.op == Op::image_bvh_intersect_ray || ins.op == Op::image_store_mip)
                {
                    return fail(ins, "image BVH / store_mip");
                }
                const bool storage = (rb->kind == ResourceKind::storage_image);
                const ImageDim dim = static_cast<ImageDim>(ins.mimg_dim & 7u);
                const ImageShape shape = shapeOf(rb->dim);
                if (dim == ImageDim::cube && ins.op != Op::image_sample && ins.op != Op::image_gather4 &&
                    ins.op != Op::image_get_resinfo)
                {
                    return fail(ins, "MIMG cube texel addressing");
                }
                const uint16_t fl = ins.mimg_flags;
                const bool sampler_op = ins.op == Op::image_sample || ins.op == Op::image_gather4 || ins.op == Op::image_get_lod;
                if ((sampler_op || ins.op == Op::image_load_mip) && storage) return fail(ins, "sampling a storage image");
                if ((ins.op == Op::image_store || ins.op == Op::image_atomic) && !storage)
                {
                    return fail(ins, "image store / atomic to a sampled image");
                }
                const bool gather_lod = ins.op == Op::image_gather4 && (fl & (ir::mimg_flag::lod | ir::mimg_flag::bias)) != 0u;
                bool implicit_lod = (ins.op == Op::image_sample &&
                                     (fl & (ir::mimg_flag::lz | ir::mimg_flag::lod | ir::mimg_flag::deriv)) == 0u) ||
                                    ins.op == Op::image_get_lod ||
                                    (ins.op == Op::image_gather4 && (fl & ir::mimg_flag::bias) != 0u);
                if ((fl & ir::mimg_flag::deriv) != 0u && ins.mimg_a16) return fail(ins, "image_sample_d with A16");
                if (implicit_lod && opts_.stage == ShaderStage::vertex)
                {
                    if (ins.op == Op::image_get_lod) return fail(ins, "image_get_lod in a vertex shader");
                    implicit_lod = false;
                }
                if (implicit_lod && opts_.stage == ShaderStage::compute)
                {
                    // AMD quads are 4 consecutive lanes: a linear derivative group.
                    const uint64_t total = static_cast<uint64_t>(std::max<uint32_t>(1u, opts_.workgroup_size[0])) *
                                           std::max<uint32_t>(1u, opts_.workgroup_size[1]) *
                                           std::max<uint32_t>(1u, opts_.workgroup_size[2]);
                    if ((total % 4u) != 0u) return fail(ins, "implicit-LOD sampling in a workgroup not a multiple of 4");
                    fn_.derivatives = true;
                }
                std::optional<uint32_t> const_offset{};
                if ((fl & ir::mimg_flag::offset) != 0u && ins.mimg_addr_count > 0u)
                {
                    const_offset = constantVgprBefore(ins, ins.mimg_addr_regs[0]);
                }
                if (ins.op == Op::image_sample && (fl & ir::mimg_flag::offset) != 0u &&
                    (!const_offset.has_value() || shape.spv_dim == spv::DimCube))
                {
                    return fail(ins, "image_sample_*_o with a non-constant offset");
                }
                if (ins.op == Op::image_get_lod && dim == ImageDim::cube) return fail(ins, "image_get_lod on a cube");
                if ((fl & ir::mimg_flag::clamp) != 0u && ins.op != Op::image_sample) return fail(ins, "MIMG LOD clamp on a gather");
                if (gather_lod && !opts_.features.gather_bias_lod_amd) return fail(ins, "gather4 with LOD / bias");
                if (sampler_op && !info->has_sampler) return fail(ins, "MIMG sampling without a sampler");

                const SampledType st = rb->stype;
                const uint32_t comp_ty = st == SampledType::u32 ? ty_u32_ : (st == SampledType::i32 ? ty_i32_ : ty_f32_);
                const Type vec4_ty = vec(typeOf(comp_ty), 4u);
                const bool is_float = (st == SampledType::f32);
                const bool non_uniform = info->index_non_uniform;

                ImageInfo ii{};
                ii.binding = info->binding;
                ii.non_uniform = non_uniform;
                ii.implicit_lod = implicit_lod;
                uint32_t res_index = 0;
                if (rb->is_array)
                {
                    ii.indexed = true;
                    res_index = info->indexed ? descriptorArrayIndex(ins.srsrc, non_uniform, false) : constU32(0u);
                }
                uint32_t smp_index = 0;
                if (sampler_op)
                {
                    ii.sampled = true;
                    ii.sampler_binding = info->sampler_binding;
                    const auto* sb = plan_.findBinding(info->sampler_binding);
                    if (sb == nullptr) return fail(ins, "missing sampler binding");
                    if (sb->is_array)
                    {
                        ii.sampler_indexed = true;
                        smp_index = info->sampler_indexed ? descriptorArrayIndex(ins.mimg_ssamp, non_uniform, true)
                                                          : constU32(0u);
                    }
                }
                // Implicit-LOD ops take derivatives across the quad, so they run for every invocation (like
                // hardware WQM); results are EXEC-masked on write instead. The others are guarded by EXEC.
                const uint32_t pred = implicit_lod ? const_true_ : execValue();

                auto int_coords = [&](uint32_t first) {
                    std::vector<uint32_t> c;
                    for (uint32_t i = 0; i < shape.coords; ++i) c.push_back(mimgComp(ins, first, i, false));
                    return makeVector(ty_u32_, c);
                };

                switch (ins.op)
                {
                case Op::image_atomic:
                {
                    if (!simpleAtomic(ins.atomic)) return fail(ins, "image atomic kind without a single SPIR-V instruction");
                    ImageInfo a = ii;
                    a.atomic = true;
                    a.atomic_kind = static_cast<uint8_t>(ins.atomic);
                    const uint32_t coord = int_coords(0u);
                    const uint32_t sample = shape.ms ? mimgComp(ins, 0u, shape.coords, false) : constU32(0u);
                    const uint32_t val = emitLoad(ty_u32_, v_regs_[ins.vdata]);
                    const uint32_t cmp =
                        (ins.atomic == ir::AtomicKind::cmpswap) ? emitLoad(ty_u32_, v_regs_[ins.vdata + 1u]) : val;
                    const uint32_t old_val = emitImage(a, kU32, execValue(), res_index, 0u, {coord, sample, val, cmp}, {});
                    if (ins.glc) writeVgprU32(ins.vdata, old_val);
                    return true;
                }
                case Op::image_get_resinfo:
                {
                    const uint32_t n = (shape.spv_dim == spv::DimCube) ? 2u : shape.coords;
                    const Type size_ty = vec(kU32, static_cast<uint8_t>(n));
                    ImageInfo q = ii;
                    uint32_t size = 0;
                    if (storage || shape.ms)
                    {
                        q.opcode = spv::OpImageQuerySize;
                        size = emitImage(q, size_ty, pred, res_index, 0u, {}, {});
                    }
                    else
                    {
                        q.opcode = spv::OpImageQuerySizeLod;
                        size = emitImage(q, size_ty, pred, res_index, 0u, {mimgComp(ins, 0u, 0u, false)}, {});
                    }
                    uint32_t levels = constU32(1u);
                    if (!storage && !shape.ms)
                    {
                        ImageInfo l = ii;
                        l.opcode = spv::OpImageQueryLevels;
                        levels = emitImage(l, kU32, pred, res_index, 0u, {}, {});
                    }
                    std::array<uint32_t, 4> comps{constU32(1u), constU32(1u), constU32(1u), levels};
                    for (uint32_t i = 0; i < n; ++i) comps[i] = (n == 1u) ? size : extract(ty_u32_, size, i);
                    writeTexelResult(ins, comps, false);
                    return true;
                }
                case Op::image_load:
                case Op::image_load_mip:
                {
                    const uint32_t coord = int_coords(0u);
                    const uint32_t slot = shape.coords;
                    ImageInfo l = ii;
                    l.decorate = non_uniform;
                    std::map<uint32_t, std::vector<uint32_t>> extra;
                    if (storage)
                    {
                        l.opcode = spv::OpImageRead;
                        if (shape.ms) extra[spv::ImageOperandsSampleMask] = {mimgComp(ins, 0u, slot, false)};
                    }
                    else
                    {
                        l.opcode = spv::OpImageFetch;
                        if (shape.ms)
                        {
                            extra[spv::ImageOperandsSampleMask] = {mimgComp(ins, 0u, slot, false)};
                        }
                        else
                        {
                            extra[spv::ImageOperandsLodMask] = {(ins.op == Op::image_load_mip) ? mimgComp(ins, 0u, slot, false)
                                                                                               : constU32(0u)};
                        }
                    }
                    const uint32_t texel = emitImage(l, vec4_ty, pred, res_index, 0u, {coord}, extra);
                    writeTexelResult(ins, texelToU32(texel, st), is_float);
                    return true;
                }
                case Op::image_store:
                {
                    const uint32_t coord = int_coords(0u);
                    const auto data = readTexelData(ins);
                    std::vector<uint32_t> comps;
                    for (const uint32_t c : data)
                    {
                        comps.push_back((st == SampledType::u32) ? c : emitUnop(spv::OpBitcast, comp_ty, c));
                    }
                    const uint32_t texel = makeVector(comp_ty, comps);
                    ImageInfo w = ii;
                    w.opcode = spv::OpImageWrite;
                    w.writes = true;
                    std::map<uint32_t, std::vector<uint32_t>> extra;
                    if (shape.ms) extra[spv::ImageOperandsSampleMask] = {mimgComp(ins, 0u, shape.coords, false)};
                    emitImage(w, kVoid, execValue(), res_index, 0u, {coord, texel}, extra);
                    return true;
                }
                case Op::image_sample:
                case Op::image_gather4:
                case Op::image_get_lod:
                    break;
                default:
                    return fail(ins, "MIMG op");
                }

                const bool is_cube = shape.spv_dim == spv::DimCube;
                uint32_t slot = 0;
                uint32_t offset_dw = 0;
                if ((fl & ir::mimg_flag::offset) != 0u) offset_dw = mimgAddr(ins, slot++);
                uint32_t bias = 0;
                if ((fl & ir::mimg_flag::bias) != 0u) bias = bitcastU32ToF32(mimgAddr(ins, slot++));
                uint32_t dref = 0;
                if ((fl & ir::mimg_flag::compare) != 0u) dref = bitcastU32ToF32(mimgAddr(ins, slot++));
                std::vector<uint32_t> dx;
                std::vector<uint32_t> dy;
                if ((fl & ir::mimg_flag::deriv) != 0u)
                {
                    const uint32_t g = is_cube ? 2u : shape.coords - (shape.arrayed ? 1u : 0u);
                    for (uint32_t i = 0; i < g; ++i) dx.push_back(bitcastU32ToF32(mimgAddr(ins, slot + i)));
                    for (uint32_t i = 0; i < g; ++i) dy.push_back(bitcastU32ToF32(mimgAddr(ins, slot + g + i)));
                    slot += 2u * g;
                }
                const uint32_t whole = slot;
                std::vector<uint32_t> fc;
                for (uint32_t i = 0; i < shape.coords; ++i) fc.push_back(bitcastU32ToF32(mimgComp(ins, whole, i, true)));
                const uint32_t coord = is_cube ? emitCubeDirection(fc) : makeVector(ty_f32_, fc);
                uint32_t grad_x = 0;
                uint32_t grad_y = 0;
                if (!dx.empty())
                {
                    grad_x = is_cube ? emitCubeGradient(fc[2], dx[0], dx[1]) : makeVector(ty_f32_, dx);
                    grad_y = is_cube ? emitCubeGradient(fc[2], dy[0], dy[1]) : makeVector(ty_f32_, dy);
                }
                uint32_t lod = 0;
                if ((fl & ir::mimg_flag::lod) != 0u) lod = bitcastU32ToF32(mimgComp(ins, whole, shape.coords, true));
                uint32_t min_lod = 0;
                if ((fl & ir::mimg_flag::clamp) != 0u) min_lod = bitcastU32ToF32(mimgComp(ins, whole, shape.coords, true));
                const uint32_t n_off = shape.coords - (shape.arrayed ? 1u : 0u);

                std::map<uint32_t, std::vector<uint32_t>> img_operands;
                if (const_offset.has_value())
                {
                    std::vector<int32_t> oc;
                    for (uint32_t i = 0; i < n_off; ++i) oc.push_back(static_cast<int32_t>(sext6(*const_offset >> (8u * i))));
                    img_operands[spv::ImageOperandsConstOffsetMask] = {constIvec(oc)};
                }
                else if (offset_dw != 0u)
                {
                    img_operands[spv::ImageOperandsOffsetMask] = {unpackTexelOffsets(offset_dw, n_off)};
                }
                if (min_lod != 0u) img_operands[spv::ImageOperandsMinLodMask] = {min_lod};
                auto dref_comps = [&](uint32_t r) {
                    return std::array<uint32_t, 4>{(st == SampledType::u32) ? r : emitUnop(spv::OpBitcast, ty_u32_, r),
                                                   constU32(0u), constU32(0u), constU32(0u)};
                };
                const uint32_t component = static_cast<uint32_t>(
                    std::countr_zero(static_cast<unsigned>((ins.mimg_dmask != 0u) ? ins.mimg_dmask : 1u)));

                ii.decorate = non_uniform;
                std::array<uint32_t, 4> comps{};
                if (ins.op == Op::image_get_lod)
                {
                    ii.opcode = spv::OpImageQueryLod;
                    const uint32_t r = emitImage(ii, vec(kF32, 2), pred, res_index, smp_index, {coord}, {});
                    comps = {bitcastF32ToU32(extract(ty_f32_, r, 0u)), bitcastF32ToU32(extract(ty_f32_, r, 1u)), constU32(0u),
                             constU32(0u)};
                }
                else if (ins.op == Op::image_sample)
                {
                    std::map<uint32_t, std::vector<uint32_t>> ops = img_operands;
                    if (implicit_lod)
                    {
                        if (bias != 0u) ops[spv::ImageOperandsBiasMask] = {bias};
                        ii.opcode = (dref != 0u) ? spv::OpImageSampleDrefImplicitLod : spv::OpImageSampleImplicitLod;
                    }
                    else
                    {
                        if (grad_x != 0u) ops[spv::ImageOperandsGradMask] = {grad_x, grad_y};
                        else ops[spv::ImageOperandsLodMask] = {(lod != 0u) ? lod : constF32(0.0f)};
                        ii.opcode = (dref != 0u) ? spv::OpImageSampleDrefExplicitLod : spv::OpImageSampleExplicitLod;
                    }
                    if (dref != 0u)
                    {
                        const uint32_t r = emitImage(ii, typeOf(comp_ty), pred, res_index, smp_index, {coord, dref}, ops);
                        comps = dref_comps(r);
                    }
                    else
                    {
                        const uint32_t r = emitImage(ii, vec4_ty, pred, res_index, smp_index, {coord}, ops);
                        comps = texelToU32(r, st);
                    }
                }
                else
                {
                    std::map<uint32_t, std::vector<uint32_t>> ops = img_operands;
                    if (gather_lod)
                    {
                        if (lod != 0u) ops[spv::ImageOperandsLodMask] = {lod};
                        else ops[spv::ImageOperandsBiasMask] = {bias};
                        ii.amd_gather_lod = true;
                    }
                    uint32_t r = 0;
                    if (dref != 0u)
                    {
                        ii.opcode = spv::OpImageDrefGather;
                        r = emitImage(ii, vec4_ty, pred, res_index, smp_index, {coord, dref}, ops);
                    }
                    else
                    {
                        ii.opcode = spv::OpImageGather;
                        r = emitImage(ii, vec4_ty, pred, res_index, smp_index, {coord, constU32(component)}, ops);
                    }
                    comps = texelToU32(r, st);
                }
                if (ins.op == Op::image_gather4)
                {
                    // Gather always returns four texels regardless of DMASK (which selects the channel).
                    ir::Instruction g = ins;
                    g.mimg_dmask = 0xFu;
                    writeTexelResult(g, comps, is_float);
                }
                else
                {
                    writeTexelResult(ins, comps, is_float);
                }
                return true;
            }

            uint32_t extract4(uint32_t ty, uint32_t composite, uint32_t index) { return extract(ty, composite, index); }

            std::array<uint32_t, 4> texelToU32(uint32_t texel, SampledType st)
            {
                std::array<uint32_t, 4> out{};
                const uint32_t sty = st == SampledType::u32 ? ty_u32_ : (st == SampledType::i32 ? ty_i32_ : ty_f32_);
                for (uint32_t ch = 0; ch < 4u; ++ch)
                {
                    const uint32_t c = extract(sty, texel, ch);
                    out[ch] = (st == SampledType::u32) ? c : emitUnop(spv::OpBitcast, ty_u32_, c);
                }
                return out;
            }


            // ---- Instructions ----

            bool lowerInstruction(const ir::Instruction& ins)
            {
                if (subgroup_) return lowerSubgroupInstruction(ins);
                if (reduction_steps_.contains(&ins))
                {
                    // A lone lane's reduction leaves the register as it is; the combine after a permlane copy is
                    // skipped, so the copy stands for the whole step.
                    if (ins.op == ir::OpKind::v_permlanex16_b32 || ins.op == ir::OpKind::v_permlane16_b32)
                    {
                        writeVgprU32(ins.dst.reg, readU32(ins.src[0]));
                    }
                    return true;
                }
                if (ins.has_dpp8 || (ins.has_dpp16 && ins.dpp_ctrl > 0xFFu))
                {
                    return fail(ins, "DPP other than quad_perm");
                }
                if (ins.has_dpp16)
                {
                    // Only quad_perm reaches a per-thread program (lane_blocker::quad_permute).
                    dpp_src_val_ = emitQuadNeighbor(readU32(ins.src[0]), ins.dpp_ctrl);
                    dpp_write_en_ = execValue();
                    dpp_src_ref_ = &ins.src[0];
                }
                under_exec_ = readsUnderExec(ins) ? execValue() : 0u;
                if (under_exec_ == const_true_) under_exec_ = 0u;
                std::string error;
                const bool ok = lowerImpl(ins, &error);
                under_exec_ = 0u;
                dpp_src_ref_ = nullptr;
                dpp_src_val_ = 0u;
                dpp_write_en_ = 0u;
                if (!ok) return fail(ins, error.empty() ? "unsupported instruction" : error);
                return true;
            }

            // ---- Compute memory ----

            // Dword index of a byte address, as the emitter's elemIndex (a bitfield extract, not a shift).
            uint32_t dwordIndex(uint32_t byte_addr)
            {
                return fn_.add(Op::spv, kU32, cur_, {byte_addr, constU32(2u), constU32(30u)}, spv::OpBitFieldUExtract);
            }

            uint32_t dsByteAddr(uint8_t vaddr_reg, uint32_t byte_offset)
            {
                const uint32_t a = emitLoad(ty_u32_, v_regs_[vaddr_reg]);
                return byte_offset != 0u ? emitBinop(spv::OpIAdd, ty_u32_, a, constU32(byte_offset)) : a;
            }

            uint32_t plus(uint32_t v, uint32_t k) { return k == 0u ? v : emitBinop(spv::OpIAdd, ty_u32_, v, constU32(k)); }

            // Component k of an n-wide u32 result.
            uint32_t component(uint32_t v, uint32_t n, uint32_t k) { return n == 1u ? v : extract(ty_u32_, v, k); }

            // One guarded read of the LDS dwords at `idx` (u32, or vecN when several).
            uint32_t ldsLoad(const std::vector<uint32_t>& idx)
            {
                std::vector<uint32_t> ops{execValue()};
                ops.insert(ops.end(), idx.begin(), idx.end());
                const Type t = idx.size() == 1u ? kU32 : vec(kU32, static_cast<uint8_t>(idx.size()));
                return fn_.add(Op::lds_load, t, cur_, std::move(ops));
            }

            // One guarded write of (dword index, value) pairs.
            void ldsStore(const std::vector<std::pair<uint32_t, uint32_t>>& writes)
            {
                std::vector<uint32_t> ops{execValue()};
                for (const auto& [i, v] : writes)
                {
                    ops.push_back(i);
                    ops.push_back(v);
                }
                fn_.add(Op::lds_store, kVoid, cur_, std::move(ops));
            }

            bool lowerDs(const ir::Instruction& ins)
            {
                using K = ir::OpKind;
                const uint32_t off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                switch (ins.op)
                {
                case K::ds_read_b32:
                case K::ds_read_b64:
                case K::ds_read_b128:
                {
                    const uint32_t n = ins.op == K::ds_read_b128 ? 4u : (ins.op == K::ds_read_b64 ? 2u : 1u);
                    const uint32_t base = dwordIndex(dsByteAddr(ins.vaddr, off));
                    std::vector<uint32_t> idx;
                    for (uint32_t k = 0; k < n; ++k) idx.push_back(plus(base, k));
                    const uint32_t v = ldsLoad(idx);
                    for (uint32_t k = 0; k < n; ++k) writeVgprU32(static_cast<uint16_t>(ins.vdst + k), component(v, n, k));
                    return true;
                }
                case K::ds_write_b32:
                case K::ds_write_b64:
                case K::ds_write_b128:
                {
                    const uint32_t n = ins.op == K::ds_write_b128 ? 4u : (ins.op == K::ds_write_b64 ? 2u : 1u);
                    const uint32_t base = dwordIndex(dsByteAddr(ins.vaddr, off));
                    std::vector<std::pair<uint32_t, uint32_t>> w;
                    for (uint32_t k = 0; k < n; ++k) w.emplace_back(plus(base, k), emitLoad(ty_u32_, v_regs_[ins.vdata + k]));
                    ldsStore(w);
                    return true;
                }
                case K::ds_read2_b32:
                case K::ds_read2st64_b32:
                case K::ds_read2_b64:
                case K::ds_read2st64_b64:
                case K::ds_write2_b32:
                case K::ds_write2st64_b32:
                case K::ds_write2_b64:
                case K::ds_write2st64_b64:
                {
                    const bool b64 = ins.op == K::ds_read2_b64 || ins.op == K::ds_read2st64_b64 ||
                                     ins.op == K::ds_write2_b64 || ins.op == K::ds_write2st64_b64;
                    const bool st64 = ins.op == K::ds_read2st64_b32 || ins.op == K::ds_read2st64_b64 ||
                                      ins.op == K::ds_write2st64_b32 || ins.op == K::ds_write2st64_b64;
                    const bool read = ins.op == K::ds_read2_b32 || ins.op == K::ds_read2st64_b32 ||
                                      ins.op == K::ds_read2_b64 || ins.op == K::ds_read2st64_b64;
                    const uint32_t dw = b64 ? 2u : 1u;
                    const uint32_t stride = (b64 ? 8u : 4u) * (st64 ? 64u : 1u);
                    const std::array<uint32_t, 2> base{
                        dwordIndex(dsByteAddr(ins.vaddr, static_cast<uint32_t>(ins.ds_offset0) * stride)),
                        dwordIndex(dsByteAddr(ins.vaddr, static_cast<uint32_t>(ins.ds_offset1) * stride))};
                    if (read)
                    {
                        std::vector<uint32_t> idx;
                        for (uint32_t q = 0; q < 2u; ++q)
                        {
                            for (uint32_t k = 0; k < dw; ++k) idx.push_back(plus(base[q], k));
                        }
                        const uint32_t v = ldsLoad(idx);
                        for (uint32_t k = 0; k < 2u * dw; ++k) writeVgprU32(static_cast<uint16_t>(ins.vdst + k), extract(ty_u32_, v, k));
                        return true;
                    }
                    std::vector<std::pair<uint32_t, uint32_t>> w;
                    for (uint32_t q = 0; q < 2u; ++q)
                    {
                        for (uint32_t k = 0; k < dw; ++k)
                        {
                            w.emplace_back(plus(base[q], k), emitLoad(ty_u32_, v_regs_[(q == 0u ? ins.vdata : ins.vdata1) + k]));
                        }
                    }
                    ldsStore(w);
                    return true;
                }
                case K::ds_add_u32:
                case K::ds_add_rtn_u32:
                case K::ds_atomic:
                case K::ds_atomic_rtn:
                case K::ds_cmpst_rtn_b32:
                {
                    ir::AtomicKind kind = ir::AtomicKind::add;
                    if (ins.op == K::ds_atomic || ins.op == K::ds_atomic_rtn) kind = ins.atomic;
                    if (ins.op == K::ds_cmpst_rtn_b32) kind = ir::AtomicKind::cmpswap;
                    if (!simpleAtomic(kind)) return fail(ins, "LDS atomic kind without a single SPIR-V instruction");
                    const uint32_t idx = dwordIndex(dsByteAddr(ins.vaddr, off));
                    // ds_cmpst: LDS = (LDS == DATA) ? DATA2 : LDS, operands swapped against cmpswap.
                    const bool cmpst = ins.op == K::ds_cmpst_rtn_b32;
                    const uint32_t val = emitLoad(ty_u32_, v_regs_[cmpst ? ins.vdata1 : ins.vdata]);
                    const uint32_t cmp = cmpst ? emitLoad(ty_u32_, v_regs_[ins.vdata]) : constU32(0u);
                    const uint32_t old =
                        fn_.add(Op::lds_atomic, kU32, cur_, {execValue(), idx, val, cmp}, 0u, static_cast<uint32_t>(kind));
                    const bool rtn = ins.op == K::ds_add_rtn_u32 || ins.op == K::ds_atomic_rtn || cmpst;
                    if (rtn) writeVgprU32(ins.vdst, old);
                    return true;
                }
                default:
                    return fail(ins, "LDS instruction");
                }
            }

            // hi == the emitter's code address high word: the access reads the program's embedded words.
            uint32_t codeCheck(uint32_t hi)
            {
                const uint32_t c = emitBinop(spv::OpIEqual, ty_bool_, hi, constU32(kCodeAddrHi));
                fn_.at(c).d |= kCodeCheck;
                return c;
            }

            uint32_t sgprValue(uint32_t r) { return r < num_sgprs_ ? emitLoad(ty_u32_, s_regs_[r]) : constU32(0u); }
            uint32_t vgprValue(uint32_t r) { return r < num_vgprs_ ? emitLoad(ty_u32_, v_regs_[r]) : constU32(0u); }

            // `n` dwords at a guest address through the address table (Op::guest_load), in loads of up to four
            // dwords that each translate the whole access.
            std::vector<uint32_t> guestLoad(uint32_t pred, uint32_t lo, uint32_t hi, uint32_t off, uint32_t in_bounds,
                                            uint32_t n, uint32_t flags, int32_t imm)
            {
                std::vector<uint32_t> vals;
                for (uint32_t first = 0; first < n; first += 4u)
                {
                    const uint32_t m = std::min<uint32_t>(4u, n - first);
                    const Type t = m == 1u ? kU32 : vec(kU32, static_cast<uint8_t>(m));
                    const uint32_t v = fn_.add(Op::guest_load, t, cur_, {pred, lo, hi, off, in_bounds}, m, flags,
                                               static_cast<uint32_t>(imm));
                    fn_.at(v).d = (first << 8) | n;
                    for (uint32_t k = 0; k < m; ++k) vals.push_back(component(v, m, k));
                }
                return vals;
            }

            // s_load / s_buffer_load from a base the program holds at run time (the emitter's emitSmemGuestLoad).
            bool lowerSmemGuest(const ir::Instruction& ins, uint32_t byte_offset)
            {
                if (plan_.addressTable() == nullptr) return fail(ins, "SMEM through the address table without a table");
                // A pointer derived from s_getpc_b64 reads the constant table embedded in the program.
                uint32_t is_code = 0u;
                uint32_t code_base = 0u;
                if (ins.op == ir::OpKind::s_load && prog_.uses_getpc && !prog_.code_words.empty())
                {
                    is_code = codeCheck(sgprValue(ins.sbase + 1u));
                    // Read before the loop below writes sdata, which may overlap sbase (s_load_dwordx4 s[20:23], s[20:21]).
                    code_base = dwordIndex(emitBinop(spv::OpIAdd, ty_u32_, sgprValue(ins.sbase), byte_offset));
                }
                const bool buffer = ins.op == ir::OpKind::s_buffer_load;
                const uint32_t n = ins.data_dwords;
                std::vector<uint32_t> vals;
                const uint32_t coherent = ins.glc ? kGuestCoherent : 0u;
                uint32_t off = constU32(0u);
                if (buffer)
                {
                    off = emitBinop(spv::OpISub, ty_u32_, byte_offset, laneAnd(byte_offset, 3u));
                    vals = guestLoad(const_true_, sgprValue(ins.sbase), sgprValue(ins.sbase + 1u), off, const_true_, n,
                                     kGuestSext48 | coherent, 0);
                }
                else
                {
                    if (ins.src_count >= 2u && ins.src[1].type != ir::ValueRef::Kind::none &&
                        ins.src[1].type != ir::ValueRef::Kind::null_reg &&
                        !(ins.src[1].type == ir::ValueRef::Kind::imm_u32 && ins.src[1].imm == 0u))
                    {
                        off = readU32(ins.src[1]);
                    }
                    const uint32_t pred = is_code != 0u ? emitUnop(spv::OpLogicalNot, ty_bool_, is_code) : const_true_;
                    vals = guestLoad(pred, sgprValue(ins.sbase), sgprValue(ins.sbase + 1u), off, const_true_, n,
                                     kGuestAlign | coherent, ins.simm);
                }
                const uint32_t records = buffer ? sgprValue(ins.sbase + 2u) : 0u;
                for (uint32_t k = 0; k < n; ++k)
                {
                    uint32_t val = vals[k];
                    if (buffer)
                    {
                        // Dwords not wholly below NUM_RECORDS read 0.
                        const uint32_t end = emitBinop(spv::OpIAdd, ty_u32_, off, constU32(4u * k + 4u));
                        val = emitSelect(ty_u32_, emitBinop(spv::OpULessThanEqual, ty_bool_, end, records), val, constU32(0u));
                    }
                    if (is_code != 0u)
                    {
                        val = emitSelect(ty_u32_, is_code, fn_.add(tir::Op::code_word, kU32, cur_, {plus(code_base, k)}), val);
                    }
                    writeSgprU32(ir::ValueRef::makeSgpr(static_cast<uint16_t>(ins.sdata + k), 1u), val);
                }
                return true;
            }

            // A MUBUF load whose V# the program builds at run time: bounds from the V# as the hardware checks them,
            // the address through the address table (the emitter's emitMubufGuest).
            bool lowerMubufGuest(const ir::Instruction& ins, bool store)
            {
                if (ins.op != ir::OpKind::buffer_load && ins.op != ir::OpKind::buffer_store)
                {
                    return fail(ins, "MUBUF access through the address table");
                }
                if (plan_.addressTable() == nullptr) return fail(ins, "raw MUBUF address without an address table");
                const uint32_t vw0 = sgprValue(ins.srsrc);
                const uint32_t vw1 = sgprValue(ins.srsrc + 1u);
                const uint32_t vw2 = sgprValue(ins.srsrc + 2u);
                const uint32_t vw3 = sgprValue(ins.srsrc + 3u);
                const uint32_t stride = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw1, constU32(16u)), 0x3FFFu);
                const uint32_t oob_sel = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, vw3, constU32(28u)), 3u);
                const uint32_t byte_addr = emitMubufByteAddr(ins, 0u, stride);
                const uint32_t index = ins.mubuf_idxen ? emitLoad(ty_u32_, v_regs_[ins.vaddr]) : constU32(0u);
                const uint32_t idx_ok = emitBinop(spv::OpULessThan, ty_bool_, index, vw2);
                const uint32_t raw_ok = emitBinop(spv::OpULessThan, ty_bool_, byte_addr, vw2);
                const uint32_t nz_ok = emitBinop(spv::OpINotEqual, ty_bool_, vw2, constU32(0u));
                uint32_t elem_off = constU32(ins.mubuf_offset);
                bool has_elem_term = ins.mubuf_offset != 0u;
                if (ins.mubuf_offen)
                {
                    const uint32_t voff = emitLoad(ty_u32_, v_regs_[ins.mubuf_idxen ? ins.vaddr + 1u : ins.vaddr]);
                    elem_off = has_elem_term ? emitBinop(spv::OpIAdd, ty_u32_, voff, elem_off) : voff;
                    has_elem_term = true;
                }
                if (ins.src_count >= 3u && ins.src[2].type != ir::ValueRef::Kind::none &&
                    ins.src[2].type != ir::ValueRef::Kind::null_reg &&
                    !(ins.src[2].type == ir::ValueRef::Kind::imm_u32 && ins.src[2].imm == 0u))
                {
                    const uint32_t soff = readU32(ins.src[2]);
                    elem_off = has_elem_term ? emitBinop(spv::OpIAdd, ty_u32_, elem_off, soff) : soff;
                }
                const uint32_t oob0_ok =
                    emitBinop(spv::OpLogicalAnd, ty_bool_, idx_ok, emitBinop(spv::OpULessThan, ty_bool_, elem_off, stride));
                const uint32_t is_oob1 = emitBinop(spv::OpIEqual, ty_bool_, oob_sel, constU32(1u));
                const uint32_t is_oob2 = emitBinop(spv::OpIEqual, ty_bool_, oob_sel, constU32(2u));
                const uint32_t is_oob3 = emitBinop(spv::OpIEqual, ty_bool_, oob_sel, constU32(3u));
                const uint32_t is_raw =
                    emitBinop(spv::OpLogicalOr, ty_bool_, is_oob3, emitBinop(spv::OpIEqual, ty_bool_, stride, constU32(0u)));
                const uint32_t in_bounds =
                    emitSelect(ty_bool_, is_raw, raw_ok,
                               emitSelect(ty_bool_, is_oob2, nz_ok, emitSelect(ty_bool_, is_oob1, idx_ok, oob0_ok)));
                const uint32_t n = ins.data_dwords;
                if (store)
                {
                    std::vector<uint32_t> ops{execValue(), vw0, vw1, byte_addr, in_bounds};
                    for (uint32_t k = 0; k < n; ++k) ops.push_back(vgprValue(ins.vdata + k));
                    fn_.add(Op::guest_store, kVoid, cur_, std::move(ops), n, kGuestSext48 | (ins.glc ? kGuestCoherent : 0u));
                    return true;
                }
                const std::vector<uint32_t> vals = guestLoad(execValue(), vw0, vw1, byte_addr, in_bounds, n,
                                                             kGuestSext48 | (ins.glc ? kGuestCoherent : 0u), 0);
                for (uint32_t k = 0; k < n; ++k) writeVgprU32(static_cast<uint16_t>(ins.vdata + k), vals[k]);
                return true;
            }

            // GLOBAL loads and stores of whole dwords: to the binding the tracker resolved, or through the address
            // table (loads).
            bool lowerGlobal(const ir::Instruction& ins)
            {
                using K = ir::OpKind;
                if (ins.op != K::global_load && ins.op != K::global_store) return fail(ins, "global sub-dword or atomic");
                const auto* info = plan_.findInst(ins.source_offset);
                const bool raw = info != nullptr && info->raw_address;
                const bool is_load = ins.op == K::global_load;
                const uint32_t n = std::max<uint32_t>(1u, ins.data_dwords);
                const bool sgpr_base = ins.saddr < 106u;
                const bool has_code = prog_.uses_getpc && !prog_.code_words.empty();
                const bool code_only = info != nullptr && info->code_address && is_load && has_code;
                // A 64-bit VGPR address formed from s_getpc_b64 plus an offset reads a table inside the program.
                uint32_t is_code = 0u;
                std::vector<uint32_t> code_vals;
                if (is_load && has_code && !sgpr_base && ins.vaddr + 1u < num_vgprs_ && (raw || code_only))
                {
                    is_code = codeCheck(vgprValue(ins.vaddr + 1u));
                    uint32_t byte_addr = vgprValue(ins.vaddr);
                    if (ins.simm != 0) byte_addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(static_cast<uint32_t>(ins.simm)));
                    const uint32_t base = dwordIndex(byte_addr);
                    for (uint32_t k = 0; k < n; ++k) code_vals.push_back(fn_.add(tir::Op::code_word, kU32, cur_, {plus(base, k)}));
                }
                if (code_only)
                {
                    for (uint32_t k = 0; k < n; ++k)
                    {
                        const uint32_t val = is_code != 0u ? emitSelect(ty_u32_, is_code, code_vals[k], constU32(0u)) : constU32(0u);
                        writeVgprU32(static_cast<uint16_t>(ins.vdata + k), val);
                    }
                    return true;
                }
                if (info != nullptr && info->code_address) return fail(ins, "global access to the program's code");
                if (!raw)
                {
                    const BufRef buf = resolveBuffer(ins, is_load ? ((ins.saddr == 2u) ? 1u : 0u) : 1u);
                    if (!buf.valid) return fail(ins, "unresolved global buffer");
                    uint32_t byte_addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
                    if (ins.simm != 0) byte_addr = emitBinop(spv::OpIAdd, ty_u32_, byte_addr, constU32(static_cast<uint32_t>(ins.simm)));
                    const uint32_t base = dwordIndex(byte_addr);
                    for (uint32_t k = 0; k < n; ++k)
                    {
                        if (is_load)
                        {
                            writeVgprU32(static_cast<uint16_t>(ins.vdata + k),
                                         bufLoad(buf.binding, plus(base, k), execValue(), buf.array_index, buf.non_uniform));
                        }
                        else
                        {
                            bufStore(buf.binding, plus(base, k), emitLoad(ty_u32_, v_regs_[ins.vdata + k]), execValue(),
                                     buf.array_index, buf.non_uniform);
                        }
                    }
                    return true;
                }
                if (plan_.addressTable() == nullptr) return fail(ins, "raw global address without an address table");
                const uint32_t lo = sgpr_base ? sgprValue(ins.saddr) : vgprValue(ins.vaddr);
                const uint32_t hi = sgpr_base ? sgprValue(ins.saddr + 1u) : vgprValue(ins.vaddr + 1u);
                const uint32_t off = sgpr_base ? vgprValue(ins.vaddr) : constU32(0u);
                if (!is_load)
                {
                    std::vector<uint32_t> ops{execValue(), lo, hi, off, const_true_};
                    for (uint32_t k = 0; k < n; ++k) ops.push_back(vgprValue(ins.vdata + k));
                    fn_.add(Op::guest_store, kVoid, cur_, std::move(ops), n, ins.glc ? kGuestCoherent : 0u,
                            static_cast<uint32_t>(ins.simm));
                    return true;
                }
                const uint32_t pred = is_code != 0u ? emitBinop(spv::OpLogicalAnd, ty_bool_, execValue(),
                                                                emitUnop(spv::OpLogicalNot, ty_bool_, is_code))
                                                    : execValue();
                const std::vector<uint32_t> vals =
                    guestLoad(pred, lo, hi, off, const_true_, n, ins.glc ? kGuestCoherent : 0u, ins.simm);
                for (uint32_t k = 0; k < n; ++k)
                {
                    uint32_t val = vals[k];
                    if (is_code != 0u) val = emitSelect(ty_u32_, is_code, code_vals[k], val);
                    writeVgprU32(static_cast<uint16_t>(ins.vdata + k), val);
                }
                return true;
            }

            // image_bvh_intersect_ray (the emitter's emitBvhIntersect).
            bool lowerBvh(const ir::Instruction& ins)
            {
                if (plan_.addressTable() == nullptr) return fail(ins, "image_bvh_intersect_ray without an address table");
                std::vector<uint32_t> ops{execValue()};
                for (uint32_t i = 0; i < 4u; ++i) ops.push_back(sgprValue(ins.srsrc + i));
                uint32_t slot = 0;
                ops.push_back(mimgAddr(ins, slot++));
                ops.push_back(ins.mimg_bvh64 ? mimgAddr(ins, slot++) : constU32(0u));
                ops.push_back(bitcastU32ToF32(mimgAddr(ins, slot++)));
                for (uint32_t k = 0; k < 3u; ++k) ops.push_back(bitcastU32ToF32(mimgAddr(ins, slot++)));
                if (ins.mimg_a16)
                {
                    // dir.xy, (dir.z, inv.x), inv.yz as f16 pairs.
                    for (uint32_t p = 0; p < 3u; ++p)
                    {
                        const auto [lo, hi] = emitUnpackHalf2x16(mimgAddr(ins, slot++));
                        ops.push_back(lo);
                        ops.push_back(hi);
                    }
                }
                else
                {
                    for (uint32_t k = 0; k < 6u; ++k) ops.push_back(bitcastU32ToF32(mimgAddr(ins, slot++)));
                }
                const uint32_t r = fn_.add(Op::bvh, vec(kU32, 4u), cur_, std::move(ops), ins.mimg_bvh64 ? 1u : 0u);
                for (uint32_t i = 0; i < 4u; ++i) writeVgprU32(static_cast<uint16_t>(ins.vdata + i), extract(ty_u32_, r, i));
                return true;
            }

            bool hasBarrier() const
            {
                for (const auto& bb : prog_.blocks)
                {
                    for (const ir::Instruction& ins : bb.insts)
                    {
                        if (ins.op == ir::OpKind::barrier) return true;
                    }
                }
                return false;
            }

            // Compute: v0-v2 local ids, the workgroup id SGPRs after the user SGPRs, and the lanes outside the
            // DispatchX thread limits (push-constant dwords 16-18) left out, as the emitter's emitBankProlog.
            void prologCompute()
            {
                std::array<uint32_t, 3> lid{};
                for (uint32_t c = 0; c < 3u; ++c)
                {
                    lid[c] = input(Op::local_id, ty_u32_, c);
                    storeVgprInit(c, lid[c]);
                }
                if (opts_.compute_dispatch_thread_limits && !plan_.oracle_abi)
                {
                    uint32_t init = const_true_;
                    for (uint32_t c = 0; c < 3u; ++c)
                    {
                        const uint32_t wg = input(Op::workgroup_id, ty_u32_, c);
                        const uint32_t ws = std::max<uint32_t>(1u, opts_.workgroup_size[c]);
                        const uint32_t gid = ws == 1u ? wg : emitBinop(spv::OpIAdd, ty_u32_, emitBinop(spv::OpIMul, ty_u32_, wg, constU32(ws)), lid[c]);
                        const uint32_t ok = emitBinop(spv::OpULessThan, ty_bool_, gid,
                                                      input(Op::user_data, ty_u32_, kComputeDispatchLimitOffsetDwords + c));
                        init = init == const_true_ ? ok : emitBinop(spv::OpLogicalAnd, ty_bool_, init, ok);
                    }
                    // Out-of-range lanes never run on the hardware: returning at entry keeps EXEC the constant true
                    // for the passes (an EXEC that starts unknown costs the giants 4x their size), and under maximal
                    // reconvergence a returned invocation is absent from subgroup operations as a lane EXEC never
                    // enabled. Vulkan needs every invocation of the workgroup at a workgroup OpControlBarrier, though
                    // s_barrier only counts the waves that run, and a quad of an implicit-LOD sample needs all four
                    // invocations: those programs keep the out-of-range lanes running with EXEC clear.
                    const bool exit_early = !hasBarrier() && (thread_blockers_ & lane_blocker::derivatives) == 0u;
                    if (exit_early) fn_.add(Op::exit_unless, kVoid, cur_, {init});
                    else emitStore(exec_var_, init);
                }
                uint32_t sys_sgpr = opts_.user_sgprs;
                if (opts_.tgid_x_en) storeSgprInit(sys_sgpr++, input(Op::workgroup_id, ty_u32_, 0u));
                if (plan_.tgid_y_en) storeSgprInit(sys_sgpr++, input(Op::workgroup_id, ty_u32_, 1u));
                if (plan_.tgid_z_en) storeSgprInit(sys_sgpr++, input(Op::workgroup_id, ty_u32_, 2u));
            }

            // ---- Subgroup class (wave32 compute, lanes as invocations) ----

            // The subgroup operation a wave reduction step folds with (findWaveReductions), 0 if none fits.
            static uint32_t reduceOp(ir::OpKind op) noexcept
            {
                using K = ir::OpKind;
                switch (op)
                {
                case K::v_or_b32: return spv::OpGroupNonUniformBitwiseOr;
                case K::v_and_b32: return spv::OpGroupNonUniformBitwiseAnd;
                case K::v_xor_b32: return spv::OpGroupNonUniformBitwiseXor;
                case K::v_add_u32: return spv::OpGroupNonUniformIAdd;
                case K::v_min_u32: return spv::OpGroupNonUniformUMin;
                case K::v_max_u32: return spv::OpGroupNonUniformUMax;
                case K::v_min_i32: return spv::OpGroupNonUniformSMin;
                case K::v_max_i32: return spv::OpGroupNonUniformSMax;
                case K::v_add_f32: return spv::OpGroupNonUniformFAdd;
                case K::v_min_f32: return spv::OpGroupNonUniformFMin;
                case K::v_max_f32: return spv::OpGroupNonUniformFMax;
                default: return 0u;
                }
            }

            // Every reduction step folds with an operation reduceOp knows, without modifiers, and no chain starts with
            // its permlane copy (the emitter's simtReductionsSupported).
            bool reductionsSupported() const
            {
                for (const auto& bb : prog_.blocks)
                {
                    std::vector<uint32_t> started;
                    for (const ir::Instruction& ins : bb.insts)
                    {
                        if (!reduction_steps_.contains(&ins)) continue;
                        const bool permlane =
                            ins.op == ir::OpKind::v_permlanex16_b32 || ins.op == ir::OpKind::v_permlane16_b32;
                        if (permlane && std::find(started.begin(), started.end(), ins.src[0].reg) == started.end())
                        {
                            return false;
                        }
                        started.push_back(ins.dst.reg);
                        if (permlane) continue;
                        const bool modified = ins.has_sdwa || ins.clamp || ins.omod != 0u || ins.src[0].abs ||
                                              ins.src[0].neg || ins.src[1].abs || ins.src[1].neg;
                        if (reduceOp(ins.op) == 0u || modified) return false;
                    }
                }
                return true;
            }

            // A wave reduction is one subgroup reduction over the running invocations: the compiler gives the lanes
            // it does not want the identity under whole-wave mode, and those are the lanes that do not run here. The
            // first step on a register reduces it; its later steps (and the permlane copy) see the reduced value.
            void lowerReductionStep(const ir::Instruction& ins)
            {
                const bool permlane = ins.op == ir::OpKind::v_permlanex16_b32 || ins.op == ir::OpKind::v_permlane16_b32;
                const uint32_t v = permlane ? ins.src[0].reg : ins.dst.reg;
                if (std::find(reduced_vgprs_.begin(), reduced_vgprs_.end(), v) == reduced_vgprs_.end())
                {
                    const uint32_t op = reduceOp(ins.op);
                    const bool f32 = op == spv::OpGroupNonUniformFAdd || op == spv::OpGroupNonUniformFMin ||
                                     op == spv::OpGroupNonUniformFMax;
                    const uint32_t val = emitLoad(f32 ? ty_f32_ : ty_u32_, v_regs_[v]);
                    writeVgprU32(static_cast<uint16_t>(v), fn_.add(Op::reduce, f32 ? kF32 : kU32, cur_, {val}, op));
                    reduced_vgprs_.push_back(v);
                }
                if (permlane)
                {
                    writeVgprU32(ins.dst.reg, emitLoad(ty_u32_, v_regs_[v]));
                    reduced_vgprs_.push_back(ins.dst.reg);
                }
            }

            // Reads `val` from `src_lane` with DPP / swizzle bounds semantics: a source lane is invalid when out of
            // range or EXEC-inactive (fetch-inactive still needs it running); invalid lanes read 0 when bound_ctrl
            // is set, otherwise the destination lane keeps its value. Returns {value, write enable}.
            std::pair<uint32_t, uint32_t> laneFetch(uint32_t val, uint32_t src_lane, uint32_t in_range, bool fi, bool bc)
            {
                const uint32_t safe_lane = laneAnd(src_lane, 31u);
                const uint32_t fetched = emitShuffle(val, safe_lane);
                const uint32_t active = emitBallotWord(fi ? const_true_ : execValue(), 0u);
                const uint32_t valid = emitBinop(spv::OpLogicalAnd, ty_bool_, in_range, laneBit(active, safe_lane));
                const uint32_t value = emitSelect(ty_u32_, valid, fetched, constU32(0u));
                uint32_t write_en = execValue();
                if (!bc) write_en = emitBinop(spv::OpLogicalAnd, ty_bool_, write_en, valid);
                return {value, write_en};
            }

            // The emitter's emitDppPrologue for the subgroup class: the source operand becomes the fetched value and
            // the write is enabled where the hardware writes.
            bool dppPrologue(const ir::Instruction& ins)
            {
                const uint32_t lane = emitWaveLaneId();
                uint32_t src_lane = 0;
                uint32_t in_range = const_true_;
                bool bc = false;
                if (ins.has_dpp8)
                {
                    // DPP8 has no bound_ctrl and writes 0 when the source lane is inactive (verified on RDNA2).
                    bc = true;
                    const uint32_t sh = emitBinop(spv::OpIMul, ty_u32_, laneAnd(lane, 7u), constU32(3u));
                    const uint32_t sel = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(ins.dpp8_sel), sh), 7u);
                    src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(lane, 0xFFFFFFF8u), sel);
                }
                else
                {
                    const uint32_t ctrl = ins.dpp_ctrl;
                    const uint32_t n = ctrl & 0xFu;
                    const uint32_t row_base = laneAnd(lane, 0xFFFFFFF0u);
                    const uint32_t in_row = laneAnd(lane, 15u);
                    bc = ins.dpp_bound_ctrl;
                    if (ctrl <= 0xFFu) // quad_perm
                    {
                        const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(lane, 3u), constU32(1u));
                        const uint32_t sel = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(ctrl), sh), 3u);
                        src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(lane, 0xFFFFFFFCu), sel);
                    }
                    else if (ctrl >= 0x101u && ctrl <= 0x10Fu) // row_shl
                    {
                        src_lane = emitBinop(spv::OpIAdd, ty_u32_, lane, constU32(n));
                        in_range = emitBinop(spv::OpULessThan, ty_bool_, in_row, constU32(16u - n));
                    }
                    else if (ctrl >= 0x111u && ctrl <= 0x11Fu) // row_shr
                    {
                        src_lane = emitBinop(spv::OpISub, ty_u32_, lane, constU32(n));
                        in_range = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, in_row, constU32(n));
                    }
                    else if (ctrl >= 0x121u && ctrl <= 0x12Fu) // row_ror
                    {
                        const uint32_t r = laneAnd(emitBinop(spv::OpISub, ty_u32_, in_row, constU32(n)), 15u);
                        src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, row_base, r);
                    }
                    else if (ctrl == 0x140u || ctrl == 0x141u) // row_mirror / row_half_mirror
                    {
                        const uint32_t m = (ctrl == 0x140u) ? 15u : 7u;
                        const uint32_t r = emitBinop(spv::OpISub, ty_u32_, constU32(m), laneAnd(lane, m));
                        src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(lane, 0xFFFFFFFFu ^ m), r);
                    }
                    else if (ctrl >= 0x150u && ctrl <= 0x15Fu) // row_share
                    {
                        src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, row_base, constU32(n));
                    }
                    else if (ctrl >= 0x160u && ctrl <= 0x16Fu) // row_xmask
                    {
                        src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, row_base,
                                             emitBinop(spv::OpBitwiseXor, ty_u32_, in_row, constU32(n)));
                    }
                    else
                    {
                        return fail(ins, "DPP16 control " + std::to_string(ctrl));
                    }
                }
                auto [value, write_en] = laneFetch(readU32(ins.src[0]), src_lane, in_range, ins.dpp_fi, bc);
                if (ins.has_dpp16 && (ins.dpp_row_mask != 0xFu || ins.dpp_bank_mask != 0xFu))
                {
                    // Row and bank masks only gate the destination write, not the source fetch.
                    const uint32_t row_bit = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(ins.dpp_row_mask),
                                                               emitBinop(spv::OpShiftRightLogical, ty_u32_, lane, constU32(4u))),
                                                     1u);
                    const uint32_t bank_bit = laneAnd(
                        emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(ins.dpp_bank_mask),
                                  laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, lane, constU32(2u)), 3u)),
                        1u);
                    const uint32_t both = emitBinop(spv::OpBitwiseAnd, ty_u32_, row_bit, bank_bit);
                    write_en = emitBinop(spv::OpLogicalAnd, ty_bool_, write_en,
                                         emitBinop(spv::OpINotEqual, ty_bool_, both, constU32(0u)));
                }
                dpp_src_val_ = value;
                dpp_write_en_ = write_en;
                dpp_src_ref_ = &ins.src[0];
                return true;
            }

            bool isReduced(const ir::ValueRef& r) const
            {
                return r.type == ir::ValueRef::Kind::vgpr &&
                       std::find(reduced_vgprs_.begin(), reduced_vgprs_.end(), r.reg) != reduced_vgprs_.end();
            }

            static bool writesLds(ir::OpKind o) noexcept
            {
                using K = ir::OpKind;
                switch (o)
                {
                case K::ds_write_b32: case K::ds_write2_b32: case K::ds_write2st64_b32: case K::ds_write_b64:
                case K::ds_write_b128: case K::ds_write_b16: case K::ds_write_b8: case K::ds_write2_b64:
                case K::ds_write2st64_b64: case K::ds_add_u32: case K::ds_add_rtn_u32: case K::ds_atomic:
                case K::ds_atomic_rtn: case K::ds_cmpst_rtn_b32:
                    return true;
                default:
                    return false;
                }
            }

            bool lowerSubgroupInstruction(const ir::Instruction& ins)
            {
                using K = ir::OpKind;
                if (reduction_steps_.contains(&ins))
                {
                    lowerReductionStep(ins);
                    return true;
                }
                if (!reduced_vgprs_.empty() && ins.op != K::v_readlane_b32 && ins.op != K::v_readfirstlane_b32)
                {
                    std::erase_if(reduced_vgprs_, [&](uint32_t v) { return ir::mayWriteVgpr(ins, v); });
                }
                if ((ins.has_dpp8 || ins.has_dpp16) && !dppPrologue(ins)) return false;
                under_exec_ = readsUnderExec(ins) ? execValue() : 0u;
                if (under_exec_ == const_true_) under_exec_ = 0u;
                std::string error;
                bool ok = true;
                switch (ins.op)
                {
                case K::v_readfirstlane_b32:
                    // The register of a finished reduction holds the wave's value in every lane, and the head of a
                    // descriptor waterfall is each lane's own value (its loop runs once, ResourcePlan).
                    writeSgprU32(ins.dst, isReduced(ins.src[0]) || plan_.isWaterfallReadfirstlane(ins.source_offset)
                                              ? readSrcU32(ins, 0)
                                              : emitReadFirstLane(readSrcU32(ins, 0)));
                    break;
                case K::v_readlane_b32:
                {
                    const uint32_t slot = spillSlot(ins.src[0], ins.src_count >= 2u ? &ins.src[1] : nullptr);
                    if (slot != kNone)
                    {
                        writeSgprU32(ins.dst, slot == 0u ? constU32(0u) : readVariable(slot, cur_));
                    }
                    else if (isReduced(ins.src[0]))
                    {
                        writeSgprU32(ins.dst, readU32(ins.src[0]));
                    }
                    else
                    {
                        writeSgprU32(ins.dst, emitLaneValue(readU32(ins.src[0]), laneAnd(readU32(ins.src[1]), 31u)));
                    }
                    break;
                }
                case K::v_writelane_b32:
                {
                    const uint32_t slot = spillSlot(ins.dst, ins.src_count >= 2u ? &ins.src[1] : nullptr);
                    if (slot != kNone)
                    {
                        if (slot != 0u) writeLoc(slot, readU32(ins.src[0]));
                        break;
                    }
                    if (ins.dst.type != ir::ValueRef::Kind::vgpr || ins.dst.reg >= num_vgprs_) break;
                    // Writes its lane whatever EXEC holds.
                    const uint32_t mine =
                        emitBinop(spv::OpIEqual, ty_bool_, emitWaveLaneId(), laneAnd(readU32(ins.src[1]), 31u));
                    const uint32_t old = emitLoad(ty_u32_, v_regs_[ins.dst.reg]);
                    emitStore(v_regs_[ins.dst.reg], emitSelect(ty_u32_, mine, readU32(ins.src[0]), old));
                    break;
                }
                case K::ds_swizzle_b32:
                {
                    const uint32_t offset = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                    if (offset >= 0xC000u)
                    {
                        ok = failMsg(&error, "ds_swizzle_b32 FFT / rotate mode");
                        break;
                    }
                    const uint32_t lane = emitWaveLaneId();
                    uint32_t src_lane = 0;
                    if ((offset & 0x8000u) != 0u)
                    {
                        const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(lane, 3u), constU32(1u));
                        const uint32_t sel =
                            laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(offset & 0xFFu), sh), 3u);
                        src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(lane, 0xFFFFFFFCu), sel);
                    }
                    else
                    {
                        uint32_t j = laneAnd(lane, offset & 0x1Fu);
                        j = emitBinop(spv::OpBitwiseOr, ty_u32_, j, constU32((offset >> 5) & 0x1Fu));
                        j = emitBinop(spv::OpBitwiseXor, ty_u32_, j, constU32((offset >> 10) & 0x1Fu));
                        src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(lane, 0xFFFFFFE0u), j);
                    }
                    // An inactive source lane reads 0; inactive destination lanes are not written (RDNA2).
                    const auto [value, write_en] =
                        laneFetch(emitLoad(ty_u32_, v_regs_[ins.vaddr]), src_lane, const_true_, false, true);
                    dpp_write_en_ = write_en;
                    writeVgprU32(ins.vdst, value);
                    break;
                }
                case K::ds_bpermute_b32:
                {
                    const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                    const uint32_t addr =
                        emitBinop(spv::OpIAdd, ty_u32_, emitLoad(ty_u32_, v_regs_[ins.vaddr]), constU32(byte_off));
                    const uint32_t src_lane = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, addr, constU32(2u)), 31u);
                    const auto [value, write_en] =
                        laneFetch(emitLoad(ty_u32_, v_regs_[ins.vdata]), src_lane, const_true_, false, true);
                    dpp_write_en_ = write_en;
                    writeVgprU32(ins.vdst, value);
                    break;
                }
                case K::v_permlane16_b32:
                case K::v_permlanex16_b32:
                case K::ds_permute_b32:
                    ok = failMsg(&error, "lane permute outside a reduction");
                    break;
                default:
                    ok = lowerImpl(ins, &error);
                    break;
                }
                under_exec_ = 0u;
                dpp_src_ref_ = nullptr;
                dpp_src_val_ = 0u;
                dpp_write_en_ = 0u;
                if (!ok) return fail(ins, error.empty() ? "unsupported instruction" : error);
                if (lds_lockstep_ && writesLds(ins.op)) fn_.add(Op::lds_sync, kVoid, cur_);
                return true;
            }

            bool lowerImpl(const ir::Instruction& ins, std::string* error)
            {
                using Op = ir::OpKind;
                switch (ins.op)
                {
                case Op::nop:
                case Op::endpgm:
                case Op::branch:
                case Op::cbranch_scc0:
                case Op::cbranch_scc1:
                case Op::cbranch_vccz:
                case Op::cbranch_vccnz:
                case Op::cbranch_execz:
                case Op::cbranch_execnz:
                case Op::s_sendmsg:
                    return true;
                case Op::wait_vscnt:
                    // As the emitter: a device memory barrier only in programs with coherent accesses.
                    if (device_coherence_) fn_.add(tir::Op::memory_barrier, kVoid, cur_);
                    return true;
                case Op::buffer_atomic_add:
                case Op::buffer_atomic_sub:
                case Op::buffer_atomic_and:
                case Op::buffer_atomic_or:
                case Op::buffer_atomic_xor:
                case Op::buffer_atomic_umin:
                case Op::buffer_atomic_umax:
                case Op::buffer_atomic_smin:
                case Op::buffer_atomic_smax:
                case Op::buffer_atomic_swap:
                case Op::buffer_atomic_cmpswap:
                case Op::buffer_atomic_inc:
                case Op::buffer_atomic_dec:
                    return lowerBufferAtomic(ins);
                case Op::exp_export:
                    return gfxExport(ins);
                case Op::barrier:
                    if (opts_.stage != ShaderStage::compute) return fail(ins, "s_barrier outside compute");
                    fn_.add(tir::Op::barrier, kVoid, cur_);
                    return true;
                case Op::global_load:
                case Op::global_store:
                case Op::global_load_sub:
                case Op::global_store_sub:
                case Op::global_atomic:
                    return lowerGlobal(ins);
                case Op::ds_read_b32:
                case Op::ds_read_b64:
                case Op::ds_read_b128:
                case Op::ds_write_b32:
                case Op::ds_write_b64:
                case Op::ds_write_b128:
                case Op::ds_read2_b32:
                case Op::ds_read2st64_b32:
                case Op::ds_read2_b64:
                case Op::ds_read2st64_b64:
                case Op::ds_write2_b32:
                case Op::ds_write2st64_b32:
                case Op::ds_write2_b64:
                case Op::ds_write2st64_b64:
                case Op::ds_add_u32:
                case Op::ds_add_rtn_u32:
                case Op::ds_atomic:
                case Op::ds_atomic_rtn:
                case Op::ds_cmpst_rtn_b32:
                case Op::ds_read_sub:
                case Op::ds_write_b16:
                case Op::ds_write_b8:
                    if (opts_.stage != ShaderStage::compute) return fail(ins, "LDS outside compute");
                    return lowerDs(ins);
                case Op::interp_p1_f32:
                case Op::interp_p2_f32:
                case Op::interp_mov_f32:
                case Op::interp_p1ll_f16:
                case Op::interp_p1lv_f16:
                case Op::interp_p2_f16:
                    return gfxInterp(ins);
                case Op::s_swappc_b64:
                    if (opts_.stage != ShaderStage::vertex) return fail(ins, "s_swappc_b64 outside a VS");
                    // The only call in a hardware VS is to the fetch shader, which loads the attributes into their
                    // table VGPRs; the return address it leaves behind is never used.
                    gfxFetchAttributes();
                    if (ins.dst.type == ir::ValueRef::Kind::sgpr)
                    {
                        storeSgprInit(ins.dst.reg, constU32(0u));
                        storeSgprInit(ins.dst.reg + 1u, constU32(0u));
                    }
                    return true;
                case Op::s_load:
                case Op::s_buffer_load:
                    return lowerSmem(ins);
                case Op::s_getpc_b64:
                    // PC-relative addressing only targets constant tables embedded after the program; the emitter models
                    // the code as living at (kCodeAddrHi << 32) | byte offset.
                    if (ins.dst.type == ir::ValueRef::Kind::sgpr)
                    {
                        storeSgprInit(ins.dst.reg, constU32(static_cast<uint32_t>(ins.simm)));
                        storeSgprInit(ins.dst.reg + 1u, constU32(kCodeAddrHi));
                    }
                    return true;
                case Op::buffer_load:
                    return lowerMubuf(ins, false);
                case Op::buffer_load_format:
                case Op::buffer_store_format:
                    return lowerTyped(ins);
                case Op::buffer_store:
                    return lowerMubuf(ins, true);
                case Op::image_load:
                case Op::image_store:
                case Op::image_load_mip:
                case Op::image_store_mip:
                case Op::image_sample:
                case Op::image_gather4:
                case Op::image_get_lod:
                case Op::image_get_resinfo:
                case Op::image_atomic:
                case Op::image_bvh_intersect_ray:
                    return lowerImage(ins);
                case Op::ds_swizzle_b32:
                {
                    const uint32_t offset = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                    writeVgprU32(ins.vdst, emitQuadNeighbor(emitLoad(ty_u32_, v_regs_[ins.vaddr]), offset));
                    return true;
                }
                case Op::v_readfirstlane_b32:
                    // A lane alone in its wave is the first active lane (or reads its own register when EXEC is 0).
                    writeSgprU32(ins.dst, readSrcU32(ins, 0));
                    return true;
                case Op::v_readlane_b32:
                    if (const uint32_t slot = spillSlot(ins.src[0], ins.src_count >= 2u ? &ins.src[1] : nullptr);
                        slot != kNone)
                    {
                        // A lane of a pure spill VGPR is a scalar of its own; one never written reads 0.
                        writeSgprU32(ins.dst, slot == 0u ? constU32(0u) : readVariable(slot, cur_));
                        return true;
                    }
                    if (has_writelane_) return fail(ins, "v_readlane_b32 with v_writelane_b32 lane spills");
                    writeSgprU32(ins.dst, readU32(ins.src[0]));
                    return true;
                case Op::v_writelane_b32:
                    if (const uint32_t slot = spillSlot(ins.dst, ins.src_count >= 2u ? &ins.src[1] : nullptr); slot != kNone)
                    {
                        // Writes its lane whatever EXEC holds.
                        if (slot != 0u) writeLoc(slot, readU32(ins.src[0]));
                        return true;
                    }
                    return fail(ins, "unsupported instruction");
                case Op::s_mov:
                {
                    const bool full_mask_op = opts_.wave32;
                    if (full_mask_op && ins.dst.isMaskSpecial())
                    {
                        writeMaskDst(ins.dst, readMask(ins.src[0]));
                    }
                    else
                    {
                        const uint32_t u = readU32(ins.src[0]);
                        uint32_t m = 0u;
                        if (full_mask_op &&
                            (ins.dst.type != ir::ValueRef::Kind::sgpr || needsSgprMask(ins.dst.reg)) &&
                            (ins.src[0].isMaskSpecial() || ins.src[0].type == ir::ValueRef::Kind::sgpr))
                        {
                            m = readMask(ins.src[0]);
                        }
                        writeSgprU32(ins.dst, u, m);
                    }
                    return true;
                }

                case Op::s_mov_b64:
                    if (ins.dst.isMaskSpecial())
                    {
                        writeMaskDst(ins.dst, readMask(ins.src[0]));
                    }
                    else if (ins.dst.type == ir::ValueRef::Kind::sgpr)
                    {
                        const uint32_t lo = readU32(ins.src[0]);
                        const uint32_t m =
                            (needsSgprMask(ins.dst.reg) &&
                             (ins.src[0].isMaskSpecial() || ins.src[0].type == ir::ValueRef::Kind::sgpr))
                                ? readMask(ins.src[0])
                                : 0u;
                        const uint32_t hi = readU32Hi(ins.src[0]);
                        writeSgprU32(ins.dst, lo, m);
                        if (ins.dst.reg + 1u < num_sgprs_)
                        {
                            emitStore(s_regs_[ins.dst.reg + 1u], hi);
                            if (m == 0u)
                            {
                                refreshSgprMask(ins.dst.reg + 1u);
                            }
                        }
                    }
                    return true;

                case Op::s_cmov:
                {
                    const uint32_t scc = emitLoad(ty_bool_, scc_var_);
                    const bool full_mask_op = opts_.wave32 || ins.dst.dwords >= 2u;
                    if (full_mask_op && ins.dst.isMaskSpecial())
                    {
                        const uint32_t sel = emitSelect(ty_bool_, scc, readMask(ins.src[0]), readMask(ins.dst));
                        writeMaskDst(ins.dst, sel);
                    }
                    else
                    {
                        const uint32_t sel_u = emitSelect(ty_u32_, scc, readU32(ins.src[0]), readU32(ins.dst));
                        uint32_t sel_m = 0u;
                        if (full_mask_op && (ins.dst.type != ir::ValueRef::Kind::sgpr || needsSgprMask(ins.dst.reg)))
                        {
                            sel_m = emitSelect(ty_bool_, scc, readMask(ins.src[0]), readMask(ins.dst));
                        }
                        writeSgprU32(ins.dst, sel_u, sel_m);
                        if (ins.dst.type == ir::ValueRef::Kind::sgpr && ins.dst.dwords == 2u &&
                            ins.dst.reg + 1u < num_sgprs_)
                        {
                            const uint32_t old_hi = emitLoad(ty_u32_, s_regs_[ins.dst.reg + 1u]);
                            const uint32_t new_hi = readU32Hi(ins.src[0]);
                            emitStore(s_regs_[ins.dst.reg + 1u], emitSelect(ty_u32_, scc, new_hi, old_hi));
                        }
                    }
                    return true;
                }

                case Op::s_cselect:
                {
                    const uint32_t scc = emitLoad(ty_bool_, scc_var_);
                    const bool full_mask_op = opts_.wave32 || ins.dst.dwords >= 2u;
                    if (full_mask_op && ins.dst.isMaskSpecial())
                    {
                        const uint32_t sel = emitSelect(ty_bool_, scc, readMask(ins.src[0]), readMask(ins.src[1]));
                        writeMaskDst(ins.dst, sel);
                    }
                    else
                    {
                        const uint32_t sel_u = emitSelect(ty_u32_, scc, readU32(ins.src[0]), readU32(ins.src[1]));
                        uint32_t sel_m = 0u;
                        if (full_mask_op && (ins.dst.type != ir::ValueRef::Kind::sgpr || needsSgprMask(ins.dst.reg)))
                        {
                            sel_m = emitSelect(ty_bool_, scc, readMask(ins.src[0]), readMask(ins.src[1]));
                        }
                        writeSgprU32(ins.dst, sel_u, sel_m);
                        if (ins.dst.type == ir::ValueRef::Kind::sgpr && ins.dst.dwords == 2u &&
                            ins.dst.reg + 1u < num_sgprs_)
                        {
                            const uint32_t hi0 = readU32Hi(ins.src[0]);
                            const uint32_t hi1 = readU32Hi(ins.src[1]);
                            emitStore(s_regs_[ins.dst.reg + 1u], emitSelect(ty_u32_, scc, hi0, hi1));
                        }
                    }
                    return true;
                }

                case Op::s_not:
                {
                    const bool full_mask_op = opts_.wave32 || ins.dst.dwords >= 2u;
                    if (full_mask_op && ins.dst.isMaskSpecial())
                    {
                        const uint32_t b = emitUnop(spv::OpLogicalNot, ty_bool_, readMask(ins.src[0]));
                        writeMaskDst(ins.dst, b);
                        storeSccAny(b);
                    }
                    else
                    {
                        const uint32_t u = emitUnop(spv::OpNot, ty_u32_, readU32(ins.src[0]));
                        uint32_t b = 0u;
                        if (full_mask_op && (ins.dst.type != ir::ValueRef::Kind::sgpr || needsSgprMask(ins.dst.reg)))
                        {
                            b = emitUnop(spv::OpLogicalNot, ty_bool_, readMask(ins.src[0]));
                        }
                        writeSgprU32(ins.dst, u, b);
                        uint32_t any_bits = u;
                        if (ins.dst.type == ir::ValueRef::Kind::sgpr && ins.dst.dwords == 2u &&
                            ins.dst.reg + 1u < num_sgprs_)
                        {
                            const uint32_t hi = emitUnop(spv::OpNot, ty_u32_, readU32Hi(ins.src[0]));
                            emitStore(s_regs_[ins.dst.reg + 1u], hi);
                            any_bits = emitBinop(spv::OpBitwiseOr, ty_u32_, u, hi);
                        }
                        emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, any_bits, constU32(0u)));
                    }
                    return true;
                }

                case Op::s_abs_i32:
                {
                    const uint32_t res = emitGlsl1(GLSLstd450SAbs, ty_u32_, readU32(ins.src[0]));
                    writeSgprU32(ins.dst, res);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, res, constU32(0u)));
                    return true;
                }

                case Op::s_brev:
                {
                    const uint32_t res = emitUnop(spv::OpBitReverse, ty_u32_, readU32(ins.src[0]));
                    writeSgprU32(ins.dst, res);
                    return true;
                }

                case Op::s_add_u32:
                {
                    const uint32_t pair = emitBinop(spv::OpIAddCarry, ty_u32_pair_, readU32(ins.src[0]), readU32(ins.src[1]));
                    const uint32_t sum = allocId();
                    const uint32_t carry = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, sum, pair, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, carry, pair, 1u});
                    writeSgprU32(ins.dst, sum);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, carry, constU32(0u)));
                    return true;
                }

                case Op::s_sub_u32:
                {
                    const uint32_t pair = emitBinop(spv::OpISubBorrow, ty_u32_pair_, readU32(ins.src[0]), readU32(ins.src[1]));
                    const uint32_t diff = allocId();
                    const uint32_t borrow = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, diff, pair, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, borrow, pair, 1u});
                    writeSgprU32(ins.dst, diff);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, borrow, constU32(0u)));
                    return true;
                }

                case Op::s_add_i32:
                {
                    const uint32_t a = readU32(ins.src[0]);
                    const uint32_t b = readU32(ins.src[1]);
                    const uint32_t sum = emitBinop(spv::OpIAdd, ty_u32_, a, b);
                    writeSgprU32(ins.dst, sum);
                    // Signed overflow: ((a ^ sum) & (b ^ sum)) < 0
                    const uint32_t ov = emitBinop(
                        spv::OpBitwiseAnd, ty_u32_, emitBinop(spv::OpBitwiseXor, ty_u32_, a, sum),
                        emitBinop(spv::OpBitwiseXor, ty_u32_, b, sum));
                    emitStore(scc_var_, emitBinop(spv::OpSLessThan, ty_bool_, ov, constU32(0u)));
                    return true;
                }

                case Op::s_sub_i32:
                {
                    const uint32_t a = readU32(ins.src[0]);
                    const uint32_t b = readU32(ins.src[1]);
                    const uint32_t diff = emitBinop(spv::OpISub, ty_u32_, a, b);
                    writeSgprU32(ins.dst, diff);
                    const uint32_t ov = emitBinop(
                        spv::OpBitwiseAnd, ty_u32_, emitBinop(spv::OpBitwiseXor, ty_u32_, a, b),
                        emitBinop(spv::OpBitwiseXor, ty_u32_, a, diff));
                    emitStore(scc_var_, emitBinop(spv::OpSLessThan, ty_bool_, ov, constU32(0u)));
                    return true;
                }

                case Op::s_addc_u32:
                {
                    const uint32_t cin = emitSelect(ty_u32_, emitLoad(ty_bool_, scc_var_), constU32(1u), constU32(0u));
                    const uint32_t p1 = emitBinop(spv::OpIAddCarry, ty_u32_pair_, readU32(ins.src[0]), readU32(ins.src[1]));
                    const uint32_t s1 = allocId(), c1 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, s1, p1, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, c1, p1, 1u});
                    const uint32_t p2 = emitBinop(spv::OpIAddCarry, ty_u32_pair_, s1, cin);
                    const uint32_t s2 = allocId(), c2 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, s2, p2, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, c2, p2, 1u});
                    writeSgprU32(ins.dst, s2);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_,
                                                    emitBinop(spv::OpBitwiseOr, ty_u32_, c1, c2), constU32(0u)));
                    return true;
                }

                case Op::s_subb_u32:
                {
                    const uint32_t bin = emitSelect(ty_u32_, emitLoad(ty_bool_, scc_var_), constU32(1u), constU32(0u));
                    const uint32_t p1 = emitBinop(spv::OpISubBorrow, ty_u32_pair_, readU32(ins.src[0]), readU32(ins.src[1]));
                    const uint32_t d1 = allocId(), b1 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, d1, p1, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, b1, p1, 1u});
                    const uint32_t p2 = emitBinop(spv::OpISubBorrow, ty_u32_pair_, d1, bin);
                    const uint32_t d2 = allocId(), b2 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, d2, p2, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, b2, p2, 1u});
                    writeSgprU32(ins.dst, d2);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_,
                                                    emitBinop(spv::OpBitwiseOr, ty_u32_, b1, b2), constU32(0u)));
                    return true;
                }

                case Op::s_mul_i32:
                    writeSgprU32(ins.dst, emitBinop(spv::OpIMul, ty_u32_, readU32(ins.src[0]), readU32(ins.src[1])));
                    return true;

                case Op::s_mul_hi_u32:
                {
                    const uint32_t pair = emitBinop(spv::OpUMulExtended, ty_u32_pair_, readU32(ins.src[0]), readU32(ins.src[1]));
                    const uint32_t hi = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, hi, pair, 1u});
                    writeSgprU32(ins.dst, hi);
                    return true;
                }

                case Op::s_mul_hi_i32:
                {
                    const uint32_t pair = emitBinop(spv::OpSMulExtended, ty_u32_pair_, readU32(ins.src[0]), readU32(ins.src[1]));
                    const uint32_t hi = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, hi, pair, 1u});
                    writeSgprU32(ins.dst, hi);
                    return true;
                }

                case Op::s_min_i32:
                case Op::s_min_u32:
                case Op::s_max_i32:
                case Op::s_max_u32:
                {
                    const uint32_t a = readU32(ins.src[0]);
                    const uint32_t b = readU32(ins.src[1]);
                    uint32_t glsl_op = GLSLstd450SMin;
                    uint16_t cmp_op = spv::OpSLessThan;
                    if (ins.op == Op::s_min_u32) { glsl_op = GLSLstd450UMin; cmp_op = spv::OpULessThan; }
                    else if (ins.op == Op::s_max_i32) { glsl_op = GLSLstd450SMax; cmp_op = spv::OpSGreaterThan; }
                    else if (ins.op == Op::s_max_u32) { glsl_op = GLSLstd450UMax; cmp_op = spv::OpUGreaterThan; }
                    writeSgprU32(ins.dst, emitGlsl2(glsl_op, ty_u32_, a, b));
                    emitStore(scc_var_, emitBinop(cmp_op, ty_bool_, a, b));
                    return true;
                }

                case Op::s_and:
                case Op::s_or:
                case Op::s_xor:
                case Op::s_andn2:
                case Op::s_orn2:
                case Op::s_nand:
                case Op::s_nor:
                case Op::s_xnor:
                {
                    const bool full_mask_op = opts_.wave32 || ins.dst.dwords >= 2u;
                    if (full_mask_op && ins.dst.isMaskSpecial())
                    {
                        const uint32_t b = emitBoolCombine(ins.op, readMask(ins.src[0]), readMask(ins.src[1]));
                        writeMaskDst(ins.dst, b);
                        storeSccAny(b);
                    }
                    else
                    {
                        const uint32_t u = emitU32BitwiseCombine(ins.op, readU32(ins.src[0]), readU32(ins.src[1]));
                        uint32_t b = 0u;
                        if (full_mask_op && (ins.dst.type != ir::ValueRef::Kind::sgpr || needsSgprMask(ins.dst.reg)))
                        {
                            b = emitBoolCombine(ins.op, readMask(ins.src[0]), readMask(ins.src[1]));
                        }
                        writeSgprU32(ins.dst, u, b);
                        uint32_t any_bits = u;
                        if (ins.dst.type == ir::ValueRef::Kind::sgpr && ins.dst.dwords == 2u &&
                            ins.dst.reg + 1u < num_sgprs_)
                        {
                            const uint32_t hi = emitU32BitwiseCombine(ins.op, readU32Hi(ins.src[0]),
                                                                         readU32Hi(ins.src[1]));
                            emitStore(s_regs_[ins.dst.reg + 1u], hi);
                            any_bits = emitBinop(spv::OpBitwiseOr, ty_u32_, u, hi);
                        }
                        emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, any_bits, constU32(0u)));
                    }
                    return true;
                }

                case Op::s_and_saveexec:
                case Op::s_or_saveexec:
                case Op::s_xor_saveexec:
                case Op::s_andn2_saveexec:
                case Op::s_orn2_saveexec:
                case Op::s_nand_saveexec:
                case Op::s_nor_saveexec:
                case Op::s_xnor_saveexec:
                case Op::s_andn1_saveexec:
                case Op::s_orn1_saveexec:
                {
                    if (!opts_.wave32 && ins.dst.dwords == 1u)
                    {
                        // 32-bit saveexec in wave64 touches EXEC_LO only and leaves EXEC_HI intact.
                        const uint32_t old_lo = readU32(ir::ValueRef::makeExec());
                        const uint32_t rhs = readU32(ins.src[0]);
                        uint32_t new_lo = 0;
                        switch (ins.op)
                        {
                        case Op::s_and_saveexec: new_lo = emitU32BitwiseCombine(Op::s_and, old_lo, rhs); break;
                        case Op::s_or_saveexec: new_lo = emitU32BitwiseCombine(Op::s_or, old_lo, rhs); break;
                        case Op::s_xor_saveexec: new_lo = emitU32BitwiseCombine(Op::s_xor, old_lo, rhs); break;
                        case Op::s_andn2_saveexec: new_lo = emitU32BitwiseCombine(Op::s_andn2, rhs, old_lo); break;
                        case Op::s_orn2_saveexec: new_lo = emitU32BitwiseCombine(Op::s_orn2, rhs, old_lo); break;
                        case Op::s_nand_saveexec: new_lo = emitU32BitwiseCombine(Op::s_nand, old_lo, rhs); break;
                        case Op::s_nor_saveexec: new_lo = emitU32BitwiseCombine(Op::s_nor, old_lo, rhs); break;
                        case Op::s_xnor_saveexec: new_lo = emitU32BitwiseCombine(Op::s_xnor, old_lo, rhs); break;
                        case Op::s_andn1_saveexec: new_lo = emitU32BitwiseCombine(Op::s_andn2, old_lo, rhs); break;
                        case Op::s_orn1_saveexec: new_lo = emitU32BitwiseCombine(Op::s_orn2, old_lo, rhs); break;
                        default: new_lo = old_lo; break;
                        }
                        writeSgprU32(ins.dst, old_lo, 0u);
                        writeSgprU32(ir::ValueRef::makeExec(), new_lo, 0u);
                        emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, new_lo, constU32(0u)));
                        return true;
                    }
                    const uint32_t old_exec = emitLoad(ty_bool_, exec_var_);
                    const uint32_t rhs = readMask(ins.src[0]);
                    writeMaskDst(ins.dst, old_exec);
                    // Note: AMD s_andn2_saveexec_b32 D, S0 sets EXEC = S0 & ~EXEC (src0 first, old_exec second!)
                    uint32_t new_exec = 0;
                    if (ins.op == Op::s_andn2_saveexec || ins.op == Op::s_orn2_saveexec ||
                        ins.op == Op::s_andn1_saveexec || ins.op == Op::s_orn1_saveexec)
                    {
                        new_exec = emitBoolCombine(ins.op, rhs, old_exec);
                    }
                    else
                    {
                        new_exec = emitBoolCombine(ins.op, old_exec, rhs);
                    }
                    emitStore(exec_var_, new_exec);
                    storeSccAny(new_exec);
                    return true;
                }

                case Op::s_lshl:
                case Op::s_lshr:
                case Op::s_ashr:
                {
                    const uint32_t a = readU32(ins.src[0]);
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(31u));
                    const uint16_t sop = (ins.op == Op::s_lshl)
                                             ? spv::OpShiftLeftLogical
                                             : (ins.op == Op::s_lshr ? spv::OpShiftRightLogical
                                                                     : spv::OpShiftRightArithmetic);
                    const uint32_t res = emitBinop(sop, ty_u32_, a, sh);
                    writeSgprU32(ins.dst, res);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, res, constU32(0u)));
                    return true;
                }

                case Op::s_lshl1_add_u32:
                case Op::s_lshl2_add_u32:
                case Op::s_lshl3_add_u32:
                case Op::s_lshl4_add_u32:
                {
                    const uint32_t sh = 1u + static_cast<uint32_t>(static_cast<uint16_t>(ins.op) -
                                                                   static_cast<uint16_t>(Op::s_lshl1_add_u32));
                    const uint32_t shifted = emitBinop(spv::OpShiftLeftLogical, ty_u32_, readU32(ins.src[0]), constU32(sh));
                    const uint32_t res = emitBinop(spv::OpIAdd, ty_u32_, shifted, readU32(ins.src[1]));
                    writeSgprU32(ins.dst, res);
                    return true;
                }

                case Op::s_bfe_u32:
                case Op::s_bfe_i32:
                {
                    const uint32_t packed = readU32(ins.src[1]);
                    const uint32_t width = emitBinop(spv::OpShiftRightLogical, ty_u32_, packed, constU32(16u));
                    const uint32_t res = emitBfe(readU32(ins.src[0]), packed, width, ins.op == Op::s_bfe_i32);
                    writeSgprU32(ins.dst, res);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, res, constU32(0u)));
                    return true;
                }

                case Op::s_bfm_b32:
                {
                    const uint32_t width = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[0]), constU32(31u));
                    const uint32_t offset = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(31u));
                    const uint32_t m =
                        emitBinop(spv::OpISub, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), width),
                                   constU32(1u));
                    writeSgprU32(ins.dst, emitBinop(spv::OpShiftLeftLogical, ty_u32_, m, offset));
                    return true;
                }

                case Op::s_bfm_b64:
                {
                    // D.u64 = ((1 << S0[5:0]) - 1) << S1[5:0], in 32-bit halves (SPIR-V shifts >= 32 are undefined).
                    const uint32_t c31 = constU32(31u);
                    const uint32_t c32 = constU32(32u);
                    const uint32_t width = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[0]), constU32(63u));
                    const uint32_t offset = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(63u));
                    auto low_bits = [&](uint32_t n) {
                        // (1 << n) - 1 for n in [0, 32]
                        const uint32_t full = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, n, c32);
                        const uint32_t part = emitBinop(spv::OpISub, ty_u32_,
                                                         emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u),
                                                                    emitBinop(spv::OpBitwiseAnd, ty_u32_, n, c31)),
                                                         constU32(1u));
                        return emitSelect(ty_u32_, full, constU32(0xFFFFFFFFu), part);
                    };
                    const uint32_t w_ge32 = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, width, c32);
                    const uint32_t m_lo = low_bits(width);
                    const uint32_t m_hi = emitSelect(ty_u32_, w_ge32, low_bits(emitBinop(spv::OpISub, ty_u32_, width, c32)),
                                                      constU32(0u));
                    const uint32_t s = emitBinop(spv::OpBitwiseAnd, ty_u32_, offset, c31);
                    const uint32_t o_ge32 = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, offset, c32);
                    const uint32_t s_zero = emitBinop(spv::OpIEqual, ty_bool_, s, constU32(0u));
                    const uint32_t carry = emitSelect(ty_u32_, s_zero, constU32(0u),
                                                       emitBinop(spv::OpShiftRightLogical, ty_u32_, m_lo,
                                                                  emitBinop(spv::OpISub, ty_u32_, c32, s)));
                    const uint32_t lo_s = emitBinop(spv::OpShiftLeftLogical, ty_u32_, m_lo, s);
                    const uint32_t hi_s = emitBinop(spv::OpBitwiseOr, ty_u32_,
                                                     emitBinop(spv::OpShiftLeftLogical, ty_u32_, m_hi, s), carry);
                    const uint32_t out_lo = emitSelect(ty_u32_, o_ge32, constU32(0u), lo_s);
                    const uint32_t out_hi = emitSelect(ty_u32_, o_ge32, lo_s, hi_s);
                    ir::ValueRef dst = ins.dst;
                    dst.dwords = 2u;
                    if (dst.type == ir::ValueRef::Kind::sgpr)
                    {
                        emitStore(s_regs_[dst.reg], out_lo);
                        if (dst.reg + 1u < num_sgprs_)
                        {
                            emitStore(s_regs_[dst.reg + 1u], out_hi);
                            refreshSgprMask(dst.reg + 1u);
                        }
                        refreshSgprMask(dst.reg);
                    }
                    else
                    {
                        writeMaskWords(dst, out_lo, out_hi);
                    }
                    return true;
                }

                case Op::s_sext_i32_i8:
                case Op::s_sext_i32_i16:
                {
                    const uint32_t sh = constU32(ins.op == Op::s_sext_i32_i8 ? 24u : 16u);
                    const uint32_t res = emitBinop(spv::OpShiftRightArithmetic, ty_u32_,
                                                    emitBinop(spv::OpShiftLeftLogical, ty_u32_, readU32(ins.src[0]), sh),
                                                    sh);
                    writeSgprU32(ins.dst, res);
                    return true;
                }

                case Op::s_bcnt1_i32_b32:
                {
                    const uint32_t res = emitUnop(spv::OpBitCount, ty_u32_, readU32(ins.src[0]));
                    writeSgprU32(ins.dst, res);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, res, constU32(0u)));
                    return true;
                }

                case Op::s_ff1_i32_b32:
                    writeSgprU32(ins.dst, emitGlsl1(GLSLstd450FindILsb, ty_u32_, readU32(ins.src[0])));
                    return true;

                case Op::s_flbit_i32_b32:
                {
                    const uint32_t x = readU32(ins.src[0]);
                    const uint32_t msb = emitGlsl1(GLSLstd450FindUMsb, ty_u32_, x);
                    const uint32_t cnt = emitBinop(spv::OpISub, ty_u32_, constU32(31u), msb);
                    const uint32_t is_z = emitBinop(spv::OpIEqual, ty_bool_, x, constU32(0u));
                    writeSgprU32(ins.dst, emitSelect(ty_u32_, is_z, constU32(0xFFFFFFFFu), cnt));
                    return true;
                }

                case Op::s_cmp:
                {
                    const bool is64 = ins.ctype == ir::CmpType::u64 || ins.ctype == ir::CmpType::i64;
                    const uint32_t cmp =
                        is64 ? emitCmpInt64(ins.pred, ins.ctype == ir::CmpType::i64,
                                            readSrcU64(ins.src[0], ins.ctype == ir::CmpType::i64),
                                            readSrcU64(ins.src[1], ins.ctype == ir::CmpType::i64))
                             : emitCmpInt(ins.pred, ins.ctype == ir::CmpType::i32, readU32(ins.src[0]), readU32(ins.src[1]));
                    emitStore(scc_var_, cmp);
                    return true;
                }

                case Op::s_bitcmp0_b32:
                case Op::s_bitcmp1_b32:
                {
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(31u));
                    const uint32_t bit = emitBinop(
                        spv::OpBitwiseAnd, ty_u32_, emitBinop(spv::OpShiftRightLogical, ty_u32_, readU32(ins.src[0]), sh),
                        constU32(1u));
                    const uint32_t target = constU32(ins.op == Op::s_bitcmp1_b32 ? 1u : 0u);
                    emitStore(scc_var_, emitBinop(spv::OpIEqual, ty_bool_, bit, target));
                    return true;
                }

                case Op::s_bitset0_b32:
                case Op::s_bitset1_b32:
                {
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[0]), constU32(31u));
                    const uint32_t bit = emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), sh);
                    const uint32_t old_val = readU32(ins.src[1]);
                    const uint32_t res =
                        (ins.op == Op::s_bitset1_b32)
                            ? emitBinop(spv::OpBitwiseOr, ty_u32_, old_val, bit)
                            : emitBinop(spv::OpBitwiseAnd, ty_u32_, old_val, emitUnop(spv::OpNot, ty_u32_, bit));
                    writeSgprU32(ins.dst, res);
                    return true;
                }

                case Op::s_wqm:
                {
                    auto wqm = [&](uint32_t w) {
                        uint32_t t = emitBinop(spv::OpBitwiseOr, ty_u32_, w,
                                                emitBinop(spv::OpShiftRightLogical, ty_u32_, w, constU32(1u)));
                        t = emitBinop(spv::OpBitwiseOr, ty_u32_, t,
                                       emitBinop(spv::OpShiftRightLogical, ty_u32_, t, constU32(2u)));
                        t = emitBinop(spv::OpBitwiseAnd, ty_u32_, t, constU32(0x11111111u));
                        return emitBinop(spv::OpIMul, ty_u32_, t, constU32(0xFu));
                    };
                    if (thread_ && opts_.stage == ShaderStage::pixel && ins.dst.isExec())
                    {
                        // Whole-quad mode: the fragment runs whenever its quad does, as a helper if need be. Its
                        // exports and stores happen after the program has dropped back to the live lanes. In a
                        // loop that would bring a finished fragment back on every pass and the loop would never
                        // end, so there the fragment only keeps its own bit: its quad loses it as a helper.
                        if (quad_cf_ && !loop_insts_.contains(&ins))
                        {
                            const uint32_t m = quadAny(emitLoad(ty_bool_, exec_var_));
                            emitStore(exec_var_, m);
                            emitStore(scc_var_, m);
                        }
                        else if (!loop_insts_.contains(&ins))
                        {
                            emitStore(exec_var_, const_true_);
                            emitStore(scc_var_, const_true_);
                        }
                        else
                        {
                            emitStore(scc_var_, emitLoad(ty_bool_, exec_var_));
                        }
                        return true;
                    }
                    if (quad_cf_ && opts_.stage == ShaderStage::pixel && !loop_insts_.contains(&ins))
                    {
                        // The discard idiom's s_wqm of the live mask: set in each fragment of a quad that has one.
                        const uint32_t m = quadAny(readMask(ins.src[0]));
                        writeMaskDst(ins.dst, m);
                        emitStore(scc_var_, m);
                        return true;
                    }
                    const uint32_t lo = wqm(readU32(ins.src[0]));
                    if (!opts_.wave32 && ins.dst.dwords == 1u)
                    {
                        writeSgprU32(ins.dst, lo, 0u);
                        emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, lo, constU32(0u)));
                        return true;
                    }
                    const bool is64 = ins.dst.dwords >= 2u;
                    const uint32_t hi = is64 ? wqm(readU32Hi(ins.src[0])) : constU32(0u);
                    writeMaskWords(ins.dst, lo, hi);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_,
                                                    emitBinop(spv::OpBitwiseOr, ty_u32_, lo, hi), constU32(0u)));
                    return true;
                }

                case Op::s_bcnt1_i32_b64:
                {
                    const uint32_t res = emitBinop(spv::OpIAdd, ty_u32_, emitUnop(spv::OpBitCount, ty_u32_, readU32(ins.src[0])),
                                                    emitUnop(spv::OpBitCount, ty_u32_, readU32Hi(ins.src[0])));
                    writeSgprU32(ins.dst, res);
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, res, constU32(0u)));
                    return true;
                }

                case Op::s_ff1_i32_b64:
                {
                    const uint32_t lo = readU32(ins.src[0]);
                    const uint32_t hi = readU32Hi(ins.src[0]);
                    const uint32_t lo_idx = emitGlsl1(GLSLstd450FindILsb, ty_u32_, lo);
                    const uint32_t hi_idx = emitGlsl1(GLSLstd450FindILsb, ty_u32_, hi);
                    const uint32_t hi_res = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, hi, constU32(0u)),
                                                        constU32(0xFFFFFFFFu),
                                                        emitBinop(spv::OpIAdd, ty_u32_, hi_idx, constU32(32u)));
                    writeSgprU32(ins.dst, emitSelect(ty_u32_, emitBinop(spv::OpINotEqual, ty_bool_, lo, constU32(0u)),
                                                        lo_idx, hi_res));
                    return true;
                }

                case Op::s_andn2_wrexec:
                case Op::s_andn1_wrexec:
                {
                    // EXEC = S0 & ~EXEC (andn2) or ~S0 & EXEC (andn1); D = EXEC; SCC = EXEC != 0.
                    if (!opts_.wave32 && ins.dst.dwords == 1u)
                    {
                        const uint32_t old_lo = readU32(ir::ValueRef::makeExec());
                        const uint32_t s0 = readU32(ins.src[0]);
                        uint32_t new_lo = 0;
                        if (ins.op == Op::s_andn2_wrexec)
                        {
                            new_lo = emitU32BitwiseCombine(Op::s_andn2, s0, old_lo);
                        }
                        else
                        {
                            new_lo = emitU32BitwiseCombine(Op::s_andn2, old_lo, s0);
                        }
                        writeSgprU32(ir::ValueRef::makeExec(), new_lo, 0u);
                        writeSgprU32(ins.dst, new_lo, 0u);
                        emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_, new_lo, constU32(0u)));
                        return true;
                    }
                    const uint32_t ex = emitLoad(ty_bool_, exec_var_);
                    const uint32_t s0 = readMask(ins.src[0]);
                    const uint32_t new_exec =
                        (ins.op == Op::s_andn2_wrexec)
                            ? emitBinop(spv::OpLogicalAnd, ty_bool_, s0, emitUnop(spv::OpLogicalNot, ty_bool_, ex))
                            : emitBinop(spv::OpLogicalAnd, ty_bool_, emitUnop(spv::OpLogicalNot, ty_bool_, s0), ex);
                    emitStore(exec_var_, new_exec);
                    writeMaskDst(ins.dst, new_exec);
                    storeSccAny(new_exec);
                    return true;
                }

                case Op::s_lshl_b64:
                case Op::s_lshr_b64:
                {
                    const uint32_t lo = readU32(ins.src[0]);
                    const uint32_t hi = readU32Hi(ins.src[0]);
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(63u));
                    const uint32_t ge32 = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, sh, constU32(32u));
                    const uint32_t s = emitBinop(spv::OpBitwiseAnd, ty_u32_, sh, constU32(31u));
                    const uint32_t inv = emitBinop(spv::OpISub, ty_u32_, constU32(32u), s);
                    const uint32_t s_zero = emitBinop(spv::OpIEqual, ty_bool_, s, constU32(0u));
                    uint32_t out_lo = 0;
                    uint32_t out_hi = 0;
                    if (ins.op == Op::s_lshl_b64)
                    {
                        const uint32_t carry = emitSelect(ty_u32_, s_zero, constU32(0u),
                                                           emitBinop(spv::OpShiftRightLogical, ty_u32_, lo, inv));
                        const uint32_t lo_s = emitBinop(spv::OpShiftLeftLogical, ty_u32_, lo, s);
                        const uint32_t hi_s = emitBinop(spv::OpBitwiseOr, ty_u32_,
                                                         emitBinop(spv::OpShiftLeftLogical, ty_u32_, hi, s), carry);
                        out_lo = emitSelect(ty_u32_, ge32, constU32(0u), lo_s);
                        out_hi = emitSelect(ty_u32_, ge32, lo_s, hi_s);
                    }
                    else
                    {
                        const uint32_t carry = emitSelect(ty_u32_, s_zero, constU32(0u),
                                                           emitBinop(spv::OpShiftLeftLogical, ty_u32_, hi, inv));
                        const uint32_t hi_s = emitBinop(spv::OpShiftRightLogical, ty_u32_, hi, s);
                        const uint32_t lo_s = emitBinop(spv::OpBitwiseOr, ty_u32_,
                                                         emitBinop(spv::OpShiftRightLogical, ty_u32_, lo, s), carry);
                        out_hi = emitSelect(ty_u32_, ge32, constU32(0u), hi_s);
                        out_lo = emitSelect(ty_u32_, ge32, hi_s, lo_s);
                    }
                    ir::ValueRef dst = ins.dst;
                    dst.dwords = 2u;
                    if (dst.type == ir::ValueRef::Kind::sgpr)
                    {
                        emitStore(s_regs_[dst.reg], out_lo);
                        if (dst.reg + 1u < num_sgprs_)
                        {
                            emitStore(s_regs_[dst.reg + 1u], out_hi);
                        }
                        refreshSgprMask(dst.reg + 1u);
                        refreshSgprMask(dst.reg);
                    }
                    else
                    {
                        writeMaskWords(dst, out_lo, out_hi);
                    }
                    emitStore(scc_var_, emitBinop(spv::OpINotEqual, ty_bool_,
                                                    emitBinop(spv::OpBitwiseOr, ty_u32_, out_lo, out_hi),
                                                    constU32(0u)));
                    return true;
                }

                case Op::v_mov:
                    if (ins.dst.type == ir::ValueRef::Kind::vgpr)
                    {
                        if (ins.src[0].abs || ins.src[0].neg || ins.omod != 0 || ins.clamp)
                        {
                            writeVgprF32(ins, readSrcF32(ins, 0));
                        }
                        else
                        {
                            writeVgprU32Inst(ins, readSrcU32(ins, 0));
                        }
                    }
                    return true;

                case Op::v_cndmask:
                {
                    // AMD ISA: D = (src2[lane] ? src1 : src0)
                    const uint32_t cond = readMask(ins.src[2]);
                    const uint32_t val = emitSelect(ty_u32_, cond, readSrcU32(ins, 1), readSrcU32(ins, 0));
                    writeVgprU32Inst(ins, val);
                    return true;
                }

                case Op::v_add_f32:
                    writeVgprF32(ins, emitBinop(spv::OpFAdd, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1)));
                    return true;

                case Op::v_sub_f32:
                    writeVgprF32(ins, emitBinop(spv::OpFSub, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1)));
                    return true;

                case Op::v_subrev_f32:
                    writeVgprF32(ins, emitBinop(spv::OpFSub, ty_f32_, readSrcF32(ins, 1), readSrcF32(ins, 0)));
                    return true;

                case Op::v_mul_f32:
                    writeVgprF32(ins, emitBinop(spv::OpFMul, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1)));
                    return true;

                case Op::v_mul_legacy_f32:
                    writeVgprF32(ins, emitMulLegacyF32(readSrcF32(ins, 0), readSrcF32(ins, 1)));
                    return true;

                case Op::v_fma_f32:
                    writeVgprF32(ins, emitGlsl3(GLSLstd450Fma, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1),
                                                   readSrcF32(ins, 2)));
                    return true;

                case Op::v_mad_f32:
                {
                    const uint32_t prod = emitBinop(spv::OpFMul, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1));
                    writeVgprF32(ins, emitBinop(spv::OpFAdd, ty_f32_, prod, readSrcF32(ins, 2)));
                    return true;
                }

                case Op::v_mad_legacy_f32:
                {
                    const uint32_t prod = emitMulLegacyF32(readSrcF32(ins, 0), readSrcF32(ins, 1));
                    writeVgprF32(ins, emitBinop(spv::OpFAdd, ty_f32_, prod, readSrcF32(ins, 2)));
                    return true;
                }

                case Op::v_fmac_f32:
                {
                    const uint32_t acc = bitcastU32ToF32(emitLoad(ty_u32_, v_regs_[ins.dst.reg]));
                    writeVgprF32(ins, emitGlsl3(GLSLstd450Fma, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1), acc));
                    return true;
                }

                case Op::v_mac_f32:
                {
                    const uint32_t acc = bitcastU32ToF32(emitLoad(ty_u32_, v_regs_[ins.dst.reg]));
                    const uint32_t prod = emitBinop(spv::OpFMul, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1));
                    writeVgprF32(ins, emitBinop(spv::OpFAdd, ty_f32_, prod, acc));
                    return true;
                }

                case Op::v_mac_legacy_f32:
                {
                    const uint32_t acc = bitcastU32ToF32(emitLoad(ty_u32_, v_regs_[ins.dst.reg]));
                    const uint32_t prod = emitMulLegacyF32(readSrcF32(ins, 0), readSrcF32(ins, 1));
                    writeVgprF32(ins, emitBinop(spv::OpFAdd, ty_f32_, prod, acc));
                    return true;
                }

                case Op::v_min_f32:
                    writeVgprF32(ins, emitGlsl2(GLSLstd450FMin, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1)));
                    return true;

                case Op::v_max_f32:
                    writeVgprF32(ins, emitGlsl2(GLSLstd450FMax, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1)));
                    return true;

                case Op::v_min3_f32:
                {
                    const uint32_t m = emitGlsl2(GLSLstd450FMin, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1));
                    writeVgprF32(ins, emitGlsl2(GLSLstd450FMin, ty_f32_, m, readSrcF32(ins, 2)));
                    return true;
                }

                case Op::v_max3_f32:
                {
                    const uint32_t m = emitGlsl2(GLSLstd450FMax, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1));
                    writeVgprF32(ins, emitGlsl2(GLSLstd450FMax, ty_f32_, m, readSrcF32(ins, 2)));
                    return true;
                }

                case Op::v_med3_f32:
                {
                    const uint32_t a = readSrcF32(ins, 0);
                    const uint32_t b = readSrcF32(ins, 1);
                    const uint32_t c = readSrcF32(ins, 2);
                    const uint32_t lo = emitGlsl2(GLSLstd450FMin, ty_f32_, a, b);
                    const uint32_t hi = emitGlsl2(GLSLstd450FMax, ty_f32_, a, b);
                    const uint32_t mid = emitGlsl2(GLSLstd450FMax, ty_f32_, lo, emitGlsl2(GLSLstd450FMin, ty_f32_, hi, c));
                    writeVgprF32(ins, mid);
                    return true;
                }

                case Op::v_trunc_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450Trunc, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_ceil_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450Ceil, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_floor_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450Floor, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_rndne_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450RoundEven, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_fract_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450Fract, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_sqrt_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450Sqrt, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_rcp_f32:
                    writeVgprF32(ins, emitBinop(spv::OpFDiv, ty_f32_, constF32(1.0f), readSrcF32(ins, 0)));
                    return true;
                case Op::v_rsq_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450InverseSqrt, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_exp_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450Exp2, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_log_f32:
                    writeVgprF32(ins, emitGlsl1(GLSLstd450Log2, ty_f32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_sin_f32:
                case Op::v_cos_f32:
                {
                    const uint32_t fr = emitGlsl1(GLSLstd450Fract, ty_f32_, readSrcF32(ins, 0));
                    const uint32_t rad = emitBinop(spv::OpFMul, ty_f32_, fr, constF32(6.28318530717958647692f));
                    writeVgprF32(ins, emitGlsl1(ins.op == Op::v_sin_f32 ? GLSLstd450Sin : GLSLstd450Cos, ty_f32_, rad));
                    return true;
                }
                case Op::v_ldexp_f32:
                {
                    const uint32_t exp_i32 = emitUnop(spv::OpBitcast, ty_i32_, readSrcU32(ins, 1));
                    writeVgprF32(ins, emitGlsl2(GLSLstd450Ldexp, ty_f32_, readSrcF32(ins, 0), exp_i32));
                    return true;
                }

                case Op::v_cvt_f32_i32:
                    writeVgprF32(ins, emitUnop(spv::OpConvertSToF, ty_f32_, readSrcU32(ins, 0)));
                    return true;
                case Op::v_cvt_f32_u32:
                    writeVgprF32(ins, emitUnop(spv::OpConvertUToF, ty_f32_, readSrcU32(ins, 0)));
                    return true;
                case Op::v_cvt_i32_f32:
                    writeVgprU32Inst(ins, emitUnop(spv::OpConvertFToS, ty_u32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_cvt_u32_f32:
                    writeVgprU32Inst(ins, emitUnop(spv::OpConvertFToU, ty_u32_, readSrcF32(ins, 0)));
                    return true;
                case Op::v_cvt_flr_i32_f32:
                    writeVgprU32Inst(ins, emitUnop(spv::OpConvertFToS, ty_u32_,
                                                       emitGlsl1(GLSLstd450Floor, ty_f32_, readSrcF32(ins, 0))));
                    return true;
                case Op::v_cvt_rpi_i32_f32:
                {
                    const uint32_t biased = emitBinop(spv::OpFAdd, ty_f32_, readSrcF32(ins, 0), constF32(0.5f));
                    writeVgprU32Inst(ins, emitUnop(spv::OpConvertFToS, ty_u32_,
                                                       emitGlsl1(GLSLstd450Floor, ty_f32_, biased)));
                    return true;
                }
                case Op::v_cvt_pkrtz_f16_f32:
                {
                    uint32_t a = readSrcF32(ins, 0);
                    uint32_t b = readSrcF32(ins, 1);
                    if (ins.clamp)
                    {
                        a = emitGlsl3(GLSLstd450FClamp, ty_f32_, a, constF32(0.0f), constF32(1.0f));
                        b = emitGlsl3(GLSLstd450FClamp, ty_f32_, b, constF32(0.0f), constF32(1.0f));
                    }
                    writeVgprU32Inst(ins, emitPackHalf2x16(a, b));
                    return true;
                }
                case Op::v_cvt_f16_f32:
                    writeVgprF16(ins, readSrcF32(ins, 0));
                    return true;
                case Op::v_cvt_f32_f16:
                    writeVgprF32(ins, readF16AsF32(ins, 0));
                    return true;
                case Op::v_pack_b32_f16:
                {
                    auto extract_half_bits = [&](uint8_t idx) -> uint32_t {
                        uint32_t raw = 0;
                        if (ins.src[idx].type == ir::ValueRef::Kind::imm_u32 && ins.src[idx].is_inline_flt)
                        {
                            raw = emitPackHalf2x16(constF32(std::bit_cast<float>(ins.src[idx].imm)), constF32(0.0f));
                        }
                        else
                        {
                            raw = readU32(ins.src[idx]);
                            if (((ins.vop3_opsel >> idx) & 1u) != 0u)
                            {
                                raw = emitBinop(spv::OpShiftRightLogical, ty_u32_, raw, constU32(16u));
                            }
                        }
                        uint32_t h = emitBinop(spv::OpBitwiseAnd, ty_u32_, raw, constU32(0xFFFFu));
                        if (ins.src[idx].abs)
                        {
                            h = emitBinop(spv::OpBitwiseAnd, ty_u32_, h, constU32(0x7FFFu));
                        }
                        if (ins.src[idx].neg)
                        {
                            h = emitBinop(spv::OpBitwiseXor, ty_u32_, h, constU32(0x8000u));
                        }
                        return h;
                    };
                    const uint32_t h0 = extract_half_bits(0);
                    const uint32_t h1 = extract_half_bits(1);
                    writeVgprU32(ins.dst.reg, packU16x2(h0, h1));
                    return true;
                }
                case Op::v_cvt_f32_ubyte0:
                case Op::v_cvt_f32_ubyte1:
                case Op::v_cvt_f32_ubyte2:
                case Op::v_cvt_f32_ubyte3:
                {
                    const uint32_t byte_idx = static_cast<uint32_t>(static_cast<uint16_t>(ins.op) -
                                                                    static_cast<uint16_t>(Op::v_cvt_f32_ubyte0));
                    uint32_t u = readSrcU32(ins, 0);
                    if (byte_idx != 0u)
                    {
                        u = emitBinop(spv::OpShiftRightLogical, ty_u32_, u, constU32(byte_idx * 8u));
                    }
                    u = emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(0xFFu));
                    writeVgprF32(ins, emitUnop(spv::OpConvertUToF, ty_f32_, u));
                    return true;
                }
                case Op::v_add_f16:
                    writeVgprF16(ins, emitBinop(spv::OpFAdd, ty_f32_, readF16AsF32(ins, 0), readF16AsF32(ins, 1)));
                    return true;
                case Op::v_sub_f16:
                    writeVgprF16(ins, emitBinop(spv::OpFSub, ty_f32_, readF16AsF32(ins, 0), readF16AsF32(ins, 1)));
                    return true;
                case Op::v_subrev_f16:
                    writeVgprF16(ins, emitBinop(spv::OpFSub, ty_f32_, readF16AsF32(ins, 1), readF16AsF32(ins, 0)));
                    return true;
                case Op::v_mul_f16:
                    writeVgprF16(ins, emitBinop(spv::OpFMul, ty_f32_, readF16AsF32(ins, 0), readF16AsF32(ins, 1)));
                    return true;
                case Op::v_min_f16:
                    writeVgprF16(ins, emitGlsl2(GLSLstd450FMin, ty_f32_, readF16AsF32(ins, 0), readF16AsF32(ins, 1)));
                    return true;
                case Op::v_max_f16:
                    writeVgprF16(ins, emitGlsl2(GLSLstd450FMax, ty_f32_, readF16AsF32(ins, 0), readF16AsF32(ins, 1)));
                    return true;
                // Fused multiply-adds round once, so they run in native f16 (an f32 fma would round twice).
                case Op::v_fma_f16:
                    writeVgprF16Native(ins, emitGlsl3(GLSLstd450Fma, tyF16(), readSrcF16(ins, 0),
                                                          readSrcF16(ins, 1), readSrcF16(ins, 2)));
                    return true;
                case Op::v_fmac_f16:
                {
                    const uint32_t t = tyF16();
                    const uint32_t acc = extract(t, emitUnop(spv::OpBitcast, ty_v2f16_, emitLoad(ty_u32_, v_regs_[ins.dst.reg])), 0u);
                    writeVgprF16Native(ins, emitGlsl3(GLSLstd450Fma, t, readSrcF16(ins, 0), readSrcF16(ins, 1), acc));
                    return true;
                }

                case Op::v_rcp_f16:
                    writeVgprF16Native(ins, emitBinop(spv::OpFDiv, tyF16(), constF16(0x3C00u), readSrcF16(ins, 0)));
                    return true;
                case Op::v_rsq_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450InverseSqrt, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_sqrt_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450Sqrt, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_exp_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450Exp2, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_log_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450Log2, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_trunc_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450Trunc, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_floor_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450Floor, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_ceil_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450Ceil, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_rndne_f16:
                    writeVgprF16Native(ins, emitGlsl1(GLSLstd450RoundEven, tyF16(), readSrcF16(ins, 0)));
                    return true;
                case Op::v_sin_f16:
                case Op::v_cos_f16:
                {
                    // sin(2*pi*x) has no SPIR-V form that compiles to the raw hardware op, so it is evaluated in f32
                    // like v_sin_f32 and rounded (within 1 ulp of v_sin_f16 / v_cos_f16).
                    const uint32_t x = emitUnop(spv::OpFConvert, ty_f32_, readSrcF16(ins, 0));
                    const uint32_t fr = emitGlsl1(GLSLstd450Fract, ty_f32_, x);
                    const uint32_t rad = emitBinop(spv::OpFMul, ty_f32_, fr, constF32(6.28318530717958647692f));
                    const uint32_t r = emitGlsl1(ins.op == Op::v_sin_f16 ? GLSLstd450Sin : GLSLstd450Cos, ty_f32_, rad);
                    writeVgprF16Native(ins, emitUnop(spv::OpFConvert, ty_f16_, r));
                    return true;
                }
                case Op::v_ldexp_f16:
                {
                    // D.f16 = S0.f16 * 2^S1.i16
                    const uint32_t e = emitUnop(spv::OpBitcast, ty_i32_, readSrcI16(ins, 1, true));
                    writeVgprF16Native(ins, emitGlsl2(GLSLstd450Ldexp, tyF16(), readSrcF16(ins, 0), e));
                    return true;
                }
                case Op::v_min3_f16:
                case Op::v_max3_f16:
                case Op::v_med3_f16:
                {
                    const uint32_t t = tyF16();
                    const uint32_t a = readSrcF16(ins, 0);
                    const uint32_t b = readSrcF16(ins, 1);
                    const uint32_t c = readSrcF16(ins, 2);
                    uint32_t r = 0;
                    if (ins.op == Op::v_min3_f16)
                    {
                        r = emitGlsl2(GLSLstd450FMin, t, emitGlsl2(GLSLstd450FMin, t, a, b), c);
                    }
                    else if (ins.op == Op::v_max3_f16)
                    {
                        r = emitGlsl2(GLSLstd450FMax, t, emitGlsl2(GLSLstd450FMax, t, a, b), c);
                    }
                    else
                    {
                        const uint32_t lo = emitGlsl2(GLSLstd450FMin, t, a, b);
                        const uint32_t hi = emitGlsl2(GLSLstd450FMax, t, a, b);
                        r = emitGlsl2(GLSLstd450FMax, t, lo, emitGlsl2(GLSLstd450FMin, t, hi, c));
                    }
                    writeVgprF16Native(ins, r);
                    return true;
                }

                case Op::v_lshlrev_b16:
                case Op::v_lshrrev_b16:
                case Op::v_ashrrev_i16:
                {
                    // Shift count is S0[3:0]; ashr sign-extends S1 from bit 15.
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcB16(ins, 0), constU32(15u));
                    const uint32_t v = readSrcI16(ins, 1, ins.op == Op::v_ashrrev_i16);
                    const uint32_t r = (ins.op == Op::v_lshlrev_b16)   ? emitBinop(spv::OpShiftLeftLogical, ty_u32_, v, sh)
                                       : (ins.op == Op::v_lshrrev_b16) ? emitBinop(spv::OpShiftRightLogical, ty_u32_, v, sh)
                                                                       : emitBinop(spv::OpShiftRightArithmetic, ty_u32_, v, sh);
                    writeVgprHalf(ins, emitBinop(spv::OpBitwiseAnd, ty_u32_, r, constU32(0xFFFFu)));
                    return true;
                }
                case Op::v_add_nc_u16:
                case Op::v_sub_nc_u16:
                case Op::v_add_nc_i16:
                case Op::v_sub_nc_i16:
                case Op::v_mul_lo_u16:
                case Op::v_mad_u16:
                case Op::v_mad_i16:
                {
                    const bool is_signed = ins.op == Op::v_add_nc_i16 || ins.op == Op::v_sub_nc_i16 || ins.op == Op::v_mad_i16;
                    const uint32_t a = readSrcI16(ins, 0, is_signed);
                    const uint32_t b = readSrcI16(ins, 1, is_signed);
                    uint32_t r = 0;
                    switch (ins.op)
                    {
                    case Op::v_add_nc_u16:
                    case Op::v_add_nc_i16: r = emitBinop(spv::OpIAdd, ty_u32_, a, b); break;
                    case Op::v_sub_nc_u16:
                    case Op::v_sub_nc_i16: r = emitBinop(spv::OpISub, ty_u32_, a, b); break;
                    case Op::v_mul_lo_u16: r = emitBinop(spv::OpIMul, ty_u32_, a, b); break;
                    default:
                        r = emitBinop(spv::OpIAdd, ty_u32_, emitBinop(spv::OpIMul, ty_u32_, a, b),
                                       readSrcI16(ins, 2, is_signed));
                        break;
                    }
                    // The ISA lists saturation for v_mul_lo_u16 too, but the Radeon ignores CLAMP there.
                    if (ins.clamp && ins.op != Op::v_mul_lo_u16)
                    {
                        // Saturate to the 16-bit domain; the 32-bit intermediate cannot overflow for add/sub, and an
                        // unsigned multiply-add is clamped from above only.
                        if (is_signed)
                        {
                            r = emitGlsl2(GLSLstd450SMin, ty_u32_, emitGlsl2(GLSLstd450SMax, ty_u32_, r, constU32(0xFFFF8000u)),
                                           constU32(0x7FFFu));
                        }
                        else if (ins.op == Op::v_sub_nc_u16)
                        {
                            r = emitGlsl2(GLSLstd450SMax, ty_u32_, r, constU32(0u));
                        }
                        else
                        {
                            r = emitGlsl2(GLSLstd450UMin, ty_u32_, r, constU32(0xFFFFu));
                        }
                    }
                    // BitFieldUExtract rather than a 0xFFFF mask: the NVIDIA driver drops that mask after the signed
                    // add/sub saturation, leaving the sign extension in the preserved half.
                    const uint32_t r16 = allocId();
                    pushInst(body_, spv::OpBitFieldUExtract, {ty_u32_, r16, r, constU32(0u), constU32(16u)});
                    writeVgprHalf(ins, r16);
                    return true;
                }
                case Op::v_max_u16:
                case Op::v_max_i16:
                case Op::v_min_u16:
                case Op::v_min_i16:
                case Op::v_min3_i16:
                case Op::v_max3_i16:
                case Op::v_med3_i16:
                case Op::v_min3_u16:
                case Op::v_max3_u16:
                case Op::v_med3_u16:
                {
                    const bool is_signed = ins.op == Op::v_max_i16 || ins.op == Op::v_min_i16 || ins.op == Op::v_min3_i16 ||
                                           ins.op == Op::v_max3_i16 || ins.op == Op::v_med3_i16;
                    const uint32_t gmin = is_signed ? GLSLstd450SMin : GLSLstd450UMin;
                    const uint32_t gmax = is_signed ? GLSLstd450SMax : GLSLstd450UMax;
                    const uint32_t a = readSrcI16(ins, 0, is_signed);
                    const uint32_t b = readSrcI16(ins, 1, is_signed);
                    uint32_t r = 0;
                    switch (ins.op)
                    {
                    case Op::v_max_u16:
                    case Op::v_max_i16: r = emitGlsl2(gmax, ty_u32_, a, b); break;
                    case Op::v_min_u16:
                    case Op::v_min_i16: r = emitGlsl2(gmin, ty_u32_, a, b); break;
                    case Op::v_min3_i16:
                    case Op::v_min3_u16:
                        r = emitGlsl2(gmin, ty_u32_, emitGlsl2(gmin, ty_u32_, a, b), readSrcI16(ins, 2, is_signed));
                        break;
                    case Op::v_max3_i16:
                    case Op::v_max3_u16:
                        r = emitGlsl2(gmax, ty_u32_, emitGlsl2(gmax, ty_u32_, a, b), readSrcI16(ins, 2, is_signed));
                        break;
                    default:
                    {
                        const uint32_t lo = emitGlsl2(gmin, ty_u32_, a, b);
                        const uint32_t hi = emitGlsl2(gmax, ty_u32_, a, b);
                        r = emitGlsl2(gmax, ty_u32_, lo, emitGlsl2(gmin, ty_u32_, hi, readSrcI16(ins, 2, is_signed)));
                        break;
                    }
                    }
                    writeVgprHalf(ins, emitBinop(spv::OpBitwiseAnd, ty_u32_, r, constU32(0xFFFFu)));
                    return true;
                }

                case Op::v_pk_add_f16:
                {
                    const auto [a_lo, a_hi] = readVop3pF16(ins, 0);
                    const auto [b_lo, b_hi] = readVop3pF16(ins, 1);
                    writeVop3pF16(ins, emitBinop(spv::OpFAdd, ty_f32_, a_lo, b_lo),
                                    emitBinop(spv::OpFAdd, ty_f32_, a_hi, b_hi));
                    return true;
                }
                case Op::v_pk_mul_f16:
                {
                    const auto [a_lo, a_hi] = readVop3pF16(ins, 0);
                    const auto [b_lo, b_hi] = readVop3pF16(ins, 1);
                    writeVop3pF16(ins, emitBinop(spv::OpFMul, ty_f32_, a_lo, b_lo),
                                    emitBinop(spv::OpFMul, ty_f32_, a_hi, b_hi));
                    return true;
                }
                case Op::v_pk_fma_f16:
                {
                    const auto [a_lo, a_hi] = readVop3pF16(ins, 0);
                    const auto [b_lo, b_hi] = readVop3pF16(ins, 1);
                    const auto [c_lo, c_hi] = readVop3pF16(ins, 2);
                    writeVop3pF16(ins, emitFmaF16OfF32(a_lo, b_lo, c_lo), emitFmaF16OfF32(a_hi, b_hi, c_hi));
                    return true;
                }
                case Op::v_pk_fmac_f16:
                {
                    const auto [a_lo, a_hi] = readVop3pF16(ins, 0);
                    const auto [b_lo, b_hi] = readVop3pF16(ins, 1);
                    const auto [c_lo, c_hi] = emitUnpackHalf2x16(emitLoad(ty_u32_, v_regs_[ins.dst.reg]));
                    writeVop3pF16(ins, emitFmaF16OfF32(a_lo, b_lo, c_lo), emitFmaF16OfF32(a_hi, b_hi, c_hi));
                    return true;
                }
                case Op::v_pk_min_f16:
                {
                    const auto [a_lo, a_hi] = readVop3pF16(ins, 0);
                    const auto [b_lo, b_hi] = readVop3pF16(ins, 1);
                    writeVop3pF16(ins, emitGlsl2(GLSLstd450FMin, ty_f32_, a_lo, b_lo),
                                    emitGlsl2(GLSLstd450FMin, ty_f32_, a_hi, b_hi));
                    return true;
                }
                case Op::v_pk_max_f16:
                {
                    const auto [a_lo, a_hi] = readVop3pF16(ins, 0);
                    const auto [b_lo, b_hi] = readVop3pF16(ins, 1);
                    writeVop3pF16(ins, emitGlsl2(GLSLstd450FMax, ty_f32_, a_lo, b_lo),
                                    emitGlsl2(GLSLstd450FMax, ty_f32_, a_hi, b_hi));
                    return true;
                }
                case Op::v_pk_add_u16:
                case Op::v_pk_add_i16:
                {
                    const bool is_s = (ins.op == Op::v_pk_add_i16);
                    const auto [a_lo, a_hi] = readVop3pI16(ins, 0, is_s);
                    const auto [b_lo, b_hi] = readVop3pI16(ins, 1, is_s);
                    uint32_t r_lo = emitBinop(spv::OpIAdd, ty_u32_, a_lo, b_lo);
                    uint32_t r_hi = emitBinop(spv::OpIAdd, ty_u32_, a_hi, b_hi);
                    if (ins.clamp)
                    {
                        if (is_s)
                        {
                            r_lo = emitGlsl2(GLSLstd450SMin, ty_u32_,
                                              emitGlsl2(GLSLstd450SMax, ty_u32_, r_lo, constU32(0xFFFF8000u)),
                                              constU32(0x7FFFu));
                            r_hi = emitGlsl2(GLSLstd450SMin, ty_u32_,
                                              emitGlsl2(GLSLstd450SMax, ty_u32_, r_hi, constU32(0xFFFF8000u)),
                                              constU32(0x7FFFu));
                        }
                        else
                        {
                            r_lo = emitGlsl2(GLSLstd450UMin, ty_u32_, r_lo, constU32(0xFFFFu));
                            r_hi = emitGlsl2(GLSLstd450UMin, ty_u32_, r_hi, constU32(0xFFFFu));
                        }
                    }
                    writeVgprU32(ins.dst.reg, packU16x2(r_lo, r_hi));
                    return true;
                }
                case Op::v_pk_sub_u16:
                case Op::v_pk_sub_i16:
                {
                    const bool is_s = (ins.op == Op::v_pk_sub_i16);
                    const auto [a_lo, a_hi] = readVop3pI16(ins, 0, is_s);
                    const auto [b_lo, b_hi] = readVop3pI16(ins, 1, is_s);
                    uint32_t r_lo = emitBinop(spv::OpISub, ty_u32_, a_lo, b_lo);
                    uint32_t r_hi = emitBinop(spv::OpISub, ty_u32_, a_hi, b_hi);
                    if (ins.clamp)
                    {
                        if (is_s)
                        {
                            r_lo = emitGlsl2(GLSLstd450SMin, ty_u32_,
                                              emitGlsl2(GLSLstd450SMax, ty_u32_, r_lo, constU32(0xFFFF8000u)),
                                              constU32(0x7FFFu));
                            r_hi = emitGlsl2(GLSLstd450SMin, ty_u32_,
                                              emitGlsl2(GLSLstd450SMax, ty_u32_, r_hi, constU32(0xFFFF8000u)),
                                              constU32(0x7FFFu));
                        }
                        else
                        {
                            r_lo = emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, a_lo, b_lo), constU32(0u), r_lo);
                            r_hi = emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, a_hi, b_hi), constU32(0u), r_hi);
                        }
                    }
                    writeVgprU32(ins.dst.reg, packU16x2(r_lo, r_hi));
                    return true;
                }
                case Op::v_pk_mul_lo_u16:
                {
                    const auto [a_lo, a_hi] = readVop3pI16(ins, 0, false);
                    const auto [b_lo, b_hi] = readVop3pI16(ins, 1, false);
                    writeVgprU32(ins.dst.reg, packU16x2(emitBinop(spv::OpIMul, ty_u32_, a_lo, b_lo),
                                                           emitBinop(spv::OpIMul, ty_u32_, a_hi, b_hi)));
                    return true;
                }
                case Op::v_pk_mad_i16:
                case Op::v_pk_mad_u16:
                {
                    const bool is_s = (ins.op == Op::v_pk_mad_i16);
                    const auto [a_lo, a_hi] = readVop3pI16(ins, 0, is_s);
                    const auto [b_lo, b_hi] = readVop3pI16(ins, 1, is_s);
                    const auto [c_lo, c_hi] = readVop3pI16(ins, 2, is_s);
                    uint32_t r_lo = emitBinop(spv::OpIAdd, ty_u32_, emitBinop(spv::OpIMul, ty_u32_, a_lo, b_lo), c_lo);
                    uint32_t r_hi = emitBinop(spv::OpIAdd, ty_u32_, emitBinop(spv::OpIMul, ty_u32_, a_hi, b_hi), c_hi);
                    if (ins.clamp)
                    {
                        if (is_s)
                        {
                            r_lo = emitGlsl2(GLSLstd450SMin, ty_u32_,
                                              emitGlsl2(GLSLstd450SMax, ty_u32_, r_lo, constU32(0xFFFF8000u)),
                                              constU32(0x7FFFu));
                            r_hi = emitGlsl2(GLSLstd450SMin, ty_u32_,
                                              emitGlsl2(GLSLstd450SMax, ty_u32_, r_hi, constU32(0xFFFF8000u)),
                                              constU32(0x7FFFu));
                        }
                        else
                        {
                            r_lo = emitGlsl2(GLSLstd450UMin, ty_u32_, r_lo, constU32(0xFFFFu));
                            r_hi = emitGlsl2(GLSLstd450UMin, ty_u32_, r_hi, constU32(0xFFFFu));
                        }
                    }
                    writeVgprU32(ins.dst.reg, packU16x2(r_lo, r_hi));
                    return true;
                }
                case Op::v_pk_min_u16:
                case Op::v_pk_max_u16:
                case Op::v_pk_min_i16:
                case Op::v_pk_max_i16:
                {
                    const bool is_s = (ins.op == Op::v_pk_min_i16 || ins.op == Op::v_pk_max_i16);
                    uint32_t glsl_op = GLSLstd450UMin;
                    if (ins.op == Op::v_pk_max_u16) glsl_op = GLSLstd450UMax;
                    else if (ins.op == Op::v_pk_min_i16) glsl_op = GLSLstd450SMin;
                    else if (ins.op == Op::v_pk_max_i16) glsl_op = GLSLstd450SMax;
                    const auto [a_lo, a_hi] = readVop3pI16(ins, 0, is_s);
                    const auto [b_lo, b_hi] = readVop3pI16(ins, 1, is_s);
                    writeVgprU32(ins.dst.reg, packU16x2(emitGlsl2(glsl_op, ty_u32_, a_lo, b_lo),
                                                           emitGlsl2(glsl_op, ty_u32_, a_hi, b_hi)));
                    return true;
                }
                case Op::v_pk_lshlrev_b16:
                case Op::v_pk_lshrrev_b16:
                case Op::v_pk_ashrrev_i16:
                {
                    const bool is_ashr = (ins.op == Op::v_pk_ashrrev_i16);
                    const auto [sh_lo_raw, sh_hi_raw] = readVop3pI16(ins, 0, false);
                    const auto [v_lo, v_hi] = readVop3pI16(ins, 1, is_ashr);
                    const uint32_t c15 = constU32(15u);
                    const uint32_t sh_lo = emitBinop(spv::OpBitwiseAnd, ty_u32_, sh_lo_raw, c15);
                    const uint32_t sh_hi = emitBinop(spv::OpBitwiseAnd, ty_u32_, sh_hi_raw, c15);
                    const uint16_t sop = (ins.op == Op::v_pk_lshlrev_b16)
                                             ? spv::OpShiftLeftLogical
                                             : (is_ashr ? spv::OpShiftRightArithmetic : spv::OpShiftRightLogical);
                    writeVgprU32(ins.dst.reg, packU16x2(emitBinop(sop, ty_u32_, v_lo, sh_lo),
                                                           emitBinop(sop, ty_u32_, v_hi, sh_hi)));
                    return true;
                }

                case Op::v_mbcnt_lo_u32_b32:
                {
                    const uint32_t lane = emitWaveLaneId();
                    const uint32_t lane_clamped = emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(31u));
                    const uint32_t lo_lt32 = emitBinop(
                        spv::OpISub, ty_u32_,
                        emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), lane_clamped), constU32(1u));
                    const uint32_t is_lt32 = emitBinop(spv::OpULessThan, ty_bool_, lane, constU32(32u));
                    const uint32_t lo_bits = emitSelect(ty_u32_, is_lt32, lo_lt32, constU32(0xFFFFFFFFu));
                    const uint32_t masked = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 0), lo_bits);
                    const uint32_t cnt = emitUnop(spv::OpBitCount, ty_u32_, masked);
                    writeVgprU32Inst(ins, emitBinop(spv::OpIAdd, ty_u32_, readSrcU32(ins, 1), cnt));
                    return true;
                }
                case Op::v_mbcnt_hi_u32_b32:
                {
                    const uint32_t lane = emitWaveLaneId();
                    const uint32_t is_ge32 = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, lane, constU32(32u));
                    const uint32_t hi_shift = emitBinop(
                        spv::OpBitwiseAnd, ty_u32_, emitBinop(spv::OpISub, ty_u32_, lane, constU32(32u)),
                        constU32(31u));
                    const uint32_t hi_ge32 = emitBinop(
                        spv::OpISub, ty_u32_,
                        emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), hi_shift), constU32(1u));
                    const uint32_t hi_bits = emitSelect(ty_u32_, is_ge32, hi_ge32, constU32(0u));
                    const uint32_t masked = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 0), hi_bits);
                    const uint32_t cnt = emitUnop(spv::OpBitCount, ty_u32_, masked);
                    writeVgprU32Inst(ins, emitBinop(spv::OpIAdd, ty_u32_, readSrcU32(ins, 1), cnt));
                    return true;
                }
                case Op::v_add_u32:
                    if (ins.has_carry_out)
                    {
                        const uint32_t pair = emitBinop(spv::OpIAddCarry, ty_u32_pair_, readSrcU32(ins, 0), readSrcU32(ins, 1));
                        const uint32_t sum = allocId(), carry = allocId();
                        pushInst(body_, spv::OpCompositeExtract, {ty_u32_, sum, pair, 0u});
                        pushInst(body_, spv::OpCompositeExtract, {ty_u32_, carry, pair, 1u});
                        writeVgprU32Inst(ins, sum);
                        const uint32_t cb = emitBinop(spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, exec_var_),
                                                       emitBinop(spv::OpINotEqual, ty_bool_, carry, constU32(0u)));
                        writeMaskDst(ins.sdst, cb);
                    }
                    else
                    {
                        writeVgprU32Inst(ins, emitBinop(spv::OpIAdd, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    }
                    return true;

                case Op::v_sub_u32:
                case Op::v_subrev_u32:
                {
                    const uint32_t lhs = readSrcU32(ins, ins.op == Op::v_sub_u32 ? 0u : 1u);
                    const uint32_t rhs = readSrcU32(ins, ins.op == Op::v_sub_u32 ? 1u : 0u);
                    if (ins.has_carry_out)
                    {
                        const uint32_t pair = emitBinop(spv::OpISubBorrow, ty_u32_pair_, lhs, rhs);
                        const uint32_t diff = allocId(), borrow = allocId();
                        pushInst(body_, spv::OpCompositeExtract, {ty_u32_, diff, pair, 0u});
                        pushInst(body_, spv::OpCompositeExtract, {ty_u32_, borrow, pair, 1u});
                        writeVgprU32Inst(ins, diff);
                        const uint32_t bb = emitBinop(spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, exec_var_),
                                                       emitBinop(spv::OpINotEqual, ty_bool_, borrow, constU32(0u)));
                        writeMaskDst(ins.sdst, bb);
                    }
                    else
                    {
                        writeVgprU32Inst(ins, emitBinop(spv::OpISub, ty_u32_, lhs, rhs));
                    }
                    return true;
                }

                case Op::v_add_co_ci_u32:
                {
                    const uint32_t cin = emitSelect(ty_u32_, readMask(ins.src[2]), constU32(1u), constU32(0u));
                    const uint32_t p1 = emitBinop(spv::OpIAddCarry, ty_u32_pair_, readSrcU32(ins, 0), readSrcU32(ins, 1));
                    const uint32_t s1 = allocId(), c1 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, s1, p1, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, c1, p1, 1u});
                    const uint32_t p2 = emitBinop(spv::OpIAddCarry, ty_u32_pair_, s1, cin);
                    const uint32_t s2 = allocId(), c2 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, s2, p2, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, c2, p2, 1u});
                    writeVgprU32Inst(ins, s2);
                    const uint32_t cb = emitBinop(
                        spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, exec_var_),
                        emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseOr, ty_u32_, c1, c2), constU32(0u)));
                    writeMaskDst(ins.sdst, cb);
                    return true;
                }

                case Op::v_sub_co_ci_u32:
                case Op::v_subrev_co_ci_u32:
                {
                    const uint32_t lhs = readSrcU32(ins, ins.op == Op::v_sub_co_ci_u32 ? 0u : 1u);
                    const uint32_t rhs = readSrcU32(ins, ins.op == Op::v_sub_co_ci_u32 ? 1u : 0u);
                    const uint32_t bin = emitSelect(ty_u32_, readMask(ins.src[2]), constU32(1u), constU32(0u));
                    const uint32_t p1 = emitBinop(spv::OpISubBorrow, ty_u32_pair_, lhs, rhs);
                    const uint32_t d1 = allocId(), b1 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, d1, p1, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, b1, p1, 1u});
                    const uint32_t p2 = emitBinop(spv::OpISubBorrow, ty_u32_pair_, d1, bin);
                    const uint32_t d2 = allocId(), b2 = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, d2, p2, 0u});
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, b2, p2, 1u});
                    writeVgprU32Inst(ins, d2);
                    const uint32_t bb = emitBinop(
                        spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, exec_var_),
                        emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseOr, ty_u32_, b1, b2), constU32(0u)));
                    writeMaskDst(ins.sdst, bb);
                    return true;
                }

                case Op::v_min_i32:
                    writeVgprU32Inst(ins, emitGlsl2(GLSLstd450SMin, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;
                case Op::v_max_i32:
                    writeVgprU32Inst(ins, emitGlsl2(GLSLstd450SMax, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;
                case Op::v_min_u32:
                    writeVgprU32Inst(ins, emitGlsl2(GLSLstd450UMin, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;
                case Op::v_max_u32:
                    writeVgprU32Inst(ins, emitGlsl2(GLSLstd450UMax, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;

                case Op::v_min3_i32:
                case Op::v_max3_i32:
                case Op::v_min3_u32:
                case Op::v_max3_u32:
                {
                    uint32_t glsl_op = GLSLstd450SMin;
                    if (ins.op == Op::v_max3_i32) glsl_op = GLSLstd450SMax;
                    else if (ins.op == Op::v_min3_u32) glsl_op = GLSLstd450UMin;
                    else if (ins.op == Op::v_max3_u32) glsl_op = GLSLstd450UMax;
                    const uint32_t m = emitGlsl2(glsl_op, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1));
                    writeVgprU32Inst(ins, emitGlsl2(glsl_op, ty_u32_, m, readSrcU32(ins, 2)));
                    return true;
                }

                case Op::v_med3_i32:
                case Op::v_med3_u32:
                {
                    const uint32_t min_op = (ins.op == Op::v_med3_i32) ? GLSLstd450SMin : GLSLstd450UMin;
                    const uint32_t max_op = (ins.op == Op::v_med3_i32) ? GLSLstd450SMax : GLSLstd450UMax;
                    const uint32_t a = readSrcU32(ins, 0);
                    const uint32_t b = readSrcU32(ins, 1);
                    const uint32_t c = readSrcU32(ins, 2);
                    const uint32_t lo = emitGlsl2(min_op, ty_u32_, a, b);
                    const uint32_t hi = emitGlsl2(max_op, ty_u32_, a, b);
                    writeVgprU32Inst(ins, emitGlsl2(max_op, ty_u32_, lo, emitGlsl2(min_op, ty_u32_, hi, c)));
                    return true;
                }

                case Op::v_lshlrev_b32:
                case Op::v_lshrrev_b32:
                case Op::v_ashrrev_i32:
                {
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 0), constU32(31u));
                    const uint32_t val = readSrcU32(ins, 1);
                    const uint16_t sop = (ins.op == Op::v_lshlrev_b32)
                                             ? spv::OpShiftLeftLogical
                                             : (ins.op == Op::v_lshrrev_b32 ? spv::OpShiftRightLogical
                                                                            : spv::OpShiftRightArithmetic);
                    writeVgprU32Inst(ins, emitBinop(sop, ty_u32_, val, sh));
                    return true;
                }

                case Op::v_and_b32:
                    writeVgprU32Inst(ins, emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;
                case Op::v_or_b32:
                    writeVgprU32Inst(ins, emitBinop(spv::OpBitwiseOr, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;
                case Op::v_xor_b32:
                    writeVgprU32Inst(ins, emitBinop(spv::OpBitwiseXor, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;
                case Op::v_xnor_b32:
                    writeVgprU32Inst(ins,
                                        emitUnop(spv::OpNot, ty_u32_,
                                                  emitBinop(spv::OpBitwiseXor, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1))));
                    return true;
                case Op::v_not_b32:
                    writeVgprU32Inst(ins, emitUnop(spv::OpNot, ty_u32_, readSrcU32(ins, 0)));
                    return true;

                case Op::v_mul_lo_u32:
                    writeVgprU32Inst(ins, emitBinop(spv::OpIMul, ty_u32_, readSrcU32(ins, 0), readSrcU32(ins, 1)));
                    return true;

                case Op::v_mul_hi_u32:
                {
                    const uint32_t pair = emitBinop(spv::OpUMulExtended, ty_u32_pair_, readSrcU32(ins, 0), readSrcU32(ins, 1));
                    const uint32_t hi = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, hi, pair, 1u});
                    writeVgprU32Inst(ins, hi);
                    return true;
                }

                case Op::v_mad_u64_u32:
                case Op::v_mad_i64_i32:
                {
                    // {carry, D} = S0 * S1 + S2 over 64 bits. The signed form's carry is bit 64 of the sign-extended
                    // sum, i.e. sign(product) ^ sign(S2) ^ the unsigned carry (verified on the Radeon).
                    const bool is_signed = ins.op == Op::v_mad_i64_i32;
                    const uint32_t prod = emitBinop(is_signed ? spv::OpSMulExtended : spv::OpUMulExtended, ty_u32_pair_,
                                                     readSrcU32(ins, 0), readSrcU32(ins, 1));
                    const uint32_t p_lo = extract(ty_u32_, prod, 0u);
                    const uint32_t p_hi = extract(ty_u32_, prod, 1u);
                    const auto& c = ins.src[2];
                    const uint32_t c_lo = readU32(c);
                    const uint32_t c_hi = (c.type == ir::ValueRef::Kind::vgpr)
                                              ? emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(c.reg + 1u, num_vgprs_ - 1u)])
                                              : readU32Hi(c);
                    const uint32_t s_lo = emitBinop(spv::OpIAddCarry, ty_u32_pair_, p_lo, c_lo);
                    const uint32_t lo = extract(ty_u32_, s_lo, 0u);
                    const uint32_t s_hi = emitBinop(spv::OpIAddCarry, ty_u32_pair_, p_hi, c_hi);
                    const uint32_t s_hi2 = emitBinop(spv::OpIAddCarry, ty_u32_pair_, extract(ty_u32_, s_hi, 0u),
                                                      extract(ty_u32_, s_lo, 1u));
                    const uint32_t hi = extract(ty_u32_, s_hi2, 0u);
                    uint32_t carry = emitBinop(spv::OpBitwiseOr, ty_u32_, extract(ty_u32_, s_hi, 1u), extract(ty_u32_, s_hi2, 1u));
                    if (is_signed)
                    {
                        const uint32_t signs = emitBinop(spv::OpShiftRightLogical, ty_u32_,
                                                          emitBinop(spv::OpBitwiseXor, ty_u32_, p_hi, c_hi), constU32(31u));
                        carry = emitBinop(spv::OpBitwiseXor, ty_u32_, carry, signs);
                    }
                    if (ins.dst.type == ir::ValueRef::Kind::vgpr)
                    {
                        writeVgprU32(ins.dst.reg, lo);
                        if (ins.dst.reg + 1u < num_vgprs_)
                        {
                            writeVgprU32(static_cast<uint16_t>(ins.dst.reg + 1u), hi);
                        }
                    }
                    writeMaskDst(ins.sdst, emitBinop(spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, exec_var_),
                                                        emitBinop(spv::OpINotEqual, ty_bool_, carry, constU32(0u))));
                    return true;
                }

                case Op::v_mul_hi_i32:
                {
                    const uint32_t pair = emitBinop(spv::OpSMulExtended, ty_u32_pair_, readSrcU32(ins, 0), readSrcU32(ins, 1));
                    const uint32_t hi = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, hi, pair, 1u});
                    writeVgprU32Inst(ins, hi);
                    return true;
                }

                case Op::v_mul_i32_i24:
                case Op::v_mad_i32_i24:
                {
                    const uint32_t c8 = constU32(8u);
                    const uint32_t a = emitBinop(spv::OpShiftRightArithmetic, ty_u32_,
                                                  emitBinop(spv::OpShiftLeftLogical, ty_u32_, readSrcU32(ins, 0), c8), c8);
                    const uint32_t b = emitBinop(spv::OpShiftRightArithmetic, ty_u32_,
                                                  emitBinop(spv::OpShiftLeftLogical, ty_u32_, readSrcU32(ins, 1), c8), c8);
                    uint32_t res = emitBinop(spv::OpIMul, ty_u32_, a, b);
                    if (ins.op == Op::v_mad_i32_i24)
                    {
                        res = emitBinop(spv::OpIAdd, ty_u32_, res, readSrcU32(ins, 2));
                    }
                    writeVgprU32Inst(ins, res);
                    return true;
                }

                case Op::v_mul_u32_u24:
                case Op::v_mad_u32_u24:
                {
                    const uint32_t m24 = constU32(0x00FFFFFFu);
                    const uint32_t a = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 0), m24);
                    const uint32_t b = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 1), m24);
                    uint32_t res = emitBinop(spv::OpIMul, ty_u32_, a, b);
                    if (ins.op == Op::v_mad_u32_u24)
                    {
                        res = emitBinop(spv::OpIAdd, ty_u32_, res, readSrcU32(ins, 2));
                    }
                    writeVgprU32Inst(ins, res);
                    return true;
                }

                case Op::v_bfe_u32:
                case Op::v_bfe_i32:
                    writeVgprU32Inst(ins,
                                        emitBfe(readSrcU32(ins, 0), readSrcU32(ins, 1), readSrcU32(ins, 2),
                                                 ins.op == Op::v_bfe_i32));
                    return true;

                case Op::v_cvt_pk_u8_f32:
                {
                    // D = (S2 & ~(0xFF << 8*S1[1:0])) | (u8(S0) << 8*S1[1:0]); u8 rounds to nearest even and
                    // saturates (NaN -> 0).
                    const uint32_t f = readSrcF32(ins, 0); // abs/neg apply to S0 (rdna2_oracle verified)
                    const uint32_t r = emitGlsl3(GLSLstd450FClamp, ty_f32_, emitGlsl1(GLSLstd450RoundEven, ty_f32_, f),
                                                  constF32(0.0f), constF32(255.0f));
                    const uint32_t is_nan = emitUnop(spv::OpIsNan, ty_bool_, f);
                    const uint32_t byte = emitSelect(ty_u32_, is_nan, constU32(0u), emitUnop(spv::OpConvertFToU, ty_u32_, r));
                    const uint32_t shift = emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                                      emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 1), constU32(3u)),
                                                      constU32(3u));
                    const uint32_t keep = emitUnop(spv::OpNot, ty_u32_,
                                                    emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(0xFFu), shift));
                    writeVgprU32Inst(ins, emitBinop(spv::OpBitwiseOr, ty_u32_,
                                                        emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 2), keep),
                                                        emitBinop(spv::OpShiftLeftLogical, ty_u32_, byte, shift)));
                    return true;
                }

                case Op::v_bfi_b32:
                {
                    const uint32_t m = readSrcU32(ins, 0);
                    const uint32_t a = readSrcU32(ins, 1);
                    const uint32_t b = readSrcU32(ins, 2);
                    const uint32_t res = emitBinop(
                        spv::OpBitwiseOr, ty_u32_, emitBinop(spv::OpBitwiseAnd, ty_u32_, m, a),
                        emitBinop(spv::OpBitwiseAnd, ty_u32_, emitUnop(spv::OpNot, ty_u32_, m), b));
                    writeVgprU32Inst(ins, res);
                    return true;
                }

                case Op::v_bfm_b32:
                {
                    const uint32_t w = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 0), constU32(31u));
                    const uint32_t o = emitBinop(spv::OpBitwiseAnd, ty_u32_, readSrcU32(ins, 1), constU32(31u));
                    const uint32_t m = emitBinop(
                        spv::OpISub, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), w), constU32(1u));
                    writeVgprU32Inst(ins, emitBinop(spv::OpShiftLeftLogical, ty_u32_, m, o));
                    return true;
                }

                case Op::v_bfrev_b32:
                    writeVgprU32Inst(ins, emitUnop(spv::OpBitReverse, ty_u32_, readSrcU32(ins, 0)));
                    return true;

                case Op::v_ffbh_u32:
                {
                    const uint32_t x = readSrcU32(ins, 0);
                    const uint32_t msb = emitGlsl1(GLSLstd450FindUMsb, ty_u32_, x);
                    const uint32_t cnt = emitBinop(spv::OpISub, ty_u32_, constU32(31u), msb);
                    const uint32_t is_z = emitBinop(spv::OpIEqual, ty_bool_, x, constU32(0u));
                    writeVgprU32Inst(ins, emitSelect(ty_u32_, is_z, constU32(0xFFFFFFFFu), cnt));
                    return true;
                }

                case Op::v_ffbh_i32:
                {
                    // Leading bits equal to the sign bit, -1 for 0 and -1 (FindSMsb returns -1 for both).
                    const uint32_t msb = emitGlsl1(GLSLstd450FindSMsb, ty_u32_, readSrcU32(ins, 0));
                    const uint32_t none = emitBinop(spv::OpIEqual, ty_bool_, msb, constU32(0xFFFFFFFFu));
                    writeVgprU32Inst(ins, emitSelect(ty_u32_, none, constU32(0xFFFFFFFFu),
                                                         emitBinop(spv::OpISub, ty_u32_, constU32(31u), msb)));
                    return true;
                }

                case Op::v_swap_b32:
                {
                    if (ins.dst.type != ir::ValueRef::Kind::vgpr || ins.src[0].type != ir::ValueRef::Kind::vgpr)
                    {
                        return failMsg(error, "v_swap_b32 needs VGPR operands");
                    }
                    const uint32_t d = emitLoad(ty_u32_, v_regs_[ins.dst.reg]);
                    const uint32_t s = emitLoad(ty_u32_, v_regs_[ins.src[0].reg]);
                    writeVgprU32(ins.dst.reg, s);
                    writeVgprU32(ins.src[0].reg, d);
                    return true;
                }

                case Op::v_ffbl_b32:
                    writeVgprU32Inst(ins, emitGlsl1(GLSLstd450FindILsb, ty_u32_, readSrcU32(ins, 0)));
                    return true;

                case Op::v_bcnt_u32_b32:
                    writeVgprU32Inst(ins,
                                        emitBinop(spv::OpIAdd, ty_u32_,
                                                   emitUnop(spv::OpBitCount, ty_u32_, readSrcU32(ins, 0)),
                                                   readSrcU32(ins, 1)));
                    return true;

                case Op::v_alignbit_b32:
                case Op::v_alignbyte_b32:
                {
                    const uint32_t hi = readU32(ins.src[0]);
                    const uint32_t lo = readU32(ins.src[1]);
                    uint32_t sh = readU32(ins.src[2]);
                    if (ins.op == Op::v_alignbyte_b32)
                    {
                        sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                        emitBinop(spv::OpBitwiseAnd, ty_u32_, sh, constU32(3u)), constU32(3u));
                    }
                    else
                    {
                        sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, sh, constU32(31u));
                    }
                    const uint32_t is_z = emitBinop(spv::OpIEqual, ty_bool_, sh, constU32(0u));
                    const uint32_t rsh = emitBinop(spv::OpShiftRightLogical, ty_u32_, lo, sh);
                    const uint32_t lamt = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                     emitBinop(spv::OpISub, ty_u32_, constU32(32u), sh), constU32(31u));
                    const uint32_t lsh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, hi, lamt);
                    const uint32_t combined = emitBinop(spv::OpBitwiseOr, ty_u32_, rsh, lsh);
                    writeVgprU32(ins.dst.reg, emitSelect(ty_u32_, is_z, lo, combined));
                    return true;
                }

                case Op::v_perm_b32:
                {
                    const uint32_t s0 = readU32(ins.src[0]); // bytes 4..7
                    const uint32_t s1 = readU32(ins.src[1]); // bytes 0..3
                    const uint32_t sel_word = readU32(ins.src[2]);
                    const uint32_t sign0 = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                      emitBinop(spv::OpShiftRightArithmetic, ty_u32_, s0, constU32(31u)),
                                                      constU32(0xFFu));
                    const uint32_t sign1 = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                      emitBinop(spv::OpShiftRightArithmetic, ty_u32_, s1, constU32(31u)),
                                                      constU32(0xFFu));
                    uint32_t acc = constU32(0u);
                    for (uint32_t lane = 0; lane < 4u; ++lane)
                    {
                        const uint32_t c = emitBinop(
                            spv::OpBitwiseAnd, ty_u32_,
                            emitBinop(spv::OpShiftRightLogical, ty_u32_, sel_word, constU32(lane * 8u)),
                            constU32(0xFFu));
                        const uint32_t low2 = emitBinop(spv::OpBitwiseAnd, ty_u32_, c, constU32(3u));
                        const uint32_t bshift = emitBinop(spv::OpShiftLeftLogical, ty_u32_, low2, constU32(3u));
                        const uint32_t b_s1 = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                         emitBinop(spv::OpShiftRightLogical, ty_u32_, s1, bshift),
                                                         constU32(0xFFu));
                        const uint32_t b_s0 = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                         emitBinop(spv::OpShiftRightLogical, ty_u32_, s0, bshift),
                                                         constU32(0xFFu));
                        uint32_t chosen = constU32(0xFFu);
                        chosen = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0xCu)), constU32(0u), chosen);
                        chosen = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0xBu)), sign0, chosen);
                        chosen = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0xAu)), sign0, chosen);
                        chosen = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0x9u)), sign0, chosen);
                        chosen = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0x8u)), sign1, chosen);
                        chosen = emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, c, constU32(8u)), b_s0, chosen);
                        chosen = emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, c, constU32(4u)), b_s1, chosen);
                        const uint32_t placed = emitBinop(spv::OpShiftLeftLogical, ty_u32_, chosen, constU32(lane * 8u));
                        acc = emitBinop(spv::OpBitwiseOr, ty_u32_, acc, placed);
                    }
                    writeVgprU32(ins.dst.reg, acc);
                    return true;
                }

                case Op::v_lshl_add_u32:
                {
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(31u));
                    const uint32_t s = emitBinop(spv::OpShiftLeftLogical, ty_u32_, readU32(ins.src[0]), sh);
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpIAdd, ty_u32_, s, readU32(ins.src[2])));
                    return true;
                }

                case Op::v_add_lshl_u32:
                {
                    const uint32_t sum = emitBinop(spv::OpIAdd, ty_u32_, readU32(ins.src[0]), readU32(ins.src[1]));
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[2]), constU32(31u));
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpShiftLeftLogical, ty_u32_, sum, sh));
                    return true;
                }

                case Op::v_lshl_or_b32:
                {
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(31u));
                    const uint32_t s = emitBinop(spv::OpShiftLeftLogical, ty_u32_, readU32(ins.src[0]), sh);
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpBitwiseOr, ty_u32_, s, readU32(ins.src[2])));
                    return true;
                }

                case Op::v_and_or_b32:
                {
                    const uint32_t a = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[0]), readU32(ins.src[1]));
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpBitwiseOr, ty_u32_, a, readU32(ins.src[2])));
                    return true;
                }

                case Op::v_or3_b32:
                {
                    const uint32_t a = emitBinop(spv::OpBitwiseOr, ty_u32_, readU32(ins.src[0]), readU32(ins.src[1]));
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpBitwiseOr, ty_u32_, a, readU32(ins.src[2])));
                    return true;
                }

                case Op::v_add3_u32:
                {
                    const uint32_t a = emitBinop(spv::OpIAdd, ty_u32_, readU32(ins.src[0]), readU32(ins.src[1]));
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpIAdd, ty_u32_, a, readU32(ins.src[2])));
                    return true;
                }

                case Op::v_xor3_b32:
                {
                    const uint32_t a = emitBinop(spv::OpBitwiseXor, ty_u32_, readU32(ins.src[0]), readU32(ins.src[1]));
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpBitwiseXor, ty_u32_, a, readU32(ins.src[2])));
                    return true;
                }

                case Op::v_xad_u32:
                {
                    const uint32_t x = emitBinop(spv::OpBitwiseXor, ty_u32_, readU32(ins.src[0]), readU32(ins.src[1]));
                    writeVgprU32(ins.dst.reg, emitBinop(spv::OpIAdd, ty_u32_, x, readU32(ins.src[2])));
                    return true;
                }

                case Op::v_cmp:
                {
                    uint32_t cmp = const_false_;
                    if (ins.ctype == ir::CmpType::f32)
                    {
                        cmp = emitCmpFloat(ins.pred, readSrcF32(ins, 0), readSrcF32(ins, 1));
                    }
                    else if (ins.ctype == ir::CmpType::f16)
                    {
                        cmp = emitCmpFloat(ins.pred, readF16AsF32(ins, 0), readF16AsF32(ins, 1));
                    }
                    else if (ins.ctype == ir::CmpType::f64)
                    {
                        return failMsg(error, "f64 compare");
                    }
                    else if (ins.ctype == ir::CmpType::i16 || ins.ctype == ir::CmpType::u16)
                    {
                        const bool is_s = (ins.ctype == ir::CmpType::i16);
                        auto read_i16 = [&](uint8_t idx) -> uint32_t {
                            uint32_t u = readSrcU32(ins, idx);
                            if (!ins.has_sdwa && (((ins.vop3_opsel >> idx) & 1u) != 0u))
                            {
                                u = emitBinop(spv::OpShiftRightLogical, ty_u32_, u, constU32(16u));
                            }
                            if (is_s)
                            {
                                const uint32_t c16 = constU32(16u);
                                return emitBinop(spv::OpShiftRightArithmetic, ty_u32_,
                                                  emitBinop(spv::OpShiftLeftLogical, ty_u32_, u, c16), c16);
                            }
                            return emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(0xFFFFu));
                        };
                        cmp = emitCmpInt(ins.pred, is_s, read_i16(0), read_i16(1));
                    }
                    else if (ins.ctype == ir::CmpType::i64 || ins.ctype == ir::CmpType::u64)
                    {
                        const bool is_s = (ins.ctype == ir::CmpType::i64);
                        cmp = emitCmpInt64(ins.pred, is_s, readSrcU64(ins.src[0], is_s), readSrcU64(ins.src[1], is_s));
                    }
                    else
                    {
                        cmp = emitCmpInt(ins.pred, ins.ctype == ir::CmpType::i32,
                                           readSrcU32(ins, 0), readSrcU32(ins, 1));
                    }
                    const uint32_t active = emitLoad(ty_bool_, exec_var_);
                    const uint32_t masked = emitBinop(spv::OpLogicalAnd, ty_bool_, active, cmp);
                    if (ins.updates_exec)
                    {
                        emitStore(exec_var_, masked);
                    }
                    else
                    {
                        writeMaskDst(ins.sdst, masked);
                    }
                    return true;
                }

                case Op::v_cmp_class:
                {
                    // Class bits: 0 sNaN, 1 qNaN, 2 -inf, 3 -normal, 4 -denorm, 5 -0, 6 +0, 7 +denorm, 8 +normal, 9 +inf.
                    uint32_t neg = 0;
                    uint32_t exp_all = 0;
                    uint32_t exp_zero = 0;
                    uint32_t mant_zero = 0;
                    uint32_t quiet = 0;
                    if (ins.ctype == ir::CmpType::f64)
                    {
                        return failMsg(error, "f64 class");
                    }
                    else
                    {
                        const bool f16 = (ins.ctype == ir::CmpType::f16);
                        uint32_t u = readSrcU32(ins, 0);
                        if (f16 && !ins.has_sdwa && (ins.vop3_opsel & 1u) != 0u)
                        {
                            u = emitBinop(spv::OpShiftRightLogical, ty_u32_, u, constU32(16u));
                        }
                        const uint32_t sign_bit = f16 ? 0x8000u : 0x80000000u;
                        if (ins.src[0].abs)
                        {
                            u = emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(~sign_bit));
                        }
                        if (ins.src[0].neg)
                        {
                            u = emitBinop(spv::OpBitwiseXor, ty_u32_, u, constU32(sign_bit));
                        }
                        const uint32_t mant_bits = f16 ? 10u : 23u;
                        const uint32_t exp_max = f16 ? 0x1Fu : 0xFFu;
                        const uint32_t exp = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                        emitBinop(spv::OpShiftRightLogical, ty_u32_, u, constU32(mant_bits)),
                                                        constU32(exp_max));
                        const uint32_t mant = emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32((1u << mant_bits) - 1u));
                        neg = emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(sign_bit)),
                                         constU32(0u));
                        exp_all = emitBinop(spv::OpIEqual, ty_bool_, exp, constU32(exp_max));
                        exp_zero = emitBinop(spv::OpIEqual, ty_bool_, exp, constU32(0u));
                        mant_zero = emitBinop(spv::OpIEqual, ty_bool_, mant, constU32(0u));
                        quiet = emitBinop(spv::OpINotEqual, ty_bool_,
                                           emitBinop(spv::OpBitwiseAnd, ty_u32_, mant, constU32(1u << (mant_bits - 1u))),
                                           constU32(0u));
                    }
                    auto pick = [&](uint32_t neg_idx, uint32_t pos_idx) {
                        return emitSelect(ty_u32_, neg, constU32(neg_idx), constU32(pos_idx));
                    };
                    uint32_t cls = pick(3u, 8u);                                                   // normal
                    cls = emitSelect(ty_u32_, exp_zero, emitSelect(ty_u32_, mant_zero, pick(5u, 6u), pick(4u, 7u)), cls);
                    const uint32_t special = emitSelect(ty_u32_, mant_zero, pick(2u, 9u),
                                                         emitSelect(ty_u32_, quiet, constU32(1u), constU32(0u)));
                    cls = emitSelect(ty_u32_, exp_all, special, cls);
                    const uint32_t mask = readSrcU32(ins, 1);
                    const uint32_t hit = emitBinop(spv::OpINotEqual, ty_bool_,
                                                    emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                                               emitBinop(spv::OpShiftRightLogical, ty_u32_, mask, cls),
                                                               constU32(1u)),
                                                    constU32(0u));
                    const uint32_t masked = emitBinop(spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, exec_var_), hit);
                    if (ins.updates_exec)
                    {
                        emitStore(exec_var_, masked);
                    }
                    else
                    {
                        writeMaskDst(ins.sdst, masked);
                    }
                    return true;
                }

                case Op::v_cubeid_f32:
                case Op::v_cubesc_f32:
                case Op::v_cubetc_f32:
                case Op::v_cubema_f32:
                {
                    const uint32_t x = readSrcF32(ins, 0);
                    const uint32_t y = readSrcF32(ins, 1);
                    const uint32_t z = readSrcF32(ins, 2);
                    const uint32_t ax = emitGlsl1(GLSLstd450FAbs, ty_f32_, x);
                    const uint32_t ay = emitGlsl1(GLSLstd450FAbs, ty_f32_, y);
                    const uint32_t az = emitGlsl1(GLSLstd450FAbs, ty_f32_, z);
                    const uint32_t z_major = emitBinop(spv::OpLogicalAnd, ty_bool_,
                                                        emitBinop(spv::OpFOrdGreaterThanEqual, ty_bool_, az, ax),
                                                        emitBinop(spv::OpFOrdGreaterThanEqual, ty_bool_, az, ay));
                    const uint32_t y_major = emitBinop(spv::OpFOrdGreaterThanEqual, ty_bool_, ay, ax);
                    const uint32_t zero = constF32(0.0f);
                    auto neg = [&](uint32_t v) { return emitUnop(spv::OpFNegate, ty_f32_, v); };
                    auto lt0 = [&](uint32_t v) { return emitBinop(spv::OpFOrdLessThan, ty_bool_, v, zero); };
                    auto pick = [&](uint32_t zv, uint32_t yv, uint32_t xv) {
                        return emitSelect(ty_f32_, z_major, zv, emitSelect(ty_f32_, y_major, yv, xv));
                    };
                    uint32_t r = 0;
                    switch (ins.op)
                    {
                    case Op::v_cubeid_f32:
                        r = pick(emitSelect(ty_f32_, lt0(z), constF32(5.0f), constF32(4.0f)),
                                 emitSelect(ty_f32_, lt0(y), constF32(3.0f), constF32(2.0f)),
                                 emitSelect(ty_f32_, lt0(x), constF32(1.0f), constF32(0.0f)));
                        break;
                    case Op::v_cubesc_f32:
                        r = pick(emitSelect(ty_f32_, lt0(z), neg(x), x), x, emitSelect(ty_f32_, lt0(x), z, neg(z)));
                        break;
                    case Op::v_cubetc_f32:
                        r = pick(neg(y), emitSelect(ty_f32_, lt0(y), neg(z), z), neg(y));
                        break;
                    default:
                    {
                        const uint32_t two = constF32(2.0f);
                        r = pick(emitBinop(spv::OpFMul, ty_f32_, two, z), emitBinop(spv::OpFMul, ty_f32_, two, y),
                                 emitBinop(spv::OpFMul, ty_f32_, two, x));
                        break;
                    }
                    }
                    writeVgprF32(ins, r);
                    return true;
                }

                case Op::v_fma_mix_f32:
                case Op::v_fma_mixlo_f16:
                case Op::v_fma_mixhi_f16:
                {
                    // op_sel_hi[i] selects an f16 source (half chosen by op_sel[i]); otherwise src i is f32.
                    std::array<uint32_t, 3> f{};
                    for (uint8_t i = 0; i < 3u; ++i)
                    {
                        const auto& ref = ins.src[i];
                        const bool is_f16 = ((ins.vop3p_opsel_hi >> i) & 1u) != 0u;
                        if (!is_f16)
                        {
                            f[i] = (ref.type == ir::ValueRef::Kind::imm_u32)
                                       ? constF32(std::bit_cast<float>(ref.imm))
                                       : bitcastU32ToF32(readU32(ref));
                        }
                        else if (ref.type == ir::ValueRef::Kind::imm_u32 && ref.is_inline_flt)
                        {
                            f[i] = constF32(std::bit_cast<float>(ref.imm));
                        }
                        else
                        {
                            const auto [lo, hi] = emitUnpackHalf2x16(readU32(ref));
                            f[i] = (((ins.vop3p_opsel >> i) & 1u) != 0u) ? hi : lo;
                        }
                        if (ref.abs)
                        {
                            f[i] = emitGlsl1(GLSLstd450FAbs, ty_f32_, f[i]);
                        }
                        if (ref.neg)
                        {
                            f[i] = emitUnop(spv::OpFNegate, ty_f32_, f[i]);
                        }
                    }
                    uint32_t r = emitGlsl3(GLSLstd450Fma, ty_f32_, f[0], f[1], f[2]);
                    if (ins.clamp)
                    {
                        r = emitGlsl3(GLSLstd450FClamp, ty_f32_, r, constF32(0.0f), constF32(1.0f));
                    }
                    if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                    {
                        return true;
                    }
                    if (ins.op == Op::v_fma_mix_f32)
                    {
                        writeVgprU32(ins.dst.reg, bitcastF32ToU32(r));
                        return true;
                    }
                    const uint32_t packed = emitPackF16Rne(r, constF32(0.0f));
                    const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.dst.reg]);
                    const uint32_t merged =
                        (ins.op == Op::v_fma_mixlo_f16)
                            ? emitBinop(spv::OpBitwiseOr, ty_u32_,
                                         emitBinop(spv::OpBitwiseAnd, ty_u32_, old_val, constU32(0xFFFF0000u)), packed)
                            : emitBinop(spv::OpBitwiseOr, ty_u32_,
                                         emitBinop(spv::OpBitwiseAnd, ty_u32_, old_val, constU32(0x0000FFFFu)),
                                         emitBinop(spv::OpShiftLeftLogical, ty_u32_, packed, constU32(16u)));
                    writeVgprU32(ins.dst.reg, merged);
                    return true;
                }

                case Op::v_lshlrev_b64:
                case Op::v_lshrrev_b64:
                case Op::v_ashrrev_i64:
                {
                    if (ins.dst.type != ir::ValueRef::Kind::vgpr)
                    {
                        return true;
                    }
                    const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[0]), constU32(63u));
                    const auto& v = ins.src[1];
                    const uint32_t lo = readU32(v);
                    const uint32_t hi = (v.type == ir::ValueRef::Kind::vgpr)
                                            ? emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(v.reg + 1u, num_vgprs_ - 1u)])
                                            : readU32Hi(v);
                    const uint32_t ge32 = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, sh, constU32(32u));
                    const uint32_t s = emitBinop(spv::OpBitwiseAnd, ty_u32_, sh, constU32(31u));
                    const uint32_t inv = emitBinop(spv::OpISub, ty_u32_, constU32(32u), s);
                    const uint32_t s_zero = emitBinop(spv::OpIEqual, ty_bool_, s, constU32(0u));
                    uint32_t out_lo = 0;
                    uint32_t out_hi = 0;
                    if (ins.op == Op::v_lshlrev_b64)
                    {
                        const uint32_t carry = emitSelect(ty_u32_, s_zero, constU32(0u),
                                                           emitBinop(spv::OpShiftRightLogical, ty_u32_, lo, inv));
                        const uint32_t lo_s = emitBinop(spv::OpShiftLeftLogical, ty_u32_, lo, s);
                        out_lo = emitSelect(ty_u32_, ge32, constU32(0u), lo_s);
                        out_hi = emitSelect(ty_u32_, ge32, lo_s,
                                             emitBinop(spv::OpBitwiseOr, ty_u32_,
                                                        emitBinop(spv::OpShiftLeftLogical, ty_u32_, hi, s), carry));
                    }
                    else
                    {
                        const bool arith = (ins.op == Op::v_ashrrev_i64);
                        const uint16_t shr = arith ? spv::OpShiftRightArithmetic : spv::OpShiftRightLogical;
                        const uint32_t carry = emitSelect(ty_u32_, s_zero, constU32(0u),
                                                           emitBinop(spv::OpShiftLeftLogical, ty_u32_, hi, inv));
                        const uint32_t hi_s = emitBinop(shr, ty_u32_, hi, s);
                        const uint32_t fill = arith ? emitBinop(spv::OpShiftRightArithmetic, ty_u32_, hi, constU32(31u))
                                                    : constU32(0u);
                        out_hi = emitSelect(ty_u32_, ge32, fill, hi_s);
                        out_lo = emitSelect(ty_u32_, ge32, hi_s,
                                             emitBinop(spv::OpBitwiseOr, ty_u32_,
                                                        emitBinop(spv::OpShiftRightLogical, ty_u32_, lo, s), carry));
                    }
                    writeVgprU32(ins.dst.reg, out_lo);
                    writeVgprU32(static_cast<uint16_t>(std::min<uint32_t>(ins.dst.reg + 1u, num_vgprs_ - 1u)), out_hi);
                    return true;
                }
                default:
                    break;
                }
                return false;
            }

            // ---- Driver ----

            std::array<uint32_t, 2> successors(const ir::BasicBlock& bb, bool& conditional) const
            {
                conditional = false;
                if (bb.insts.empty() || bb.ends_with_endpgm) return {kNone, kNone};
                const auto& last = bb.insts.back();
                const uint32_t fall = bb.fallthrough_block.value_or(kNone);
                if (last.op == ir::OpKind::branch) return {last.target_block, kNone};
                if (isCbranch(last.op))
                {
                    if (last.target_block == fall) return {fall, kNone};
                    conditional = true;
                    return {last.target_block, fall};
                }
                return {fall, kNone};
            }

            // Quad control flow (AME_SHADER_IR_QUAD): a fragment's quad stays together. A branch on SCC, VCC or
            // EXEC is taken as the hardware takes it for a wave holding just this quad, so a fragment whose own bit
            // is clear keeps running with its quad (its writes still predicated) and implicit-LOD sampling and
            // derivatives see the quad's registers as the hardware does, helpers and discarded fragments included.
            uint32_t quadAny(uint32_t b)
            {
                if (!quad_cf_ || fn_.isConstant(b)) return b;
                return fn_.add(Op::quad_any, kB1, cur_, {b});
            }

            uint32_t emitBranchCond(ir::OpKind op)
            {
                if (subgroup_) return subgroupBranchCond(op);
                switch (op)
                {
                case ir::OpKind::cbranch_scc0: return emitUnop(spv::OpLogicalNot, ty_bool_, quadAny(emitLoad(ty_bool_, scc_var_)));
                case ir::OpKind::cbranch_scc1: return quadAny(emitLoad(ty_bool_, scc_var_));
                case ir::OpKind::cbranch_vccz: return emitUnop(spv::OpLogicalNot, ty_bool_, quadAny(emitLoad(ty_bool_, vcc_var_)));
                case ir::OpKind::cbranch_vccnz: return quadAny(emitLoad(ty_bool_, vcc_var_));
                case ir::OpKind::cbranch_execz: return emitUnop(spv::OpLogicalNot, ty_bool_, quadAny(emitLoad(ty_bool_, exec_var_)));
                case ir::OpKind::cbranch_execnz: return quadAny(emitLoad(ty_bool_, exec_var_));
                default: return const_false_;
                }
            }

            // Subgroup class: EXEC-skip branches are per thread (a lane whose bit is clear has nothing to do in the
            // region it skips), and so is a branch on SCC when SCC says whether any lane of the current EXEC is set
            // (s_and_saveexec + s_cbranch_scc0, a loop's s_andn2 exec + s_cbranch_scc1). Other mask conditions are
            // decided for the wave.
            uint32_t subgroupBranchCond(ir::OpKind op)
            {
                const uint32_t exec = execValue();
                auto scc = [&]() {
                    const uint32_t v = emitLoad(ty_bool_, scc_var_);
                    if (const Inst& in = fn_.at(v); in.op == Op::any && in.operands[0] == exec) return exec;
                    return v;
                };
                auto any_vcc = [&]() { return emitAny(emitLoad(ty_bool_, vcc_var_)); };
                switch (op)
                {
                case ir::OpKind::cbranch_scc0: return emitUnop(spv::OpLogicalNot, ty_bool_, scc());
                case ir::OpKind::cbranch_scc1: return scc();
                case ir::OpKind::cbranch_vccz: return emitUnop(spv::OpLogicalNot, ty_bool_, any_vcc());
                case ir::OpKind::cbranch_vccnz: return any_vcc();
                case ir::OpKind::cbranch_execz: return emitUnop(spv::OpLogicalNot, ty_bool_, exec);
                case ir::OpKind::cbranch_execnz: return exec;
                default: return const_false_;
                }
            }

            bool checkCompute()
            {
                auto no = [&](std::string why) {
                    if (decline_ != nullptr) decline_->reason = std::move(why);
                    return false;
                };
                if (prog_.blocks.empty()) return no("empty program");
                if (plan_.oracle_abi) return no("oracle ABI");
                if (!opts_.features.per_thread) return no("per-thread mode not available");
                if (const char* v = std::getenv("AME_SHADER_PER_THREAD"); v != nullptr && std::string_view(v) == "0")
                {
                    return no("per-thread mode disabled");
                }
                reduction_steps_ = findWaveReductions(prog_);
                const uint32_t blockers = laneBlockers(prog_, plan_, opts_.wave32, true, reduction_steps_, nullptr);
                thread_blockers_ = blockers;
                if (blockers == 0u) return true;
                // Lanes that interact: one invocation per lane, wave operations as subgroup operations.
                constexpr uint32_t kSubgroupOps =
                    lane_blocker::cross_lane | lane_blocker::read_first_lane | lane_blocker::vcc_branch |
                    lane_blocker::scc_of_mask | lane_blocker::mask_as_number | lane_blocker::number_as_mask |
                    lane_blocker::wave_reduction | lane_blocker::partial_mask | lane_blocker::derivatives |
                    lane_blocker::dpp | lane_blocker::lane_shuffle | lane_blocker::quad_permute |
                    lane_blocker::lds_lockstep;
                if (!opts_.wave32) return no("wave64 program that observes the wave");
                if (!opts_.features.maximal_reconvergence) return no("no maximal reconvergence");
                if ((blockers & ~kSubgroupOps) != 0u) return no("wave operation without a subgroup form");
                if (!reductionsSupported()) return no("wave reduction without a subgroup form");
                subgroup_ = true;
                lds_lockstep_ = (blockers & lane_blocker::lds_lockstep) != 0u;
                return true;
            }

            bool checkProgram()
            {
                Decline* d = decline_;
                auto no = [&](std::string why) {
                    if (d != nullptr) d->reason = std::move(why);
                    return false;
                };
                for (const auto& bb : prog_.blocks)
                {
                    for (const auto& ins : bb.insts)
                    {
                        using Op = ir::OpKind;
                        if (ins.op == Op::v_writelane_b32) has_writelane_ = true;
                        const bool device_atomic = ins.op == Op::buffer_atomic || ins.op == Op::global_atomic ||
                                                   (ins.op >= Op::buffer_atomic_add && ins.op <= Op::buffer_atomic_dec);
                        if (device_atomic || (ins.glc && (ins.op == Op::buffer_load || ins.op == Op::buffer_store ||
                                                          ins.op == Op::buffer_load_sub || ins.op == Op::buffer_store_sub ||
                                                          ins.op == Op::buffer_load_format ||
                                                          ins.op == Op::buffer_store_format || ins.op == Op::global_load ||
                                                          ins.op == Op::global_store || ins.op == Op::global_load_sub ||
                                                          ins.op == Op::global_store_sub || ins.op == Op::s_load ||
                                                          ins.op == Op::s_buffer_load)))
                        {
                            device_coherence_ = true;
                        }
                    }
                }
                if (opts_.stage == ShaderStage::compute) return checkCompute();
                if (opts_.stage != ShaderStage::vertex && opts_.stage != ShaderStage::pixel) return no("stage");
                if (opts_.graphics == nullptr) return no("no graphics config");
                if (gfx().legacy_es) return no("legacy ES");
                if (prog_.blocks.empty()) return no("empty program");
                if (prog_.uses_lds || opts_.lds_bytes > 0u) return no("LDS");
                // The emitter's per-thread decision (SpirvEmitter::build): only programs it runs per thread.
                reduction_steps_ = findWaveReductions(prog_);
                const uint32_t blockers = laneBlockers(prog_, plan_, opts_.wave32, true, reduction_steps_, nullptr);
                const uint32_t shuffles = opts_.stage == ShaderStage::pixel
                                              ? (lane_blocker::shuffles & ~lane_blocker::late_wqm)
                                              : (lane_blocker::shuffles | lane_blocker::quad_permute);
                const uint32_t blocking = opts_.features.per_thread_wave_ops ? (blockers & shuffles) : blockers;
                if (!opts_.features.per_thread || blocking != 0u) return no("not per thread");
                if (const char* v = std::getenv("AME_SHADER_PER_THREAD"); v != nullptr && std::string_view(v) == "0")
                {
                    return no("per-thread mode disabled");
                }
                thread_blockers_ = blockers;
                return true;
            }

            void finish()
            {
                // Phi operands of another type than the phi (a location's u32 default meeting an f32 value) get a
                // retype at the end of their predecessor.
                const size_t n = fn_.insts.size();
                for (uint32_t v = 1; v < n; ++v)
                {
                    if (fn_.at(v).op != Op::phi) continue;
                    const auto& preds = fn_.blocks[fn_.at(v).block].preds;
                    for (size_t i = 0; i < fn_.at(v).operands.size(); ++i)
                    {
                        const uint32_t o = resolve(fn_.at(v).operands[i]);
                        if (fn_.at(o).type != fn_.at(v).type)
                        {
                            const uint32_t saved = cur_;
                            cur_ = preds[i];
                            const uint32_t r = fn_.add(Op::retype, fn_.at(v).type, cur_, {o});
                            cur_ = saved;
                            fn_.at(v).operands[i] = r;
                        }
                        else
                        {
                            fn_.at(v).operands[i] = o;
                        }
                    }
                }
                for (uint32_t v = 1; v < fn_.insts.size(); ++v)
                {
                    Inst& in = fn_.at(v);
                    if (in.op != Op::retype) continue;
                    const uint32_t o = resolve(in.operands[0]);
                    if (fn_.at(o).type == in.type)
                    {
                        forward(v, o);
                        in.op = Op::nop;
                        in.operands.clear();
                    }
                    else
                    {
                        in.op = Op::spv;
                        in.a = spv::OpBitcast;
                        in.operands[0] = o;
                    }
                }
                for (Inst& in : fn_.insts)
                {
                    for (uint32_t& o : in.operands) o = resolve(o);
                }
                for (Block& b : fn_.blocks)
                {
                    if (b.cond != 0u) b.cond = resolve(b.cond);
                }
                fn_.compact();
            }

        public:
            std::optional<Function> runImpl()
            {
                if (!checkProgram()) return std::nullopt;
                fn_.stage = opts_.stage;
                fn_.thread_blockers = thread_blockers_;
                fn_.subgroup = subgroup_;
                fn_.lds_lockstep = lds_lockstep_;
                const_true_ = fn_.constB1(true);
                const_false_ = fn_.constB1(false);
                num_vgprs_ = std::max<uint32_t>(prog_.max_vgpr + 1u, 4u);
                num_sgprs_ = std::min<uint32_t>(std::max<uint32_t>({prog_.max_sgpr + 1u, opts_.user_sgprs + 4u, 16u}), kSgprCount);
                if (prog_.max_vgpr >= kVgprCount) return std::nullopt;
                if (opts_.stage == ShaderStage::pixel) loop_insts_ = findLoopInstructions(prog_);
                quad_cf_ = opts_.stage == ShaderStage::pixel && quadControlFlowByEnvironment();

                const auto nb = static_cast<uint32_t>(prog_.blocks.size());
                fn_.blocks.resize(nb);
                std::vector<std::array<uint32_t, 2>> succ(nb);
                std::vector<bool> conditional(nb, false);
                for (uint32_t b = 0; b < nb; ++b)
                {
                    bool c = false;
                    succ[b] = successors(prog_.blocks[b], c);
                    conditional[b] = c;
                    for (const uint32_t s : succ[b])
                    {
                        if (s != kNone && s >= nb) return std::nullopt;
                    }
                }
                // Reverse post-order of the reachable blocks.
                std::vector<uint32_t> rpo;
                {
                    std::vector<uint8_t> seen(nb, 0u);
                    std::vector<std::pair<uint32_t, uint32_t>> stack{{0u, 0u}};
                    seen[0] = 1u;
                    std::vector<uint32_t> post;
                    while (!stack.empty())
                    {
                        auto& [u, i] = stack.back();
                        if (i < 2u)
                        {
                            const uint32_t s = succ[u][i++];
                            if (s != kNone && seen[s] == 0u)
                            {
                                seen[s] = 1u;
                                stack.emplace_back(s, 0u);
                            }
                            continue;
                        }
                        post.push_back(u);
                        stack.pop_back();
                    }
                    rpo.assign(post.rbegin(), post.rend());
                    for (uint32_t b = 0; b < nb; ++b) fn_.blocks[b].reachable = seen[b] != 0u;
                }
                for (const uint32_t b : rpo)
                {
                    Block& blk = fn_.blocks[b];
                    blk.succ = succ[b];
                    for (const uint32_t s : succ[b])
                    {
                        if (s != kNone) fn_.addEdge(b, s);
                    }
                }
                if (!fn_.blocks[0].preds.empty())
                {
                    if (decline_ != nullptr) decline_->reason = "entry block is a branch target";
                    return std::nullopt;
                }

                if (!findSpillSlots()) return std::nullopt;
                defs_.assign(static_cast<size_t>(nb) * loc_count_, 0u);
                sealed_.assign(nb, false);
                incomplete_.assign(nb, {});
                std::vector<bool> filled(nb, false);
                auto try_seal = [&](uint32_t b) {
                    if (sealed_[b]) return;
                    for (const uint32_t p : fn_.blocks[b].preds)
                    {
                        if (!filled[p]) return;
                    }
                    sealBlock(b);
                };
                for (const uint32_t b : rpo)
                {
                    try_seal(b);
                    cur_ = b;
                    if (b == 0u) prolog();
                    const auto& bb = prog_.blocks[b];
                    bool exits = succ[b][0] == kNone;
                    for (const auto& ins : bb.insts)
                    {
                        if (ins.op == ir::OpKind::endpgm) break;
                        if (ins.op == ir::OpKind::s_setpc_b64) return fail(ins, "s_setpc_b64"), std::nullopt;
                        if (!lowerInstruction(ins)) return std::nullopt;
                    }
                    if (conditional[b])
                    {
                        fn_.blocks[b].cond = emitBranchCond(bb.insts.back().op);
                    }
                    if (exits && opts_.stage == ShaderStage::pixel && gfx().has_done_export)
                    {
                        fn_.add(Op::kill_unless, kVoid, b, {readVariable(kLocAlive, b)});
                    }
                    filled[b] = true;
                    for (const uint32_t s : succ[b])
                    {
                        if (s != kNone) try_seal(s);
                    }
                }
                for (const uint32_t b : rpo) sealBlock(b);
                finish();
                return std::move(fn_);
            }

        private:
            const ir::Program& prog_;
            const CompileOptions& opts_;
            const ResourcePlan& plan_;
            Decline* decline_{nullptr};
            Function fn_{};
            uint32_t cur_{0};
            uint32_t num_vgprs_{4};
            uint32_t num_sgprs_{16};
            uint32_t thread_blockers_{0};
            std::vector<uint32_t> defs_{};
            std::vector<bool> sealed_{};
            std::vector<std::vector<std::pair<uint32_t, uint32_t>>> incomplete_{};
            std::vector<uint32_t> forward_{};
            std::unordered_map<uint32_t, std::vector<uint32_t>> phi_users_{};
            InstructionSet reduction_steps_{};
            InstructionSet loop_insts_{};
            bool has_writelane_{false};
            bool quad_cf_{false};
            bool subgroup_{false};      // wave32 compute with lanes as invocations
            bool lds_lockstep_{false};  // lds_sync after LDS writes
            uint32_t lane_id_{0};
            std::vector<uint32_t> reduced_vgprs_{}; // VGPRs that hold a finished wave reduction
            // SSA locations past kLocCount: one per written lane of a pure SGPR spill VGPR (findLaneSpills), keyed
            // vgpr * 64 + lane. VGPRs that are also used as such keep declining.
            uint32_t loc_count_{kLocCount};
            std::unordered_map<uint32_t, uint32_t> spill_slots_{};
            std::vector<uint8_t> pure_spill_{};

            bool findSpillSlots()
            {
                const auto spills = findLaneSpills(prog_, opts_.stage, opts_.graphics, opts_.wave32, num_vgprs_);
                if (!spills) return true;
                pure_spill_.assign(num_vgprs_, 0u);
                const uint32_t lane_mask = opts_.wave32 ? 31u : 63u;
                for (uint32_t v = 0; v < num_vgprs_; ++v)
                {
                    if (spills->non_pure[v] != 0u || (spills->write_lanes[v] | spills->read_lanes[v]) == 0ull) continue;
                    pure_spill_[v] = 1u;
                    for (uint32_t lane = 0; lane <= lane_mask; ++lane)
                    {
                        if (((spills->write_lanes[v] >> lane) & 1ull) != 0ull) spill_slots_.emplace(v * 64u + lane, loc_count_++);
                    }
                }
                return true;
            }

            // The location of the spill lane a clean v_writelane_b32 / v_readlane_b32 names: kNone when `vgpr` is
            // not a pure spill VGPR, 0 for a lane nothing writes.
            uint32_t spillSlot(const ir::ValueRef& vgpr, const ir::ValueRef* lane) const
            {
                if (vgpr.type != ir::ValueRef::Kind::vgpr || vgpr.reg >= pure_spill_.size() || pure_spill_[vgpr.reg] == 0u ||
                    lane == nullptr || lane->type != ir::ValueRef::Kind::imm_u32)
                {
                    return kNone;
                }
                const uint32_t l = lane->imm & (opts_.wave32 ? 31u : 63u);
                const auto it = spill_slots_.find(vgpr.reg * 64u + l);
                return it != spill_slots_.end() ? it->second : 0u;
            }
            bool device_coherence_{false}; // the emitter's has_device_coherence_
            bool texel_write_masked_{true};
            const ir::ValueRef* dpp_src_ref_{nullptr};
            uint32_t dpp_src_val_{0};
            uint32_t dpp_write_en_{0};
            uint32_t under_exec_{0};
            static constexpr bool thread_ = true;
        };

        std::optional<Function> Lowerer::run() { return runImpl(); }
    } // namespace

    std::optional<Function> lower(const ir::Program& prog, const LowerConfig& cfg, Decline* decline)
    {
        Lowerer l(prog, cfg, decline);
        return l.run();
    }
} // namespace ame::shader::tir
