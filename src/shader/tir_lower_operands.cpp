#include "shader/tir_lowerer.hpp"

namespace ame::shader::tir::lowering
{
    void Lowerer::pushInst(BodyTag&, uint32_t opcode, std::initializer_list<uint32_t> words)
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

    uint32_t Lowerer::emitBinop(uint32_t op, uint32_t ty, uint32_t a, uint32_t b)
    {
        return fn_.add(Op::spv, typeOf(ty), cur_, {a, b}, op);
    }
    uint32_t Lowerer::emitSelect(uint32_t ty, uint32_t c, uint32_t t, uint32_t f)
    {
        return fn_.add(Op::spv, typeOf(ty), cur_, {c, t, f}, spv::OpSelect);
    }
    uint32_t Lowerer::emitGlsl2(uint32_t op, uint32_t ty, uint32_t a, uint32_t b)
    {
        return fn_.add(Op::glsl, typeOf(ty), cur_, {a, b}, op);
    }
    uint32_t Lowerer::emitGlsl3(uint32_t op, uint32_t ty, uint32_t a, uint32_t b, uint32_t c)
    {
        return fn_.add(Op::glsl, typeOf(ty), cur_, {a, b, c}, op);
    }
    uint32_t Lowerer::extract(uint32_t ty, uint32_t composite, uint32_t index)
    {
        const uint32_t id = fn_.add(Op::spv, typeOf(ty), cur_, {composite}, spv::OpCompositeExtract);
        fn_.at(id).lits = {index};
        return id;
    }
    uint32_t Lowerer::makeVector(uint32_t scalar_ty, const std::vector<uint32_t>& comps)
    {
        if (comps.size() == 1u) return comps[0];
        const Type t = vec(typeOf(scalar_ty), static_cast<uint8_t>(comps.size()));
        return fn_.add(Op::spv, t, cur_, comps, spv::OpCompositeConstruct);
    }
    uint32_t Lowerer::constIvec(const std::vector<int32_t>& v)
    {
        if (v.size() == 1u) return constI32(v[0]);
        std::vector<uint32_t> comps;
        for (const int32_t c : v) comps.push_back(constI32(c));
        return fn_.add(Op::composite, vec(kI32, static_cast<uint8_t>(v.size())), kNone, comps);
    }

    bool Lowerer::failMsg(std::string* error, const std::string& msg)
    {
        if (error != nullptr) *error = msg;
        return false;
    }
    bool Lowerer::fail(const ir::Instruction& ins, std::string reason)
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
    uint32_t Lowerer::emitWaveLaneId()
    {
        if (!subgroup_) return constU32(0u);
        if (lane_id_ == 0u) lane_id_ = fn_.add(Op::lane_id, kU32, 0u);
        return lane_id_;
    }
    uint32_t Lowerer::emitAny(uint32_t b)
    {
        if (!subgroup_ || fn_.isConstant(b)) return b;
        return fn_.add(Op::any, kB1, cur_, {b});
    }
    // This lane's bit of a mask held as (lo, hi) dwords.
    uint32_t Lowerer::maskBitFromWords(uint32_t lo, uint32_t hi)
    {
        if (subgroup_ && wave64_)
        {
            const uint32_t lane = emitWaveLaneId();
            const uint32_t bit = laneAnd(lane, 31u);
            return emitSelect(ty_bool_, emitBinop(spv::OpUGreaterThanEqual, ty_bool_, lane, constU32(32u)),
                              fn_.add(Op::mask_bit, kB1, cur_, {hi, bit}, 1u),
                              fn_.add(Op::mask_bit, kB1, cur_, {lo, bit}, 0u));
        }
        if (subgroup_) return fn_.add(Op::mask_bit, kB1, cur_, {lo, emitWaveLaneId()});
        return emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty_u32_, lo, constU32(1u)),
                         constU32(0u));
    }
    uint32_t Lowerer::emitBallotWord(uint32_t b, uint32_t word)
    {
        if (subgroup_)
        {
            if (word > (wave64_ ? 1u : 0u)) return constU32(0u);
            if (const auto k = fn_.constBits(b); k && *k == 0u) return constU32(0u);
            return fn_.add(Op::ballot, kU32, cur_, {b}, word);
        }
        return word == 0u ? emitSelect(ty_u32_, b, constU32(1u), constU32(0u)) : constU32(0u);
    }
    // Bit `lane` (below 32) of a mask word.
    uint32_t Lowerer::laneBit(uint32_t mask, uint32_t lane)
    {
        const uint32_t bit = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                       emitBinop(spv::OpShiftRightLogical, ty_u32_, mask, laneAnd(lane, 31u)),
                                       constU32(1u));
        return emitBinop(spv::OpINotEqual, ty_bool_, bit, constU32(0u));
    }
    // Whether b is set in wave lane `lane`, which is in this lane's 32-lane half (gfx10 lane operations never
    // cross halves): a split wave64 finds that in its own subgroup's ballot, with no exchange.
    uint32_t Lowerer::ballotBit(uint32_t b, uint32_t lane)
    {
        if (!wave64_) return laneBit(emitBallotWord(b, 0u), lane);
        const uint32_t in_hi = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, emitWaveLaneId(), constU32(32u));
        return laneBit(emitSelect(ty_u32_, in_hi, emitBallotWord(b, 1u), emitBallotWord(b, 0u)), lane);
    }
    // u32 x of wave lane `lane` (the same in every invocation), which must be running. A bitwise-or
    // reduction of the one lane's value rather than a shuffle: the RTX driver crashed compiling one such
    // shuffle in ScreenProbes_ActivateRays (and the same as OpGroupNonUniformBroadcast).
    uint32_t Lowerer::emitLaneValue(uint32_t x, uint32_t lane)
    {
        const uint32_t mine = emitBinop(spv::OpIEqual, ty_bool_, emitWaveLaneId(), lane);
        return fn_.add(Op::reduce, kU32, cur_, {emitSelect(ty_u32_, mine, x, constU32(0u))},
                       spv::OpGroupNonUniformBitwiseOr);
    }

    // v_readfirstlane: x of the lowest lane with EXEC set (lane 0 when there is none).
    uint32_t Lowerer::emitReadFirstLane(uint32_t x, size_t source_offset)
    {
        const uint32_t ex = execValue();
        if (ex == const_true_) return fn_.add(Op::first_lane, fn_.at(x).type, cur_, {x});
        const uint32_t mask = emitBallotWord(ex, 0u);
        const uint32_t lsb = emitGlsl1(GLSLstd450FindILsb, ty_u32_, mask);
        const uint32_t none = emitBinop(spv::OpIEqual, ty_bool_, mask, constU32(0u));
        uint32_t none_lane = constU32(0u);
        if (wave64_)
        {
            const uint32_t hi = emitBallotWord(ex, 1u);
            none_lane = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, hi, constU32(0u)), constU32(0u),
                                   emitBinop(spv::OpIAdd, ty_u32_, emitGlsl1(GLSLstd450FindILsb, ty_u32_, hi),
                                             constU32(32u)));
        }
        const uint32_t r = emitLaneValue(x, emitSelect(ty_u32_, none, none_lane, lsb));
        // Where the hardware never runs it with EXEC=0, the lane it reads holds EXEC (and a wave the split runs
        // there with EXEC=0 is inside an EXEC-skip it dropped, where nothing that wave reads matters).
        if (wave64_hints_ != nullptr)
        {
            const bool nonzero = std::binary_search(exec_nonzero_reads_.begin(), exec_nonzero_reads_.end(), source_offset);
            wave64_hints_->first_lanes.push_back({r, nonzero});
        }
        return r;
    }

    uint32_t Lowerer::readU32(const ir::ValueRef& ref)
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
        case ir::ValueRef::Kind::vcc_hi: return emitBallotWord(emitLoad(ty_bool_, vcc_var_), 1u);
        case ir::ValueRef::Kind::exec_hi: return emitBallotWord(emitLoad(ty_bool_, exec_var_), 1u);
        case ir::ValueRef::Kind::scc:
            return emitSelect(ty_u32_, emitLoad(ty_bool_, scc_var_), constU32(1u), constU32(0u));
        case ir::ValueRef::Kind::vccz:
        case ir::ValueRef::Kind::execz:
        {
            // Whether the whole mask is zero, not this lane's bit.
            const uint32_t mask = emitLoad(ty_bool_, ref.type == ir::ValueRef::Kind::vccz ? vcc_var_ : exec_var_);
            const uint32_t any = emitBinop(spv::OpBitwiseOr, ty_u32_, emitBallotWord(mask, 0u), emitBallotWord(mask, 1u));
            return emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, any, constU32(0u)), constU32(1u), constU32(0u));
        }
        case ir::ValueRef::Kind::m0: return emitLoad(ty_u32_, m0_var_);
        case ir::ValueRef::Kind::null_reg:
        case ir::ValueRef::Kind::none: return constU32(0u);
        }
        return constU32(0u);
    }

    // A source as `ty` (f32 sources keep their float values, no u32 round trip).
    uint32_t Lowerer::readTyped(const ir::ValueRef& ref, uint32_t ty)
    {
        if (&ref != dpp_src_ref_)
        {
            if (ref.type == ir::ValueRef::Kind::vgpr) return emitLoad(ty, v_regs_[ref.reg]);
            if (ref.type == ir::ValueRef::Kind::sgpr && ref.reg < kSgprCount) return emitLoad(ty, s_regs_[ref.reg]);
            if (ref.type == ir::ValueRef::Kind::imm_u32) return fn_.constant(typeOf(ty), ref.imm);
        }
        return emitUnop(spv::OpBitcast, ty, readU32(ref));
    }

    uint32_t Lowerer::readU32Hi(const ir::ValueRef& ref)
    {
        switch (ref.type)
        {
        case ir::ValueRef::Kind::sgpr:
            return (ref.reg + 1u < num_sgprs_) ? emitLoad(ty_u32_, s_regs_[ref.reg + 1u]) : constU32(0u);
        case ir::ValueRef::Kind::vcc_lo: return emitBallotWord(emitLoad(ty_bool_, vcc_var_), 1u);
        case ir::ValueRef::Kind::exec_lo: return emitBallotWord(emitLoad(ty_bool_, exec_var_), 1u);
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

    uint32_t Lowerer::readMask(const ir::ValueRef& ref)
    {
        switch (ref.type)
        {
        case ir::ValueRef::Kind::exec_lo: return emitLoad(ty_bool_, exec_var_);
        case ir::ValueRef::Kind::vcc_lo: return emitLoad(ty_bool_, vcc_var_);
        case ir::ValueRef::Kind::sgpr: return maskBitFromWords(readU32(ref), wave64_ ? readU32Hi(ref) : 0u);
        case ir::ValueRef::Kind::scc: return emitLoad(ty_bool_, scc_var_);
        case ir::ValueRef::Kind::vccz: return emitUnop(spv::OpLogicalNot, ty_bool_, emitLoad(ty_bool_, vcc_var_));
        case ir::ValueRef::Kind::execz: return emitUnop(spv::OpLogicalNot, ty_bool_, emitLoad(ty_bool_, exec_var_));
        case ir::ValueRef::Kind::imm_u32:
            if (ref.imm == 0u || ref.imm == 0xFFFFFFFFu) return ref.imm != 0u ? const_true_ : const_false_;
            if (subgroup_) return maskBitFromWords(constU32(ref.imm), readU32Hi(ref));
            return (ref.imm & 1u) != 0u ? const_true_ : const_false_;
        default: return const_false_;
        }
    }

    void Lowerer::writeMaskDst(const ir::ValueRef& dst, uint32_t bval)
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
            if (!opts_.wave32 && dst.reg + 1u < num_sgprs_) emitStore(s_regs_[dst.reg + 1u], emitBallotWord(bval, 1u));
        }
    }

    void Lowerer::writeMaskWords(const ir::ValueRef& dst, uint32_t lo, uint32_t hi)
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

    void Lowerer::writeSgprU32(const ir::ValueRef& dst, uint32_t val, uint32_t mask_override)
    {
        if (dst.type == ir::ValueRef::Kind::sgpr)
        {
            if (dst.reg < num_sgprs_) emitStore(s_regs_[dst.reg], val);
        }
        else if (dst.type == ir::ValueRef::Kind::exec_lo || dst.type == ir::ValueRef::Kind::vcc_lo)
        {
            const uint32_t var = (dst.type == ir::ValueRef::Kind::exec_lo) ? exec_var_ : vcc_var_;
            if (mask_override != 0u)
            {
                emitStore(var, mask_override);
                return;
            }
            // A 32-bit write replaces the lanes of the low half only.
            emitStore(var, maskBitFromWords(val, wave64_ ? emitBallotWord(emitLoad(ty_bool_, var), 1u) : 0u));
        }
        else if ((dst.type == ir::ValueRef::Kind::exec_hi || dst.type == ir::ValueRef::Kind::vcc_hi) && wave64_)
        {
            const uint32_t var = (dst.type == ir::ValueRef::Kind::exec_hi) ? exec_var_ : vcc_var_;
            emitStore(var, maskBitFromWords(emitBallotWord(emitLoad(ty_bool_, var), 0u), val));
        }
        else if (dst.type == ir::ValueRef::Kind::m0)
        {
            emitStore(m0_var_, val);
        }
        // Otherwise exec_hi / vcc_hi: lanes 32-63, none of which is this one.
    }

    // A VALU result: where EXEC (or the DPP write enable) is clear the register keeps its value.
    void Lowerer::writeVgprU32(uint16_t idx, uint32_t new_val)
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
        const uint32_t sel = emitSelect(typeCode(t), active, new_val, asType(old_raw, t));
        if (dpp_write_en_ == 0u) fn_.at(sel).d = kExecSelect;
        emitStore(v_regs_[idx], sel);
    }

    uint32_t Lowerer::applySdwaSrc(uint32_t val, uint8_t sel, bool sext)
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

    uint32_t Lowerer::applySdwaDst(uint16_t dst_reg, uint32_t val, uint8_t dst_sel, uint8_t dst_unused)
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

    uint32_t Lowerer::readSrcU32(const ir::Instruction& ins, uint8_t idx)
    {
        uint32_t u = readU32(ins.src[idx]);
        if (ins.has_sdwa && idx < 2u)
        {
            u = applySdwaSrc(u, ins.sdwa_src_sel[idx], ins.sdwa_src_sext[idx]);
        }
        return u;
    }

    uint32_t Lowerer::readSrcF32(const ir::Instruction& ins, uint8_t idx)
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

    void Lowerer::writeVgprU32Inst(const ir::Instruction& ins, uint32_t new_u32)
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

    uint32_t Lowerer::applyFloatOutMods(uint32_t fval, uint8_t omod, bool clamp)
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
            fval = clampUnitResult(fval, ty_f32_);
        }
        return fval;
    }

    void Lowerer::writeVgprF32(const ir::Instruction& ins, uint32_t fval)
    {
        if (ins.dst.type != ir::ValueRef::Kind::vgpr)
        {
            return;
        }
        fval = applyFloatOutMods(fval, ins.omod, ins.clamp);
        writeVgprU32Inst(ins, bitcastF32ToU32(fval));
    }

    uint32_t Lowerer::emitMulLegacyF32(uint32_t a, uint32_t b)
    {
        // One instruction until the backend: (a == 0 || b == 0) ? +0 : a * b.
        return fn_.add(Op::mul_legacy, kF32, cur_, {a, b});
    }

    uint32_t Lowerer::emitRdnaF32(RdnaF32 op, std::initializer_list<uint32_t> args)
    {
        // min / max are NMin / NMax (MODE.IEEE clear): plain GLSL for the passes.
        if (op == RdnaF32::min || op == RdnaF32::max)
        {
            return emitGlsl2(op == RdnaF32::max ? GLSLstd450NMax : GLSLstd450NMin, ty_f32_, *args.begin(), *(args.begin() + 1));
        }
        const bool to_int = op == RdnaF32::cvt_flr_i32 || op == RdnaF32::cvt_rpi_i32;
        return fn_.add(Op::rdna_f32, to_int ? kU32 : kF32, cur_, args, static_cast<uint32_t>(op));
    }

    // packHalf2x16 rounds toward zero on RADV (v_cvt_pkrtz_f16_f32), which suits v_cvt_pkrtz; f16 ALU
    // results use emitPackF16Rne.
    uint32_t Lowerer::emitPackHalf2x16(uint32_t lo_f32, uint32_t hi_f32)
    {
        const uint32_t vec = allocId();
        pushInst(body_, spv::OpCompositeConstruct, {ty_vec2_f32_, vec, lo_f32, hi_f32});
        return emitGlsl1(GLSLstd450PackHalf2x16, ty_u32_, vec);
    }

    // Two f32 values rounded to nearest even f16 (OpFConvert), packed low / high: the rounding of every
    // GFX10.3 f16 ALU result and of v_cvt_f16_f32.
    uint32_t Lowerer::emitPackF16Rne(uint32_t lo_f32, uint32_t hi_f32)
    {
        const uint32_t t = tyF16();
        const uint32_t vec = allocId();
        pushInst(body_, spv::OpCompositeConstruct,
                  {ty_v2f16_, vec, emitUnop(spv::OpFConvert, t, lo_f32), emitUnop(spv::OpFConvert, t, hi_f32)});
        return emitUnop(spv::OpBitcast, ty_u32_, vec);
    }

    // fma of three f16 values held as f32 (exactly), rounded once in native f16; the result is returned as
    // f32 again (exact) for writeVop3pF16.
    uint32_t Lowerer::emitFmaF16OfF32(uint32_t a, uint32_t b, uint32_t c)
    {
        const uint32_t t = tyF16();
        const uint32_t r = emitFusedFma(t, emitUnop(spv::OpFConvert, t, a),
                                      emitUnop(spv::OpFConvert, t, b), emitUnop(spv::OpFConvert, t, c));
        return emitUnop(spv::OpFConvert, ty_f32_, r);
    }

    // CLAMP is a non-IEEE output modifier (DX10_CLAMP): [0, 1], with NaN and -0 becoming +0 (verified on the
    // Radeon for f32 and f16). FClamp leaves NaN undefined.
    uint32_t Lowerer::clampUnitResult(uint32_t f, uint32_t ty)
    {
        const uint32_t zero = (ty == ty_f32_) ? constF32(0.0f) : constF16(0u);
        const uint32_t one = (ty == ty_f32_) ? constF32(1.0f) : constF16(0x3C00u);
        const uint32_t positive = emitBinop(spv::OpFOrdGreaterThan, ty_bool_, f, zero);
        return emitSelect(ty, positive, emitGlsl2(GLSLstd450FMin, ty, f, one), zero);
    }

    std::pair<uint32_t, uint32_t> Lowerer::emitUnpackHalf2x16(uint32_t packed_u32)
    {
        const uint32_t vec = emitGlsl1(GLSLstd450UnpackHalf2x16, ty_vec2_f32_, packed_u32);
        const uint32_t lo = allocId();
        const uint32_t hi = allocId();
        pushInst(body_, spv::OpCompositeExtract, {ty_f32_, lo, vec, 0u});
        pushInst(body_, spv::OpCompositeExtract, {ty_f32_, hi, vec, 1u});
        return {lo, hi};
    }

    uint32_t Lowerer::readF16AsF32(const ir::Instruction& ins, uint8_t idx)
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

    void Lowerer::writeVgprF16(const ir::Instruction& ins, uint32_t fval)
    {
        if (ins.dst.type != ir::ValueRef::Kind::vgpr)
        {
            return;
        }
        // OMOD is ignored while f16 output denormals are enabled (ISA 6.2.1; the MODE the title runs with,
        // verified on the Radeon).
        if (ins.clamp)
        {
            fval = clampUnitResult(fval, ty_f32_);
        }
        writeVgprHalf(ins, emitPackF16Rne(fval, constF32(0.0f)));
    }

    // A 16-bit VALU result replaces one half of the destination VGPR (op_sel[3] selects the high half) and
    // preserves the other, on GFX10.3 for VOP1/VOP2/VOP3 alike (rdna2_oracle verified); SDWA forms follow
    // dst_sel instead. `bits` must have its upper 16 bits clear.
    void Lowerer::writeVgprHalf(const ir::Instruction& ins, uint32_t bits)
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
    uint16_t Lowerer::inlineF32ToF16(uint32_t f32) noexcept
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
    uint32_t Lowerer::readSrcB16(const ir::Instruction& ins, uint8_t idx)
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
    uint32_t Lowerer::readSrcI16(const ir::Instruction& ins, uint8_t idx, bool is_signed)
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

    uint32_t Lowerer::readSrcF16(const ir::Instruction& ins, uint8_t idx)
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
    uint32_t Lowerer::f16ToBits(uint32_t h)
    {
        const uint32_t pair = allocId();
        pushInst(body_, spv::OpCompositeConstruct, {ty_v2f16_, pair, h, constF16(0u)});
        return emitUnop(spv::OpBitcast, ty_u32_, pair);
    }

    void Lowerer::writeVgprF16Native(const ir::Instruction& ins, uint32_t h)
    {
        if (ins.dst.type != ir::ValueRef::Kind::vgpr)
        {
            return;
        }
        // OMOD is ignored for f16 results (see writeVgprF16).
        if (ins.clamp)
        {
            h = clampUnitResult(h, ty_f16_);
        }
        writeVgprHalf(ins, f16ToBits(h));
    }

    std::pair<uint32_t, uint32_t> Lowerer::readVop3pF16(const ir::Instruction& ins, uint8_t idx)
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

    void Lowerer::writeVop3pF16(const ir::Instruction& ins, uint32_t lo_f32, uint32_t hi_f32)
    {
        if (ins.dst.type != ir::ValueRef::Kind::vgpr)
        {
            return;
        }
        if (ins.clamp)
        {
            lo_f32 = clampUnitResult(lo_f32, ty_f32_);
            hi_f32 = clampUnitResult(hi_f32, ty_f32_);
        }
        writeVgprU32(ins.dst.reg, emitPackF16Rne(lo_f32, hi_f32));
    }

    // Integer dot products: D = S2 (or D for v_dot4c) + sum of the lane products of S0 and S1, exact for 4 x i8,
    // 4 x u8 and 8 x 4-bit lanes. CLAMP saturates the final accumulation to the 32-bit range instead of
    // wrapping (verified on the RDNA2 oracle).
    uint32_t Lowerer::readDotSrc(const ir::Instruction& ins, uint8_t idx)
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

    uint32_t Lowerer::emitUaddSat(uint32_t a, uint32_t b)
    {
        const uint32_t r = emitBinop(spv::OpIAdd, ty_u32_, a, b);
        return emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, r, a), constU32(0xFFFFFFFFu), r);
    }

    uint32_t Lowerer::emitSaddSat(uint32_t a, uint32_t b)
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

    std::pair<uint32_t, uint32_t> Lowerer::readVop3pI16(const ir::Instruction& ins, uint8_t idx, bool is_signed)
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

    uint32_t Lowerer::packU16x2(uint32_t lo, uint32_t hi)
    {
        const uint32_t m16 = constU32(0xFFFFu);
        const uint32_t lo16 = emitBinop(spv::OpBitwiseAnd, ty_u32_, lo, m16);
        const uint32_t hi16 = emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                         emitBinop(spv::OpBitwiseAnd, ty_u32_, hi, m16),
                                         constU32(16u));
        return emitBinop(spv::OpBitwiseOr, ty_u32_, lo16, hi16);
    }

    uint32_t Lowerer::emitCmpFloat(ir::CmpPred pred, uint32_t a, uint32_t b)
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
    uint64_t Lowerer::immU64(const ir::ValueRef& ref, bool is_signed) noexcept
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

    std::pair<uint32_t, uint32_t> Lowerer::readSrcU64(const ir::ValueRef& ref, bool is_signed)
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

    uint32_t Lowerer::emitCmpInt64(ir::CmpPred pred, bool is_signed, std::pair<uint32_t, uint32_t> a,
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


    uint32_t Lowerer::emitCmpInt(ir::CmpPred pred, bool is_signed, uint32_t a, uint32_t b)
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

    uint32_t Lowerer::emitBfe(uint32_t src, uint32_t offset_raw, uint32_t width_raw, uint32_t width_mask, bool is_signed)
    {
        const uint32_t c0 = constU32(0u);
        const uint32_t c31 = constU32(31u);
        const uint32_t c32 = constU32(32u);
        const uint32_t offset = emitBinop(spv::OpBitwiseAnd, ty_u32_, offset_raw, c31);
        const uint32_t width = emitBinop(spv::OpBitwiseAnd, ty_u32_, width_raw, constU32(width_mask));
        const uint32_t w_zero = emitBinop(spv::OpIEqual, ty_bool_, width, c0);
        const bool wide = width_mask >= 32u;
        const uint32_t w_ge32 = wide ? emitBinop(spv::OpUGreaterThanEqual, ty_bool_, width, c32) : 0u;
        const uint32_t w_safe = wide ? emitSelect(ty_u32_, w_ge32, c31, width) : width;

        if (!is_signed)
        {
            const uint32_t shifted = emitBinop(spv::OpShiftRightLogical, ty_u32_, src, offset);
            const uint32_t mask =
                emitBinop(spv::OpISub, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), w_safe),
                           constU32(1u));
            const uint32_t masked = emitBinop(spv::OpBitwiseAnd, ty_u32_, shifted, mask);
            const uint32_t full_or_part = wide ? emitSelect(ty_u32_, w_ge32, shifted, masked) : masked;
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
            // A field reaching past bit 31 is sign-extended from bit 31 of the source.
            const uint32_t full = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, src, offset);
            const uint32_t reach = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, emitBinop(spv::OpIAdd, ty_u32_, offset, width), c32);
            const uint32_t full_or_part = emitSelect(ty_u32_, reach, full, sext);
            return emitSelect(ty_u32_, w_zero, c0, full_or_part);
        }
    }

    uint32_t Lowerer::emitBoolCombine(ir::OpKind op, uint32_t a, uint32_t b)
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

    uint32_t Lowerer::emitU32BitwiseCombine(ir::OpKind op, uint32_t a, uint32_t b)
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
} // namespace ame::shader::tir::lowering
