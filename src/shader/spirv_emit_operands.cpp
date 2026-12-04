#include "shader/spirv_emitter.hpp"

namespace ame::shader::emit
{
    uint32_t SpirvEmitter::readU32(const ir::ValueRef& ref)
    {
        if (&ref == dpp_src_ref_)
        {
            return dpp_src_val_;
        }
        switch (ref.type)
        {
        case ir::ValueRef::Kind::vgpr:
            return emitLoad(ty_u32_, v_regs_[ref.reg]);
        case ir::ValueRef::Kind::sgpr:
            return emitLoad(ty_u32_, s_regs_[ref.reg]);
        case ir::ValueRef::Kind::imm_u32:
            return constU32(ref.imm);
        case ir::ValueRef::Kind::vcc_lo:
            return waveMaskWord(true, 0u);
        case ir::ValueRef::Kind::exec_lo:
            return waveMaskWord(false, 0u);
        case ir::ValueRef::Kind::vcc_hi:
            return opts_.wave32 ? constU32(0u) : waveMaskWord(true, 1u);
        case ir::ValueRef::Kind::exec_hi:
            return opts_.wave32 ? constU32(0u) : waveMaskWord(false, 1u);
        case ir::ValueRef::Kind::scc:
            return emitSelect(ty_u32_, emitLoad(ty_bool_, scc_var_), constU32(1u), constU32(0u));
        case ir::ValueRef::Kind::vccz:
            return emitSelect(ty_u32_, waveAnyMask(true), constU32(0u), constU32(1u));
        case ir::ValueRef::Kind::execz:
            return emitSelect(ty_u32_, waveAnyMask(false), constU32(0u), constU32(1u));
        case ir::ValueRef::Kind::m0:
            return emitLoad(ty_u32_, m0_var_);
        case ir::ValueRef::Kind::null_reg:
        case ir::ValueRef::Kind::none:
            return constU32(0u);
        }
        return constU32(0u);
    }

    // High dword of a 64-bit scalar operand (wave64 masks, s_*_b64 ALU).
    uint32_t SpirvEmitter::readU32Hi(const ir::ValueRef& ref)
    {
        switch (ref.type)
        {
        case ir::ValueRef::Kind::sgpr:
            return (ref.reg + 1u < num_sgprs_) ? emitLoad(ty_u32_, s_regs_[ref.reg + 1u]) : constU32(0u);
        case ir::ValueRef::Kind::vcc_lo:
            return opts_.wave32 ? constU32(0u) : waveMaskWord(true, 1u);
        case ir::ValueRef::Kind::exec_lo:
            return opts_.wave32 ? constU32(0u) : waveMaskWord(false, 1u);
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

    void SpirvEmitter::writeSgprU32(const ir::ValueRef& dst, uint32_t val, uint32_t mask_override)
    {
        if (dst.type == ir::ValueRef::Kind::sgpr)
        {
            emitStore(s_regs_[dst.reg], val);
            if (mask_override != 0)
            {
                if (s_mask_[dst.reg] != 0u)
                {
                    emitStore(s_mask_[dst.reg], mask_override);
                }
            }
            else
            {
                refreshSgprMask(dst.reg);
            }
        }
        else if (dst.type == ir::ValueRef::Kind::exec_lo || dst.type == ir::ValueRef::Kind::vcc_lo)
        {
            const uint32_t var = (dst.type == ir::ValueRef::Kind::exec_lo) ? exec_var_ : vcc_var_;
            if (mask_override != 0)
            {
                emitStore(var, mask_override);
            }
            else if (dual_)
            {
                // A 32-bit write only replaces the low-half lanes, which are bank 0.
                if (bank_ == 0u)
                {
                    emitStore(var, maskBitFromWords(val, val));
                }
            }
            else
            {
                // A 32-bit write only replaces the low-half lanes.
                const uint32_t hi =
                    opts_.wave32 ? constU32(0u) : emitBallotWord(emitLoad(ty_bool_, var), 1u);
                emitStore(var, maskBitFromWords(val, hi));
            }
        }
        else if ((dst.type == ir::ValueRef::Kind::exec_hi || dst.type == ir::ValueRef::Kind::vcc_hi) &&
                 !opts_.wave32)
        {
            const uint32_t var = (dst.type == ir::ValueRef::Kind::exec_hi) ? exec_var_ : vcc_var_;
            if (dual_)
            {
                if (bank_ == 1u)
                {
                    emitStore(var, maskBitFromWords(val, val));
                }
                return;
            }
            const uint32_t lo = emitBallotWord(emitLoad(ty_bool_, var), 0u);
            emitStore(var, maskBitFromWords(lo, val));
        }
        else if (dst.type == ir::ValueRef::Kind::m0)
        {
            emitStore(m0_var_, val);
        }
    }

    bool SpirvEmitter::allowsDeferredVgprWrite(const ir::Instruction& ins) const noexcept
    {
        using Op = ir::OpKind;
        if (ins.has_dpp16 || ins.has_dpp8) return false;
        if (ins.dst.isExec() || ins.sdst.isExec()) return false;
        switch (ins.op)
        {
        case Op::nop:
        case Op::wait_vscnt:
        case Op::s_mov:
        case Op::s_mov_b64:
        case Op::s_cmov:
        case Op::s_cselect:
        case Op::s_not:
        case Op::s_abs_i32:
        case Op::s_brev:
        case Op::s_wqm:
        case Op::s_bcnt1_i32_b64:
        case Op::s_ff1_i32_b64:
        case Op::s_lshl_b64:
        case Op::s_lshr_b64:
        case Op::s_bfm_b64:
        case Op::s_getpc_b64:
        case Op::v_mbcnt_lo_u32_b32:
        case Op::v_mbcnt_hi_u32_b32:
        case Op::v_fma_mix_f32:
        case Op::v_fma_mixlo_f16:
        case Op::v_fma_mixhi_f16:
            return true;
        case Op::v_cmp:
        case Op::v_cmp_class:
            return !ins.updates_exec;
        default:
            break;
        }
        if (ins.op >= Op::s_add_u32 && ins.op <= Op::s_xnor) return true;
        if (ins.op >= Op::s_lshl && ins.op <= Op::s_bitset1_b32) return true;
        if (ins.op >= Op::v_mov && ins.op <= Op::v_dot4c_i32_i8) return true;
        if (ins.op >= Op::v_add_u32 && ins.op <= Op::v_trig_preop_f64) return true;
        if (ins.op >= Op::v_cubeid_f32 && ins.op <= Op::v_ashrrev_i64) return true;
        return false;
    }

    void SpirvEmitter::flushPendingVgprs()
    {
        if (pending_vgpr_list_.empty()) return;
        const uint32_t active = emitLoad(ty_bool_, exec_var_);
        for (const uint16_t idx : pending_vgpr_list_)
        {
            const uint32_t cur = emitLoad(ty_u32_, v_regs_[idx]);
            emitStore(v_regs_[idx], emitSelect(ty_u32_, active, cur, pending_vgpr_orig_[idx]));
            pending_vgpr_orig_[idx] = 0u;
        }
        pending_vgpr_list_.clear();
    }

    void SpirvEmitter::flushAllPendingVgprs()
    {
        flushPendingVgprs();
        if (dual_)
        {
            const uint32_t cur_bank = bank_;
            selectBank(cur_bank ^ 1u);
            flushPendingVgprs();
            selectBank(cur_bank);
        }
    }

    void SpirvEmitter::writeVgprU32(uint16_t idx, uint32_t new_u32)
    {
        if (exec_known_ && dpp_write_en_ == 0u)
        {
            emitStore(v_regs_[idx], new_u32);
            return;
        }
        if (dpp_write_en_ == 0u && defer_vgpr_writes_)
        {
            if (pending_vgpr_orig_[idx] == 0u)
            {
                pending_vgpr_orig_[idx] = emitLoad(ty_u32_, v_regs_[idx]);
                pending_vgpr_list_.push_back(idx);
            }
            emitStore(v_regs_[idx], new_u32);
            return;
        }
        const uint32_t old_val = emitLoad(ty_u32_, v_regs_[idx]);
        const uint32_t active = (dpp_write_en_ != 0u) ? dpp_write_en_ : emitLoad(ty_bool_, exec_var_);
        const uint32_t sel = emitSelect(ty_u32_, active, new_u32, old_val);
        emitStore(v_regs_[idx], sel);
    }

    uint32_t SpirvEmitter::applySdwaSrc(uint32_t val, uint8_t sel, bool sext)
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

    uint32_t SpirvEmitter::applySdwaDst(uint16_t dst_reg, uint32_t val, uint8_t dst_sel, uint8_t dst_unused)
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

    uint32_t SpirvEmitter::readSrcU32(const ir::Instruction& ins, uint8_t idx)
    {
        uint32_t u = readU32(ins.src[idx]);
        if (ins.has_sdwa && idx < 2u)
        {
            u = applySdwaSrc(u, ins.sdwa_src_sel[idx], ins.sdwa_src_sext[idx]);
        }
        return u;
    }

    uint32_t SpirvEmitter::readSrcF32(const ir::Instruction& ins, uint8_t idx)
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

    void SpirvEmitter::writeVgprU32Inst(const ir::Instruction& ins, uint32_t new_u32)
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

    uint32_t SpirvEmitter::applyFloatOutMods(uint32_t fval, uint8_t omod, bool clamp)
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

    void SpirvEmitter::writeVgprF32(const ir::Instruction& ins, uint32_t fval)
    {
        if (ins.dst.type != ir::ValueRef::Kind::vgpr)
        {
            return;
        }
        fval = applyFloatOutMods(fval, ins.omod, ins.clamp);
        writeVgprU32Inst(ins, bitcastF32ToU32(fval));
    }

    uint32_t SpirvEmitter::readF16AsF32(const ir::Instruction& ins, uint8_t idx)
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

    void SpirvEmitter::writeVgprF16(const ir::Instruction& ins, uint32_t fval)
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
    void SpirvEmitter::writeVgprHalf(const ir::Instruction& ins, uint32_t bits)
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
    uint32_t SpirvEmitter::tyF16()
    {
        if (ty_f16_ == 0u)
        {
            requireCap(spv::CapabilityFloat16);
            ty_f16_ = allocId();
            ty_v2f16_ = allocId();
            pushInst(types_consts_, spv::OpTypeFloat, {ty_f16_, 16u});
            pushInst(types_consts_, spv::OpTypeVector, {ty_v2f16_, ty_f16_, 2u});
        }
        return ty_f16_;
    }

    uint32_t SpirvEmitter::constF16(uint16_t bits)
    {
        if (const auto it = f16_consts_.find(bits); it != f16_consts_.end())
        {
            return it->second;
        }
        const uint32_t ty = tyF16();
        const uint32_t id = allocId();
        pushInst(types_consts_, spv::OpConstant, {ty, id, bits});
        f16_consts_.emplace(bits, id);
        return id;
    }

    // Inline float constants arrive as f32 bits; a 16-bit operand sees the f16 constant of the same value
    // (1/(2*pi) rounds to 0x3118).
    uint16_t SpirvEmitter::inlineF32ToF16(uint32_t f32) noexcept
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
    uint32_t SpirvEmitter::readSrcB16(const ir::Instruction& ins, uint8_t idx)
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
    uint32_t SpirvEmitter::readSrcI16(const ir::Instruction& ins, uint8_t idx, bool is_signed)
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

    uint32_t SpirvEmitter::readSrcF16(const ir::Instruction& ins, uint8_t idx)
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
    uint32_t SpirvEmitter::f16ToBits(uint32_t h)
    {
        const uint32_t pair = allocId();
        pushInst(body_, spv::OpCompositeConstruct, {ty_v2f16_, pair, h, constF16(0u)});
        return emitUnop(spv::OpBitcast, ty_u32_, pair);
    }

    void SpirvEmitter::writeVgprF16Native(const ir::Instruction& ins, uint32_t h)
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

    std::pair<uint32_t, uint32_t> SpirvEmitter::readVop3pF16(const ir::Instruction& ins, uint8_t idx)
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

    void SpirvEmitter::writeVop3pF16(const ir::Instruction& ins, uint32_t lo_f32, uint32_t hi_f32)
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

    // A packed dot-product source: op_sel / op_sel_hi pick which 16-bit half of the operand feeds the low and
    // the high half of the lanes, as for the other VOP3P sources.
    uint32_t SpirvEmitter::readDotSrc(const ir::Instruction& ins, uint8_t idx)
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

    std::pair<uint32_t, uint32_t> SpirvEmitter::readVop3pI16(const ir::Instruction& ins, uint8_t idx, bool is_signed)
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

    uint32_t SpirvEmitter::packU16x2(uint32_t lo, uint32_t hi)
    {
        const uint32_t m16 = constU32(0xFFFFu);
        const uint32_t lo16 = emitBinop(spv::OpBitwiseAnd, ty_u32_, lo, m16);
        const uint32_t hi16 = emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                         emitBinop(spv::OpBitwiseAnd, ty_u32_, hi, m16),
                                         constU32(16u));
        return emitBinop(spv::OpBitwiseOr, ty_u32_, lo16, hi16);
    }

    // 64-bit integer operand as (lo, hi). Constants expand per ISA 6.2.1: inline integers and i64 literals
    // sign-extend, u64 literals zero-extend, and inline float constants are the f64 value (verified on the
    // Radeon).
    uint64_t SpirvEmitter::immU64(const ir::ValueRef& ref, bool is_signed) noexcept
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

    std::pair<uint32_t, uint32_t> SpirvEmitter::readSrcU64(const ir::ValueRef& ref, bool is_signed)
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

    uint32_t SpirvEmitter::loadBuiltinU32(uint32_t var, uint32_t ty)
    {
        const uint32_t v = emitLoad(ty, var);
        return (ty == ty_u32_) ? v : emitUnop(spv::OpBitcast, ty_u32_, v);
    }

    void SpirvEmitter::storeVgprInit(uint32_t reg, uint32_t value)
    {
        if (reg < num_vgprs_)
        {
            emitStore(v_regs_[reg], value);
        }
    }

    void SpirvEmitter::storeSgprInit(uint32_t reg, uint32_t value)
    {
        if (reg < num_sgprs_)
        {
            emitStore(s_regs_[reg], value);
            if (s_mask_[reg] != 0u)
            {
                emitStore(s_mask_[reg], emitBinop(spv::OpINotEqual, ty_bool_, value, constU32(0u)));
            }
        }
    }
} // namespace ame::shader::emit
