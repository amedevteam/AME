#include "shader/spirv_emitter.hpp"

namespace ame::shader::emit
{
    // packHalf2x16 rounds toward zero on RADV (v_cvt_pkrtz_f16_f32), which suits v_cvt_pkrtz; f16 ALU
    // results use emitPackF16Rne.
    uint32_t SpirvEmitter::emitPackHalf2x16(uint32_t lo_f32, uint32_t hi_f32)
    {
        const uint32_t vec = allocId();
        pushInst(body_, spv::OpCompositeConstruct, {ty_vec2_f32_, vec, lo_f32, hi_f32});
        return emitGlsl1(GLSLstd450PackHalf2x16, ty_u32_, vec);
    }

    // Two f32 values rounded to nearest even f16 (OpFConvert), packed low / high: the rounding of every
    // GFX10.3 f16 ALU result and of v_cvt_f16_f32.
    uint32_t SpirvEmitter::emitPackF16Rne(uint32_t lo_f32, uint32_t hi_f32)
    {
        const uint32_t t = tyF16();
        const uint32_t vec = allocId();
        pushInst(body_, spv::OpCompositeConstruct,
                  {ty_v2f16_, vec, emitUnop(spv::OpFConvert, t, lo_f32), emitUnop(spv::OpFConvert, t, hi_f32)});
        return emitUnop(spv::OpBitcast, ty_u32_, vec);
    }

    // fma of three f16 values held as f32 (exactly), rounded once in native f16; the result is returned as
    // f32 again (exact) for writeVop3pF16.
    uint32_t SpirvEmitter::emitFmaF16OfF32(uint32_t a, uint32_t b, uint32_t c)
    {
        const uint32_t t = tyF16();
        const uint32_t r = emitFusedFma(t, emitUnop(spv::OpFConvert, t, a),
                                      emitUnop(spv::OpFConvert, t, b), emitUnop(spv::OpFConvert, t, c));
        return emitUnop(spv::OpFConvert, ty_f32_, r);
    }

    // CLAMP is a non-IEEE output modifier (DX10_CLAMP): [0, 1], with NaN and -0 becoming +0 (verified on the
    // Radeon for f32 and f16). FClamp leaves NaN undefined.
    uint32_t SpirvEmitter::clampUnitResult(uint32_t f, uint32_t ty)
    {
        const uint32_t zero = (ty == ty_f32_) ? constF32(0.0f) : constF16(0u);
        const uint32_t one = (ty == ty_f32_) ? constF32(1.0f) : constF16(0x3C00u);
        const uint32_t positive = emitBinop(spv::OpFOrdGreaterThan, ty_bool_, f, zero);
        return emitSelect(ty, positive, emitGlsl2(GLSLstd450FMin, ty, f, one), zero);
    }

    // Integer dot products: D = S2 (or D for v_dot4c) + sum of the lane products of S0 and S1, exact for 4 x i8,
    // 4 x u8 and 8 x 4-bit lanes. CLAMP saturates the final accumulation to the 32-bit range instead of
    // wrapping (verified on the RDNA2 oracle).
    bool SpirvEmitter::emitIntegerDot(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        const bool accumulate_dst = ins.op == Op::v_dot4c_i32_i8;
        const bool is_signed = ins.op == Op::v_dot2_i32_i16 || ins.op == Op::v_dot4_i32_i8 ||
                               ins.op == Op::v_dot8_i32_i4 || accumulate_dst;
        const bool halves = ins.op == Op::v_dot2_i32_i16 || ins.op == Op::v_dot2_u32_u16;
        if (ins.vop3p_neg_lo != 0u || ins.vop3p_neg_hi != 0u || (ins.vop3p_opsel & 4u) != 0u ||
            (!accumulate_dst && (ins.vop3p_opsel_hi & 4u) == 0u))
        {
            return failMsg(error, "Unsupported neg / accumulator op_sel modifiers on an integer dot product");
        }
        const uint32_t acc = accumulate_dst ? emitLoad(ty_u32_, v_regs_[ins.dst.reg]) : readU32(ins.src[2]);
        const bool clamp = ins.clamp && !accumulate_dst;

        if (halves)
        {
            const auto [a_lo, a_hi] = readVop3pI16(ins, 0, is_signed);
            const auto [b_lo, b_hi] = readVop3pI16(ins, 1, is_signed);
            const uint32_t p0 = emitBinop(spv::OpIMul, ty_u32_, a_lo, b_lo);
            const uint32_t p1 = emitBinop(spv::OpIMul, ty_u32_, a_hi, b_hi);
            const uint32_t sum = emitBinop(spv::OpIAdd, ty_u32_, p0, p1);
            if (!clamp)
            {
                writeVgprU32Inst(ins, emitBinop(spv::OpIAdd, ty_u32_, sum, acc));
            }
            else if (!is_signed)
            {
                // Every term is non-negative, so saturating step by step equals saturating the exact sum.
                writeVgprU32Inst(ins, emitUaddSat(emitUaddSat(p0, p1), acc));
            }
            else
            {
                // p0 + p1 only leaves the i32 range for (-32768)^2 + (-32768)^2 = 2^31; then the exact result
                // is acc + 2^31, which saturates for acc >= 0 and is exact (and wraps back into range) below.
                const uint32_t big = constU32(0x40000000u);
                const uint32_t both_max = emitBinop(spv::OpLogicalAnd, ty_bool_,
                                                     emitBinop(spv::OpIEqual, ty_bool_, p0, big),
                                                     emitBinop(spv::OpIEqual, ty_bool_, p1, big));
                const uint32_t acc_neg = emitBinop(spv::OpSLessThan, ty_bool_, acc, constU32(0u));
                const uint32_t over = emitSelect(ty_u32_, acc_neg,
                                                  emitBinop(spv::OpIAdd, ty_u32_, acc, constU32(0x80000000u)),
                                                  constU32(0x7FFFFFFFu));
                writeVgprU32Inst(ins, emitSelect(ty_u32_, both_max, over, emitSaddSat(acc, sum)));
            }
            return true;
        }

        const uint32_t a0 = accumulate_dst ? readSrcU32(ins, 0) : readDotSrc(ins, 0);
        const uint32_t b = accumulate_dst ? readSrcU32(ins, 1) : readDotSrc(ins, 1);
        const bool bytes = ins.op != Op::v_dot8_i32_i4 && ins.op != Op::v_dot8_u32_u4;
        if (bytes && opts_.features.integer_dot_product)
        {
            requireCap(spv::CapabilityDotProduct);
            requireCap(spv::CapabilityDotProductInput4x8BitPacked);
            extensions_.insert("SPV_KHR_integer_dot_product");
            const uint32_t r = allocId();
            if (clamp)
            {
                pushInst(body_, is_signed ? spv::OpSDotAccSat : spv::OpUDotAccSat,
                          {ty_u32_, r, a0, b, acc, spv::PackedVectorFormatPackedVectorFormat4x8Bit});
                writeVgprU32Inst(ins, r);
            }
            else
            {
                pushInst(body_, is_signed ? spv::OpSDot : spv::OpUDot,
                          {ty_u32_, r, a0, b, spv::PackedVectorFormatPackedVectorFormat4x8Bit});
                writeVgprU32Inst(ins, emitBinop(spv::OpIAdd, ty_u32_, r, acc));
            }
            return true;
        }
        const uint32_t lanes = bytes ? 4u : 8u;
        const uint32_t width = bytes ? 8u : 4u;
        const uint16_t extract_op = is_signed ? spv::OpBitFieldSExtract : spv::OpBitFieldUExtract;
        uint32_t sum = 0;
        for (uint32_t i = 0; i < lanes; ++i)
        {
            const uint32_t ea = allocId();
            const uint32_t eb = allocId();
            pushInst(body_, extract_op, {ty_u32_, ea, a0, constU32(i * width), constU32(width)});
            pushInst(body_, extract_op, {ty_u32_, eb, b, constU32(i * width), constU32(width)});
            const uint32_t p = emitBinop(spv::OpIMul, ty_u32_, ea, eb);
            sum = (i == 0u) ? p : emitBinop(spv::OpIAdd, ty_u32_, sum, p);
        }
        if (!clamp)
        {
            writeVgprU32Inst(ins, emitBinop(spv::OpIAdd, ty_u32_, sum, acc));
        }
        else
        {
            writeVgprU32Inst(ins, is_signed ? emitSaddSat(acc, sum) : emitUaddSat(acc, sum));
        }
        return true;
    }

    uint32_t SpirvEmitter::emitUaddSat(uint32_t a, uint32_t b)
    {
        const uint32_t r = emitBinop(spv::OpIAdd, ty_u32_, a, b);
        return emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, r, a), constU32(0xFFFFFFFFu), r);
    }

    uint32_t SpirvEmitter::emitSaddSat(uint32_t a, uint32_t b)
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

    uint32_t SpirvEmitter::emitCmpFloat(ir::CmpPred pred, uint32_t a, uint32_t b)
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

    uint32_t SpirvEmitter::emitCmpInt64(ir::CmpPred pred, bool is_signed, std::pair<uint32_t, uint32_t> a,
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

    uint32_t SpirvEmitter::emitCmpInt(ir::CmpPred pred, bool is_signed, uint32_t a, uint32_t b)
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

    uint32_t SpirvEmitter::emitBfe(uint32_t src, uint32_t offset_raw, uint32_t width_raw, uint32_t width_mask, bool is_signed)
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

    std::optional<bool> SpirvEmitter::emitVectorFloat(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        switch (ins.op)
        {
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
            // AMD ISA: D = (src2[lane] ? src1 : src0). The float input modifiers apply to the sign bit of either
            // source, whatever the bits are (the compiler's conditional negate and abs).
            const uint32_t cond = readMask(ins.src[2]);
            auto source = [&](uint8_t idx) {
                uint32_t u = readSrcU32(ins, idx);
                if (ins.src[idx].abs) u = laneAnd(u, 0x7FFFFFFFu);
                if (ins.src[idx].neg) u = emitBinop(spv::OpBitwiseXor, ty_u32_, u, constU32(0x80000000u));
                return u;
            };
            const uint32_t val = emitSelect(ty_u32_, cond, source(1), source(0));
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
            writeVgprF32(ins, emitFusedFma(ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1),
                                           readSrcF32(ins, 2)));
            return true;

        case Op::v_mad_f32:
        {
            const uint32_t prod = emitBinop(spv::OpFMul, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1));
            writeVgprF32(ins, emitBinop(spv::OpFAdd, ty_f32_, prod, readSrcF32(ins, 2)));
            return true;
        }

        case Op::v_mad_legacy_f32: // v_fma_legacy_f32 on GFX10.3
            writeVgprF32(ins, emitRdnaF32(RdnaF32::fma_legacy,
                                          {readSrcF32(ins, 0), readSrcF32(ins, 1), readSrcF32(ins, 2)}));
            return true;

        case Op::v_fmac_f32:
        {
            const uint32_t acc = bitcastU32ToF32(emitLoad(ty_u32_, v_regs_[ins.dst.reg]));
            writeVgprF32(ins, emitFusedFma(ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1), acc));
            return true;
        }

        case Op::v_mac_f32:
        {
            const uint32_t acc = bitcastU32ToF32(emitLoad(ty_u32_, v_regs_[ins.dst.reg]));
            const uint32_t prod = emitBinop(spv::OpFMul, ty_f32_, readSrcF32(ins, 0), readSrcF32(ins, 1));
            writeVgprF32(ins, emitBinop(spv::OpFAdd, ty_f32_, prod, acc));
            return true;
        }

        case Op::v_mac_legacy_f32: // v_fmac_legacy_f32 on GFX10.3
        {
            const uint32_t acc = bitcastU32ToF32(emitLoad(ty_u32_, v_regs_[ins.dst.reg]));
            writeVgprF32(ins, emitRdnaF32(RdnaF32::fma_legacy, {readSrcF32(ins, 0), readSrcF32(ins, 1), acc}));
            return true;
        }

        case Op::v_min_f32:
        case Op::v_max_f32:
        {
            const RdnaF32 k = ins.op == Op::v_max_f32 ? RdnaF32::max : RdnaF32::min;
            writeVgprF32(ins, emitRdnaF32(k, {readSrcF32(ins, 0), readSrcF32(ins, 1)}));
            return true;
        }

        case Op::v_min3_f32:
        case Op::v_max3_f32:
        {
            const RdnaF32 k = ins.op == Op::v_max3_f32 ? RdnaF32::max : RdnaF32::min;
            const uint32_t m = emitRdnaF32(k, {readSrcF32(ins, 0), readSrcF32(ins, 1)});
            writeVgprF32(ins, emitRdnaF32(k, {m, readSrcF32(ins, 2)}));
            return true;
        }

        case Op::v_med3_f32:
            writeVgprF32(ins, emitRdnaF32(RdnaF32::med3, {readSrcF32(ins, 0), readSrcF32(ins, 1), readSrcF32(ins, 2)}));
            return true;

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
            writeVgprF32(ins, emitRdnaF32(RdnaF32::fract, {readSrcF32(ins, 0)}));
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
            writeVgprU32Inst(ins, emitRdnaF32(RdnaF32::cvt_flr_i32, {readSrcF32(ins, 0)}));
            return true;

        case Op::v_cvt_rpi_i32_f32:
            writeVgprU32Inst(ins, emitRdnaF32(RdnaF32::cvt_rpi_i32, {readSrcF32(ins, 0)}));
            return true;

        case Op::v_cvt_pkrtz_f16_f32:
        {
            uint32_t a = readSrcF32(ins, 0);
            uint32_t b = readSrcF32(ins, 1);
            if (ins.clamp)
            {
                a = clampUnitResult(a, ty_f32_);
                b = clampUnitResult(b, ty_f32_);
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
            return emitPackB32F16(ins);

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

        case Op::v_cubeid_f32:
        case Op::v_cubesc_f32:
        case Op::v_cubetc_f32:
        case Op::v_cubema_f32:
            return emitCubeOp(ins);
        default: return std::nullopt;
        }
    }

    bool SpirvEmitter::emitPackB32F16(const ir::Instruction& ins)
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

    bool SpirvEmitter::emitCubeOp(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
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

    std::optional<bool> SpirvEmitter::emitVector16(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        switch (ins.op)
        {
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
            writeVgprF16(ins, emitGlsl2(GLSLstd450NMin, ty_f32_, readF16AsF32(ins, 0), readF16AsF32(ins, 1)));
            return true;

        case Op::v_max_f16:
            writeVgprF16(ins, emitGlsl2(GLSLstd450NMax, ty_f32_, readF16AsF32(ins, 0), readF16AsF32(ins, 1)));
            return true;

        // Fused multiply-adds round once, so they run in native f16 (an f32 fma would round twice).
        case Op::v_fma_f16:
            writeVgprF16Native(ins, emitFusedFma(tyF16(), readSrcF16(ins, 0),
                                                  readSrcF16(ins, 1), readSrcF16(ins, 2)));
            return true;

        case Op::v_fmac_f16:
        {
            const uint32_t t = tyF16();
            const uint32_t acc = extract(t, emitUnop(spv::OpBitcast, ty_v2f16_, emitLoad(ty_u32_, v_regs_[ins.dst.reg])), 0u);
            writeVgprF16Native(ins, emitFusedFma(t, readSrcF16(ins, 0), readSrcF16(ins, 1), acc));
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
            return emitMinMax3F16(ins);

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
            return emitArith16(ins);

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
            return emitMinMax16(ins);

        case Op::v_fma_mix_f32:
        case Op::v_fma_mixlo_f16:
        case Op::v_fma_mixhi_f16:
            return emitFmaMix(ins);
        default: return std::nullopt;
        }
    }

    bool SpirvEmitter::emitMinMax3F16(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
        const uint32_t t = tyF16();
        const uint32_t a = readSrcF16(ins, 0);
        const uint32_t b = readSrcF16(ins, 1);
        const uint32_t c = readSrcF16(ins, 2);
        uint32_t r = 0;
        if (ins.op == Op::v_min3_f16)
        {
            r = emitGlsl2(GLSLstd450NMin, t, emitGlsl2(GLSLstd450NMin, t, a, b), c);
        }
        else if (ins.op == Op::v_max3_f16)
        {
            r = emitGlsl2(GLSLstd450NMax, t, emitGlsl2(GLSLstd450NMax, t, a, b), c);
        }
        else
        {
            // A NaN operand gives min3 (as v_med3_f32).
            const uint32_t lo = emitGlsl2(GLSLstd450NMin, t, a, b);
            const uint32_t hi = emitGlsl2(GLSLstd450NMax, t, a, b);
            const uint32_t mid = emitGlsl2(GLSLstd450NMax, t, lo, emitGlsl2(GLSLstd450NMin, t, hi, c));
            const uint32_t any_nan = emitBinop(spv::OpLogicalOr, ty_bool_,
                                               emitBinop(spv::OpLogicalOr, ty_bool_, emitUnop(spv::OpIsNan, ty_bool_, a),
                                                         emitUnop(spv::OpIsNan, ty_bool_, b)),
                                               emitUnop(spv::OpIsNan, ty_bool_, c));
            r = emitSelect(t, any_nan, emitGlsl2(GLSLstd450NMin, t, lo, c), mid);
        }
        writeVgprF16Native(ins, r);
        return true;
    }

    bool SpirvEmitter::emitArith16(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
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

    bool SpirvEmitter::emitMinMax16(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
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

    bool SpirvEmitter::emitFmaMix(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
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
        uint32_t r = emitFusedFma(ty_f32_, f[0], f[1], f[2]);
        if (ins.clamp)
        {
            r = clampUnitResult(r, ty_f32_);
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

    std::optional<bool> SpirvEmitter::emitVectorPacked(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        switch (ins.op)
        {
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
            writeVop3pF16(ins, emitGlsl2(GLSLstd450NMin, ty_f32_, a_lo, b_lo),
                            emitGlsl2(GLSLstd450NMin, ty_f32_, a_hi, b_hi));
            return true;
        }

        case Op::v_pk_max_f16:
        {
            const auto [a_lo, a_hi] = readVop3pF16(ins, 0);
            const auto [b_lo, b_hi] = readVop3pF16(ins, 1);
            writeVop3pF16(ins, emitGlsl2(GLSLstd450NMax, ty_f32_, a_lo, b_lo),
                            emitGlsl2(GLSLstd450NMax, ty_f32_, a_hi, b_hi));
            return true;
        }

        case Op::v_pk_add_u16:
        case Op::v_pk_add_i16:
            return emitPackedAdd16(ins);

        case Op::v_pk_sub_u16:
        case Op::v_pk_sub_i16:
            return emitPackedSub16(ins);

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
            return emitPackedMad16(ins);

        case Op::v_dot2_i32_i16:
        case Op::v_dot2_u32_u16:
        case Op::v_dot4_i32_i8:
        case Op::v_dot4_u32_u8:
        case Op::v_dot8_i32_i4:
        case Op::v_dot8_u32_u4:
        case Op::v_dot4c_i32_i8:
        {
            return emitIntegerDot(ins, error);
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
        default: return std::nullopt;
        }
    }

    bool SpirvEmitter::emitPackedAdd16(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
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

    bool SpirvEmitter::emitPackedSub16(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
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

    bool SpirvEmitter::emitPackedMad16(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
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

    std::optional<bool> SpirvEmitter::emitVectorInt(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        switch (ins.op)
        {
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
            return emitMad64(ins);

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
                                emitBfe(readSrcU32(ins, 0), readSrcU32(ins, 1), readSrcU32(ins, 2), 31u,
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

        case Op::v_movrels_b32:
        case Op::v_movreld_b32:
        case Op::v_movrelsd_b32:
            return emitMovrel(ins, error);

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
            return emitPermB32(ins);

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

        case Op::v_lshlrev_b64:
        case Op::v_lshrrev_b64:
        case Op::v_ashrrev_i64:
            return emitVectorShift64(ins);
        default: return std::nullopt;
        }
    }

    bool SpirvEmitter::emitMad64(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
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

    bool SpirvEmitter::emitMovrel(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        // VGPR operands are register numbers offset by M0. An out-of-range source reads v0 and an
        // out-of-range destination is not written (ISA 6.2.6); the range is the register file the
        // program addresses.
        if (ins.dst.type != ir::ValueRef::Kind::vgpr)
        {
            return true;
        }
        const uint32_t m0 = emitLoad(ty_u32_, m0_var_);
        uint32_t val = 0;
        if (ins.op == Op::v_movreld_b32)
        {
            val = readSrcU32(ins, 0);
        }
        else
        {
            if (ins.src[0].type != ir::ValueRef::Kind::vgpr)
            {
                return failMsg(error, "v_movrels with a non-VGPR source");
            }
            const uint32_t idx = emitBinop(spv::OpIAdd, ty_u32_, constU32(ins.src[0].reg), m0);
            val = emitLoad(ty_u32_, v_regs_[0]);
            for (uint32_t r = ins.src[0].reg; r < num_vgprs_; ++r)
            {
                val = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, idx, constU32(r)),
                                  emitLoad(ty_u32_, v_regs_[r]), val);
            }
        }
        if (ins.op == Op::v_movrels_b32)
        {
            writeVgprU32(ins.dst.reg, val);
            return true;
        }
        const uint32_t didx = emitBinop(spv::OpIAdd, ty_u32_, constU32(ins.dst.reg), m0);
        const uint32_t merge_lbl = allocId();
        std::vector<uint32_t> ops{didx, merge_lbl};
        std::vector<uint32_t> labels;
        for (uint32_t r = ins.dst.reg; r < num_vgprs_; ++r)
        {
            labels.push_back(allocId());
            ops.push_back(r);
            ops.push_back(labels.back());
        }
        pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
        body_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpSwitch);
        body_.insert(body_.end(), ops.begin(), ops.end());
        for (uint32_t r = ins.dst.reg, k = 0; r < num_vgprs_; ++r, ++k)
        {
            pushInst(body_, spv::OpLabel, {labels[k]});
            writeVgprU32(static_cast<uint16_t>(r), val);
            pushInst(body_, spv::OpBranch, {merge_lbl});
        }
        pushInst(body_, spv::OpLabel, {merge_lbl});
        return true;
    }

    bool SpirvEmitter::emitPermB32(const ir::Instruction& ins)
    {
        const uint32_t s0 = readU32(ins.src[0]); // bytes 4..7
        const uint32_t s1 = readU32(ins.src[1]); // bytes 0..3
        const uint32_t sel_word = readU32(ins.src[2]);
        // Selectors 8-11 replicate the top bit of bytes 1, 3, 5 and 7 of {S0, S1}: bits 15 and 31 of S1, then S0.
        auto sign_byte = [&](uint32_t x, uint32_t bit) {
            const uint32_t top = emitBinop(spv::OpShiftLeftLogical, ty_u32_, x, constU32(31u - bit));
            return emitBinop(spv::OpBitwiseAnd, ty_u32_, emitBinop(spv::OpShiftRightArithmetic, ty_u32_, top, constU32(31u)),
                             constU32(0xFFu));
        };
        const uint32_t sign8 = sign_byte(s1, 15u);
        const uint32_t sign9 = sign_byte(s1, 31u);
        const uint32_t sign10 = sign_byte(s0, 15u);
        const uint32_t sign11 = sign_byte(s0, 31u);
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
            chosen = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0xBu)), sign11, chosen);
            chosen = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0xAu)), sign10, chosen);
            chosen = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0x9u)), sign9, chosen);
            chosen = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0x8u)), sign8, chosen);
            chosen = emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, c, constU32(8u)), b_s0, chosen);
            chosen = emitSelect(ty_u32_, emitBinop(spv::OpULessThan, ty_bool_, c, constU32(4u)), b_s1, chosen);
            const uint32_t placed = emitBinop(spv::OpShiftLeftLogical, ty_u32_, chosen, constU32(lane * 8u));
            acc = emitBinop(spv::OpBitwiseOr, ty_u32_, acc, placed);
        }
        writeVgprU32(ins.dst.reg, acc);
        return true;
    }

    bool SpirvEmitter::emitVectorShift64(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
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

    std::optional<bool> SpirvEmitter::emitVectorCompare(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        switch (ins.op)
        {
        case Op::v_cmp:
            return emitVectorCmp(ins);

        case Op::v_cmp_class:
            return emitCmpClass(ins);
        default: return std::nullopt;
        }
    }

    bool SpirvEmitter::emitVectorCmp(const ir::Instruction& ins)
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
            cmp = emitCmpFloat(ins.pred, asF64(readSrcF64(ins, 0)), asF64(readSrcF64(ins, 1)));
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

    bool SpirvEmitter::emitCmpClass(const ir::Instruction& ins)
    {
        // Class bits: 0 sNaN, 1 qNaN, 2 -inf, 3 -normal, 4 -denorm, 5 -0, 6 +0, 7 +denorm, 8 +normal, 9 +inf.
        uint32_t neg = 0;
        uint32_t exp_all = 0;
        uint32_t exp_zero = 0;
        uint32_t mant_zero = 0;
        uint32_t quiet = 0;
        if (ins.ctype == ir::CmpType::f64)
        {
            const uint32_t b = readSrcF64(ins, 0);
            const uint32_t exp = f64Exp(b);
            neg = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, b, constU64(kF64Sign));
            exp_all = emitBinop(spv::OpIEqual, ty_bool_, exp, constU32(0x7FFu));
            exp_zero = emitBinop(spv::OpIEqual, ty_bool_, exp, constU32(0u));
            mant_zero = u64Eq(u64And(b, 0xFFFFFFFFFFFFFull), 0u);
            quiet = emitUnop(spv::OpLogicalNot, ty_bool_, u64Eq(u64And(b, kF64Quiet), 0u));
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
} // namespace ame::shader::emit
