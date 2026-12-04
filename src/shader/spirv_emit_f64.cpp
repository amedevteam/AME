#include "shader/spirv_emitter.hpp"

namespace ame::shader::emit
{
    uint32_t SpirvEmitter::noContraction(uint32_t id)
    {
        pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationNoContraction});
        return id;
    }
    // Signed clamp of u32-typed values with compares and selects: spirv-opt's constant folding of GLSL SClamp
    // on u32-typed operands broke v_div_scale_f64's ldexp by +-128 (f64_valu_edges with AME_SPIRV_OPT=1).
    uint32_t SpirvEmitter::sclampU32(uint32_t x, uint32_t lo, uint32_t hi)
    {
        const uint32_t m = selectU32(emitBinop(spv::OpSLessThan, ty_bool_, x, lo), lo, x);
        return selectU32(emitBinop(spv::OpSGreaterThan, ty_bool_, m, hi), hi, m);
    }

    uint32_t SpirvEmitter::f64IsNan(uint32_t b)
    {
        return emitBinop(spv::OpUGreaterThan, ty_bool_, u64And(b, ~kF64Sign), constU64(kF64Inf));
    }
    uint32_t SpirvEmitter::f64IsSnan(uint32_t b)
    {
        return emitBinop(spv::OpLogicalAnd, ty_bool_, f64IsNan(b), u64Eq(u64And(b, kF64Quiet), 0u));
    }
    uint32_t SpirvEmitter::f64IsDenorm(uint32_t b)
    {
        return emitBinop(spv::OpLogicalAnd, ty_bool_, emitBinop(spv::OpIEqual, ty_bool_, f64Exp(b), constU32(0u)),
                          emitUnop(spv::OpLogicalNot, ty_bool_, f64IsZero(b)));
    }
    // Biased exponent field.
    uint32_t SpirvEmitter::f64Exp(uint32_t b)
    {
        return emitUnop(spv::OpUConvert, ty_u32_,
                         emitBinop(spv::OpShiftRightLogical, u64Type(), u64And(b, ~kF64Sign), constU32(52u)));
    }

    // A native result whose NaN becomes the default NaN, then the first NaN source (quieted) in `srcs` order.
    uint32_t SpirvEmitter::f64NanFixup(uint32_t r, std::initializer_list<uint32_t> srcs)
    {
        r = selectU64(f64IsNan(r), constU64(kF64DefaultNan), r);
        for (auto it = std::rbegin(srcs); it != std::rend(srcs); ++it)
        {
            r = selectU64(f64IsNan(*it), f64Quiet(*it), r);
        }
        return r;
    }

    uint32_t SpirvEmitter::f64Native2(uint16_t op, uint32_t a, uint32_t b)
    {
        return f64Bits(noContraction(emitBinop(op, f64Type(), asF64(a), asF64(b))));
    }
    uint32_t SpirvEmitter::f64Glsl1(uint32_t glsl_op, uint32_t a)
    {
        return f64Bits(noContraction(emitGlsl1(glsl_op, f64Type(), asF64(a))));
    }
    uint32_t SpirvEmitter::f64Fma(uint32_t a, uint32_t b, uint32_t c)
    {
        return f64Bits(noContraction(emitGlsl3(GLSLstd450Fma, f64Type(), asF64(a), asF64(b), asF64(c))));
    }

    // 2^k for k in [-1022, 1023] (an i32 value).
    uint32_t SpirvEmitter::f64Pow2(uint32_t k)
    {
        const uint32_t field = emitUnop(spv::OpUConvert, u64Type(), emitBinop(spv::OpIAdd, ty_u32_, k, constU32(1023u)));
        return emitBinop(spv::OpShiftLeftLogical, u64Type(), field, constU32(52u));
    }

    // {significand in [0.5, 1) with the sign, exponent} of a finite non-zero value; denormals are normalized.
    std::pair<uint32_t, uint32_t> SpirvEmitter::f64Frexp(uint32_t b)
    {
        const uint32_t denorm = emitBinop(spv::OpIEqual, ty_bool_, f64Exp(b), constU32(0u));
        const uint32_t n = selectU64(denorm, f64Native2(spv::OpFMul, b, constU64(0x4350000000000000ull)), b); // 2^54
        const uint32_t e = emitBinop(spv::OpISub, ty_u32_, f64Exp(n),
                                      selectU32(denorm, constU32(1022u + 54u), constU32(1022u)));
        return {u64Or(u64And(n, 0x800FFFFFFFFFFFFFull), 0x3FE0000000000000ull), e};
    }

    // x * 2^n (n an i32 value) rounded once: the significand is scaled exactly to a normal value and a final
    // power-of-two multiply does the only rounding (underflow) or overflows. Zero and inf pass, NaN is quieted.
    uint32_t SpirvEmitter::f64Ldexp(uint32_t x, uint32_t n)
    {
        const auto [m, e] = f64Frexp(x);
        const uint32_t n_cl = sclampU32(n, constS32(-2200), constS32(2200));
        const uint32_t big_e = sclampU32(emitBinop(spv::OpIAdd, ty_u32_, e, n_cl),
                                          constS32(-1100), constS32(1100));
        const uint32_t s = selectU32(emitBinop(spv::OpSLessThan, ty_bool_, big_e, constU32(0u)), constS32(-200),
                                      constS32(100));
        const uint32_t p1 = f64Pow2(emitBinop(spv::OpISub, ty_u32_, big_e, s));
        const uint32_t r = f64Native2(spv::OpFMul, f64Native2(spv::OpFMul, m, p1), f64Pow2(s));
        const uint32_t pass = emitBinop(spv::OpLogicalOr, ty_bool_, f64IsInf(x), f64IsZero(x));
        return selectU64(f64IsNan(x), f64Quiet(x), selectU64(pass, x, r));
    }

    // An f64 source: a VGPR / SGPR pair or a constant (a 32-bit literal is the high dword, inline integers
    // sign-extend, inline floats are the f64 value). ABS / NEG only touch the sign bit.
    uint32_t SpirvEmitter::readSrcF64(const ir::Instruction& ins, uint8_t idx)
    {
        const auto& ref = ins.src[idx];
        uint32_t b = 0;
        if (ref.type == ir::ValueRef::Kind::imm_u32)
        {
            b = constU64(ref.is_literal ? (uint64_t{ref.imm} << 32) : immU64(ref, true));
        }
        else
        {
            const auto [lo, hi] = readSrcU64(ref, true);
            b = makeU64(lo, hi);
        }
        if (ref.abs)
        {
            b = u64And(b, ~kF64Sign);
        }
        if (ref.neg)
        {
            b = emitBinop(spv::OpBitwiseXor, u64Type(), b, constU64(kF64Sign));
        }
        return b;
    }

    // CLAMP on an f64 result: NaN, -0 and negatives become +0, values above 1.0 become 1.0.
    uint32_t SpirvEmitter::f64Clamp(uint32_t b)
    {
        const uint32_t to_zero = emitBinop(spv::OpLogicalOr, ty_bool_, f64IsNan(b),
                                            emitBinop(spv::OpUGreaterThanEqual, ty_bool_, b, constU64(kF64Sign)));
        const uint32_t one = emitBinop(spv::OpUGreaterThan, ty_bool_, b, constU64(kF64One));
        return selectU64(to_zero, constU64(0u), selectU64(one, constU64(kF64One), b));
    }

    void SpirvEmitter::writeVgprF64(const ir::Instruction& ins, uint32_t b)
    {
        if (ins.dst.type != ir::ValueRef::Kind::vgpr)
        {
            return;
        }
        if (ins.clamp)
        {
            b = f64Clamp(b);
        }
        const auto [lo, hi] = splitU64(b);
        writeVgprU32(ins.dst.reg, lo);
        if (ins.dst.reg + 1u < num_vgprs_)
        {
            writeVgprU32(static_cast<uint16_t>(ins.dst.reg + 1u), hi);
        }
    }

    // IEEE min/max: an sNaN source wins quieted (src0 first); otherwise a NaN src1 gives src0 and a NaN src0
    // gives src1, so two quiet NaNs give src0. -0 orders below +0.
    uint32_t SpirvEmitter::f64MinMax(uint32_t a, uint32_t b, bool is_max)
    {
        auto key = [&](uint32_t x) {
            const uint32_t neg = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, x, constU64(kF64Sign));
            return selectU64(neg, emitUnop(spv::OpNot, u64Type(), x), u64Or(x, kF64Sign));
        };
        const uint32_t pick_a =
            emitBinop(is_max ? spv::OpUGreaterThanEqual : spv::OpULessThanEqual, ty_bool_, key(a), key(b));
        uint32_t r = selectU64(pick_a, a, b);
        r = selectU64(f64IsNan(a), b, r);
        r = selectU64(f64IsNan(b), a, r);
        r = selectU64(f64IsSnan(b), f64Quiet(b), r);
        return selectU64(f64IsSnan(a), f64Quiet(a), r);
    }

    // f64 -> f32 bits, rounded to nearest even in integer arithmetic (FConvert rounding is not pinned down
    // across drivers). The hardware rounds to 24 bits as if the exponent were unbounded and flushes a result
    // below FLT_MIN to signed zero; a NaN keeps its sign and the top of its payload, quieted.
    uint32_t SpirvEmitter::f64ToF32Bits(uint32_t b)
    {
        const auto [lo, hi] = splitU64(b);
        const uint32_t sign = emitBinop(spv::OpBitwiseAnd, ty_u32_, hi, constU32(0x80000000u));
        // 23 mantissa bits, and the 29 bits below them.
        const uint32_t m23 = emitBinop(
            spv::OpBitwiseOr, ty_u32_,
            emitBinop(spv::OpShiftLeftLogical, ty_u32_, emitBinop(spv::OpBitwiseAnd, ty_u32_, hi, constU32(0xFFFFFu)),
                       constU32(3u)),
            emitBinop(spv::OpShiftRightLogical, ty_u32_, lo, constU32(29u)));
        const uint32_t rem = emitBinop(spv::OpBitwiseAnd, ty_u32_, lo, constU32(0x1FFFFFFFu));
        const uint32_t half = constU32(0x10000000u);
        const uint32_t odd = emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpBitwiseAnd, ty_u32_, m23, constU32(1u)),
                                        constU32(0u));
        const uint32_t up = emitBinop(
            spv::OpLogicalOr, ty_bool_, emitBinop(spv::OpUGreaterThan, ty_bool_, rem, half),
            emitBinop(spv::OpLogicalAnd, ty_bool_, emitBinop(spv::OpIEqual, ty_bool_, rem, half), odd));
        // Biased f32 exponent E = e - 896: (E << 23) + mantissa, where a rounding carry steps the exponent.
        const uint32_t big_e = emitBinop(spv::OpISub, ty_u32_, f64Exp(b), constU32(896u));
        const uint32_t packed = emitBinop(
            spv::OpIAdd, ty_u32_,
            emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                       sclampU32(big_e, constU32(0u), constU32(255u)), constU32(23u)),
            emitBinop(spv::OpIAdd, ty_u32_, m23, selectU32(up, constU32(1u), constU32(0u))));
        const uint32_t inf = constU32(0x7F800000u);
        uint32_t mag = selectU32(emitBinop(spv::OpULessThan, ty_bool_, packed, constU32(0x00800000u)), constU32(0u),
                                  packed);
        mag = selectU32(emitBinop(spv::OpSLessThan, ty_bool_, big_e, constU32(0u)), constU32(0u), mag);
        mag = selectU32(emitBinop(spv::OpUGreaterThanEqual, ty_bool_, packed, inf), inf, mag);
        const uint32_t nan = emitBinop(spv::OpBitwiseOr, ty_u32_, sign,
                                        emitBinop(spv::OpBitwiseOr, ty_u32_, constU32(0x7FC00000u), m23));
        return selectU32(f64IsNan(b), nan, emitBinop(spv::OpBitwiseOr, ty_u32_, sign, mag));
    }

    // f32 bits -> f64 bits, exact. f32 denormal inputs are flushed (FLOAT_MODE); NaNs are quieted with the payload.
    uint32_t SpirvEmitter::f32ToF64Bits(uint32_t u)
    {
        const uint32_t sign = emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(0x80000000u));
        const uint32_t e = emitBinop(spv::OpBitwiseAnd, ty_u32_, emitBinop(spv::OpShiftRightLogical, ty_u32_, u, constU32(23u)),
                                      constU32(0xFFu));
        const uint32_t m = emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(0x7FFFFFu));
        const uint32_t is_max = emitBinop(spv::OpIEqual, ty_bool_, e, constU32(0xFFu));
        const uint32_t e64 = selectU32(is_max, constU32(0x7FFu), emitBinop(spv::OpIAdd, ty_u32_, e, constU32(896u)));
        uint32_t hi = emitBinop(
            spv::OpBitwiseOr, ty_u32_, sign,
            emitBinop(spv::OpBitwiseOr, ty_u32_, emitBinop(spv::OpShiftLeftLogical, ty_u32_, e64, constU32(20u)),
                       emitBinop(spv::OpShiftRightLogical, ty_u32_, m, constU32(3u))));
        const uint32_t nan =
            emitBinop(spv::OpLogicalAnd, ty_bool_, is_max, emitBinop(spv::OpINotEqual, ty_bool_, m, constU32(0u)));
        hi = selectU32(nan, emitBinop(spv::OpBitwiseOr, ty_u32_, hi, constU32(0x00080000u)), hi);
        const uint32_t lo = emitBinop(spv::OpShiftLeftLogical, ty_u32_, m, constU32(29u));
        const uint32_t zero = emitBinop(spv::OpIEqual, ty_bool_, e, constU32(0u));
        return selectU64(zero, makeU64(constU32(0u), sign), makeU64(lo, hi));
    }

    // Word `idx` of kTwoOverPiWords, 0 past its end.
    uint32_t SpirvEmitter::twoOverPiWord(uint32_t idx)
    {
        constexpr auto n = static_cast<uint32_t>(std::size(kTwoOverPiWords));
        if (two_over_pi_var_ == 0u)
        {
            const uint32_t arr_ty = allocId();
            pushInst(types_consts_, spv::OpTypeArray, {arr_ty, ty_u32_, constU32(n)});
            std::vector<uint32_t> ops{arr_ty, allocId()};
            for (const uint32_t w : kTwoOverPiWords)
            {
                ops.push_back(constU32(w));
            }
            types_consts_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpConstantComposite);
            types_consts_.insert(types_consts_.end(), ops.begin(), ops.end());
            two_over_pi_var_ = allocId();
            pushInst(types_consts_, spv::OpVariable,
                      {typePtr(spv::StorageClassPrivate, arr_ty), two_over_pi_var_, spv::StorageClassPrivate, ops[1]});
            emitName(two_over_pi_var_, "two_over_pi");
            addEntryInterface(two_over_pi_var_);
        }
        const uint32_t w = emitLoad(ty_u32_, access(typePtr(spv::StorageClassPrivate, ty_u32_), two_over_pi_var_,
                                                     {emitGlsl2(GLSLstd450UMin, ty_u32_, idx, constU32(n - 1u))}));
        return selectU32(emitBinop(spv::OpULessThan, ty_bool_, idx, constU32(n)), w, constU32(0u));
    }

    // V_TRIG_PREOP_F64: the 53 bits of 2/pi from bit `shift` after the binary point, times 2^(-53 - shift)
    // (+128 for exponents >= 1968), rounded toward zero.
    uint32_t SpirvEmitter::f64TrigPreop(uint32_t x, uint32_t seg)
    {
        const uint32_t e = f64Exp(x);
        const uint32_t shift = emitBinop(
            spv::OpIAdd, ty_u32_,
            emitBinop(spv::OpIMul, ty_u32_, emitBinop(spv::OpBitwiseAnd, ty_u32_, seg, constU32(31u)), constU32(53u)),
            emitBinop(spv::OpISub, ty_u32_, emitGlsl2(GLSLstd450UMax, ty_u32_, e, constU32(1077u)), constU32(1077u)));
        // The 96 bits of the three words from shift / 32 on, shifted left by shift % 32; their top 53.
        const uint32_t wi = emitBinop(spv::OpShiftRightLogical, ty_u32_, shift, constU32(5u));
        const uint32_t bit = emitBinop(spv::OpBitwiseAnd, ty_u32_, shift, constU32(31u));
        const uint32_t top = makeU64(twoOverPiWord(emitBinop(spv::OpIAdd, ty_u32_, wi, constU32(1u))),
                                      twoOverPiWord(wi));
        const uint32_t w2 = emitUnop(spv::OpUConvert, u64Type(),
                                      twoOverPiWord(emitBinop(spv::OpIAdd, ty_u32_, wi, constU32(2u))));
        const uint32_t shifted = emitBinop(
            spv::OpBitwiseOr, u64Type(), emitBinop(spv::OpShiftLeftLogical, u64Type(), top, bit),
            emitBinop(spv::OpShiftRightLogical, u64Type(), w2,
                       emitBinop(spv::OpISub, ty_u32_, constU32(32u), bit)));
        const uint32_t result = emitBinop(spv::OpShiftRightLogical, u64Type(), shifted, constU32(11u));
        const uint32_t scale = emitBinop(
            spv::OpIAdd, ty_u32_, emitBinop(spv::OpISub, ty_u32_, constS32(-53), shift),
            selectU32(emitBinop(spv::OpUGreaterThanEqual, ty_bool_, e, constU32(1968u)), constU32(128u), constU32(0u)));
        // result * 2^scale = result * 2^(s - 1074): on the denormal grid (truncated) unless it is normal, where
        // the product of the exact integer and a power of two (itself possibly denormal) is exact.
        const uint32_t s = emitBinop(spv::OpIAdd, ty_u32_, scale, constU32(1074u));
        const uint32_t neg_s = emitUnop(spv::OpSNegate, ty_u32_, s);
        const uint32_t right = selectU64(emitBinop(spv::OpULessThan, ty_bool_, neg_s, constU32(64u)),
                                          emitBinop(spv::OpShiftRightLogical, u64Type(), result,
                                                     emitGlsl2(GLSLstd450UMin, ty_u32_, neg_s, constU32(63u))),
                                          constU64(0u));
        const uint32_t s_cl = sclampU32(s, constU32(0u), constU32(52u));
        const uint32_t left = emitBinop(spv::OpShiftLeftLogical, u64Type(), result, s_cl);
        const uint32_t denorm_left = emitBinop(
            spv::OpLogicalAnd, ty_bool_, emitBinop(spv::OpSLessThanEqual, ty_bool_, s, constU32(52u)),
            emitBinop(spv::OpULessThan, ty_bool_, result,
                       emitBinop(spv::OpShiftLeftLogical, u64Type(), constU64(1u),
                                  emitBinop(spv::OpISub, ty_u32_, constU32(52u), s_cl))));
        const uint32_t sc = sclampU32(scale, constS32(-1074), constS32(1023));
        const uint32_t p2 = selectU64(
            emitBinop(spv::OpSGreaterThanEqual, ty_bool_, sc, constS32(-1022)),
            f64Pow2(sclampU32(sc, constS32(-1022), constS32(1023))),
            emitBinop(spv::OpShiftLeftLogical, u64Type(), constU64(1u),
                       sclampU32(emitBinop(spv::OpIAdd, ty_u32_, sc, constU32(1074u)),
                                  constU32(0u), constU32(63u))));
        const uint32_t normal = f64Native2(spv::OpFMul, f64Bits(emitUnop(spv::OpConvertUToF, f64Type(), result)), p2);
        return selectU64(emitBinop(spv::OpSLessThan, ty_bool_, s, constU32(0u)), right,
                          selectU64(denorm_left, left, normal));
    }

    // V_DIV_SCALE_F64 as the Radeon behaves: {the scaled operand, the post-scale flag for V_DIV_FMAS_F64}. S1 is
    // the denominator, S2 the numerator, S0 one of them. The ISA's "1 / S1 == DENORM" is an exponent of 2045 or
    // more and its "S2 / S1 == DENORM" an exponent difference of -768 or less; with both, the denominator is
    // scaled down (ISA: up). Zero, inf and NaN are never rescaled (NaN stays unquieted). The flag ignores the
    // zero check.
    std::pair<uint32_t, uint32_t> SpirvEmitter::f64DivScale(uint32_t s0, uint32_t s1, uint32_t s2)
    {
        const uint32_t e1 = f64Exp(s1);
        const uint32_t e2 = f64Exp(s2);
        const uint32_t diff = emitBinop(spv::OpISub, ty_u32_, e2, e1);
        const uint32_t rcp_tiny = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, e1, constU32(2045u));
        const uint32_t quot_tiny = emitBinop(spv::OpSLessThanEqual, ty_bool_, diff, constS32(-768));
        const uint32_t keep = emitBinop(spv::OpLogicalOr, ty_bool_, f64IsZero(s0),
                                         emitBinop(spv::OpIEqual, ty_bool_, f64Exp(s0), constU32(0x7FFu)));
        const uint32_t up = selectU64(keep, s0, f64Ldexp(s0, constU32(128u)));
        const uint32_t down = selectU64(keep, s0, f64Ldexp(s0, constS32(-128)));
        const uint32_t is_s1 = emitBinop(spv::OpIEqual, ty_bool_, s0, s1);
        const uint32_t is_s2 = emitBinop(spv::OpIEqual, ty_bool_, s0, s2);

        // The if / else-if chain, applied from its last branch so earlier ones override.
        uint32_t d = s0;
        uint32_t vcc = const_false_;
        auto branch = [&](uint32_t cond, uint32_t dv, uint32_t flag) {
            d = selectU64(cond, dv, d);
            vcc = emitSelect(ty_bool_, cond, flag, vcc);
        };
        branch(emitBinop(spv::OpULessThanEqual, ty_bool_, e2, constU32(53u)), up, const_false_);
        branch(quot_tiny, selectU64(is_s2, up, s0), const_true_);
        branch(rcp_tiny, down, const_false_);
        branch(emitBinop(spv::OpLogicalAnd, ty_bool_, rcp_tiny, quot_tiny), selectU64(is_s1, down, s0), const_true_);
        branch(emitBinop(spv::OpIEqual, ty_bool_, e1, constU32(0u)), up, const_false_);
        branch(emitBinop(spv::OpSGreaterThanEqual, ty_bool_, diff, constU32(768u)), selectU64(is_s1, up, s0), const_true_);
        d = selectU64(emitBinop(spv::OpLogicalOr, ty_bool_, f64IsZero(s1), f64IsZero(s2)), constU64(kF64DefaultNan),
                       d);
        return {d, vcc};
    }

    // V_DIV_FIXUP_F64 (S0 quotient, S1 denominator, S2 numerator) per the ISA pseudo-code, except that the
    // overflow check is on the quotient's exponent (an inf / NaN quotient gives a signed inf).
    uint32_t SpirvEmitter::f64DivFixup(uint32_t s0, uint32_t s1, uint32_t s2)
    {
        const uint32_t sign = u64And(emitBinop(spv::OpBitwiseXor, u64Type(), s1, s2), kF64Sign);
        const uint32_t exp_diff = emitBinop(spv::OpISub, ty_u32_, f64Exp(s2), f64Exp(s1));
        uint32_t d = emitBinop(spv::OpBitwiseOr, u64Type(), sign, u64And(s0, ~kF64Sign));
        d = selectU64(emitBinop(spv::OpIEqual, ty_bool_, f64Exp(s0), constU32(0x7FFu)), u64Or(sign, kF64Inf), d);
        d = selectU64(emitBinop(spv::OpSLessThan, ty_bool_, exp_diff, constS32(-1075)), sign, d);
        d = selectU64(emitBinop(spv::OpLogicalOr, ty_bool_, f64IsInf(s1), f64IsZero(s2)), sign, d);
        d = selectU64(emitBinop(spv::OpLogicalOr, ty_bool_, f64IsZero(s1), f64IsInf(s2)), u64Or(sign, kF64Inf), d);
        const uint32_t invalid = emitBinop(
            spv::OpLogicalOr, ty_bool_, emitBinop(spv::OpLogicalAnd, ty_bool_, f64IsInf(s1), f64IsInf(s2)),
            emitBinop(spv::OpLogicalAnd, ty_bool_, f64IsZero(s1), f64IsZero(s2)));
        d = selectU64(invalid, constU64(kF64DefaultNan), d);
        d = selectU64(f64IsNan(s1), f64Quiet(s1), d);
        return selectU64(f64IsNan(s2), f64Quiet(s2), d);
    }

    // Radeon FMA NaN rules: NaN src0/src1 first (quieted), then inf * 0 (default NaN), then NaN src2, then
    // inf - inf (default NaN).
    uint32_t SpirvEmitter::f64FmaNanFixup(uint32_t a, uint32_t b, uint32_t c, uint32_t r)
    {
        r = selectU64(f64IsNan(r), constU64(kF64DefaultNan), r);
        r = selectU64(f64IsNan(c), f64Quiet(c), r);
        const uint32_t inf_zero =
            emitBinop(spv::OpLogicalOr, ty_bool_, emitBinop(spv::OpLogicalAnd, ty_bool_, f64IsInf(a), f64IsZero(b)),
                       emitBinop(spv::OpLogicalAnd, ty_bool_, f64IsZero(a), f64IsInf(b)));
        r = selectU64(inf_zero, constU64(kF64DefaultNan), r);
        r = selectU64(f64IsNan(b), f64Quiet(b), r);
        return selectU64(f64IsNan(a), f64Quiet(a), r);
    }

    std::optional<bool> SpirvEmitter::emitVectorF64(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        switch (ins.op)
        {
        case Op::v_add_f64:
        case Op::v_mul_f64:
        {
            const uint32_t a = readSrcF64(ins, 0);
            const uint32_t b = readSrcF64(ins, 1);
            const uint32_t r = f64Native2(ins.op == Op::v_add_f64 ? spv::OpFAdd : spv::OpFMul, a, b);
            writeVgprF64(ins, f64NanFixup(r, {a, b}));
            return true;
        }

        case Op::v_fma_f64:
        case Op::v_div_fmas_f64:
            return emitFmaF64(ins);

        case Op::v_min_f64:
        case Op::v_max_f64:
            writeVgprF64(ins, f64MinMax(readSrcF64(ins, 0), readSrcF64(ins, 1), ins.op == Op::v_max_f64));
            return true;

        case Op::v_ldexp_f64:
            writeVgprF64(ins, f64Ldexp(readSrcF64(ins, 0), readSrcU32(ins, 1)));
            return true;

        case Op::v_trunc_f64:
        case Op::v_ceil_f64:
        case Op::v_floor_f64:
        case Op::v_rndne_f64:
        {
            const uint32_t x = readSrcF64(ins, 0);
            const uint32_t glsl_op = ins.op == Op::v_trunc_f64   ? GLSLstd450Trunc
                                     : ins.op == Op::v_ceil_f64  ? GLSLstd450Ceil
                                     : ins.op == Op::v_floor_f64 ? GLSLstd450Floor
                                                                 : GLSLstd450RoundEven;
            writeVgprF64(ins, selectU64(f64IsNan(x), f64Quiet(x), f64Glsl1(glsl_op, x)));
            return true;
        }

        case Op::v_fract_f64:
        {
            // min(x - floor(x), the largest double below 1); infinities give the default NaN.
            const uint32_t x = readSrcF64(ins, 0);
            constexpr uint64_t kBelowOne = 0x3FEFFFFFFFFFFFFFull;
            uint32_t f = f64Native2(spv::OpFSub, x, f64Glsl1(GLSLstd450Floor, x));
            f = selectU64(emitBinop(spv::OpUGreaterThan, ty_bool_, f, constU64(kBelowOne)), constU64(kBelowOne), f);
            f = selectU64(f64IsInf(x), constU64(kF64DefaultNan), f);
            writeVgprF64(ins, selectU64(f64IsNan(x), f64Quiet(x), f));
            return true;
        }

        case Op::v_frexp_mant_f64:
        case Op::v_frexp_exp_i32_f64:
        {
            // Zero (signed), inf and NaN (quieted) are their own significand and have exponent 0.
            const uint32_t x = readSrcF64(ins, 0);
            const auto [m, e] = f64Frexp(x);
            const uint32_t special = emitBinop(spv::OpLogicalOr, ty_bool_, f64IsZero(x),
                                                emitBinop(spv::OpIEqual, ty_bool_, f64Exp(x), constU32(0x7FFu)));
            if (ins.op == Op::v_frexp_exp_i32_f64)
            {
                writeVgprU32Inst(ins, selectU32(special, constU32(0u), e));
            }
            else
            {
                writeVgprF64(ins, selectU64(f64IsNan(x), f64Quiet(x), selectU64(special, x, m)));
            }
            return true;
        }

        case Op::v_rcp_f64:
        case Op::v_rsq_f64:
        case Op::v_sqrt_f64:
            return emitRcpRsqSqrtF64(ins);

        case Op::v_cvt_f32_f64:
        {
            uint32_t u = f64ToF32Bits(readSrcF64(ins, 0));
            if (ins.clamp)
            {
                // Negative values (and -0, as unsigned) and NaN are above +inf's bits.
                u = selectU32(emitBinop(spv::OpUGreaterThan, ty_bool_, u, constU32(0x7F800000u)), constU32(0u),
                               emitGlsl2(GLSLstd450UMin, ty_u32_, u, constU32(0x3F800000u)));
            }
            writeVgprU32Inst(ins, u);
            return true;
        }

        case Op::v_cvt_f64_f32:
        {
            uint32_t u = readSrcU32(ins, 0);
            if (ins.src[0].abs)
            {
                u = emitBinop(spv::OpBitwiseAnd, ty_u32_, u, constU32(0x7FFFFFFFu));
            }
            if (ins.src[0].neg)
            {
                u = emitBinop(spv::OpBitwiseXor, ty_u32_, u, constU32(0x80000000u));
            }
            writeVgprF64(ins, f32ToF64Bits(u));
            return true;
        }

        case Op::v_cvt_f64_i32:
        case Op::v_cvt_f64_u32:
            writeVgprF64(ins, f64Bits(emitUnop(ins.op == Op::v_cvt_f64_i32 ? spv::OpConvertSToF : spv::OpConvertUToF,
                                                   f64Type(), readSrcU32(ins, 0))));
            return true;

        case Op::v_cvt_i32_f64:
        case Op::v_cvt_u32_f64:
        {
            // Truncating and saturating (infinities too); NaN gives 0. CLAMP has no effect.
            const bool is_signed = ins.op == Op::v_cvt_i32_f64;
            const uint32_t x = readSrcF64(ins, 0);
            const uint32_t lo = constU64(std::bit_cast<uint64_t>(is_signed ? -2147483648.0 : 0.0));
            const uint32_t hi = constU64(std::bit_cast<uint64_t>(is_signed ? 2147483647.0 : 4294967295.0));
            const uint32_t xf = asF64(selectU64(f64IsNan(x), constU64(0u), x));
            const uint32_t cl = emitGlsl2(GLSLstd450FMax, f64Type(), emitGlsl2(GLSLstd450FMin, f64Type(), xf, asF64(hi)),
                                           asF64(lo));
            writeVgprU32Inst(ins, emitUnop(is_signed ? spv::OpConvertFToS : spv::OpConvertFToU, ty_u32_, cl));
            return true;
        }

        case Op::v_div_scale_f64:
        {
            const auto [d, flag] = f64DivScale(readSrcF64(ins, 0), readSrcF64(ins, 1), readSrcF64(ins, 2));
            writeVgprF64(ins, d);
            writeMaskDst(ins.sdst, emitBinop(spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, exec_var_), flag));
            return true;
        }

        case Op::v_div_fixup_f64:
            writeVgprF64(ins, f64DivFixup(readSrcF64(ins, 0), readSrcF64(ins, 1), readSrcF64(ins, 2)));
            return true;

        case Op::v_trig_preop_f64:
            writeVgprF64(ins, f64TrigPreop(readSrcF64(ins, 0), readSrcU32(ins, 1)));
            return true;
        default: return std::nullopt;
        }
    }

    bool SpirvEmitter::emitFmaF64(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
        const uint32_t a = readSrcF64(ins, 0);
        const uint32_t b = readSrcF64(ins, 1);
        const uint32_t c = readSrcF64(ins, 2);
        uint32_t r = f64Fma(a, b, c);
        if (ins.op == Op::v_div_fmas_f64)
        {
            // With VCC: 2^128 * fma when src2's exponent is above 1023, else 2^-128 * fma, rounded once. Scaling the
            // rounded FMA is exact while the result is normal; otherwise the scale moves into src2 and its factor.
            const uint32_t up = emitBinop(spv::OpUGreaterThan, ty_bool_, f64Exp(c), constU32(1023u));
            const uint32_t pow = selectU64(up, constU64(0x47F0000000000000ull), constU64(0x37F0000000000000ull));
            const uint32_t mag = u64And(r, ~kF64Sign);
            const uint32_t post_ok = emitSelect(
                ty_bool_, up, emitBinop(spv::OpUGreaterThanEqual, ty_bool_, mag, constU64(0x0010000000000000ull)),
                emitBinop(spv::OpLogicalAnd, ty_bool_,
                           emitBinop(spv::OpUGreaterThanEqual, ty_bool_, mag, constU64(0x0810000000000000ull)),
                           emitBinop(spv::OpULessThan, ty_bool_, mag, constU64(kF64Inf))));
            const uint32_t scale_a = emitBinop(spv::OpLogicalNotEqual, ty_bool_, up,
                                                emitBinop(spv::OpUGreaterThanEqual, ty_bool_, f64Exp(a), f64Exp(b)));
            const uint32_t sa = selectU64(scale_a, f64Native2(spv::OpFMul, a, pow), a);
            const uint32_t sb = selectU64(scale_a, b, f64Native2(spv::OpFMul, b, pow));
            uint32_t scaled = f64Fma(sa, sb, f64Native2(spv::OpFMul, c, pow));
            scaled = selectU64(f64IsZero(scaled), u64And(r, kF64Sign), scaled);
            scaled = selectU64(post_ok, f64Native2(spv::OpFMul, r, pow), scaled);
            r = selectU64(readMask(ir::ValueRef::makeVcc()), scaled, r);
        }
        writeVgprF64(ins, f64FmaNanFixup(a, b, c, r));
        return true;
    }

    bool SpirvEmitter::emitRcpRsqSqrtF64(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
        // The hardware's approximations (ISA: 2^29 ULP; measured up to about 2^27) are not
        // reproduced: the result is the driver's double-precision one. RADV gets zeros, infinities and
        // negatives wrong and flushes denormal quotients, so those are selected here and denormal inputs
        // and outputs are rescaled by powers of two.
        const uint32_t x = readSrcF64(ins, 0);
        const uint32_t one = constU64(kF64One);
        const uint32_t sign = u64And(x, kF64Sign);
        const uint32_t neg = emitBinop(spv::OpLogicalAnd, ty_bool_, emitUnop(spv::OpLogicalNot, ty_bool_, f64IsZero(x)),
                                        emitBinop(spv::OpUGreaterThanEqual, ty_bool_, x, constU64(kF64Sign)));
        const uint32_t denorm = emitBinop(spv::OpIEqual, ty_bool_, f64Exp(x), constU32(0u));
        uint32_t r = 0;
        if (ins.op == Op::v_rcp_f64)
        {
            // |x| > 2^1022 has a denormal reciprocal: 1 / (x / 2^64) / 2^64. Denormal x: 1 / (x * 2^64) * 2^64.
            const uint32_t big = emitBinop(spv::OpUGreaterThan, ty_bool_, u64And(x, ~kF64Sign),
                                            constU64(0x7FD0000000000000ull));
            const uint32_t k = selectU64(big, constU64(0x3BF0000000000000ull),
                                          selectU64(denorm, constU64(0x43F0000000000000ull), one));
            r = f64Native2(spv::OpFMul, f64Native2(spv::OpFDiv, one, f64Native2(spv::OpFMul, x, k)), k);
            r = selectU64(f64IsInf(x), sign, r);
            r = selectU64(f64IsZero(x), u64Or(sign, kF64Inf), r);
        }
        else
        {
            // Denormal x: sqrt(x * 2^64) / 2^32.
            const uint32_t xs = selectU64(denorm, f64Native2(spv::OpFMul, x, constU64(0x43F0000000000000ull)), x);
            r = f64Glsl1(GLSLstd450Sqrt, xs);
            if (ins.op == Op::v_rsq_f64)
            {
                r = f64Native2(spv::OpFDiv, one, r);
                r = selectU64(denorm, f64Native2(spv::OpFMul, r, constU64(0x41F0000000000000ull)), r);
                r = selectU64(u64Eq(x, kF64Inf), constU64(0u), r);
                r = selectU64(f64IsZero(x), u64Or(sign, kF64Inf), r);
            }
            else
            {
                r = selectU64(denorm, f64Native2(spv::OpFMul, r, constU64(0x3DF0000000000000ull)), r);
                r = selectU64(emitBinop(spv::OpLogicalOr, ty_bool_, f64IsZero(x), u64Eq(x, kF64Inf)), x, r);
            }
            r = selectU64(neg, constU64(kF64DefaultNan), r);
        }
        writeVgprF64(ins, selectU64(f64IsNan(x), f64Quiet(x), r));
        return true;
    }
} // namespace ame::shader::emit
