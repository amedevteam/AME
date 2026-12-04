#include "shader/spirv_emitter.hpp"

namespace ame::shader::emit
{
    uint32_t SpirvEmitter::emitBoolCombine(ir::OpKind op, uint32_t a, uint32_t b)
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

    uint32_t SpirvEmitter::emitU32BitwiseCombine(ir::OpKind op, uint32_t a, uint32_t b)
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

    std::optional<bool> SpirvEmitter::emitScalarAlu(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        switch (ins.op)
        {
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
            return emitScalarMov64(ins);

        case Op::s_cmov:
            return emitScalarCmov(ins);

        case Op::s_cselect:
            return emitScalarCselect(ins);

        case Op::s_not:
            return emitScalarNot(ins);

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
            return emitScalarBitwise(ins);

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
            return emitSaveexec(ins);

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
            const uint32_t s0 = readU32(ins.src[0]);
            const uint32_t shifted = emitBinop(spv::OpShiftLeftLogical, ty_u32_, s0, constU32(sh));
            const uint32_t res = emitBinop(spv::OpIAdd, ty_u32_, shifted, readU32(ins.src[1]));
            writeSgprU32(ins.dst, res);
            // SCC: the 64-bit (S0 << N) + S1 overflows 32 bits, through the shift or the add.
            const uint32_t lost = emitBinop(spv::OpShiftRightLogical, ty_u32_, s0, constU32(32u - sh));
            emitStore(scc_var_, emitBinop(spv::OpLogicalOr, ty_bool_, emitBinop(spv::OpINotEqual, ty_bool_, lost, constU32(0u)),
                                          emitBinop(spv::OpULessThan, ty_bool_, res, shifted)));
            return true;
        }

        case Op::s_bfe_u32:
        case Op::s_bfe_i32:
        {
            const uint32_t packed = readU32(ins.src[1]);
            const uint32_t width = emitBinop(spv::OpShiftRightLogical, ty_u32_, packed, constU32(16u));
            const uint32_t res = emitBfe(readU32(ins.src[0]), packed, width, 0x7Fu, ins.op == Op::s_bfe_i32);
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
            return emitScalarBfm64(ins);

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
                     : emitCmpInt(ins.pred, ins.ctype == ir::CmpType::i32, readU32(ins.src[0]),
                                    readU32(ins.src[1]));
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
            return emitScalarWqm(ins);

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
            return emitWrexec(ins);

        case Op::s_lshl_b64:
        case Op::s_lshr_b64:
            return emitScalarShift64(ins);

        case Op::s_getpc_b64:
        {
            // PC-relative addressing only ever targets constant tables embedded after the program; model
            // the code as living at address (kCodeAddrHi << 32) | byte_offset.
            if (ins.dst.type == ir::ValueRef::Kind::sgpr)
            {
                emitStore(s_regs_[ins.dst.reg], constU32(static_cast<uint32_t>(ins.simm)));
                if (ins.dst.reg + 1u < num_sgprs_)
                {
                    emitStore(s_regs_[ins.dst.reg + 1u], constU32(kCodeAddrHi));
                }
            }
            return true;
        }
        default: return std::nullopt;
        }
    }

    bool SpirvEmitter::emitScalarMov64(const ir::Instruction& ins)
    {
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
    }

    bool SpirvEmitter::emitScalarCmov(const ir::Instruction& ins)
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

    bool SpirvEmitter::emitScalarCselect(const ir::Instruction& ins)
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

    bool SpirvEmitter::emitScalarNot(const ir::Instruction& ins)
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

    bool SpirvEmitter::emitScalarBitwise(const ir::Instruction& ins)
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

    bool SpirvEmitter::emitSaveexec(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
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

    bool SpirvEmitter::emitScalarBfm64(const ir::Instruction& ins)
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

    bool SpirvEmitter::emitScalarWqm(const ir::Instruction& ins)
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
            if (!loop_insts_.contains(&ins))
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

    bool SpirvEmitter::emitWrexec(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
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

    bool SpirvEmitter::emitScalarShift64(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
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
} // namespace ame::shader::emit
