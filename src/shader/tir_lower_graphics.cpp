#include "shader/tir_lowerer.hpp"

namespace ame::shader::tir::lowering
{
    uint32_t Lowerer::input(Op op, uint32_t ty, uint32_t a, uint32_t b, uint32_t c)
    {
        return fn_.add(op, typeOf(ty), cur_, {}, a, b, c);
    }

    void Lowerer::output(OutputKind kind, uint32_t slot, uint32_t comp, uint32_t value, uint32_t active, uint32_t high)
    {
        const uint32_t id = fn_.add(Op::output, kVoid, cur_, {active, value}, static_cast<uint32_t>(kind), slot, comp);
        fn_.at(id).d = high;
    }

    void Lowerer::storeVgprInit(uint32_t reg, uint32_t value)
    {
        if (reg < num_vgprs_) emitStore(v_regs_[reg], value);
    }

    void Lowerer::storeSgprInit(uint32_t reg, uint32_t value)
    {
        if (reg < num_sgprs_) emitStore(s_regs_[reg], value);
    }

    void Lowerer::gfxFetchAttributes()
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

    void Lowerer::prolog()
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
    uint32_t Lowerer::exportComponent(const ir::Instruction& ins, uint32_t c, bool as_f32_from_f16)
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

    uint32_t Lowerer::u32As(IoType t, uint32_t u)
    {
        const uint32_t ty = (t == IoType::u32) ? ty_u32_ : ((t == IoType::i32) ? ty_i32_ : ty_f32_);
        return (t == IoType::u32) ? u : emitUnop(spv::OpBitcast, ty, u);
    }

    bool Lowerer::gfxExport(const ir::Instruction& ins)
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

    uint32_t Lowerer::psAttrComponent(uint32_t attr, uint32_t chan, bool high)
    {
        if (gfx().barycentric_fallback && gfx().attributes[attr].mode != InterpMode::flat)
        {
            return psVertexComponent(attr, chan, high, 0u);
        }
        return input(Op::attr, ty_f32_, attr, chan, high ? 1u : 0u);
    }

    uint32_t Lowerer::psVertexComponent(uint32_t attr, uint32_t chan, bool high, uint32_t vertex)
    {
        return input(Op::attr_vertex, ty_f32_, attr, chan, (high ? 1u : 0u) | (vertex << 1));
    }

    // Barycentric fallback: P0 + P10 * I (p1) and P20 * J + D (p2), as the hardware evaluates them.
    uint32_t Lowerer::psInterpArith(const ir::Instruction& ins, bool second)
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

    bool Lowerer::gfxInterp(const ir::Instruction& ins)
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
    uint32_t Lowerer::emitQuadNeighbor(uint32_t val, uint32_t perm)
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
} // namespace ame::shader::tir::lowering
