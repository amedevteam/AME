#include "shader/tir_lowerer.hpp"

namespace ame::shader::tir::lowering
{
    // The subgroup operation a wave reduction step folds with (findWaveReductions), 0 if none fits.
    uint32_t Lowerer::reduceOp(ir::OpKind op) noexcept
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
    bool Lowerer::reductionsSupported() const
    {
        for (const auto& bb : prog_.blocks)
        {
            std::vector<uint32_t> started;
            for (const ir::Instruction& ins : bb.insts)
            {
                if (!reduction_steps_.contains(&ins))
                {
                    // A fold that is no step (a row shift) ends the chain: lowerReductionStep would start a
                    // new one at the permlane.
                    std::erase_if(started, [&](uint32_t v) { return ir::mayWriteVgpr(ins, v); });
                    continue;
                }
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
    void Lowerer::lowerReductionStep(const ir::Instruction& ins)
    {
        const bool permlane = ins.op == ir::OpKind::v_permlanex16_b32 || ins.op == ir::OpKind::v_permlane16_b32;
        const uint32_t v = permlane ? ins.src[0].reg : ins.dst.reg;
        if (std::find(reduced_vgprs_.begin(), reduced_vgprs_.end(), v) == reduced_vgprs_.end())
        {
            const uint32_t op = reduceOp(ins.op);
            const bool f32 = op == spv::OpGroupNonUniformFAdd || op == spv::OpGroupNonUniformFMin ||
                             op == spv::OpGroupNonUniformFMax;
            const uint32_t val = emitLoad(f32 ? ty_f32_ : ty_u32_, v_regs_[v]);
            if (wave64_) reduceHalves(ins, v, op, f32, val);
            else writeVgprU32(static_cast<uint16_t>(v), fn_.add(Op::reduce, f32 ? kF32 : kU32, cur_, {val}, op));
            reduced_vgprs_.push_back(v);
        }
        if (permlane)
        {
            writeVgprU32(ins.dst.reg, emitLoad(ty_u32_, v_regs_[v]));
            reduced_vgprs_.push_back(ins.dst.reg);
            if (const HalfReduction* h = halfReduction(v))
            {
                HalfReduction copy = *h;
                copy.vgpr = ins.dst.reg;
                half_reductions_.push_back(copy);
            }
        }
    }

    // Wave64: the steps fold each 32-lane half (permlanex16 stays in its half), and the program combines the
    // halves itself, reading the other half's result with v_readlane_b32 from a lane that need not run here.
    // So each half's result is kept as a value every invocation has: a reduction over the subgroup with the
    // other half's lanes giving the identity (and lanes that do not run giving it as in the wave32 form).
    void Lowerer::reduceHalves(const ir::Instruction& ins, uint32_t v, uint32_t op, bool f32, uint32_t val)
    {
        const uint32_t ident = reduceIdentity(op);
        const Type t = f32 ? kF32 : kU32;
        const uint32_t id = fn_.constant(t, ident);
        const uint32_t in_hi = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, emitWaveLaneId(), constU32(32u));
        HalfReduction h{};
        h.vgpr = v;
        h.fold = ins.op;
        h.op = op;
        h.f32 = f32;
        h.x = val;
        h.half[0] = fn_.add(Op::reduce, t, cur_, {emitSelect(typeCode(t), in_hi, id, val)}, op);
        h.half[1] = fn_.add(Op::reduce, t, cur_, {emitSelect(typeCode(t), in_hi, val, id)}, op);
        writeVgprU32(static_cast<uint16_t>(v), emitSelect(typeCode(t), in_hi, h.half[1], h.half[0]));
        half_reductions_.push_back(h);
    }

    const Lowerer::HalfReduction* Lowerer::halfReduction(uint32_t vgpr) const
    {
        for (const HalfReduction& h : half_reductions_)
        {
            if (h.vgpr == vgpr) return &h;
        }
        return nullptr;
    }

    // Wave64 v_readlane_b32 of a register reduceHalves left one value per half in (or, past the program's
    // combine, the whole wave's value in one half): the value of the lane's half whether or not it runs.
    bool Lowerer::readHalfReduction(const ir::Instruction& ins, const HalfReduction& h)
    {
        if (ins.src_count < 2u || ins.src[1].type != ir::ValueRef::Kind::imm_u32)
        {
            return fail(ins, "wave64 wave reduction read from a lane not known");
        }
        const uint32_t half = (ins.src[1].imm & 63u) >> 5;
        uint32_t value = 0;
        if (h.combined_half == kNoHalf)
        {
            value = h.half[half];
        }
        else if (h.combined_half == half)
        {
            value = fn_.add(Op::reduce, h.f32 ? kF32 : kU32, cur_, {h.x}, h.op);
        }
        else
        {
            return fail(ins, "wave64 wave reduction read from a half the program did not combine");
        }
        writeSgprU32(ins.dst, h.f32 ? emitUnop(spv::OpBitcast, ty_u32_, value) : value);
        return true;
    }

    // The program's combine of a wave64 reduction, `op v, s, v` with s the other half's result: in the lanes
    // of v's own half that gives the whole wave's value. Returns that half, kNoHalf when `ins` is no combine.
    uint32_t Lowerer::halfCombine(const ir::Instruction& ins, HalfReduction* out)
    {
        if (ins.dst.type != ir::ValueRef::Kind::vgpr || ins.src_count != 2u || ins.has_dpp8 || ins.has_dpp16 ||
            ins.has_sdwa || ins.clamp || ins.omod != 0u || ins.src[0].abs || ins.src[0].neg || ins.src[1].abs ||
            ins.src[1].neg)
        {
            return kNoHalf;
        }
        const HalfReduction* h = halfReduction(ins.dst.reg);
        if (h == nullptr || h->combined_half != kNoHalf || ins.op != h->fold) return kNoHalf;
        for (int k = 0; k < 2; ++k)
        {
            const ir::ValueRef& s = ins.src[k];
            const ir::ValueRef& r = ins.src[1 - k];
            if (s.type != ir::ValueRef::Kind::sgpr || r.type != ir::ValueRef::Kind::vgpr || r.reg != h->vgpr) continue;
            uint32_t sv = readU32(s);
            if (const Inst& si = fn_.at(sv); h->f32 && si.op == Op::spv && si.a == spv::OpBitcast) sv = si.operands[0];
            for (uint32_t o = 0; o < 2u; ++o)
            {
                if (sv != h->half[o]) continue;
                *out = *h;
                return o ^ 1u;
            }
        }
        return kNoHalf;
    }

    // Reads `val` from `src_lane` with DPP / swizzle bounds semantics: a source lane is invalid when out of
    // range or EXEC-inactive (fetch-inactive still needs it running); invalid lanes read 0 when bound_ctrl
    // is set, otherwise the destination lane keeps its value. Returns {value, write enable}.
    std::pair<uint32_t, uint32_t> Lowerer::laneFetch(uint32_t val, uint32_t src_lane, uint32_t in_range, bool fi,
                                                     bool bc)
    {
        const uint32_t safe_lane = laneAnd(src_lane, laneMask());
        const uint32_t fetched = emitShuffle(val, safe_lane);
        const uint32_t valid = emitBinop(spv::OpLogicalAnd, ty_bool_, in_range,
                                         ballotBit(fi ? const_true_ : execValue(), safe_lane));
        const uint32_t value = emitSelect(ty_u32_, valid, fetched, constU32(0u));
        uint32_t write_en = execValue();
        if (!bc) write_en = emitBinop(spv::OpLogicalAnd, ty_bool_, write_en, valid);
        return {value, write_en};
    }

    // The emitter's emitDppPrologue for the subgroup class: the source operand becomes the fetched value and
    // the write is enabled where the hardware writes.
    bool Lowerer::dppPrologue(const ir::Instruction& ins)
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

    bool Lowerer::isReduced(const ir::ValueRef& r) const
    {
        return r.type == ir::ValueRef::Kind::vgpr &&
               std::find(reduced_vgprs_.begin(), reduced_vgprs_.end(), r.reg) != reduced_vgprs_.end();
    }

    bool Lowerer::writesLds(ir::OpKind o) noexcept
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

    bool Lowerer::lowerSubgroupInstruction(const ir::Instruction& ins)
    {
        using K = ir::OpKind;
        if (reduction_steps_.contains(&ins))
        {
            lowerReductionStep(ins);
            return true;
        }
        HalfReduction combined{};
        uint32_t combined_half = kNoHalf;
        if (!half_reductions_.empty() && ins.op != K::v_readlane_b32 && ins.op != K::v_readfirstlane_b32)
        {
            combined_half = halfCombine(ins, &combined);
            std::erase_if(half_reductions_, [&](const HalfReduction& h) { return ir::mayWriteVgpr(ins, h.vgpr); });
        }
        if (!reduced_vgprs_.empty() && ins.op != K::v_readlane_b32 && ins.op != K::v_readfirstlane_b32)
        {
            std::erase_if(reduced_vgprs_, [&](uint32_t v) { return ir::mayWriteVgpr(ins, v); });
        }
        if ((ins.has_dpp8 || ins.has_dpp16) && !dppPrologue(ins)) return false;
        // The other subgroup of a split wave64 must have done its reads of what this write replaces.
        if (lds_lockstep_ && wave64_split_ && writesLds(ins.op)) ldsSync();
        under_exec_ = readsUnderExec(ins) ? execValue() : 0u;
        if (under_exec_ == const_true_) under_exec_ = 0u;
        std::string error;
        bool ok = true;
        switch (ins.op)
        {
        case K::v_readfirstlane_b32:
            if (wave64_ && isReduced(ins.src[0]))
            {
                ok = failMsg(&error, "wave64 wave reduction read by v_readfirstlane_b32");
                break;
            }
            // The register of a finished reduction holds the wave's value in every lane, and the head of a
            // descriptor waterfall is each lane's own value (its loop runs once, ResourcePlan).
            writeSgprU32(ins.dst, isReduced(ins.src[0]) || plan_.isWaterfallReadfirstlane(ins.source_offset)
                                      ? readSrcU32(ins, 0)
                                      : emitReadFirstLane(readSrcU32(ins, 0), ins.source_offset));
            break;
        case K::v_readlane_b32:
        {
            const uint32_t slot = spillSlot(ins.src[0], ins.src_count >= 2u ? &ins.src[1] : nullptr);
            if (slot != kNone)
            {
                writeSgprU32(ins.dst, slot == 0u ? constU32(0u) : readVariable(slot, cur_));
            }
            else if (const HalfReduction* h = wave64_ ? halfReduction(ins.src[0].reg) : nullptr)
            {
                ok = readHalfReduction(ins, *h);
            }
            else if (wave64_ && isReduced(ins.src[0]))
            {
                ok = failMsg(&error, "wave64 wave reduction read after its combine");
            }
            else if (isReduced(ins.src[0]))
            {
                writeSgprU32(ins.dst, readU32(ins.src[0]));
            }
            else
            {
                writeSgprU32(ins.dst, emitLaneValue(readU32(ins.src[0]), laneAnd(readU32(ins.src[1]), laneMask())));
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
                emitBinop(spv::OpIEqual, ty_bool_, emitWaveLaneId(), laneAnd(readU32(ins.src[1]), laneMask()));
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
            // Each 32-lane half of a wave64 permutes on its own (RDNA2; the oracle's cross-lane sweep).
            uint32_t src_lane = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, addr, constU32(2u)), 31u);
            if (wave64_) src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(emitWaveLaneId(), 32u), src_lane);
            const auto [value, write_en] =
                laneFetch(emitLoad(ty_u32_, v_regs_[ins.vdata]), src_lane, const_true_, false, true);
            dpp_write_en_ = write_en;
            writeVgprU32(ins.vdst, value);
            break;
        }
        case K::v_permlane16_b32:
        case K::v_permlanex16_b32:
        {
            if (ins.dst.type != ir::ValueRef::Kind::vgpr) break;
            // Lane i of each 16-lane row reads lane sel[i] of its own row (x16: of the other row of its 32
            // lanes), sel[i] the i-th nibble of {src2, src1}. OPSEL[0] is FI, OPSEL[1] BOUND_CTRL, both as DPP.
            const uint32_t lane = emitWaveLaneId();
            const uint32_t i = laneAnd(lane, 15u);
            const uint32_t word = emitSelect(ty_u32_, emitBinop(spv::OpUGreaterThanEqual, ty_bool_, i, constU32(8u)),
                                             readU32(ins.src[2]), readU32(ins.src[1]));
            const uint32_t nib_sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(i, 7u), constU32(2u));
            const uint32_t sel = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, word, nib_sh), 15u);
            uint32_t row_base = laneAnd(lane, 0xFFFFFFF0u);
            if (ins.op == K::v_permlanex16_b32) row_base = emitBinop(spv::OpBitwiseXor, ty_u32_, row_base, constU32(16u));
            const auto [value, write_en] =
                laneFetch(readU32(ins.src[0]), emitBinop(spv::OpBitwiseOr, ty_u32_, row_base, sel), const_true_,
                          (ins.vop3_opsel & 1u) != 0u, (ins.vop3_opsel & 2u) != 0u);
            dpp_write_en_ = write_en;
            writeVgprU32(ins.dst.reg, value);
            break;
        }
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
        if (combined_half != kNoHalf)
        {
            combined.combined_half = combined_half;
            half_reductions_.push_back(combined);
        }
        if (lds_lockstep_ && writesLds(ins.op)) ldsSync();
        return true;
    }

    // An lds_sync, unless one already orders this block's LDS accesses since the last of them.
    void Lowerer::ldsSync()
    {
        const auto& insts = fn_.blocks[cur_].insts;
        for (auto it = insts.rbegin(); it != insts.rend(); ++it)
        {
            const Op op = fn_.at(*it).op;
            if (op == Op::lds_sync) return;
            if (op == Op::lds_load || op == Op::lds_store || op == Op::lds_atomic || op == Op::barrier ||
                op == Op::memory_barrier || op == Op::xchg)
            {
                break;
            }
        }
        fn_.add(Op::lds_sync, kVoid, cur_);
    }
} // namespace ame::shader::tir::lowering
