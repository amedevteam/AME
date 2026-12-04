#include "shader/spirv_emitter.hpp"

namespace ame::shader::emit
{
    // Wave lane i maps to subgroup invocation i, so the runtime must dispatch with
    // requiredSubgroupSize == wave size and full subgroups.
    uint32_t SpirvEmitter::emitBallot(uint32_t b)
    {
        if (thread_ && !simt_)
        {
            const uint32_t c0 = constU32(0u);
            return makeVector(ty_u32_, {emitBallotWord(b, 0u), emitBallotWord(b, 1u), c0, c0});
        }
        requireCap(spv::CapabilityGroupNonUniform);
        requireCap(spv::CapabilityGroupNonUniformBallot);
        const uint32_t id = allocId();
        pushInst(body_, spv::OpGroupNonUniformBallot, {ty_uvec4_, id, constU32(spv::ScopeSubgroup), b});
        return id;
    }

    uint32_t SpirvEmitter::emitBallotWord(uint32_t b, uint32_t word)
    {
        if (thread_ && !simt_)
        {
            // The lane is alone in its wave, at its own position: the mask is its bit or nothing.
            if (word > (opts_.wave32 ? 0u : 1u))
            {
                return constU32(0u);
            }
            const uint32_t lane = emitWaveLaneId();
            const uint32_t bit = emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u),
                                            emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(31u)));
            uint32_t set = b;
            if (!opts_.wave32)
            {
                const uint32_t in_word =
                    emitBinop(spv::OpIEqual, ty_bool_,
                               emitBinop(spv::OpShiftRightLogical, ty_u32_, lane, constU32(5u)), constU32(word));
                set = emitBinop(spv::OpLogicalAnd, ty_bool_, b, in_word);
            }
            return emitSelect(ty_u32_, set, bit, constU32(0u));
        }
        const uint32_t bal = emitBallot(b);
        const uint32_t id = allocId();
        pushInst(body_, spv::OpCompositeExtract, {ty_u32_, id, bal, word});
        return id;
    }

    uint32_t SpirvEmitter::emitAny(uint32_t b)
    {
        if (thread_ && !simt_)
        {
            return b;
        }
        requireCap(spv::CapabilityGroupNonUniform);
        requireCap(spv::CapabilityGroupNonUniformVote);
        const uint32_t id = allocId();
        pushInst(body_, spv::OpGroupNonUniformAny, {ty_bool_, id, constU32(spv::ScopeSubgroup), b});
        return id;
    }

    uint32_t SpirvEmitter::emitShuffle(uint32_t ty, uint32_t val, uint32_t lane)
    {
        if (dual_)
        {
            // Every shuffle the ISA offers (DPP, permlane, ds_swizzle / ds_[b]permute) stays inside its
            // 32-lane half, i.e. inside one bank.
            lane = emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(31u));
        }
        requireCap(spv::CapabilityGroupNonUniform);
        requireCap(spv::CapabilityGroupNonUniformShuffle);
        const uint32_t id = allocId();
        pushInst(body_, spv::OpGroupNonUniformShuffle, {ty, id, constU32(spv::ScopeSubgroup), val, lane});
        return id;
    }

    uint32_t SpirvEmitter::emitBroadcast(uint32_t val, uint32_t lane)
    {
        if (thread_ && !simt_)
        {
            return val;
        }
        requireCap(spv::CapabilityGroupNonUniform);
        requireCap(spv::CapabilityGroupNonUniformBallot);
        const uint32_t id = allocId();
        pushInst(body_, spv::OpGroupNonUniformBroadcast,
                  {ty_u32_, id, constU32(spv::ScopeSubgroup), val, lane});
        return id;
    }

    // Lane of the first EXEC-active lane, or 0 when EXEC == 0 (v_readfirstlane_b32 semantics).
    uint32_t SpirvEmitter::emitFirstActiveLane()
    {
        if (thread_ && !simt_)
        {
            return emitWaveLaneId(); // the only lane there is
        }
        if (dual_)
        {
            const uint32_t lo = waveMaskWord(false, 0u);
            const uint32_t hi = waveMaskWord(false, 1u);
            const uint32_t hi_lane = emitBinop(spv::OpIAdd, ty_u32_, emitGlsl1(GLSLstd450FindILsb, ty_u32_, hi),
                                                constU32(32u));
            const uint32_t hi_or_0 = emitSelect(ty_u32_, emitBinop(spv::OpINotEqual, ty_bool_, hi, constU32(0u)),
                                                 hi_lane, constU32(0u));
            return emitSelect(ty_u32_, emitBinop(spv::OpINotEqual, ty_bool_, lo, constU32(0u)),
                               emitGlsl1(GLSLstd450FindILsb, ty_u32_, lo), hi_or_0);
        }
        const uint32_t ex = emitLoad(ty_bool_, exec_var_);
        const uint32_t lsb = allocId();
        pushInst(body_, spv::OpGroupNonUniformBallotFindLSB,
                  {ty_u32_, lsb, constU32(spv::ScopeSubgroup), emitBallot(ex)});
        return emitSelect(ty_u32_, emitAny(ex), lsb, constU32(0u));
    }

    // Removes `if (true)` selections whose merge block has no other predecessor: the EXEC guards of
    // instructions that run with EXEC known set.
    void SpirvEmitter::foldTrueSelections()
    {
        struct Inst
        {
            size_t at;
            uint16_t op;
            uint16_t wc;
        };
        std::vector<Inst> insts;
        for (size_t i = 0; i < body_.size();)
        {
            const uint16_t wc = static_cast<uint16_t>(body_[i] >> 16);
            insts.push_back({i, static_cast<uint16_t>(body_[i] & 0xFFFFu), wc});
            i += std::max<uint16_t>(wc, 1u);
        }
        std::unordered_map<uint32_t, uint32_t> refs;
        std::unordered_map<uint32_t, size_t> label_at;
        for (size_t k = 0; k < insts.size(); ++k)
        {
            const uint32_t* w = &body_[insts[k].at];
            switch (insts[k].op)
            {
            case spv::OpLabel:
                label_at[w[1]] = k;
                break;
            case spv::OpBranch:
            case spv::OpSelectionMerge:
                ++refs[w[1]];
                break;
            case spv::OpLoopMerge:
                ++refs[w[1]];
                ++refs[w[2]];
                break;
            case spv::OpBranchConditional:
                ++refs[w[2]];
                ++refs[w[3]];
                break;
            case spv::OpSwitch:
                ++refs[w[2]];
                for (uint32_t o = 4; o < insts[k].wc; o += 2u) ++refs[w[o]];
                break;
            case spv::OpPhi:
                for (uint32_t o = 4; o < insts[k].wc; o += 2u) refs[w[o]] += 2u; // never folded
                break;
            default:
                break;
            }
        }
        std::vector<bool> dead(insts.size(), false);
        bool any = false;
        for (size_t k = 0; k + 2u < insts.size(); ++k)
        {
            if (insts[k].op != spv::OpSelectionMerge || insts[k + 1u].op != spv::OpBranchConditional ||
                insts[k + 1u].wc != 4u || insts[k + 2u].op != spv::OpLabel)
            {
                continue;
            }
            const uint32_t merge = body_[insts[k].at + 1u];
            const uint32_t* br = &body_[insts[k + 1u].at];
            const uint32_t then_lbl = body_[insts[k + 2u].at + 1u];
            if (br[1] != const_true_ || br[2] != then_lbl || br[3] != merge || refs[then_lbl] != 1u ||
                refs[merge] != 3u)
            {
                continue;
            }
            const auto it = label_at.find(merge);
            if (it == label_at.end() || it->second == 0u) continue;
            const size_t m = it->second;
            if (insts[m - 1u].op != spv::OpBranch || body_[insts[m - 1u].at + 1u] != merge) continue;
            dead[k] = dead[k + 1u] = dead[k + 2u] = dead[m - 1u] = dead[m] = true;
            any = true;
        }
        if (!any) return;
        std::vector<uint32_t> out;
        out.reserve(body_.size());
        for (size_t k = 0; k < insts.size(); ++k)
        {
            if (dead[k]) continue;
            out.insert(out.end(), body_.begin() + static_cast<std::ptrdiff_t>(insts[k].at),
                       body_.begin() + static_cast<std::ptrdiff_t>(insts[k].at + insts[k].wc));
        }
        body_ = std::move(out);
    }

    // SGPRs a scalar instruction writes.
    std::pair<uint32_t, uint32_t> SpirvEmitter::scalarWrites(const ir::Instruction& ins) noexcept
    {
        if (ins.op == ir::OpKind::s_load || ins.op == ir::OpKind::s_buffer_load)
        {
            return {ins.sdata, ins.data_dwords};
        }
        if (ins.dst.type != ir::ValueRef::Kind::sgpr)
        {
            return {0u, 0u};
        }
        const bool wide = ins.op == ir::OpKind::s_mov_b64 || ins.op == ir::OpKind::s_getpc_b64 ||
                          ins.op == ir::OpKind::s_lshl_b64 || ins.op == ir::OpKind::s_lshr_b64 ||
                          ins.op == ir::OpKind::s_bfm_b64;
        return {ins.dst.reg, std::max<uint32_t>(ins.dst.dwords, wide ? 2u : 1u)};
    }

    bool SpirvEmitter::needsSgprMask(uint32_t reg) const noexcept
    {
        return reg < mask_read_sgprs_.size() && mask_read_sgprs_[reg];
    }

    // SGPRs whose lane-mask view (s_mask_) can reach a mask consumer: v_cndmask / carry-in selectors and
    // EXEC / VCC writes, through the SALU logic that copies mask views. Only those SGPRs allocate and
    // maintain s_mask_ variables, avoiding dead bit-extract refreshes on integer SGPRs.
    //
    // On native (non-dual) targets s_regs_ already holds all lane bits, so s_mask_[r] is purely an
    // optimization: we drop it for SGPRs heavily written by integer ALU/SMEM where eager refresh costs more
    // than lazy bit extraction at readMask() sites.
    void SpirvEmitter::findMaskReadSgprs()
    {
        using Op = ir::OpKind;
        mask_read_sgprs_.assign(128u, false);
        auto is_mask_logic = [](Op op) {
            return op == Op::s_mov || op == Op::s_mov_b64 || op == Op::s_cmov || op == Op::s_cselect ||
                   op == Op::s_not || (op >= Op::s_and && op <= Op::s_xnor);
        };
        auto is_full_mask = [&](const ir::Instruction& ins) {
            if (ins.op == Op::s_mov) return opts_.wave32;
            if (ins.op == Op::s_mov_b64) return true;
            return opts_.wave32 || ins.dst.dwords >= 2u;
        };
        auto is_saveexec_or_wrexec = [](Op op) {
            return (op >= Op::s_and_saveexec && op <= Op::s_orn1_saveexec) ||
                   op == Op::s_andn2_wrexec || op == Op::s_andn1_wrexec;
        };
        auto add = [&](const ir::ValueRef& r, bool& changed) {
            if (r.type != ir::ValueRef::Kind::sgpr || r.reg >= 128u) return;
            if (!mask_read_sgprs_[r.reg])
            {
                mask_read_sgprs_[r.reg] = true;
                changed = true;
            }
            // On dual-bank wave64, keep the conservative 2-dword pair coverage if a wide ref appears.
            if (dual_ && !opts_.wave32 && r.reg + 1u < 128u && !mask_read_sgprs_[r.reg + 1u])
            {
                mask_read_sgprs_[r.reg + 1u] = true;
                changed = true;
            }
        };
        auto is_marked = [&](const ir::ValueRef& r) {
            return r.type == ir::ValueRef::Kind::sgpr && r.reg < 128u && mask_read_sgprs_[r.reg];
        };

        for (bool changed = true; changed;)
        {
            changed = false;
            for (const auto& bb : prog_.blocks)
            {
                for (const auto& ins : bb.insts)
                {
                    const bool selector = ins.op == Op::v_cndmask || ins.op == Op::v_add_co_ci_u32 ||
                                          ins.op == Op::v_sub_co_ci_u32 || ins.op == Op::v_subrev_co_ci_u32;
                    if (selector && ins.src_count > 2u)
                    {
                        add(ins.src[2], changed);
                        continue;
                    }
                    if (is_saveexec_or_wrexec(ins.op) && ins.src_count > 0u)
                    {
                        add(ins.src[0], changed);
                        continue;
                    }
                    if (is_mask_logic(ins.op) && is_full_mask(ins) &&
                        (ins.dst.isMaskSpecial() || is_marked(ins.dst)))
                    {
                        for (uint8_t i = 0; i < ins.src_count; ++i) add(ins.src[i], changed);
                        if (ins.op == Op::s_cmov) add(ins.dst, changed);
                    }
                }
            }
        }

        if (dual_) return;

        // Profitability filter on native targets where s_regs_ already holds the full wave mask:
        // compare eager s_mask_ maintenance cost against lazy maskBitFromWords() at readMask() sites.
        std::array<uint32_t, 128> bool_w{};
        std::array<uint32_t, 128> bitop_w{};
        std::array<uint32_t, 128> refresh_w{};
        for (const auto& bb : prog_.blocks)
        {
            for (const auto& ins : bb.insts)
            {
                if (ins.sdst.type == ir::ValueRef::Kind::sgpr && ins.sdst.reg < 128u)
                {
                    ++bool_w[ins.sdst.reg];
                }
                if (is_saveexec_or_wrexec(ins.op))
                {
                    if (ins.dst.type == ir::ValueRef::Kind::sgpr && ins.dst.reg < 128u)
                    {
                        ++bool_w[ins.dst.reg];
                    }
                    continue;
                }
                if (is_mask_logic(ins.op) && is_full_mask(ins) &&
                    ins.dst.type == ir::ValueRef::Kind::sgpr && ins.dst.reg < 128u)
                {
                    const bool mov_imm = (ins.op == Op::s_mov || ins.op == Op::s_mov_b64) &&
                                         !(ins.src[0].isMaskSpecial() ||
                                           ins.src[0].type == ir::ValueRef::Kind::sgpr);
                    if (mov_imm)
                    {
                        ++refresh_w[ins.dst.reg];
                    }
                    else
                    {
                        ++bitop_w[ins.dst.reg];
                        for (uint8_t i = 0; i < ins.src_count; ++i)
                        {
                            if (ins.src[i].isMaskSpecial())
                            {
                                ++bool_w[ins.dst.reg];
                                break;
                            }
                        }
                    }
                    continue;
                }
                const auto [first, count] =
                    (ins.op == Op::v_readfirstlane_b32 || ins.op == Op::v_readlane_b32)
                        ? std::pair<uint32_t, uint32_t>{ins.dst.reg, 1u}
                        : scalarWrites(ins);
                for (uint32_t r = first; r < first + count && r < 128u; ++r)
                {
                    ++refresh_w[r];
                    if (!opts_.wave32 && r > 0u) ++refresh_w[r - 1u];
                }
            }
        }

        const uint32_t extract_cost = opts_.wave32 ? 3u : 6u;
        for (bool changed = true; changed;)
        {
            changed = false;
            std::array<uint32_t, 128> mask_r{};
            for (const auto& bb : prog_.blocks)
            {
                for (const auto& ins : bb.insts)
                {
                    const bool selector = ins.op == Op::v_cndmask || ins.op == Op::v_add_co_ci_u32 ||
                                          ins.op == Op::v_sub_co_ci_u32 || ins.op == Op::v_subrev_co_ci_u32;
                    if (selector && ins.src_count > 2u && ins.src[2].type == ir::ValueRef::Kind::sgpr &&
                        ins.src[2].reg < 128u)
                    {
                        ++mask_r[ins.src[2].reg];
                        continue;
                    }
                    if (is_saveexec_or_wrexec(ins.op) && ins.src_count > 0u &&
                        ins.src[0].type == ir::ValueRef::Kind::sgpr && ins.src[0].reg < 128u)
                    {
                        ++mask_r[ins.src[0].reg];
                        continue;
                    }
                    if (is_mask_logic(ins.op) && is_full_mask(ins) &&
                        (ins.dst.isMaskSpecial() || is_marked(ins.dst)))
                    {
                        for (uint8_t i = 0; i < ins.src_count; ++i)
                        {
                            if (ins.src[i].type == ir::ValueRef::Kind::sgpr && ins.src[i].reg < 128u)
                            {
                                ++mask_r[ins.src[i].reg];
                            }
                        }
                        if (ins.op == Op::s_cmov && ins.dst.type == ir::ValueRef::Kind::sgpr &&
                            ins.dst.reg < 128u)
                        {
                            ++mask_r[ins.dst.reg];
                        }
                    }
                }
            }

            for (uint32_t r = 0; r < 128u; ++r)
            {
                if (!mask_read_sgprs_[r]) continue;
                const uint64_t keep_cost =
                    static_cast<uint64_t>(refresh_w[r]) * (extract_cost + 1u) +
                    static_cast<uint64_t>(bitop_w[r]) * 2u;
                const uint64_t drop_cost =
                    static_cast<uint64_t>(mask_r[r]) * extract_cost +
                    static_cast<uint64_t>(bool_w[r]) * 3u;
                if (mask_r[r] == 0u || keep_cost > drop_cost)
                {
                    mask_read_sgprs_[r] = false;
                    changed = true;
                }
            }
        }
    }

    // Per-lane SGPRs: waterfall heads and what scalar code derives from them (flow-insensitive).
    void SpirvEmitter::findLaneVaryingSgprs()
    {
        lane_sgprs_.assign(128u, false);
        auto tainted = [&](const ir::ValueRef& r) {
            if (r.type == ir::ValueRef::Kind::scc) return lane_scc_;
            if (r.type != ir::ValueRef::Kind::sgpr) return false;
            for (uint32_t d = 0; d < std::max<uint32_t>(1u, r.dwords); ++d)
            {
                if (r.reg + d < lane_sgprs_.size() && lane_sgprs_[r.reg + d]) return true;
            }
            return false;
        };
        for (bool changed = true; changed;)
        {
            changed = false;
            for (const auto& bb : prog_.blocks)
            {
                for (const auto& ins : bb.insts)
                {
                    bool lane = ins.op == ir::OpKind::v_readfirstlane_b32 &&
                                plan_.isWaterfallReadfirstlane(ins.source_offset);
                    if (!lane && isScalarOp(ins.op))
                    {
                        for (uint8_t i = 0; i < ins.src_count; ++i) lane = lane || tainted(ins.src[i]);
                        if (ins.op == ir::OpKind::s_load || ins.op == ir::OpKind::s_buffer_load)
                        {
                            lane = lane || tainted(ir::ValueRef::makeSgpr(ins.sbase, 2u));
                        }
                        if (lane && !keepsScc(ins.op) && !lane_scc_)
                        {
                            lane_scc_ = true;
                            changed = true;
                        }
                    }
                    if (!lane) continue;
                    const auto [first, count] = ins.op == ir::OpKind::v_readfirstlane_b32
                                                    ? std::pair<uint32_t, uint32_t>{ins.dst.reg, 1u}
                                                    : scalarWrites(ins);
                    for (uint32_t r = first; r < first + count && r < lane_sgprs_.size(); ++r)
                    {
                        if (!lane_sgprs_[r])
                        {
                            lane_sgprs_[r] = true;
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    bool SpirvEmitter::bankUniform(const ir::Instruction& ins) const
    {
        if (!isScalarOp(ins.op) || lane_scc_ ||
            (ins.op >= ir::OpKind::s_and_saveexec && ins.op <= ir::OpKind::s_orn1_saveexec) ||
            ins.op == ir::OpKind::s_andn2_wrexec || ins.op == ir::OpKind::s_andn1_wrexec)
        {
            return false;
        }
        auto varies = [&](const ir::ValueRef& r) {
            if (r.isMaskSpecial() || r.type == ir::ValueRef::Kind::vccz ||
                r.type == ir::ValueRef::Kind::execz)
            {
                return true;
            }
            if (r.type != ir::ValueRef::Kind::sgpr) return false;
            for (uint32_t d = 0; d < std::max<uint32_t>(1u, r.dwords); ++d)
            {
                if (r.reg + d < lane_sgprs_.size() && lane_sgprs_[r.reg + d]) return true;
            }
            return false;
        };
        if (varies(ins.dst)) return false;
        for (uint8_t i = 0; i < ins.src_count; ++i)
        {
            if (varies(ins.src[i])) return false;
        }
        if ((ins.op == ir::OpKind::s_load || ins.op == ir::OpKind::s_buffer_load) &&
            varies(ir::ValueRef::makeSgpr(ins.sbase, 2u)))
        {
            return false;
        }
        const auto [first, count] = scalarWrites(ins);
        for (uint32_t r = first; r < first + count; ++r)
        {
            if (r < lane_sgprs_.size() && lane_sgprs_[r]) return false;
        }
        return true;
    }

    // After a bank-0-only scalar instruction: bank 1 takes its SGPRs (and their lane-mask views), SCC, M0.
    void SpirvEmitter::copyScalarResults(const ir::Instruction& ins)
    {
        const auto [first, count] = scalarWrites(ins);
        const uint32_t end = std::min<uint32_t>(first + count, num_sgprs_);
        for (uint32_t r = first; r < end; ++r)
        {
            emitStore(other_.s[r], emitLoad(ty_u32_, s_regs_[r]));
        }
        if (!keepsScc(ins.op))
        {
            emitStore(other_.scc, emitLoad(ty_bool_, scc_var_));
        }
        if (ins.dst.type == ir::ValueRef::Kind::m0)
        {
            emitStore(other_.m0, emitLoad(ty_u32_, m0_var_));
        }
        selectBank(1u);
        for (uint32_t r = first; r < end; ++r)
        {
            refreshSgprMask(r);
        }
        selectBank(0u);
    }

    // A guest wave64 is one 32-wide subgroup whose invocation i carries lanes i (bank 0) and i + 32 (bank 1).
    // Each instruction is emitted once per bank against that bank's registers. Values one bank needs from
    // the other (the other half of a mask, a lane read across halves) are read in a prefix placed before
    // both passes, so they are the instruction's inputs; results each bank computes for its own half (a mask
    // SGPR word, SCC from a wave-wide any) are copied across after both passes.
    uint32_t SpirvEmitter::dualGuestInvocations() const noexcept
    {
        return std::max<uint32_t>(1u, opts_.workgroup_size[0]) * std::max<uint32_t>(1u, opts_.workgroup_size[1]) *
               std::max<uint32_t>(1u, opts_.workgroup_size[2]);
    }

    // Flat thread id of this bank's lane within the guest workgroup: wave * 64 + bank * 32 + lane.
    uint32_t SpirvEmitter::emitGuestThreadId()
    {
        const uint32_t wave = emitLoad(ty_u32_, dual_wave_var_);
        uint32_t t = emitBinop(spv::OpBitwiseOr, ty_u32_,
                                emitBinop(spv::OpShiftLeftLogical, ty_u32_, wave, constU32(6u)), emitBankLane());
        if (bank_ != 0u)
        {
            t = emitBinop(spv::OpBitwiseOr, ty_u32_, t, constU32(32u));
        }
        return t;
    }

    void SpirvEmitter::allocBankRegisters()
    {
        auto var = [&](uint32_t ptr_ty, uint32_t init) {
            const uint32_t id = allocId();
            pushInst(func_vars_, spv::OpVariable, {ptr_ty, id, spv::StorageClassFunction, init});
            return id;
        };
        const uint32_t c0 = constU32(0u);
        other_.v.resize(num_vgprs_);
        other_.pending_vgpr_orig.assign(num_vgprs_, 0u);
        other_.pending_vgpr_list.clear();
        for (auto& id : other_.v)
        {
            id = var(ty_ptr_fn_u32_, c0);
        }
        other_.s.resize(num_sgprs_);
        other_.smask.assign(num_sgprs_, 0u);
        for (uint32_t i = 0; i < num_sgprs_; ++i)
        {
            other_.s[i] = var(ty_ptr_fn_u32_, c0);
            if (needsSgprMask(i))
            {
                other_.smask[i] = var(ty_ptr_fn_bool_, const_false_);
            }
        }
        other_.vcc = var(ty_ptr_fn_bool_, const_false_);
        other_.exec = var(ty_ptr_fn_bool_, const_true_);
        other_.scc = var(ty_ptr_fn_bool_, const_false_);
        other_.m0 = var(ty_ptr_fn_u32_, c0);
    }

    void SpirvEmitter::selectBank(uint32_t bank)
    {
        if (bank == bank_)
        {
            return;
        }
        std::swap(v_regs_, other_.v);
        std::swap(pending_vgpr_orig_, other_.pending_vgpr_orig);
        std::swap(pending_vgpr_list_, other_.pending_vgpr_list);
        std::swap(s_regs_, other_.s);
        std::swap(s_mask_, other_.smask);
        std::swap(vcc_var_, other_.vcc);
        std::swap(exec_var_, other_.exec);
        std::swap(scc_var_, other_.scc);
        std::swap(m0_var_, other_.m0);
        bank_ = bank;
    }

    // Word w of the wave's EXEC or VCC mask.
    uint32_t SpirvEmitter::waveMaskWord(bool vcc, uint32_t w)
    {
        auto own = [&] {
            return emitBallotWord(emitLoad(ty_bool_, vcc ? vcc_var_ : exec_var_), dual_ ? 0u : w);
        };
        if (!dual_ || w == bank_)
        {
            return own();
        }
        return otherBankValue(own);
    }

    // EXEC / VCC != 0 over the whole wave.
    uint32_t SpirvEmitter::waveAnyMask(bool vcc)
    {
        auto own = [&] { return emitAny(emitLoad(ty_bool_, vcc ? vcc_var_ : exec_var_)); };
        const uint32_t mine = own();
        if (!dual_)
        {
            return mine;
        }
        return emitBinop(spv::OpLogicalOr, ty_bool_, mine, otherBankValue(own));
    }

    // SCC = any lane of `b` set, over the whole wave.
    void SpirvEmitter::storeSccAny(uint32_t b)
    {
        emitStore(scc_var_, emitAny(b));
        if (dual_)
        {
            merge_scc_ = true;
        }
    }

    // v_readlane / v_readfirstlane of a uniform lane; `own` / `other` are the source in this / the other bank.
    uint32_t SpirvEmitter::readWaveLane(uint32_t own, uint32_t other, uint32_t lane)
    {
        if (!dual_)
        {
            return emitBroadcast(own, lane);
        }
        const uint32_t in_own = emitBinop(spv::OpIEqual, ty_bool_,
                                           emitBinop(spv::OpShiftRightLogical, ty_u32_, lane, constU32(5u)),
                                           constU32(bank_));
        return emitBroadcast(emitSelect(ty_u32_, in_own, own, other),
                              emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(31u)));
    }

    void SpirvEmitter::emitBankMerges()
    {
        for (const auto& [reg, from] : bank_merges_)
        {
            const uint32_t src = (from == bank_) ? s_regs_[reg] : other_.s[reg];
            const uint32_t dst = (from == bank_) ? other_.s[reg] : s_regs_[reg];
            emitStore(dst, emitLoad(ty_u32_, src));
        }
        if (merge_scc_)
        {
            const uint32_t any = emitBinop(spv::OpLogicalOr, ty_bool_, emitLoad(ty_bool_, scc_var_),
                                            emitLoad(ty_bool_, other_.scc));
            emitStore(scc_var_, any);
            emitStore(other_.scc, any);
        }
        bank_merges_.clear();
        merge_scc_ = false;
    }

    // Per-lane bit of a wave mask held as (lo, hi) dwords.
    uint32_t SpirvEmitter::maskBitFromWords(uint32_t lo, uint32_t hi)
    {
        if (dual_)
        {
            const uint32_t word = (bank_ == 0u) ? lo : hi;
            const uint32_t bit = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                            emitBinop(spv::OpShiftRightLogical, ty_u32_, word, emitBankLane()),
                                            constU32(1u));
            return emitBinop(spv::OpINotEqual, ty_bool_, bit, constU32(0u));
        }
        const uint32_t lane = emitWaveLaneId();
        uint32_t word = lo;
        if (!opts_.wave32)
        {
            const uint32_t is_hi = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, lane, constU32(32u));
            word = emitSelect(ty_u32_, is_hi, hi, lo);
        }
        const uint32_t sh = emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(31u));
        const uint32_t bit = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                        emitBinop(spv::OpShiftRightLogical, ty_u32_, word, sh), constU32(1u));
        return emitBinop(spv::OpINotEqual, ty_bool_, bit, constU32(0u));
    }

    // Recomputes the per-lane mask view of SGPR r (and of r-1, whose wave64 high dword is r).
    void SpirvEmitter::refreshSgprMask(uint32_t r)
    {
        auto refresh = [&](uint32_t base) {
            if (base >= num_sgprs_ || s_mask_[base] == 0u)
            {
                return;
            }
            const uint32_t lo = emitLoad(ty_u32_, s_regs_[base]);
            const uint32_t hi = (!opts_.wave32 && base + 1u < num_sgprs_)
                                    ? emitLoad(ty_u32_, s_regs_[base + 1u])
                                    : constU32(0u);
            emitStore(s_mask_[base], maskBitFromWords(lo, hi));
        };
        refresh(r);
        if (!opts_.wave32 && r > 0u)
        {
            refresh(r - 1u);
        }
    }

    // Writes a full wave mask given as (lo, hi) dwords to an SGPR (pair) or to EXEC/VCC.
    void SpirvEmitter::writeMaskWords(const ir::ValueRef& dst, uint32_t lo, uint32_t hi)
    {
        if (dst.type == ir::ValueRef::Kind::sgpr)
        {
            emitStore(s_regs_[dst.reg], lo);
            const bool pair = !opts_.wave32 && dst.dwords >= 2u && dst.reg + 1u < num_sgprs_;
            if (pair)
            {
                emitStore(s_regs_[dst.reg + 1u], hi);
            }
            refreshSgprMask(pair ? dst.reg + 1u : dst.reg);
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

    uint32_t SpirvEmitter::readMask(const ir::ValueRef& ref)
    {
        switch (ref.type)
        {
        case ir::ValueRef::Kind::exec_lo:
            return emitLoad(ty_bool_, exec_var_);
        case ir::ValueRef::Kind::vcc_lo:
            return emitLoad(ty_bool_, vcc_var_);
        case ir::ValueRef::Kind::sgpr:
            if (s_mask_[ref.reg] != 0u)
            {
                return emitLoad(ty_bool_, s_mask_[ref.reg]);
            }
            return maskBitFromWords(readU32(ref), opts_.wave32 ? constU32(0u) : readU32Hi(ref));
        case ir::ValueRef::Kind::scc:
            return emitLoad(ty_bool_, scc_var_);
        case ir::ValueRef::Kind::vccz:
            return emitUnop(spv::OpLogicalNot, ty_bool_, waveAnyMask(true));
        case ir::ValueRef::Kind::execz:
            // simt_: an EXEC-skip branch stays per thread. A thread whose bit is clear has nothing to do in
            // the region (findExecTrue relies on that), and the threads that do enter are the lanes EXEC
            // holds, which is all the subgroup operations in there may see.
            if (simt_)
            {
                return emitUnop(spv::OpLogicalNot, ty_bool_, emitLoad(ty_bool_, exec_var_));
            }
            return emitUnop(spv::OpLogicalNot, ty_bool_, waveAnyMask(false));
        case ir::ValueRef::Kind::imm_u32:
            if (ref.imm == 0u || ref.imm == 0xFFFFFFFFu)
            {
                return (ref.imm != 0u) ? const_true_ : const_false_;
            }
            return maskBitFromWords(constU32(ref.imm), readU32Hi(ref));
        default:
            return const_false_;
        }
    }

    void SpirvEmitter::writeMaskDst(const ir::ValueRef& dst, uint32_t bval)
    {
        if (dst.type == ir::ValueRef::Kind::exec_lo)
        {
            emitStore(exec_var_, bval);
        }
        else if (dst.type == ir::ValueRef::Kind::vcc_lo)
        {
            emitStore(vcc_var_, bval);
        }
        else if (dst.type == ir::ValueRef::Kind::sgpr)
        {
            // The SGPR(s) hold the wave mask bits; s_mask_ keeps the exact per-lane predicate.
            if (dual_)
            {
                // Each bank has its own half of the mask; the other bank's copy gets it after both passes.
                const uint32_t reg = dst.reg + bank_;
                if (reg < num_sgprs_)
                {
                    emitStore(s_regs_[reg], emitBallotWord(bval, 0u));
                    bank_merges_.push_back({reg, bank_});
                }
                if (s_mask_[dst.reg] != 0u)
                {
                    emitStore(s_mask_[dst.reg], bval);
                }
                return;
            }
            emitStore(s_regs_[dst.reg], emitBallotWord(bval, 0u));
            if (!opts_.wave32 && dst.reg + 1u < num_sgprs_)
            {
                emitStore(s_regs_[dst.reg + 1u], emitBallotWord(bval, 1u));
            }
            if (s_mask_[dst.reg] != 0u)
            {
                emitStore(s_mask_[dst.reg], bval);
            }
        }
    }

    uint32_t SpirvEmitter::emitWaveLaneId()
    {
        if (dual_)
        {
            const uint32_t lane = emitBankLane();
            return (bank_ == 0u) ? lane : emitBinop(spv::OpBitwiseOr, ty_u32_, lane, constU32(32u));
        }
        if (!hasWorkgroupBuiltins())
        {
            // Vertices and fragments have no position in a wave of their own: lane 0.
            return thread_ ? constU32(0u) : emitLoad(ty_u32_, gfx_subgroup_lane_var_);
        }
        const uint32_t lid = emitLoad(ty_uvec3_, local_id_var_);
        const uint32_t lx = allocId();
        pushInst(body_, spv::OpCompositeExtract, {ty_u32_, lx, lid, 0u});
        uint32_t flat_tid = lx;
        const uint32_t wx = std::max<uint32_t>(1u, opts_.workgroup_size[0]);
        const uint32_t wy = std::max<uint32_t>(1u, opts_.workgroup_size[1]);
        const uint32_t wz = std::max<uint32_t>(1u, opts_.workgroup_size[2]);
        if (wy > 1u || wz > 1u)
        {
            const uint32_t ly = allocId();
            pushInst(body_, spv::OpCompositeExtract, {ty_u32_, ly, lid, 1u});
            flat_tid = emitBinop(spv::OpIAdd, ty_u32_, flat_tid,
                                  emitBinop(spv::OpIMul, ty_u32_, ly, constU32(wx)));
            if (wz > 1u)
            {
                const uint32_t lz = allocId();
                pushInst(body_, spv::OpCompositeExtract, {ty_u32_, lz, lid, 2u});
                flat_tid = emitBinop(spv::OpIAdd, ty_u32_, flat_tid,
                                      emitBinop(spv::OpIMul, ty_u32_, lz, constU32(wx * wy)));
            }
        }
        // A half wave (wave64LaneLocal) is lanes 0-31 of a wave whose upper half was not launched.
        const uint32_t lane_mask = (opts_.wave32 || half_wave_) ? 31u : 63u;
        return emitBinop(spv::OpBitwiseAnd, ty_u32_, flat_tid, constU32(lane_mask));
    }

    void SpirvEmitter::emitBankProlog()
    {
        if (user_data_var_ != 0u)
        {
            loadUserData();
        }
        if (isGraphics())
        {
            gfxProlog();
            return;
        }
        // Initialize v0..v2 from gl_LocalInvocationID
        std::array<uint32_t, 3> local_xyz{};
        uint32_t init_exec = const_true_;
        if (dual_)
        {
            // The guest id of this bank's lane, decomposed over the guest workgroup shape. Lanes past the
            // end of a partial last wave start inactive, as on the hardware.
            const uint32_t t = emitGuestThreadId();
            const uint32_t wx = std::max<uint32_t>(1u, opts_.workgroup_size[0]);
            const uint32_t wy = std::max<uint32_t>(1u, opts_.workgroup_size[1]);
            const uint32_t x = (wx == 1u) ? constU32(0u) : emitBinop(spv::OpUMod, ty_u32_, t, constU32(wx));
            const uint32_t txy = (wx == 1u) ? t : emitBinop(spv::OpUDiv, ty_u32_, t, constU32(wx));
            const uint32_t y = (wy == 1u) ? constU32(0u) : emitBinop(spv::OpUMod, ty_u32_, txy, constU32(wy));
            const uint32_t z = (wy == 1u) ? txy : emitBinop(spv::OpUDiv, ty_u32_, txy, constU32(wy));
            const uint32_t y_val = (opts_.workgroup_size[1] <= 1u && opts_.workgroup_size[2] <= 1u)
                                       ? constU32(0u)
                                       : y;
            const uint32_t z_val = (opts_.workgroup_size[2] <= 1u) ? constU32(0u) : z;
            local_xyz = {x, y_val, z_val};
            emitStore(v_regs_[0], x);
            emitStore(v_regs_[1], y_val);
            emitStore(v_regs_[2], z_val);
            if (dualGuestInvocations() % 64u != 0u)
            {
                init_exec = emitBinop(spv::OpULessThan, ty_bool_, t, constU32(dualGuestInvocations()));
            }
        }
        else
        {
            const uint32_t lid = emitLoad(ty_uvec3_, local_id_var_);
            for (uint32_t c = 0; c < 3u; ++c)
            {
                const uint32_t comp = allocId();
                pushInst(body_, spv::OpCompositeExtract, {ty_u32_, comp, lid, c});
                local_xyz[c] = comp;
                emitStore(v_regs_[c], comp);
            }
        }

        const uint32_t c0 = constU32(0u);
        const bool need_wgid = opts_.tgid_x_en || plan_.tgid_y_en || plan_.tgid_z_en ||
                               (hasComputeDispatchLimits() && user_data_var_ != 0u);
        const uint32_t wgid = need_wgid ? emitLoad(ty_uvec3_, workgroup_id_var_) : 0u;

        if (hasComputeDispatchLimits() && user_data_var_ != 0u)
        {
            for (uint32_t c = 0; c < 3u; ++c)
            {
                const uint32_t wg_c = allocId();
                pushInst(body_, spv::OpCompositeExtract, {ty_u32_, wg_c, wgid, c});
                const uint32_t ws_c = std::max<uint32_t>(1u, opts_.workgroup_size[c]);
                uint32_t gid_c = 0;
                if (ws_c == 1u)
                {
                    gid_c = wg_c;
                }
                else
                {
                    const uint32_t base_c = emitBinop(spv::OpIMul, ty_u32_, wg_c, constU32(ws_c));
                    gid_c = emitBinop(spv::OpIAdd, ty_u32_, base_c, local_xyz[c]);
                }
                const uint32_t lim_ptr = allocId();
                pushInst(body_, spv::OpAccessChain,
                         {ty_ptr_pc_u32_, lim_ptr, user_data_var_, c0,
                          constU32(kComputeDispatchLimitOffsetDwords + c)});
                const uint32_t ok_c = emitBinop(spv::OpULessThan, ty_bool_, gid_c, emitLoad(ty_u32_, lim_ptr));
                if (init_exec == const_true_)
                {
                    init_exec = ok_c;
                }
                else
                {
                    init_exec = emitBinop(spv::OpLogicalAnd, ty_bool_, init_exec, ok_c);
                }
            }
        }
        if (init_exec != const_true_)
        {
            emitStore(exec_var_, init_exec);
        }

        // Initialize s4..s7 from PushConstants.params[0..3] in oracle ABI mode
        if (plan_.oracle_abi && push_const_var_ != 0u)
        {
            for (uint32_t i = 0; i < 4u; ++i)
            {
                const uint32_t ptr = allocId();
                pushInst(body_, spv::OpAccessChain, {ty_ptr_pc_u32_, ptr, push_const_var_, c0, constU32(i)});
                // Through writeSgprU32, so a parameter pair also reads correctly as a wave mask.
                writeSgprU32(ir::ValueRef::makeSgpr(4u + i, 1u), emitLoad(ty_u32_, ptr));
            }
        }

        // Initialize s[opts_.user_sgprs..] from gl_WorkGroupID.{x,y,z}
        if (opts_.tgid_x_en || plan_.tgid_y_en || plan_.tgid_z_en)
        {
            uint32_t sys_sgpr = opts_.user_sgprs;
            auto init_wg_comp = [&](uint32_t comp_idx) {
                if (sys_sgpr < num_sgprs_)
                {
                    const uint32_t wg_c = allocId();
                    pushInst(body_, spv::OpCompositeExtract, {ty_u32_, wg_c, wgid, comp_idx});
                    emitStore(s_regs_[sys_sgpr], wg_c);
                    if (s_mask_[sys_sgpr] != 0u)
                    {
                        const uint32_t nz = emitBinop(spv::OpINotEqual, ty_bool_, wg_c, c0);
                        emitStore(s_mask_[sys_sgpr], nz);
                    }
                    ++sys_sgpr;
                }
            };
            if (opts_.tgid_x_en) init_wg_comp(0u);
            if (plan_.tgid_y_en) init_wg_comp(1u);
            if (plan_.tgid_z_en) init_wg_comp(2u);
        }
    }

    // Reads `val` from `src_lane` with DPP/permlane bounds semantics: a source lane is invalid when out
    // of range or EXEC-inactive (unless fetch-inactive); invalid lanes read 0 when bound_ctrl is set,
    // otherwise the destination lane is left unwritten.
    std::pair<uint32_t, uint32_t> SpirvEmitter::emitLaneFetch(uint32_t val, uint32_t src_lane, uint32_t in_range,
                                                              bool fi, bool bc)
    {
        const uint32_t lane_mask = constU32(opts_.wave32 ? 31u : 63u);
        const uint32_t safe_lane = emitBinop(spv::OpBitwiseAnd, ty_u32_, src_lane, lane_mask);
        const uint32_t fetched = emitShuffle(ty_u32_, val, safe_lane);
        uint32_t valid = in_range;
        if (!fi)
        {
            valid = emitBinop(spv::OpLogicalAnd, ty_bool_, valid, laneExecActive(safe_lane));
        }
        else if (simt_)
        {
            // Fetch-inactive reads a lane whatever its EXEC bit, but a lane that is not running here has
            // no value to give.
            valid = emitBinop(spv::OpLogicalAnd, ty_bool_, valid, laneBit(emitBallotWord(const_true_, 0u), safe_lane));
        }
        const uint32_t value = emitSelect(ty_u32_, valid, fetched, constU32(0u));
        uint32_t write_en = emitLoad(ty_bool_, exec_var_);
        if (!bc)
        {
            write_en = emitBinop(spv::OpLogicalAnd, ty_bool_, write_en, valid);
        }
        return {value, write_en};
    }

    // EXEC bit of wave lane `lane` (a dynamically uniform or per-invocation index below the wave size).
    // simt_ reads it from a ballot: an invocation that is not running cannot be shuffled from, and its lane
    // counts as inactive, as it is on the hardware.
    uint32_t SpirvEmitter::laneExecActive(uint32_t lane)
    {
        if (simt_)
        {
            return laneBit(emitBallotWord(emitLoad(ty_bool_, exec_var_), 0u), lane);
        }
        return emitShuffle(ty_bool_, emitLoad(ty_bool_, exec_var_), lane);
    }

    uint32_t SpirvEmitter::laneBit(uint32_t mask, uint32_t lane)
    {
        const uint32_t bit = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                       emitBinop(spv::OpShiftRightLogical, ty_u32_, mask, laneAnd(lane, 31u)),
                                       constU32(1u));
        return emitBinop(spv::OpINotEqual, ty_bool_, bit, constU32(0u));
    }

    void SpirvEmitter::emitLaneFetchWrite(uint16_t dst_reg, uint32_t val, uint32_t src_lane, uint32_t in_range, bool fi,
                                          bool bc)
    {
        const auto [value, write_en] = emitLaneFetch(val, src_lane, in_range, fi, bc);
        const uint32_t old_val = emitLoad(ty_u32_, v_regs_[dst_reg]);
        emitStore(v_regs_[dst_reg], emitSelect(ty_u32_, write_en, value, old_val));
    }

    // Per-thread fragments: the value `val` (f32 bits) has in the quad lane that `perm` selects for this
    // fragment (2 bits per lane; lane = x parity + 2 * y parity). The fragment's own value is exact; a
    // neighbour's is the own value stepped by the fine derivatives, which for the compiler's
    // right-minus-left and below-minus-above differences yields the fragment's fine derivative.
    uint32_t SpirvEmitter::emitQuadNeighbor(uint32_t val, uint32_t perm)
    {
        requireCap(spv::CapabilityDerivativeControl);
        const uint32_t coord = emitLoad(ty_vec4_f32_, gfx_frag_coord_var_);
        const uint32_t px = laneAnd(emitUnop(spv::OpConvertFToU, ty_u32_, extract(ty_f32_, coord, 0u)), 1u);
        const uint32_t py = laneAnd(emitUnop(spv::OpConvertFToU, ty_u32_, extract(ty_f32_, coord, 1u)), 1u);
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
        const uint32_t there =
            emitBinop(spv::OpFAdd, ty_f32_, emitBinop(spv::OpFAdd, ty_f32_, f, dx), dy);
        const uint32_t same = emitBinop(spv::OpLogicalAnd, ty_bool_, emitBinop(spv::OpIEqual, ty_bool_, kx, px),
                                         emitBinop(spv::OpIEqual, ty_bool_, ky, py));
        return emitSelect(ty_u32_, same, val, bitcastF32ToU32(there));
    }

    bool SpirvEmitter::emitDppPrologue(const ir::Instruction& ins, std::string* error)
    {
        if (thread_ && !simt_)
        {
            // Only quad_perm reaches a per-thread program (lane_blocker::quad_permute).
            dpp_src_val_ = emitQuadNeighbor(readU32(ins.src[0]), ins.dpp_ctrl);
            dpp_write_en_ = emitLoad(ty_bool_, exec_var_);
            dpp_src_ref_ = &ins.src[0];
            return true;
        }
        const uint32_t lane = emitWaveLaneId();
        uint32_t src_lane = 0;
        uint32_t in_range = const_true_;
        bool bc = false;
        if (ins.has_dpp8)
        {
            // Verified on RDNA2: DPP8 has no bound_ctrl and writes 0 when the source lane is inactive.
            bc = true;
            const uint32_t sh = emitBinop(spv::OpIMul, ty_u32_, laneAnd(lane, 7u), constU32(3u));
            const uint32_t sel = laneAnd(
                emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(ins.dpp8_sel), sh), 7u);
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
                const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(lane, 3u),
                                               constU32(1u));
                const uint32_t sel = laneAnd(
                    emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(ctrl), sh), 3u);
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
                if (error != nullptr)
                {
                    *error = "Unsupported DPP16 control " + std::to_string(ctrl);
                }
                return false;
            }
        }

        auto [value, write_en] = emitLaneFetch(readU32(ins.src[0]), src_lane, in_range, ins.dpp_fi, bc);
        if (ins.has_dpp16 && (ins.dpp_row_mask != 0xFu || ins.dpp_bank_mask != 0xFu))
        {
            // Row/bank masks only gate the destination write, not the source fetch.
            const uint32_t row_bit = laneAnd(
                emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(ins.dpp_row_mask),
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

    uint32_t SpirvEmitter::laneKey(uint32_t vgpr, uint32_t lane) noexcept
    {
        return (vgpr << 6) | (lane & 63u);
    }

    // Pre-scans the program (!dual_ only) to identify:
    //  1. Pure SGPR spill VGPRs: VGPRs accessed exclusively via constant-lane scalar v_writelane_b32
    //     and constant-lane v_readlane_b32 (and not initialized by the stage prologue). Each written
    //     (vgpr, lane) gets a Function-scope uint32 OpVariable, making spills immune to wave32
    //     downgrading, partial waves and subgroup broadcasts, and promoting cleanly to SSA.
    //  2. Non-pure VGPR scalar shadows: for VGPRs that mix constant-lane v_writelane_b32 / v_readlane_b32
    //     with regular vector ops, each (vgpr, lane) both written and read gets a {val, valid} shadow
    //     invalidated whenever a non-v_writelane instruction may write that VGPR.
    void SpirvEmitter::analyzeLaneSpills(uint32_t c0)
    {
        if (dual_)
        {
            return;
        }
        const auto spills = findLaneSpills(prog_, opts_.stage, opts_.graphics, opts_.wave32, num_vgprs_);
        if (!spills)
        {
            return;
        }
        const std::vector<uint8_t>& non_pure = spills->non_pure;
        const std::vector<uint64_t>& writelane_lanes = spills->write_lanes;
        const std::vector<uint64_t>& readlane_lanes = spills->read_lanes;

        pure_spill_vgpr_.assign(num_vgprs_, 0u);
        vgpr_shadows_.assign(num_vgprs_, {});
        for (uint32_t v = 0; v < num_vgprs_; ++v)
        {
            const uint64_t wl = writelane_lanes[v];
            const uint64_t rl = readlane_lanes[v];
            if (wl == 0ull && rl == 0ull)
            {
                continue;
            }
            if (non_pure[v] == 0u)
            {
                pure_spill_vgpr_[v] = 1u;
                for (uint32_t lane = 0; lane < 64u; ++lane)
                {
                    if (((wl >> lane) & 1ull) == 0ull)
                    {
                        continue;
                    }
                    const uint32_t var = allocId();
                    pushInst(func_vars_, spv::OpVariable,
                             {ty_ptr_fn_u32_, var, spv::StorageClassFunction, c0});
                    pure_spill_vars_.emplace(laneKey(v, lane), var);
                }
            }
            else
            {
                const uint64_t both = wl & rl;
                if (both == 0ull)
                {
                    continue;
                }
                shadowed_vgprs_.push_back(v);
                for (uint32_t lane = 0; lane < 64u; ++lane)
                {
                    if (((both >> lane) & 1ull) == 0ull)
                    {
                        continue;
                    }
                    LaneShadow s{};
                    s.val_var = allocId();
                    s.valid_var = allocId();
                    pushInst(func_vars_, spv::OpVariable,
                             {ty_ptr_fn_u32_, s.val_var, spv::StorageClassFunction, c0});
                    pushInst(func_vars_, spv::OpVariable,
                             {ty_ptr_fn_bool_, s.valid_var, spv::StorageClassFunction, const_false_});
                    lane_shadows_.emplace(laneKey(v, lane), s);
                    vgpr_shadows_[v].emplace_back(lane, s);
                }
            }
        }
    }

    void SpirvEmitter::invalidateLaneShadows(const ir::Instruction& ins)
    {
        if (dual_ || shadowed_vgprs_.empty())
        {
            return;
        }
        using Op = ir::OpKind;
        if (ins.op == Op::v_writelane_b32 || ins.op == Op::v_readlane_b32 || ins.op == Op::s_setpc_b64)
        {
            return;
        }
        auto clear_vgpr = [&](uint32_t v) {
            if (v >= vgpr_shadows_.size())
            {
                return;
            }
            for (const auto& [lane, s] : vgpr_shadows_[v])
            {
                (void)lane;
                emitStore(s.valid_var, const_false_);
            }
        };
        if (ins.op == Op::s_swappc_b64)
        {
            if (opts_.stage == ShaderStage::vertex)
            {
                for (const auto& a : gfx().vertex_attributes)
                {
                    const uint32_t ch = std::min<uint32_t>(a.channels, 4u);
                    for (uint32_t c = 0; c < ch; ++c)
                    {
                        clear_vgpr(a.vgpr + c);
                    }
                }
            }
            return;
        }
        for (const uint32_t v : shadowed_vgprs_)
        {
            if (writesVgpr(ins, v))
            {
                clear_vgpr(v);
            }
        }
    }

    bool SpirvEmitter::writesVgpr(const ir::Instruction& ins, uint32_t v)
    {
        using Op = ir::OpKind;
        if (ir::mayWriteVgpr(ins, v)) return true;
        uint32_t first = 0u;
        uint32_t dwords = 0u;
        if (ins.op == Op::global_atomic && ins.dst.type == ir::ValueRef::Kind::vgpr)
        {
            first = ins.vdst;
            dwords = std::max<uint32_t>(2u, ins.dst.dwords);
        }
        else if (ins.op == Op::buffer_load_format)
        {
            first = ins.vdata;
            dwords = std::max<uint32_t>(ins.data_dwords, ins.fmt_channels);
        }
        else if (ins.op == Op::buffer_atomic && ins.mem_bytes == 8u)
        {
            first = ins.vdata;
            dwords = std::max<uint32_t>(2u, ins.data_dwords);
        }
        else if (ins.op == Op::image_bvh_intersect_ray)
        {
            first = ins.vdata;
            dwords = std::max<uint32_t>(4u, ins.data_dwords);
        }
        return v >= first && v < first + dwords;
    }

    // simt_: the subgroup operation a wave reduction step folds with (findWaveReductions), 0 if none fits.
    uint32_t SpirvEmitter::simtReduceOp(ir::OpKind op) noexcept
    {
        using Op = ir::OpKind;
        switch (op)
        {
        case Op::v_or_b32: return spv::OpGroupNonUniformBitwiseOr;
        case Op::v_and_b32: return spv::OpGroupNonUniformBitwiseAnd;
        case Op::v_xor_b32: return spv::OpGroupNonUniformBitwiseXor;
        case Op::v_add_u32: return spv::OpGroupNonUniformIAdd;
        case Op::v_min_u32: return spv::OpGroupNonUniformUMin;
        case Op::v_max_u32: return spv::OpGroupNonUniformUMax;
        case Op::v_min_i32: return spv::OpGroupNonUniformSMin;
        case Op::v_max_i32: return spv::OpGroupNonUniformSMax;
        case Op::v_add_f32: return spv::OpGroupNonUniformFAdd;
        case Op::v_min_f32: return spv::OpGroupNonUniformFMin;
        case Op::v_max_f32: return spv::OpGroupNonUniformFMax;
        default: return 0u;
        }
    }

    // Every reduction step folds with an operation simtReduceOp knows (a permlane step folds in the
    // instruction after it, which is a step too).
    bool SpirvEmitter::simtReductionsSupported() const
    {
        // emitSimtReductionStep starts a chain at a register's first fold; one whose first step (in
        // emission order) is the permlane copy has no fold op yet there.
        for (const auto& bb : prog_.blocks)
        {
            std::unordered_set<uint32_t> started;
            for (const ir::Instruction& ins : bb.insts)
            {
                if (!reduction_steps_.contains(&ins)) continue;
                if (ins.op == ir::OpKind::v_permlanex16_b32 || ins.op == ir::OpKind::v_permlane16_b32)
                {
                    if (!started.contains(ins.src[0].reg)) return false;
                    started.insert(ins.dst.reg);
                }
                else
                {
                    started.insert(ins.dst.reg);
                }
            }
        }
        for (const ir::Instruction* ins : reduction_steps_)
        {
            if (ins->op == ir::OpKind::v_permlanex16_b32 || ins->op == ir::OpKind::v_permlane16_b32) continue;
            const bool modified = ins->has_sdwa || ins->clamp || ins->omod != 0u || ins->src[0].abs ||
                                  ins->src[0].neg || ins->src[1].abs || ins->src[1].neg;
            if (simtReduceOp(ins->op) == 0u || modified)
            {
                return false;
            }
        }
        return true;
    }

    // simt_: a wave reduction runs as one subgroup reduction over the active invocations. The compiler
    // gives every lane it does not want the operation's identity under whole-wave mode, and those are the
    // lanes that are not running here, so the result is the hardware's. The first step on a register
    // reduces it; the rest of its steps (and the permlane copy) only see the reduced value.
    bool SpirvEmitter::emitSimtReductionStep(const ir::Instruction& ins)
    {
        const bool permlane =
            ins.op == ir::OpKind::v_permlanex16_b32 || ins.op == ir::OpKind::v_permlane16_b32;
        const uint32_t v = permlane ? ins.src[0].reg : ins.dst.reg;
        if (!reduced_vgprs_.contains(v))
        {
            if (permlane)
            {
                return false; // a chain that starts with permlane: its fold op comes later
            }
            const uint32_t op = simtReduceOp(ins.op);
            const bool f32 = op == spv::OpGroupNonUniformFAdd || op == spv::OpGroupNonUniformFMin ||
                             op == spv::OpGroupNonUniformFMax;
            requireCap(spv::CapabilityGroupNonUniform);
            requireCap(spv::CapabilityGroupNonUniformArithmetic);
            const uint32_t ty = f32 ? ty_f32_ : ty_u32_;
            uint32_t val = emitLoad(ty_u32_, v_regs_[v]);
            if (f32) val = emitUnop(spv::OpBitcast, ty_f32_, val);
            const uint32_t red = allocId();
            pushInst(body_, op, {ty, red, constU32(spv::ScopeSubgroup), spv::GroupOperationReduce, val});
            writeVgprU32(v, f32 ? emitUnop(spv::OpBitcast, ty_u32_, red) : red);
            reduced_vgprs_.insert(v);
        }
        if (permlane)
        {
            writeVgprU32(ins.dst.reg, emitLoad(ty_u32_, v_regs_[v]));
            reduced_vgprs_.insert(ins.dst.reg);
        }
        return true;
    }

    bool SpirvEmitter::writesLds(ir::OpKind o) noexcept
    {
        using Op = ir::OpKind;
        switch (o)
        {
        case Op::ds_write_b32: case Op::ds_write2_b32: case Op::ds_write2st64_b32: case Op::ds_write_b64:
        case Op::ds_write_b128: case Op::ds_write_b16: case Op::ds_write_b8: case Op::ds_write2_b64:
        case Op::ds_write2st64_b64: case Op::ds_add_u32: case Op::ds_add_rtn_u32: case Op::ds_atomic:
        case Op::ds_atomic_rtn: case Op::ds_cmpst_rtn_b32:
            return true;
        default:
            return false;
        }
    }

    bool SpirvEmitter::isReducedVgpr(const ir::ValueRef& r) const
    {
        return simt_ && r.type == ir::ValueRef::Kind::vgpr && reduced_vgprs_.contains(r.reg);
    }

    void SpirvEmitter::emitLdsSubgroupSync()
    {
        pushInst(body_, spv::OpControlBarrier,
                 {constU32(spv::ScopeSubgroup), constU32(spv::ScopeSubgroup),
                  constU32(spv::MemorySemanticsAcquireReleaseMask | spv::MemorySemanticsWorkgroupMemoryMask)});
    }

    bool SpirvEmitter::emitWaveInstruction(const ir::Instruction& ins, std::string* error)
    {
        if (!dual_ || ins.op == ir::OpKind::barrier || ins.op == ir::OpKind::wait_vscnt)
        {
            return emitBankInstruction(ins, error);
        }
        if (bankUniform(ins))
        {
            if (!emitBankInstruction(ins, error))
            {
                return false;
            }
            copyScalarResults(ins);
            return true;
        }
        const size_t start = body_.size();
        bank_prefix_.clear();
        in_bank_pass_ = true;
        for (uint32_t bank = 0; bank < 2u; ++bank)
        {
            selectBank(bank);
            if (!emitBankInstruction(ins, error))
            {
                in_bank_pass_ = false;
                selectBank(0u);
                return false;
            }
        }
        in_bank_pass_ = false;
        selectBank(0u);
        body_.insert(body_.begin() + static_cast<std::ptrdiff_t>(start), bank_prefix_.begin(), bank_prefix_.end());
        emitBankMerges();
        return true;
    }

    bool SpirvEmitter::emitBankInstruction(const ir::Instruction& ins, std::string* error)
    {
        if (!ins.has_dpp16 && !ins.has_dpp8)
        {
            defer_vgpr_writes_ = allowsDeferredVgprWrite(ins);
            const bool ok = emitInstructionImpl(ins, error);
            defer_vgpr_writes_ = false;
            if (!ok)
            {
                return false;
            }
            invalidateLaneShadows(ins);
            return true;
        }
        flushPendingVgprs();
        if (!emitDppPrologue(ins, error))
        {
            return false;
        }
        const bool ok = emitInstructionImpl(ins, error);
        dpp_src_ref_ = nullptr;
        dpp_src_val_ = 0u;
        dpp_write_en_ = 0u;
        if (ok)
        {
            invalidateLaneShadows(ins);
        }
        return ok;
    }

    std::optional<bool> SpirvEmitter::emitLaneInstruction(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        switch (ins.op)
        {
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

        case Op::v_readfirstlane_b32:
        {
            const uint32_t val = readSrcU32(ins, 0);
            if (isReducedVgpr(ins.src[0]))
            {
                writeSgprU32(ins.dst, val); // every active invocation holds the reduction's result
                return true;
            }
            if (plan_.isWaterfallReadfirstlane(ins.source_offset))
            {
                // Waterfall head: every lane takes its own value, so the loop body runs exactly once with
                // the full EXEC mask and the descriptor index becomes a NonUniform per-lane index.
                writeSgprU32(ins.dst, val);
                return true;
            }
            // All lanes are live invocations (EXEC is emulated), so pick the first EXEC lane explicitly.
            const uint32_t other = dual_ ? otherBankValue([&] { return readSrcU32(ins, 0); }) : 0u;
            writeSgprU32(ins.dst, readWaveLane(val, other, emitFirstActiveLane()));
            return true;
        }

        case Op::v_readlane_b32:
            return emitReadlane(ins);

        case Op::v_writelane_b32:
            return emitWritelane(ins);

        case Op::v_permlane16_b32:
        case Op::v_permlanex16_b32:
            return emitPermlane16(ins);

        case Op::ds_swizzle_b32:
            return emitDsSwizzle(ins, error);

        case Op::ds_bpermute_b32:
        {
            const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
            const uint32_t addr = emitBinop(spv::OpIAdd, ty_u32_, emitLoad(ty_u32_, v_regs_[ins.vaddr]),
                                             constU32(byte_off));
            // Verified on RDNA2: in wave64 the LDS crossbar only permutes within each 32-lane half.
            const uint32_t half_base = laneAnd(emitWaveLaneId(), 32u);
            const uint32_t src_lane = emitBinop(
                spv::OpBitwiseOr, ty_u32_, half_base,
                laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, addr, constU32(2u)), 31u));
            const uint32_t data = emitLoad(ty_u32_, v_regs_[ins.vdata]);
            const auto [value, write_en] = emitLaneFetch(data, src_lane, const_true_, false, true);
            const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.vdst]);
            emitStore(v_regs_[ins.vdst], emitSelect(ty_u32_, write_en, value, old_val));
            return true;
        }

        case Op::ds_permute_b32:
            return emitDsPermute(ins);
        default: return std::nullopt;
        }
    }

    bool SpirvEmitter::emitReadlane(const ir::Instruction& ins)
    {
        if (isReducedVgpr(ins.src[0]))
        {
            // The lane it names may not be running; every active invocation holds the same result.
            writeSgprU32(ins.dst, readU32(ins.src[0]));
            return true;
        }
        const uint32_t mask = opts_.wave32 ? 31u : 63u;
        const bool const_lane = ins.src_count >= 2u && ins.src[1].type == ir::ValueRef::Kind::imm_u32;
        if (!dual_ && const_lane && ins.src[0].type == ir::ValueRef::Kind::vgpr)
        {
            const uint32_t v = ins.src[0].reg;
            if (v < pure_spill_vgpr_.size() && pure_spill_vgpr_[v] != 0u)
            {
                const uint32_t lane = ins.src[1].imm & mask;
                const auto it = pure_spill_vars_.find(laneKey(v, lane));
                const uint32_t val =
                    (it != pure_spill_vars_.end()) ? emitLoad(ty_u32_, it->second) : constU32(0u);
                writeSgprU32(ins.dst, val);
                return true;
            }
        }
        uint32_t bcast = 0u;
        if (!dual_ && !thread_ && !opts_.wave32 && !opts_.features.subgroup64)
        {
            // Wave64 shader running on 32-wide subgroups: never pass lane >= 32 to
            // OpGroupNonUniformBroadcast.
            if (const_lane)
            {
                const uint32_t lane = ins.src[1].imm & 63u;
                bcast = (lane < 32u) ? emitBroadcast(readU32(ins.src[0]), constU32(lane)) : constU32(0u);
            }
            else
            {
                const uint32_t lane =
                    emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(63u));
                const uint32_t in_bounds = emitBinop(spv::OpULessThan, ty_bool_, lane, constU32(32u));
                const uint32_t safe_lane = emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(31u));
                const uint32_t raw = emitBroadcast(readU32(ins.src[0]), safe_lane);
                bcast = emitSelect(ty_u32_, in_bounds, raw, constU32(0u));
            }
        }
        else
        {
            const uint32_t lane =
                const_lane
                    ? constU32(ins.src[1].imm & mask)
                    : emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(mask));
            const uint32_t other = dual_ ? otherBankValue([&] { return readU32(ins.src[0]); }) : 0u;
            bcast = readWaveLane(readU32(ins.src[0]), other, lane);
        }
        if (!dual_ && const_lane && ins.src[0].type == ir::ValueRef::Kind::vgpr)
        {
            const uint32_t lane = ins.src[1].imm & mask;
            if (const auto it = lane_shadows_.find(laneKey(ins.src[0].reg, lane));
                it != lane_shadows_.end())
            {
                bcast = emitSelect(ty_u32_, emitLoad(ty_bool_, it->second.valid_var),
                                   emitLoad(ty_u32_, it->second.val_var), bcast);
            }
        }
        writeSgprU32(ins.dst, bcast);
        return true;
    }

    bool SpirvEmitter::emitWritelane(const ir::Instruction& ins)
    {
        // Writes exactly one lane regardless of EXEC.
        if (ins.dst.type != ir::ValueRef::Kind::vgpr)
        {
            return true;
        }
        const uint32_t v = ins.dst.reg;
        const uint32_t mask = opts_.wave32 ? 31u : 63u;
        const uint32_t src_val = readU32(ins.src[0]);
        const bool const_lane = ins.src_count >= 2u && ins.src[1].type == ir::ValueRef::Kind::imm_u32;
        if (!dual_ && const_lane && v < pure_spill_vgpr_.size() && pure_spill_vgpr_[v] != 0u)
        {
            const uint32_t lane = ins.src[1].imm & mask;
            if (const auto it = pure_spill_vars_.find(laneKey(v, lane)); it != pure_spill_vars_.end())
            {
                emitStore(it->second, src_val);
            }
            return true;
        }
        const uint32_t sel =
            const_lane ? constU32(ins.src[1].imm & mask)
                       : emitBinop(spv::OpBitwiseAnd, ty_u32_, readU32(ins.src[1]), constU32(mask));
        if (!dual_ && v < vgpr_shadows_.size() && !vgpr_shadows_[v].empty())
        {
            if (const_lane)
            {
                const uint32_t lane = ins.src[1].imm & mask;
                if (const auto it = lane_shadows_.find(laneKey(v, lane)); it != lane_shadows_.end())
                {
                    if (ins.src[0].type != ir::ValueRef::Kind::vgpr)
                    {
                        emitStore(it->second.val_var, src_val);
                        emitStore(it->second.valid_var, const_true_);
                    }
                    else
                    {
                        emitStore(it->second.valid_var, const_false_);
                    }
                }
            }
            else
            {
                for (const auto& [lane, s] : vgpr_shadows_[v])
                {
                    const uint32_t keep = emitBinop(
                        spv::OpLogicalAnd, ty_bool_, emitLoad(ty_bool_, s.valid_var),
                        emitBinop(spv::OpINotEqual, ty_bool_, sel, constU32(lane)));
                    emitStore(s.valid_var, keep);
                }
            }
        }
        const uint32_t hit = emitBinop(spv::OpIEqual, ty_bool_, emitWaveLaneId(), sel);
        const uint32_t old_val = emitLoad(ty_u32_, v_regs_[v]);
        emitStore(v_regs_[v], emitSelect(ty_u32_, hit, src_val, old_val));
        return true;
    }

    bool SpirvEmitter::emitPermlane16(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
        if (ins.dst.type != ir::ValueRef::Kind::vgpr)
        {
            return true;
        }
        const uint32_t lane = emitWaveLaneId();
        const uint32_t i = emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(15u));
        const uint32_t sel_lo = readU32(ins.src[1]);
        const uint32_t sel_hi = readU32(ins.src[2]);
        const uint32_t use_hi = emitBinop(spv::OpUGreaterThanEqual, ty_bool_, i, constU32(8u));
        const uint32_t word = emitSelect(ty_u32_, use_hi, sel_hi, sel_lo);
        const uint32_t nib_sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                           emitBinop(spv::OpBitwiseAnd, ty_u32_, i, constU32(7u)),
                                           constU32(2u));
        const uint32_t sel = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                        emitBinop(spv::OpShiftRightLogical, ty_u32_, word, nib_sh),
                                        constU32(15u));
        uint32_t row_base = emitBinop(spv::OpBitwiseAnd, ty_u32_, lane, constU32(~15u));
        if (ins.op == Op::v_permlanex16_b32)
        {
            row_base = emitBinop(spv::OpBitwiseXor, ty_u32_, row_base, constU32(16u));
        }
        const uint32_t src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, row_base, sel);
        const bool fi = (ins.vop3_opsel & 1u) != 0u;
        const bool bc = (ins.vop3_opsel & 2u) != 0u;
        emitLaneFetchWrite(ins.dst.reg, readU32(ins.src[0]), src_lane, const_true_, fi, bc);
        return true;
    }

    bool SpirvEmitter::emitDsSwizzle(const ir::Instruction& ins, std::string* error)
    {
        const uint32_t offset = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
        if (thread_ && !simt_)
        {
            writeVgprU32(ins.vdst, emitQuadNeighbor(emitLoad(ty_u32_, v_regs_[ins.vaddr]), offset));
            return true;
        }
        const uint32_t lane = emitWaveLaneId();
        uint32_t src_lane = 0;
        if (offset >= 0xC000u)
        {
            if (error != nullptr)
            {
                *error = "Unsupported ds_swizzle_b32 FFT/rotate mode offset " + std::to_string(offset);
            }
            return false;
        }
        if ((offset & 0x8000u) != 0u)
        {
            // Quad permute: offset[2k+1:2k] selects the source for lane k of each quad.
            const uint32_t sh = emitBinop(spv::OpShiftLeftLogical, ty_u32_, laneAnd(lane, 3u), constU32(1u));
            const uint32_t sel = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, constU32(offset & 0xFFu), sh), 3u);
            src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(lane, 0xFFFFFFFCu), sel);
        }
        else
        {
            // Bitmask permute within each group of 32 lanes.
            const uint32_t and_mask = offset & 0x1Fu;
            const uint32_t or_mask = (offset >> 5) & 0x1Fu;
            const uint32_t xor_mask = (offset >> 10) & 0x1Fu;
            uint32_t j = laneAnd(lane, and_mask);
            j = emitBinop(spv::OpBitwiseOr, ty_u32_, j, constU32(or_mask));
            j = emitBinop(spv::OpBitwiseXor, ty_u32_, j, constU32(xor_mask));
            src_lane = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(lane, 0xFFFFFFE0u), j);
        }
        // Verified on RDNA2: an inactive source lane reads 0; inactive destination lanes are not written.
        emitLaneFetchWrite(ins.vdst, emitLoad(ty_u32_, v_regs_[ins.vaddr]), src_lane, const_true_,
                              false, true);
        return true;
    }

    bool SpirvEmitter::emitDsPermute(const ir::Instruction& ins)
    {
        // Forward permute: every active lane pushes its data to dst_lane within its 32-lane half; the
        // highest-numbered writer wins and lanes nobody writes receive 0.
        const uint32_t byte_off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
        const uint32_t addr = emitBinop(spv::OpIAdd, ty_u32_, emitLoad(ty_u32_, v_regs_[ins.vaddr]),
                                         constU32(byte_off));
        const uint32_t me = emitWaveLaneId();
        const uint32_t half_base = laneAnd(me, 32u);
        const uint32_t my_target = emitBinop(
            spv::OpBitwiseOr, ty_u32_, half_base,
            laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, addr, constU32(2u)), 31u));
        const uint32_t data = emitLoad(ty_u32_, v_regs_[ins.vdata]);
        const uint32_t ex = emitLoad(ty_bool_, exec_var_);
        uint32_t result = constU32(0u);
        for (uint32_t k = 0; k < 32u; ++k)
        {
            const uint32_t ck = emitBinop(spv::OpBitwiseOr, ty_u32_, half_base, constU32(k));
            const uint32_t t = emitShuffle(ty_u32_, my_target, ck);
            const uint32_t a = laneExecActive(ck);
            const uint32_t v = emitShuffle(ty_u32_, data, ck);
            const uint32_t hit = emitBinop(spv::OpLogicalAnd, ty_bool_, a,
                                            emitBinop(spv::OpIEqual, ty_bool_, t, me));
            result = emitSelect(ty_u32_, hit, v, result);
        }
        const uint32_t old_val = emitLoad(ty_u32_, v_regs_[ins.vdst]);
        emitStore(v_regs_[ins.vdst], emitSelect(ty_u32_, ex, result, old_val));
        return true;
    }
} // namespace ame::shader::emit
