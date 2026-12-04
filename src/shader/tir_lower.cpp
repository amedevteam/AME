#include "shader/tir_lowerer.hpp"

#include "common/config.hpp"

namespace ame::shader::tir::lowering
{
    namespace
    {
        bool perThreadAllowed() noexcept
        {
            return ame::config().shader.per_thread;
        }
    } // namespace

    std::optional<Function> Lowerer::run() { return runImpl(); }

    Lowerer::Lowerer(const ir::Program& prog, const LowerConfig& cfg, Decline* decline)
        : prog_(prog), opts_(*cfg.opts), plan_(*cfg.plan), decline_(decline), wave_branches_(cfg.wave_branches),
          walk_blocks_(cfg.walk_blocks), wave64_hints_(cfg.wave64)
    {
    }

    // ---- SSA construction (Braun et al., "Simple and Efficient Construction of SSA Form") ----

    Type Lowerer::locType(uint32_t loc) const noexcept
    {
        return (loc == kLocExec || loc == kLocVcc || loc == kLocScc || loc == kLocAlive) ? kB1 : kU32;
    }

    uint32_t Lowerer::resolve(uint32_t v)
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

    void Lowerer::forward(uint32_t from, uint32_t to)
    {
        if (forward_.size() <= from) forward_.resize(fn_.insts.size() + 1024u, 0u);
        forward_[from] = to;
    }

    uint32_t Lowerer::initialValue(uint32_t loc)
    {
        if (loc == kLocExec) return const_true_;
        if (locType(loc) == kB1) return const_false_;
        return fn_.constU32(0u);
    }

    uint32_t Lowerer::newPhi(uint32_t block, uint32_t loc)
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

    uint32_t Lowerer::readVariable(uint32_t loc, uint32_t block)
    {
        if (const uint32_t v = def(block, loc); v != 0u) return resolve(v);
        return readVariableRecursive(loc, block);
    }

    uint32_t Lowerer::readVariableRecursive(uint32_t loc, uint32_t block)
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

    uint32_t Lowerer::addPhiOperands(uint32_t loc, uint32_t phi)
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

    uint32_t Lowerer::tryRemoveTrivialPhi(uint32_t phi)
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

    void Lowerer::sealBlock(uint32_t block)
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
    uint32_t Lowerer::asType(uint32_t raw, Type type)
    {
        const Inst& in = fn_.at(raw);
        if (in.op != Op::phi && in.type == type) return raw;
        return fn_.add(Op::retype, type, cur_, {raw});
    }

    // Location read for an instruction. Under readsUnderExec, a select on the current EXEC yields the value
    // it takes where EXEC is set.
    uint32_t Lowerer::readLoc(uint32_t loc, Type type)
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


    // ---- Instructions ----

    bool Lowerer::lowerInstruction(const ir::Instruction& ins)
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

    // image_bvh_intersect_ray (the emitter's emitBvhIntersect).
    bool Lowerer::lowerBvh(const ir::Instruction& ins)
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

    bool Lowerer::hasBarrier() const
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
    void Lowerer::prologCompute()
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
            const bool exit_early =
                !hasBarrier() && !wave64_split_ && (thread_blockers_ & lane_blocker::derivatives) == 0u;
            if (exit_early) fn_.add(Op::exit_unless, kVoid, cur_, {init});
            else emitStore(exec_var_, init);
        }
        uint32_t sys_sgpr = opts_.user_sgprs;
        if (opts_.tgid_x_en) storeSgprInit(sys_sgpr++, input(Op::workgroup_id, ty_u32_, 0u));
        if (plan_.tgid_y_en) storeSgprInit(sys_sgpr++, input(Op::workgroup_id, ty_u32_, 1u));
        if (plan_.tgid_z_en) storeSgprInit(sys_sgpr++, input(Op::workgroup_id, ty_u32_, 2u));
    }

    bool Lowerer::lowerImpl(const ir::Instruction& ins, std::string* error)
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
        default:
            break;
        }
        // The ALU families each handle their own opcodes and decline the rest.
        using Family = std::optional<bool> (Lowerer::*)(const ir::Instruction&, std::string*);
        static constexpr Family kFamilies[] = {
            &Lowerer::emitScalarAlu,
            &Lowerer::emitVectorFloat,
            &Lowerer::emitVector16,
            &Lowerer::emitVectorPacked,
            &Lowerer::emitVectorInt,
            &Lowerer::emitVectorCompare,
        };
        for (const Family family : kFamilies)
        {
            if (const std::optional<bool> handled = (this->*family)(ins, error))
            {
                return *handled;
            }
        }
        return false;
    }

    // ---- Driver ----

    std::array<uint32_t, 2> Lowerer::successors(const ir::BasicBlock& bb, bool& conditional) const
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
    uint32_t Lowerer::quadAny(uint32_t b)
    {
        if (!quad_cf_ || fn_.isConstant(b)) return b;
        return fn_.add(Op::quad_any, kB1, cur_, {b});
    }

    uint32_t Lowerer::emitBranchCond(ir::OpKind op)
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
    uint32_t Lowerer::subgroupBranchCond(ir::OpKind op)
    {
        const uint32_t exec = execValue();
        // A split wave64 branches as the hardware wave does: the exchanges of its wave operations are
        // barriers, which both subgroups of the wave must reach together. An EXEC-skip whose code does nothing
        // with EXEC=0 (findNeutralExecSkips) never jumps, so it is the same in every wave of the workgroup. So does
        // a branch whose region reaches the registers of lanes it would leave behind (findWaveBranches).
        if (wave64_split_ || (cur_ < wave_branch_.size() && wave_branch_[cur_] != 0u))
        {
            const uint8_t neutral = cur_ < neutral_skips_.size() ? neutral_skips_[cur_] : 0u;
            const bool dropped = (neutral & kNeutralSkip) != 0u;
            if ((neutral & kNeutralLaneTest) != 0u && wave64_hints_ != nullptr)
            {
                wave64_hints_->lane_tests.resize(prog_.blocks.size(), kNone);
                wave64_hints_->lane_tests[cur_] = exec;
            }
            switch (op)
            {
            case ir::OpKind::cbranch_scc0:
                if (dropped) return const_false_;
                return emitUnop(spv::OpLogicalNot, ty_bool_, emitLoad(ty_bool_, scc_var_));
            case ir::OpKind::cbranch_scc1: return emitLoad(ty_bool_, scc_var_);
            case ir::OpKind::cbranch_vccz: return emitUnop(spv::OpLogicalNot, ty_bool_, emitAny(emitLoad(ty_bool_, vcc_var_)));
            case ir::OpKind::cbranch_vccnz: return emitAny(emitLoad(ty_bool_, vcc_var_));
            case ir::OpKind::cbranch_execz: return dropped ? const_false_ : emitUnop(spv::OpLogicalNot, ty_bool_, emitAny(exec));
            case ir::OpKind::cbranch_execnz: return emitAny(exec);
            default: return const_false_;
            }
        }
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

    uint32_t Lowerer::workgroupInvocations() const
    {
        return std::max<uint32_t>(1u, opts_.workgroup_size[0]) * std::max<uint32_t>(1u, opts_.workgroup_size[1]) *
               std::max<uint32_t>(1u, opts_.workgroup_size[2]);
    }

    bool Lowerer::checkCompute()
    {
        auto no = [&](std::string why) {
            if (decline_ != nullptr) decline_->reason = std::move(why);
            return false;
        };
        if (prog_.blocks.empty()) return no("empty program");
        if (plan_.oracle_abi) return no("oracle ABI");
        if (!opts_.features.per_thread) return no("per-thread mode not available");
        if (!perThreadAllowed())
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
        // A wave64 is one 64-wide subgroup, or on 32-wide subgroups two subgroups that exchange through
        // workgroup memory with barriers (splitWave64), in a workgroup of whole waves when it has several.
        const bool split = !opts_.wave32 && !opts_.features.subgroup64;
        if (split && workgroupInvocations() > 64u && workgroupInvocations() % 64u != 0u)
        {
            return no("wave64 program that observes the wave, several waves per workgroup, the last one partial");
        }
        if (!opts_.features.maximal_reconvergence) return no("no maximal reconvergence");
        if ((blockers & ~kSubgroupOps) != 0u) return no("wave operation without a subgroup form");
        if (!reductionsSupported()) return no("wave reduction without a subgroup form");
        subgroup_ = true;
        wave64_ = !opts_.wave32;
        wave64_split_ = split;
        // A skip the lowering drops needs no exchange to decide it.
        if (split)
        {
            neutral_skips_ = findNeutralExecSkips(prog_, (blockers & lane_blocker::derivatives) != 0u, &exec_nonzero_reads_);
        }
        lds_lockstep_ = (blockers & lane_blocker::lds_lockstep) != 0u;
        return true;
    }

    bool Lowerer::checkProgram()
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
        if (!perThreadAllowed())
        {
            return no("per-thread mode disabled");
        }
        thread_blockers_ = blockers;
        return true;
    }

    void Lowerer::finish()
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
    std::optional<Function> Lowerer::runImpl()
    {
        if (!checkProgram()) return std::nullopt;
        fn_.stage = opts_.stage;
        fn_.thread_blockers = thread_blockers_;
        fn_.subgroup = subgroup_;
        fn_.lds_lockstep = lds_lockstep_;
        fn_.wave64_split = wave64_split_;
        fn_.keep_address_selects = opts_.features.keep_address_selects;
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
        if (subgroup_ && !wave64_split_ && wave_branches_) findWaveBranches();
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

    bool Lowerer::findSpillSlots()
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
    uint32_t Lowerer::spillSlot(const ir::ValueRef& vgpr, const ir::ValueRef* lane) const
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

    // Instructions that read or write a register of a lane whatever its EXEC bit: v_readlane_b32 and
    // v_writelane_b32 (outside spill slots, and the reads of a wave reduction's result, whose lowering gives
    // every invocation the value), DPP and permlane fetching inactive lanes (FI).
    bool Lowerer::readsAbsentLanes(const ir::Instruction& ins, const std::vector<uint8_t>& reduced) const
    {
        using K = ir::OpKind;
        if (reduction_steps_.contains(&ins)) return false;
        const ir::ValueRef* lane = ins.src_count >= 2u ? &ins.src[1] : nullptr;
        switch (ins.op)
        {
        case K::v_readlane_b32:
            return spillSlot(ins.src[0], lane) == kNone &&
                   !(ins.src[0].type == ir::ValueRef::Kind::vgpr && ins.src[0].reg < reduced.size() &&
                     reduced[ins.src[0].reg] != 0u);
        case K::v_writelane_b32: return spillSlot(ins.dst, lane) == kNone;
        case K::v_permlane16_b32:
        case K::v_permlanex16_b32: return (ins.vop3_opsel & 1u) != 0u;
        default: return (ins.has_dpp8 || ins.has_dpp16) && ins.dpp_fi;
        }
    }

    // Subgroup class: a branch on EXEC is taken per thread, so the lanes whose bit is clear leave the region it
    // opens (the blocks before its immediate post-dominator, where they rejoin) and are absent from it, a loop's
    // exited lanes from its later iterations. On the hardware such a lane stays in its wave with EXEC clear: its
    // registers are still there for v_readlane_b32 / v_writelane_b32, and what the region does to the wave's
    // scalar state (SGPRs, SCC, VCC, M0) is done for it too. A branch is decided for the wave, as the hardware
    // decides it, when its region holds an instruction that reaches other lanes' registers or writes scalar state
    // read as a number after the region; the other branches stay per thread.
    void Lowerer::findWaveBranches()
    {
        using K = ir::OpKind;
        const auto nb = static_cast<uint32_t>(prog_.blocks.size());
        auto per_thread_branch = [&](uint32_t b) {
            const ir::BasicBlock& bb = prog_.blocks[b];
            if (!fn_.blocks[b].reachable || fn_.blocks[b].succ[1] == kNone || bb.insts.empty()) return false;
            const K op = bb.insts.back().op;
            return op == K::cbranch_execz || op == K::cbranch_execnz || op == K::cbranch_scc0 || op == K::cbranch_scc1;
        };
        bool any = false;
        for (uint32_t b = 0; b < nb && !any; ++b) any = per_thread_branch(b);
        if (!any) return;

        std::vector<uint8_t> reduced(num_vgprs_, 0u);
        for (const ir::Instruction* ins : reduction_steps_)
        {
            if (ins->dst.type == ir::ValueRef::Kind::vgpr && ins->dst.reg < num_vgprs_) reduced[ins->dst.reg] = 1u;
        }
        auto walk = [&](uint32_t b) {
            return walk_blocks_ != nullptr && b < walk_blocks_->size() && (*walk_blocks_)[b] != 0u;
        };
        // VGPRs whose lanes a walk reads or writes as its own state (HT keeps its TLAS walk in lanes of one): the
        // rewrite replaces those accesses with the walk, so the ones outside it, which set it up, go with them.
        std::vector<uint8_t> walk_state(num_vgprs_, 0u);
        auto lane_vgpr = [&](const ir::Instruction& ins) -> const ir::ValueRef* {
            if (ins.op == K::v_readlane_b32) return &ins.src[0];
            if (ins.op == K::v_writelane_b32) return &ins.dst;
            return nullptr;
        };
        for (uint32_t b = 0; walk_blocks_ != nullptr && b < nb; ++b)
        {
            if (!fn_.blocks[b].reachable || !walk(b)) continue;
            for (const ir::Instruction& ins : prog_.blocks[b].insts)
            {
                const ir::ValueRef* v = lane_vgpr(ins);
                if (v != nullptr && v->type == ir::ValueRef::Kind::vgpr && v->reg < num_vgprs_) walk_state[v->reg] = 1u;
            }
        }
        std::vector<uint8_t> observes(nb, 0u);
        std::vector<ScalarRegs> defs(nb);
        for (uint32_t b = 0; b < nb; ++b)
        {
            if (!fn_.blocks[b].reachable || walk(b)) continue;
            for (const ir::Instruction& ins : prog_.blocks[b].insts)
            {
                const ir::ValueRef* v = lane_vgpr(ins);
                const bool state = v != nullptr && v->type == ir::ValueRef::Kind::vgpr && v->reg < num_vgprs_ &&
                                   walk_state[v->reg] != 0u;
                if (!state && readsAbsentLanes(ins, reduced)) observes[b] = 1u;
                defs[b] |= scalarEffects(ins, opts_.wave32).def;
            }
        }

        // Immediate post-dominators (Cooper, Harvey and Kennedy on the reversed graph), node nb the exit every
        // block that ends the program leads to. Blocks that never reach it keep kNone.
        const uint32_t exit = nb;
        auto succs = [&](uint32_t b) {
            std::array<uint32_t, 2> s = fn_.blocks[b].succ;
            if (s[0] == kNone) s[0] = exit;
            return s;
        };
        std::vector<uint32_t> ends;
        for (uint32_t b = 0; b < nb; ++b)
        {
            if (fn_.blocks[b].reachable && fn_.blocks[b].succ[0] == kNone) ends.push_back(b);
        }
        std::vector<uint32_t> order(nb + 1u, kNone); // reverse post-order index on the reversed graph
        std::vector<uint32_t> rpo;
        {
            std::vector<uint8_t> seen(nb + 1u, 0u);
            std::vector<std::pair<uint32_t, uint32_t>> stack{{exit, 0u}};
            seen[exit] = 1u;
            while (!stack.empty())
            {
                auto& [u, i] = stack.back();
                const std::vector<uint32_t>& next = u == exit ? ends : fn_.blocks[u].preds;
                if (i < next.size())
                {
                    const uint32_t p = next[i++];
                    if (seen[p] == 0u && fn_.blocks[p].reachable)
                    {
                        seen[p] = 1u;
                        stack.emplace_back(p, 0u);
                    }
                    continue;
                }
                rpo.push_back(u);
                stack.pop_back();
            }
            std::reverse(rpo.begin(), rpo.end());
            for (uint32_t i = 0; i < rpo.size(); ++i) order[rpo[i]] = i;
        }
        std::vector<uint32_t> ipdom(nb + 1u, kNone);
        ipdom[exit] = exit;
        auto intersect = [&](uint32_t a, uint32_t b) {
            while (a != b)
            {
                while (order[a] > order[b]) a = ipdom[a];
                while (order[b] > order[a]) b = ipdom[b];
            }
            return a;
        };
        for (bool changed = true; changed;)
        {
            changed = false;
            for (size_t k = 1; k < rpo.size(); ++k)
            {
                const uint32_t b = rpo[k];
                uint32_t nd = kNone;
                for (const uint32_t s : succs(b))
                {
                    if (s == kNone || order[s] == kNone || ipdom[s] == kNone) continue;
                    nd = nd == kNone ? s : intersect(s, nd);
                }
                if (nd != ipdom[b])
                {
                    ipdom[b] = nd;
                    changed = true;
                }
            }
        }

        // Scalar state read as a number on entry to each block (scalarEffects), over the same order.
        std::vector<ScalarRegs> live(nb);
        for (bool changed = true; changed;)
        {
            changed = false;
            for (size_t k = 1; k < rpo.size(); ++k)
            {
                const uint32_t b = rpo[k];
                ScalarRegs now{};
                for (const uint32_t s : fn_.blocks[b].succ)
                {
                    if (s != kNone) now |= live[s];
                }
                const auto& insts = prog_.blocks[b].insts;
                for (auto it = insts.rbegin(); it != insts.rend(); ++it)
                {
                    const ScalarEffects e = scalarEffects(*it, opts_.wave32);
                    const bool read = (now & e.def).any();
                    now &= ~e.def;
                    now |= e.use;
                    if (read) now |= e.pass;
                }
                if (now != live[b])
                {
                    live[b] = now;
                    changed = true;
                }
            }
        }

        wave_branch_.assign(nb, 0u);
        std::vector<uint32_t> visited(nb, kNone);
        std::vector<uint32_t> work;
        for (uint32_t b = 0; b < nb; ++b)
        {
            if (!per_thread_branch(b) || walk(b)) continue;
            // Without a post-dominator (a loop that never ends) the region is all the branch reaches.
            const uint32_t join = ipdom[b];
            const ScalarRegs after = join < nb ? live[join] : ScalarRegs{};
            bool wave = false;
            work.assign(fn_.blocks[b].succ.begin(), fn_.blocks[b].succ.end());
            while (!work.empty() && !wave)
            {
                const uint32_t r = work.back();
                work.pop_back();
                if (r == kNone || r == join || visited[r] == b) continue;
                visited[r] = b;
                wave = wave || observes[r] != 0u || (defs[r] & after).any();
                for (const uint32_t s : fn_.blocks[r].succ) work.push_back(s);
            }
            if (wave) wave_branch_[b] = 1u;
        }
    }
} // namespace ame::shader::tir::lowering

namespace ame::shader::tir
{
    std::optional<Function> lower(const ir::Program& prog, const LowerConfig& cfg, Decline* decline)
    {
        lowering::Lowerer l(prog, cfg, decline);
        return l.run();
    }
} // namespace ame::shader::tir
