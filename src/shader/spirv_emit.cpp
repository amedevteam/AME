#include "shader/spirv_emit.hpp"

#include "common/config.hpp"
#include "shader/spirv_emitter.hpp"
#include "shader/spirv_ssa.hpp"

namespace ame::shader::emit
{
    SpirvEmitter::SpirvEmitter(const ir::Program& prog, const CompileOptions& opts, const ResourcePlan* resources)
        : SpirvModule(prog, opts)
    {
        dual_ = !opts.wave32 && !opts.features.subgroup64 &&
                (opts.stage == ShaderStage::compute || opts.stage == ShaderStage::mesh);
        if (resources != nullptr)
        {
            plan_ = *resources;
            lowerPlanForTarget(plan_, opts.features);
        }
        else
        {
            plan_.oracle_abi = true;
            ResourceBinding in_b{};
            in_b.binding = 0u;
            in_b.kind = ResourceKind::ssbo_ro;
            in_b.is_oracle_builtin = true;
            in_b.debug_name = "in_buf";
            plan_.bindings.push_back(std::move(in_b));

            ResourceBinding out_b{};
            out_b.binding = 1u;
            out_b.kind = ResourceKind::ssbo_rw;
            out_b.is_oracle_builtin = true;
            out_b.debug_name = "out_buf";
            plan_.bindings.push_back(std::move(out_b));
        }
    }

    bool SpirvEmitter::build(std::vector<uint32_t>& out_words, std::string* error)
    {
        if (isGraphics() && opts_.graphics == nullptr)
        {
            return failMsg(error, "graphics stage compiled without graphics_emit_config");
        }
        if (isGraphics() && opts_.stage != ShaderStage::mesh && !legacyRingStage() &&
            ((opts_.lds_bytes > 0u) || prog_.uses_lds))
        {
            return failMsg(error, "LDS access in a vertex/pixel shader has no Vulkan equivalent");
        }
        reduction_steps_ = findWaveReductions(prog_);
        thread_blockers_ = laneBlockers(prog_, plan_, opts_.wave32, true, reduction_steps_, &blocker_sites_);
        explainBlockers();
        // A fragment is a thread already: helper invocations stand in for the lanes s_wqm enables.
        const uint32_t shuffles = opts_.stage == ShaderStage::pixel
                                      ? (lane_blocker::shuffles & ~lane_blocker::late_wqm)
                                      : (lane_blocker::shuffles | lane_blocker::quad_permute);
        // Compute stays strict: run against the wave emulation on the corpus (ame-dev diff-shaders), one in
        // ten compute programs that use wave operations and write anything gives different results when
        // those are evaluated per thread (tile min/max by reduction, lane-indexed work lists).
        const bool wave_ops = opts_.features.per_thread_wave_ops && opts_.stage != ShaderStage::compute;
        const uint32_t blocking = wave_ops ? (thread_blockers_ & shuffles) : thread_blockers_;
        const bool thread_stage = opts_.stage == ShaderStage::compute || opts_.stage == ShaderStage::mesh ||
                                  opts_.stage == ShaderStage::pixel ||
                                  (opts_.stage == ShaderStage::vertex && !isLegacyEs());
        if (thread_stage && opts_.features.per_thread && blocking == 0u &&
            !perThreadDisabled())
        {
            thread_ = true;
            dual_ = false;
            // A fragment starts as a helper or a covered one; other threads start active unless DispatchX
            // thread limits cut the group short.
            exec_true_ = findExecTrue(prog_, opts_.stage != ShaderStage::pixel && !hasComputeDispatchLimits());
            if (opts_.stage == ShaderStage::pixel)
            {
                loop_insts_ = findLoopInstructions(prog_);
            }
        }
        // Lanes that do interact: one lane per invocation all the same, with per-thread control flow, and the
        // wave operations as subgroup operations over the active invocations (TargetFeatures::
        // maximal_reconvergence). Wave emulation keeps the control flow wave-uniform and selects every
        // register write on EXEC, about 20 SPIR-V words per instruction, which NVIDIA compiles slowly and
        // with gigabytes of heap.
        constexpr uint32_t kSimtWaveOps = lane_blocker::cross_lane | lane_blocker::read_first_lane |
                                          lane_blocker::vcc_branch | lane_blocker::scc_of_mask |
                                          lane_blocker::mask_as_number | lane_blocker::number_as_mask |
                                          lane_blocker::wave_reduction | lane_blocker::partial_mask |
                                          lane_blocker::derivatives;
        // Not differentially tested yet (AME_SHADER_SIMT=full): lane shuffles with ballot-based source
        // activity, and a subgroup barrier after each LDS write for wave-synchronous LDS code.
        constexpr uint32_t kSimtExperimental = lane_blocker::dpp | lane_blocker::lane_shuffle |
                                               lane_blocker::quad_permute | lane_blocker::lds_lockstep;
        const uint32_t simt_ops = kSimtWaveOps | (simtFull() ? kSimtExperimental : 0u);
        if (!thread_ && opts_.stage == ShaderStage::compute && opts_.wave32 && opts_.features.per_thread &&
            opts_.features.maximal_reconvergence && (thread_blockers_ & ~simt_ops) == 0u &&
            simtReductionsSupported() && !perThreadDisabled() && !simtDisabled())
        {
            thread_ = true;
            simt_ = true;
            dual_ = false;
            lds_sync_ = (thread_blockers_ & lane_blocker::lds_lockstep) != 0u;
            exec_true_ = findExecTrue(prog_, !hasComputeDispatchLimits());
        }
        if (dual_ && opts_.stage == ShaderStage::compute && opts_.features.half_waves && wave64LaneLocal())
        {
            dual_ = false;
            half_wave_ = true;
        }
        // Wave emulation keeps a guest wave in one subgroup, but a 32-wide subgroup is an NVIDIA warp, whose
        // threads are not guaranteed to see each other's shared memory writes without a warp barrier.
        if (!thread_ && opts_.stage == ShaderStage::compute)
        {
            lds_sync_ = (thread_blockers_ & lane_blocker::lds_lockstep) != 0u;
        }
        findMaskReadSgprs();
        if (dual_)
        {
            findLaneVaryingSgprs();
        }
        if (prog_.has_branches && opts_.structured_cfg && !cfg::dispatchLoopForced())
        {
            structured_ = cfg::structurize(prog_, &cfg_fallback_);
        }
        findCoherentBindings();
        initModule();
        if (!emitBody(error))
        {
            return false;
        }
        if (thread_)
        {
            foldTrueSelections();
        }
        finishHelpers();
        if (bvh_calls_ >= kBvhCallsNotInlined)
        {
            extra_functions_[bvh_control_word_] = spv::FunctionControlDontInlineMask;
        }
        assemble(out_words);
        return true;
    }
    std::array<uint32_t, 3> SpirvEmitter::localSize() const noexcept
    {
        if (dual_)
        {
            return {dualHostInvocations(), 1u, 1u};
        }
        return {std::max<uint32_t>(1u, opts_.workgroup_size[0]), std::max<uint32_t>(1u, opts_.workgroup_size[1]),
                std::max<uint32_t>(1u, opts_.workgroup_size[2])};
    }
    uint32_t SpirvEmitter::dispatchBlocks() const noexcept
    {
        return (prog_.has_branches && !structured_) ? static_cast<uint32_t>(prog_.blocks.size()) : 0u;
    }
    void SpirvEmitter::initModule()
    {
        beginModule();

        allocModuleIds();

        if (isGraphics())
        {
            gfxAllocInterface(!thread_);
        }

        emitEntryPoint();

        declareCoreTypes();

        // Module-scope descriptor variables from ResourcePlan
        emitDescriptorVariables();

        declareInterfaceVariables();

        declareLds();

        declareCodeTable();

        decorateCoreTypes();

        if (hasWorkgroupBuiltins())
        {
            pushInst(annotations_, spv::OpDecorate, {local_id_var_, spv::DecorationBuiltIn, spv::BuiltInLocalInvocationId});
            pushInst(annotations_, spv::OpDecorate, {workgroup_id_var_, spv::DecorationBuiltIn, spv::BuiltInWorkgroupId});
        }
        if (num_workgroups_var_ != 0u)
        {
            pushInst(annotations_, spv::OpDecorate,
                     {num_workgroups_var_, spv::DecorationBuiltIn, spv::BuiltInNumWorkgroups});
        }
        nameCoreTypes();
        if (plan_.oracle_abi)
        {
            emitName(push_const_var_, "push_const");
        }
        if (hasWorkgroupBuiltins())
        {
            emitName(local_id_var_, "gl_LocalInvocationID");
            emitName(workgroup_id_var_, "gl_WorkGroupID");
        }
        if (num_workgroups_var_ != 0u)
        {
            emitName(num_workgroups_var_, "gl_NumWorkGroups");
        }
        if (isGraphics())
        {
            gfxDeclareInterface();
        }
        if (need_lds_)
        {
            emitName(lds_var_, "lds_mem");
        }

        declareRegisterFile();
    }

    // Ids of the module-scope variables, which the entry point lists before they are declared.
    void SpirvEmitter::allocModuleIds()
    {
        // Core IDs
        main_fn_ = allocId();
        for (const auto& b : plan_.bindings)
        {
            const uint32_t var_id = allocId();
            binding_vars_.emplace(b.binding, var_id);
        }
        if (plan_.oracle_abi)
        {
            in_buf_var_ = binding_vars_.count(0u) ? binding_vars_[0u] : allocId();
            out_buf_var_ = binding_vars_.count(1u) ? binding_vars_[1u] : allocId();
            push_const_var_ = allocId();
        }
        else if (!plan_.user_data.empty() || plan_.hasBindlessResources() || plan_.hasBindlessSamplers() ||
                 hasComputeDispatchLimits())
        {
            user_data_var_ = allocId();
        }
        if (plan_.usesHeapTypedTable())
        {
            heap_typed_table_var_ = allocId();
        }
        local_id_var_ = allocId();
        workgroup_id_var_ = allocId();
        if (opts_.stage == ShaderStage::mesh)
        {
            num_workgroups_var_ = allocId();
        }
        if (dual_)
        {
            dual_lane_var_ = allocId();
            dual_wave_var_ = allocId();
        }

        if (opts_.stage == ShaderStage::mesh)
        {
            findAllocBarriers();
        }
        // ES/GS LDS accesses are the ESGS/GSVS rings, lowered to stage interfaces and private arrays.
        need_lds_ = !legacyRingStage() && ((opts_.lds_bytes > 0u) || prog_.uses_lds);
        if (need_lds_)
        {
            lds_var_ = allocId();
        }
        if (prog_.uses_getpc && !prog_.code_words.empty())
        {
            code_var_ = allocId();
            // RADV expands the initializer into one store per element and copy-propagates them in time
            // quadratic in the count, so only the words from the lowest table address on are embedded.
            const auto total = static_cast<uint32_t>(prog_.code_words.size());
            code_base_words_ = std::min(prog_.code_min_word, total - 1u);
            code_words_ = total - code_base_words_;
            // One OpConstantComposite holds at most 65532 elements. Larger windows keep their tail, where
            // the compiler places the constant pool after the last instruction.
            if (code_words_ > kMaxCompositeWords)
            {
                code_base_words_ = total - kMaxCompositeWords;
                code_words_ = kMaxCompositeWords;
            }
        }
    }

    void SpirvEmitter::emitEntryPoint()
    {
        // OpEntryPoint GLCompute %main "main" <interface vars>
        std::vector<uint32_t> tmp;
        tmp.push_back(execModel());
        tmp.push_back(main_fn_);
        pushString(tmp, "main");
        for (const auto& b : plan_.bindings)
        {
            tmp.push_back(binding_vars_[b.binding]);
        }
        if (heap_typed_table_var_ != 0u)
        {
            tmp.push_back(heap_typed_table_var_);
        }
        if (plan_.oracle_abi)
        {
            tmp.push_back(push_const_var_);
        }
        if (user_data_var_ != 0u)
        {
            tmp.push_back(user_data_var_);
        }
        if (hasWorkgroupBuiltins())
        {
            tmp.push_back(local_id_var_);
            tmp.push_back(workgroup_id_var_);
        }
        if (num_workgroups_var_ != 0u)
        {
            tmp.push_back(num_workgroups_var_);
        }
        if (dual_)
        {
            tmp.push_back(dual_lane_var_);
            tmp.push_back(dual_wave_var_);
        }
        tmp.insert(tmp.end(), gfx_interface_.begin(), gfx_interface_.end());
        if (need_lds_)
        {
            tmp.push_back(lds_var_);
        }
        if (code_var_ != 0u)
        {
            tmp.push_back(code_var_);
        }
        const uint32_t wc = static_cast<uint32_t>(1 + tmp.size());
        entry_sec_.push_back((wc << 16) | spv::OpEntryPoint);
        entry_sec_.insert(entry_sec_.end(), tmp.begin(), tmp.end());

        if (hasWorkgroupBuiltins())
        {
            const auto ls = localSize();
            pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeLocalSize, ls[0], ls[1], ls[2]});
        }
        if (simt_)
        {
            extensions_.insert("SPV_KHR_maximal_reconvergence");
            pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeMaximallyReconvergesKHR});
        }
    }

    void SpirvEmitter::declareInterfaceVariables()
    {
        if (plan_.oracle_abi)
        {
            pushInst(types_consts_, spv::OpVariable, {ty_ptr_pc_struct_, push_const_var_, spv::StorageClassPushConstant});
        }
        if (user_data_var_ != 0u)
        {
            declareUserDataBlock();
        }
        if (hasWorkgroupBuiltins())
        {
            pushInst(types_consts_, spv::OpVariable, {ty_ptr_in_uvec3_, local_id_var_, spv::StorageClassInput});
            pushInst(types_consts_, spv::OpVariable, {ty_ptr_in_uvec3_, workgroup_id_var_, spv::StorageClassInput});
        }
        if (num_workgroups_var_ != 0u)
        {
            pushInst(types_consts_, spv::OpVariable, {ty_ptr_in_uvec3_, num_workgroups_var_, spv::StorageClassInput});
        }
        if (dual_)
        {
            const uint32_t ptr_in_u32 = typePtr(spv::StorageClassInput, ty_u32_);
            pushInst(types_consts_, spv::OpVariable, {ptr_in_u32, dual_lane_var_, spv::StorageClassInput});
            pushInst(types_consts_, spv::OpVariable, {ptr_in_u32, dual_wave_var_, spv::StorageClassInput});
            pushInst(annotations_, spv::OpDecorate,
                      {dual_lane_var_, spv::DecorationBuiltIn, spv::BuiltInSubgroupLocalInvocationId});
            pushInst(annotations_, spv::OpDecorate, {dual_wave_var_, spv::DecorationBuiltIn, spv::BuiltInSubgroupId});
            emitName(dual_lane_var_, "gl_SubgroupInvocationID");
            emitName(dual_wave_var_, "gl_SubgroupID");
            requireCap(spv::CapabilityGroupNonUniform);
        }
    }

    void SpirvEmitter::declareLds()
    {
        if (need_lds_)
        {
            lds_dwords_ = (std::max<uint32_t>(opts_.lds_bytes, 4096u) + 3u) / 4u;
            // Two dwords past the allocation take what ldsIndex sends out of range: writes the first, reads
            // the second, which nothing writes.
            const uint32_t c_lds_n = constU32(lds_dwords_ + 2u);
            ty_arr_lds_ = allocId();
            ty_ptr_wg_arr_ = allocId();
            ty_ptr_wg_u32_ = allocId();
            pushInst(types_consts_, spv::OpTypeArray, {ty_arr_lds_, ty_u32_, c_lds_n});
            pushInst(types_consts_, spv::OpTypePointer, {ty_ptr_wg_arr_, spv::StorageClassWorkgroup, ty_arr_lds_});
            pushInst(types_consts_, spv::OpTypePointer, {ty_ptr_wg_u32_, spv::StorageClassWorkgroup, ty_u32_});
            pushInst(types_consts_, spv::OpVariable, {ty_ptr_wg_arr_, lds_var_, spv::StorageClassWorkgroup});
        }
    }

    void SpirvEmitter::declareCodeTable()
    {
        if (code_var_ != 0u)
        {
            const uint32_t arr_ty = allocId();
            pushInst(types_consts_, spv::OpTypeArray, {arr_ty, ty_u32_, constU32(code_words_)});
            std::vector<uint32_t> elems;
            elems.reserve(code_words_);
            for (size_t w = code_base_words_; w < prog_.code_words.size(); ++w)
            {
                elems.push_back(constU32(prog_.code_words[w]));
            }
            const uint32_t init = allocId();
            std::vector<uint32_t> ops{arr_ty, init};
            ops.insert(ops.end(), elems.begin(), elems.end());
            types_consts_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpConstantComposite);
            types_consts_.insert(types_consts_.end(), ops.begin(), ops.end());
            pushInst(types_consts_, spv::OpVariable, {typePtr(spv::StorageClassPrivate, arr_ty), code_var_, spv::StorageClassPrivate, init});
            emitName(code_var_, "program_code");
        }
    }

    // The function header and the Function variables of the guest registers and the dispatch state.
    void SpirvEmitter::declareRegisterFile()
    {
        // Register file sizes
        num_vgprs_ = std::max<uint32_t>(prog_.max_vgpr + 1u, 4u);
        num_sgprs_ = std::max<uint32_t>({prog_.max_sgpr + 1u, opts_.user_sgprs + 4u, 16u});

        // Function header & entry label
        pushInst(func_header_, spv::OpFunction, {ty_void_, main_fn_, 0u, ty_fn_void_});
        const uint32_t entry_lbl = allocId();
        pushInst(func_header_, spv::OpLabel, {entry_lbl});

        // Function-scoped OpVariables (MUST all appear before any non-OpVariable instruction)
        const uint32_t c0 = constU32(0u);
        v_regs_.resize(num_vgprs_);
        pending_vgpr_orig_.assign(num_vgprs_, 0u);
        pending_vgpr_list_.clear();
        for (uint32_t i = 0; i < num_vgprs_; ++i)
        {
            v_regs_[i] = allocId();
            pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_u32_, v_regs_[i], spv::StorageClassFunction, c0});
        }

        s_regs_.resize(num_sgprs_);
        s_mask_.assign(num_sgprs_, 0u);
        for (uint32_t i = 0; i < num_sgprs_; ++i)
        {
            s_regs_[i] = allocId();
            pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_u32_, s_regs_[i], spv::StorageClassFunction, c0});
            if (needsSgprMask(i))
            {
                s_mask_[i] = allocId();
                pushInst(func_vars_, spv::OpVariable,
                         {ty_ptr_fn_bool_, s_mask_[i], spv::StorageClassFunction, const_false_});
            }
        }

        vcc_var_ = allocId();
        pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_bool_, vcc_var_, spv::StorageClassFunction, const_false_});
        exec_var_ = allocId();
        pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_bool_, exec_var_, spv::StorageClassFunction, const_true_});
        scc_var_ = allocId();
        pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_bool_, scc_var_, spv::StorageClassFunction, const_false_});
        m0_var_ = allocId();
        pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_u32_, m0_var_, spv::StorageClassFunction, c0});

        if (dual_)
        {
            // Bank 1 (lanes 32-63) gets its own copy of the whole register state, SGPRs included: SGPRs
            // stay equal in both banks except where a waterfall makes them per lane.
            allocBankRegisters();
        }
        else
        {
            analyzeLaneSpills(c0);
        }

        if (isGraphics() && gfx().has_done_export)
        {
            ps_alive_var_ = allocId();
            pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_bool_, ps_alive_var_, spv::StorageClassFunction, const_false_});
        }

        if (prog_.has_branches && !structured_)
        {
            pc_var_ = allocId();
            pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_u32_, pc_var_, spv::StorageClassFunction, c0});
            running_var_ = allocId();
            pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_bool_, running_var_, spv::StorageClassFunction, const_true_});
        }
    }

    uint32_t SpirvEmitter::emitLoad(uint32_t ty, uint32_t ptr)
    {
        if (exec_known_ && ptr == exec_var_)
        {
            return const_true_;
        }
        const uint32_t id = allocId();
        pushInst(body_, spv::OpLoad, {ty, id, ptr});
        return id;
    }

    void SpirvEmitter::emitStore(uint32_t ptr, uint32_t val)
    {
        if (ptr == exec_var_)
        {
            exec_known_ = false;
            exec_stored_ = true;
        }
        pushInst(body_, spv::OpStore, {ptr, val});
    }

    // AME_SHADER_INLINE=1: leave the address lookup for the driver to inline (no DontInline).

    // AME_SHADER_EXPLAIN_BLOCKERS=1: print each instruction behind thread_blockers_ (byte offset in the
    // program, lane_blocker bits) to stderr, for matching against an ISA dump.
    void SpirvEmitter::explainBlockers() const
    {
        const bool enabled = ame::config().shader.explain_blockers;
        if (!enabled || blocker_sites_.empty()) return;
        std::vector<std::pair<uint32_t, uint32_t>> rows;
        rows.reserve(blocker_sites_.size());
        for (const auto& [ins, why] : blocker_sites_) rows.emplace_back(static_cast<uint32_t>(ins->source_offset), why);
        std::sort(rows.begin(), rows.end());
        std::string out = "lane blockers 0x" + hexU32(thread_blockers_) + ":";
        for (const auto& [off, why] : rows) out += " " + hexU32(off) + "=" + hexU32(why);
        std::fprintf(stderr, "%s\n", out.c_str());
    }

    std::string SpirvEmitter::hexU32(uint32_t v)
    {
        char buf[12];
        std::snprintf(buf, sizeof(buf), "%X", v);
        return buf;
    }

    bool SpirvEmitter::perThreadDisabled() noexcept
    {
        return !ame::config().shader.per_thread;
    }

    // Opt-in (AME_SHADER_SIMT=1 or full) until the in-game miscompile is found: with it, the title's lit
    // passes came out with wrong colours on NVIDIA where the per-thread / wave-emulated forms were right.
    bool SpirvEmitter::simtDisabled() noexcept
    {
        return ame::config().shader.simt == SimtMode::off;
    }

    bool SpirvEmitter::simtFull() noexcept
    {
        return ame::config().shader.simt == SimtMode::full;
    }

    void SpirvEmitter::loadUserData()
    {
        for (const auto& u : plan_.user_data)
        {
            if (u.sgpr >= num_sgprs_)
            {
                continue;
            }
            const uint32_t ptr = allocId();
            pushInst(body_, spv::OpAccessChain,
                      {ty_ptr_pc_u32_, ptr, user_data_var_, constU32(0u), constU32(u.dword)});
            writeSgprU32(ir::ValueRef::makeSgpr(u.sgpr, 1u), emitLoad(ty_u32_, ptr));
        }
    }

    void SpirvEmitter::emitProlog()
    {
        if (!dual_)
        {
            emitBankProlog();
            return;
        }
        for (uint32_t bank = 0; bank < 2u; ++bank)
        {
            selectBank(bank);
            emitBankProlog();
        }
        selectBank(0u);
    }

    // LocalInvocationIndex of this lane in the guest workgroup.
    uint32_t SpirvEmitter::emitLocalIndex()
    {
        return dual_ ? emitGuestThreadId() : emitLoad(ty_u32_, gfx_local_index_var_);
    }

    bool SpirvEmitter::emitBvhIntersect(const ir::Instruction& ins, std::string* error)
    {
        if (plan_.addressTable() == nullptr)
        {
            return failMsg(error, "image_bvh_intersect_ray without an address table binding");
        }
        const uint32_t fn = emitBvhFunction();
        std::array<uint32_t, 4> t{};
        for (uint32_t i = 0; i < 4; ++i)
        {
            t[i] = (ins.srsrc + i < num_sgprs_) ? emitLoad(ty_u32_, s_regs_[ins.srsrc + i]) : constU32(0u);
        }
        uint32_t slot = 0;
        const uint32_t node_lo = mimgAddr(ins, slot++);
        const uint32_t node = ins.mimg_bvh64 ? makeU64(node_lo, mimgAddr(ins, slot++))
                                             : emitUnop(spv::OpUConvert, u64Type(), node_lo);
        const uint32_t extent = bitcastU32ToF32(mimgAddr(ins, slot++));
        std::vector<uint32_t> org, dir, inv;
        for (uint32_t k = 0; k < 3; ++k)
        {
            org.push_back(bitcastU32ToF32(mimgAddr(ins, slot++)));
        }
        if (ins.mimg_a16)
        {
            // dir.xy, (dir.z, inv.x), inv.yz as f16 pairs.
            std::array<uint32_t, 6> h{};
            for (uint32_t p = 0; p < 3; ++p)
            {
                const auto [lo, hi] = emitUnpackHalf2x16(mimgAddr(ins, slot++));
                h[2u * p] = lo;
                h[2u * p + 1u] = hi;
            }
            dir = {h[0], h[1], h[2]};
            inv = {h[3], h[4], h[5]};
        }
        else
        {
            for (uint32_t k = 0; k < 3; ++k)
            {
                dir.push_back(bitcastU32ToF32(mimgAddr(ins, slot++)));
            }
            for (uint32_t k = 0; k < 3; ++k)
            {
                inv.push_back(bitcastU32ToF32(mimgAddr(ins, slot++)));
            }
        }
        uint32_t merge_lbl = 0;
        beginExecGuard(merge_lbl);
        const uint32_t res = allocId();
        pushInst(body_, spv::OpFunctionCall,
                  {ty_uvec4_, res, fn, makeVector(ty_u32_, {t[0], t[1], t[2], t[3]}), node, extent,
                   makeVector(ty_f32_, org), makeVector(ty_f32_, dir), makeVector(ty_f32_, inv)});
        ++bvh_calls_;
        for (uint32_t i = 0; i < 4; ++i)
        {
            if (ins.vdata + i < num_vgprs_)
            {
                emitStore(v_regs_[ins.vdata + i], extract(ty_u32_, res, i));
            }
        }
        endExecGuard(merge_lbl);
        return true;
    }

    uint32_t SpirvEmitter::constI32(int32_t v)
    {
        const auto bits = static_cast<uint32_t>(v);
        if (const auto it = i32_consts_.find(bits); it != i32_consts_.end())
        {
            return it->second;
        }
        const uint32_t id = allocId();
        pushInst(types_consts_, spv::OpConstant, {ty_i32_, id, bits});
        i32_consts_.emplace(bits, id);
        return id;
    }

    bool SpirvEmitter::failMsg(std::string* error, std::string msg)
    {
        if (error != nullptr)
        {
            *error = std::move(msg);
        }
        return false;
    }

    uint32_t SpirvEmitter::sext6(uint32_t v) noexcept
    {
        return static_cast<uint32_t>(static_cast<int32_t>((v & 0x3Fu) << 26) >> 26);
    }

    void SpirvEmitter::beginExecGuard(uint32_t& merge_lbl)
    {
        const uint32_t active = emitLoad(ty_bool_, exec_var_);
        const uint32_t then_lbl = allocId();
        merge_lbl = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
        pushInst(body_, spv::OpBranchConditional, {active, then_lbl, merge_lbl});
        pushInst(body_, spv::OpLabel, {then_lbl});
    }

    void SpirvEmitter::endExecGuard(uint32_t merge_lbl)
    {
        pushInst(body_, spv::OpBranch, {merge_lbl});
        pushInst(body_, spv::OpLabel, {merge_lbl});
    }

    bool SpirvEmitter::emitInstruction(const ir::Instruction& ins, std::string* error)
    {
        if (!allowsDeferredVgprWrite(ins))
        {
            flushAllPendingVgprs();
        }
        if (thread_)
        {
            // EXEC is only known inside the instruction: branch conditions and block glue load it.
            if (simt_ && reduction_steps_.contains(&ins))
            {
                if (!emitSimtReductionStep(ins))
                {
                    return failMsg(error, "wave reduction that starts with a permlane");
                }
                return true;
            }
            if (simt_ && !reduced_vgprs_.empty() && ins.op != ir::OpKind::v_readlane_b32 &&
                ins.op != ir::OpKind::v_readfirstlane_b32)
            {
                std::erase_if(reduced_vgprs_, [&](uint32_t v) { return writesVgpr(ins, v); });
            }
            if (reduction_steps_.contains(&ins))
            {
                if (ins.op == ir::OpKind::v_permlanex16_b32 || ins.op == ir::OpKind::v_permlane16_b32)
                {
                    writeVgprU32(ins.dst.reg, readU32(ins.src[0])); // the combine that follows is skipped
                }
                return true;
            }
            exec_known_ = exec_true_.contains(&ins);
            exec_stored_ = false;
            const bool ok = emitBankInstruction(ins, error);
            exec_known_ = false;
            if (ok && lds_sync_ && writesLds(ins.op))
            {
                emitLdsSubgroupSync();
            }
            if (ok && exec_stored_ && !writesExec(ins))
            {
                return failMsg(error, "EXEC written by an instruction the per-thread analysis took as keeping it");
            }
            return ok;
        }
        if (!emitWaveInstruction(ins, error))
        {
            return false;
        }
        // Wave-emulated control flow is uniform over the subgroup, so every invocation reaches the barrier.
        if (lds_sync_ && writesLds(ins.op))
        {
            emitLdsSubgroupSync();
        }
        return true;
    }

    bool SpirvEmitter::emitInstructionImpl(const ir::Instruction& ins, std::string* error)
    {
        if (isGraphics() && legacyRingStage() && isLdsMemoryOp(ins.op))
        {
            return emitRingDs(ins, error);
        }
        // Each family handles its own opcodes and declines the rest.
        using Family = std::optional<bool> (SpirvEmitter::*)(const ir::Instruction&, std::string*);
        static constexpr Family kFamilies[] = {
            &SpirvEmitter::emitControlInstruction,
            &SpirvEmitter::emitScalarAlu,
            &SpirvEmitter::emitVectorFloat,
            &SpirvEmitter::emitVector16,
            &SpirvEmitter::emitVectorPacked,
            &SpirvEmitter::emitVectorInt,
            &SpirvEmitter::emitVectorCompare,
            &SpirvEmitter::emitVectorF64,
            &SpirvEmitter::emitLaneInstruction,
            &SpirvEmitter::emitMemoryInstruction,
            &SpirvEmitter::emitImageInstruction,
            &SpirvEmitter::emitLdsInstruction,
        };
        for (const Family family : kFamilies)
        {
            if (const std::optional<bool> handled = (this->*family)(ins, error))
            {
                return *handled;
            }
        }
        if (error != nullptr)
        {
            *error = "Unhandled IR op in SPIR-V emitter";
        }
        return false;
    }

    uint32_t SpirvEmitter::emitBranchCond(ir::OpKind op)
    {
        switch (op)
        {
        case ir::OpKind::cbranch_scc0:
            return emitUnop(spv::OpLogicalNot, ty_bool_, emitLoad(ty_bool_, scc_var_));
        case ir::OpKind::cbranch_scc1:
            return emitLoad(ty_bool_, scc_var_);
        // VCCZ/EXECZ are wave-wide flags, which also keeps every branch wave-uniform so that all lanes
        // stay converged for subgroup operations.
        case ir::OpKind::cbranch_vccz:
            return emitUnop(spv::OpLogicalNot, ty_bool_, waveAnyMask(true));
        case ir::OpKind::cbranch_vccnz:
            return waveAnyMask(true);
        // simt_: EXEC-skip branches are per thread (see readMask, execz).
        case ir::OpKind::cbranch_execz:
            return emitUnop(spv::OpLogicalNot, ty_bool_,
                            simt_ ? emitLoad(ty_bool_, exec_var_) : waveAnyMask(false));
        case ir::OpKind::cbranch_execnz:
            return simt_ ? emitLoad(ty_bool_, exec_var_) : waveAnyMask(false);
        default:
            return const_false_;
        }
    }

    bool SpirvEmitter::emitBody(std::string* error)
    {
        emitProlog();

        if (!prog_.has_branches)
        {
            // Straight-line fast path: emit all blocks sequentially without dispatch loop.
            for (const auto& bb : prog_.blocks)
            {
                for (const auto& ins : bb.insts)
                {
                    if (ins.op == ir::OpKind::endpgm || (ins.op == ir::OpKind::s_setpc_b64 && isLegacyEs()))
                    {
                        flushAllPendingVgprs();
                        emitEpilogue();
                        pushInst(body_, spv::OpReturn, {});
                        pushInst(body_, spv::OpFunctionEnd, {});
                        return true;
                    }
                    if (!emitInstruction(ins, error))
                    {
                        return false;
                    }
                }
            }
            flushAllPendingVgprs();
            emitEpilogue();
            pushInst(body_, spv::OpReturn, {});
            pushInst(body_, spv::OpFunctionEnd, {});
            return true;
        }

        if (structured_)
        {
            return emitStructured(*structured_, error);
        }

        // Dispatch loop, for control flow the structurizer does not handle:
        //   OpLoopMerge %loop_merge %loop_continue None
        //   -> OpSelectionMerge %switch_merge None
        //   -> OpSwitch %pc %switch_default [0 %bb0, 1 %bb1, ...]
        const uint32_t loop_header = allocId();
        const uint32_t loop_body = allocId();
        const uint32_t switch_default = allocId();
        const uint32_t switch_merge = allocId();
        const uint32_t loop_continue = allocId();
        const uint32_t loop_merge = allocId();

        std::vector<uint32_t> bb_labels(prog_.blocks.size());
        for (size_t i = 0; i < prog_.blocks.size(); ++i)
        {
            bb_labels[i] = allocId();
        }

        emitStore(pc_var_, constU32(0u));
        emitStore(running_var_, const_true_);
        pushInst(body_, spv::OpBranch, {loop_header});

        // Loop header
        pushInst(body_, spv::OpLabel, {loop_header});
        pushInst(body_, spv::OpLoopMerge, {loop_merge, loop_continue, 0u});
        pushInst(body_, spv::OpBranch, {loop_body});

        // Loop body: dispatch on %pc
        pushInst(body_, spv::OpLabel, {loop_body});
        const uint32_t pc_val = emitLoad(ty_u32_, pc_var_);
        pushInst(body_, spv::OpSelectionMerge, {switch_merge, 0u});
        {
            const uint32_t wc = static_cast<uint32_t>(3 + prog_.blocks.size() * 2);
            body_.push_back((wc << 16) | spv::OpSwitch);
            body_.push_back(pc_val);
            body_.push_back(switch_default);
            for (size_t i = 0; i < prog_.blocks.size(); ++i)
            {
                body_.push_back(static_cast<uint32_t>(i));
                body_.push_back(bb_labels[i]);
            }
        }

        // Emit each basic block case
        for (size_t bi = 0; bi < prog_.blocks.size(); ++bi)
        {
            const auto& bb = prog_.blocks[bi];
            pushInst(body_, spv::OpLabel, {bb_labels[bi]});

            bool terminated = false;
            for (const auto& ins : bb.insts)
            {
                if (ins.op == ir::OpKind::endpgm || (ins.op == ir::OpKind::s_setpc_b64 && isLegacyEs()))
                {
                    flushAllPendingVgprs();
                    emitStore(running_var_, const_false_);
                    pushInst(body_, spv::OpBranch, {switch_merge});
                    terminated = true;
                    break;
                }
                if (ins.op == ir::OpKind::branch)
                {
                    flushAllPendingVgprs();
                    emitStore(pc_var_, constU32(ins.target_block));
                    pushInst(body_, spv::OpBranch, {switch_merge});
                    terminated = true;
                    break;
                }
                if (ins.op == ir::OpKind::cbranch_scc0 || ins.op == ir::OpKind::cbranch_scc1 ||
                    ins.op == ir::OpKind::cbranch_vccz || ins.op == ir::OpKind::cbranch_vccnz ||
                    ins.op == ir::OpKind::cbranch_execz || ins.op == ir::OpKind::cbranch_execnz)
                {
                    flushAllPendingVgprs();
                    const uint32_t cond = emitBranchCond(ins.op);
                    if (bb.fallthrough_block.has_value())
                    {
                        const uint32_t next_pc = emitSelect(ty_u32_, cond, constU32(ins.target_block),
                                                             constU32(*bb.fallthrough_block));
                        emitStore(pc_var_, next_pc);
                    }
                    else
                    {
                        emitStore(pc_var_, constU32(ins.target_block));
                        emitStore(running_var_, cond);
                    }
                    pushInst(body_, spv::OpBranch, {switch_merge});
                    terminated = true;
                    break;
                }
                if (!emitInstruction(ins, error))
                {
                    return false;
                }
            }

            if (!terminated)
            {
                flushAllPendingVgprs();
                if (bb.fallthrough_block.has_value())
                {
                    emitStore(pc_var_, constU32(*bb.fallthrough_block));
                }
                else
                {
                    emitStore(running_var_, const_false_);
                }
                pushInst(body_, spv::OpBranch, {switch_merge});
            }
        }

        // Default case
        pushInst(body_, spv::OpLabel, {switch_default});
        emitStore(running_var_, const_false_);
        pushInst(body_, spv::OpBranch, {switch_merge});

        // Switch merge -> branch to loop continue or loop merge
        pushInst(body_, spv::OpLabel, {switch_merge});
        const uint32_t still_running = emitLoad(ty_bool_, running_var_);
        pushInst(body_, spv::OpBranchConditional, {still_running, loop_continue, loop_merge});

        // Loop continue
        pushInst(body_, spv::OpLabel, {loop_continue});
        pushInst(body_, spv::OpBranch, {loop_header});

        // Loop merge
        pushInst(body_, spv::OpLabel, {loop_merge});
        emitEpilogue();
        pushInst(body_, spv::OpReturn, {});
        pushInst(body_, spv::OpFunctionEnd, {});
        return true;
    }

    // Plays back the structurizer's steps. Registers are emitted as Function variables and become SSA values
    // afterwards (promoteFunctionVariables in emitSpirv).
    bool SpirvEmitter::emitStructured(const cfg::StructuredProgram& sp, std::string* error)
    {
        std::vector<uint32_t> labels(sp.labels);
        for (auto& l : labels) l = allocId();
        if (sp.uses_selector)
        {
            selector_var_ = allocId();
            pushInst(func_vars_, spv::OpVariable,
                      {ty_ptr_fn_u32_, selector_var_, spv::StorageClassFunction, constU32(0u)});
        }
        if (sp.uses_pending)
        {
            pending_var_ = allocId();
            pushInst(func_vars_, spv::OpVariable,
                      {ty_ptr_fn_u32_, pending_var_, spv::StorageClassFunction, constU32(0u)});
        }
        using Sop = cfg::Step::Op;
        uint32_t cond = 0;
        uint32_t loop_bail = 0;      // merge label the next branch leaves to when the loop budget is spent
        uint32_t loop_bail_cond = 0; // budget left
        for (const cfg::Step& s : sp.steps)
        {
            switch (s.kind)
            {
            case Sop::label:
                pushInst(body_, spv::OpLabel, {labels[s.a]});
                break;
            case Sop::code:
                for (const auto& ins : prog_.blocks[s.a].insts)
                {
                    if (ins.op == ir::OpKind::endpgm || (ins.op == ir::OpKind::s_setpc_b64 && isLegacyEs()))
                    {
                        break;
                    }
                    if (!emitInstruction(ins, error))
                    {
                        return false;
                    }
                }
                flushAllPendingVgprs();
                break;
            case Sop::eval_cond:
                switch (s.ck)
                {
                case cfg::CondKind::block_branch:
                    cond = emitBranchCond(prog_.blocks[s.a].insts.back().op);
                    break;
                case cfg::CondKind::selector_is:
                    cond = emitBinop(spv::OpIEqual, ty_bool_, emitLoad(ty_u32_, selector_var_), constU32(s.a));
                    break;
                case cfg::CondKind::pending_is:
                    cond = emitBinop(spv::OpIEqual, ty_bool_, emitLoad(ty_u32_, pending_var_), constU32(s.a));
                    break;
                }
                break;
            case Sop::set_selector:
            case Sop::set_pending:
            {
                const uint32_t var = (s.kind == Sop::set_selector) ? selector_var_ : pending_var_;
                uint32_t value = constU32(s.a);
                if (s.guard != 0u)
                {
                    const uint32_t old = emitLoad(ty_u32_, var);
                    value = (s.guard == 1u) ? emitSelect(ty_u32_, cond, value, old)
                                            : emitSelect(ty_u32_, cond, old, value);
                }
                emitStore(var, value);
                break;
            }
            case Sop::branch:
                if (loop_bail != 0u)
                {
                    pushInst(body_, spv::OpBranchConditional, {loop_bail_cond, labels[s.a], loop_bail});
                    loop_bail = 0u;
                    break;
                }
                pushInst(body_, spv::OpBranch, {labels[s.a]});
                break;
            case Sop::branch_cond:
                pushInst(body_, spv::OpBranchConditional, {cond, labels[s.a], labels[s.b]});
                break;
            case Sop::selection_merge:
                pushInst(body_, spv::OpSelectionMerge, {labels[s.a], 0u});
                break;
            case Sop::loop_merge:
                // Loop budget: a program whose loops have gone round kLoopBudget times in one invocation
                // leaves every loop at its header from then on. A loop that never ends (guest data the
                // traversal does not expect, a translation fault) would otherwise hang the GPU until the
                // kernel resets it, which costs the whole session.
                if (loop_budget_ != 0u && cfg::loopMergeReachable(sp, s.a))
                {
                    if (loop_budget_var_ == 0u)
                    {
                        loop_budget_var_ = allocId();
                        pushInst(func_vars_, spv::OpVariable,
                                  {ty_ptr_fn_u32_, loop_budget_var_, spv::StorageClassFunction, constU32(0u)});
                    }
                    const uint32_t turns = emitLoad(ty_u32_, loop_budget_var_);
                    emitStore(loop_budget_var_, emitBinop(spv::OpIAdd, ty_u32_, turns, constU32(1u)));
                    loop_bail_cond = emitBinop(spv::OpULessThan, ty_bool_, turns, constU32(loop_budget_));
                    loop_bail = labels[s.a];
                }
                pushInst(body_, spv::OpLoopMerge, {labels[s.a], labels[s.b], 0u});
                break;
            case Sop::switch_default:
                pushInst(body_, spv::OpSwitch, {constU32(0u), labels[s.a]});
                break;
            case Sop::switch_pending:
            {
                const uint32_t pv = emitLoad(ty_u32_, pending_var_);
                pushInst(body_, spv::OpSelectionMerge, {labels[s.c], 0u});
                pushInst(body_, spv::OpSwitch, {pv, labels[s.c], s.a, labels[s.b]});
                break;
            }
            case Sop::exit:
                emitEpilogue();
                pushInst(body_, spv::OpReturn, {});
                break;
            case Sop::unreachable:
                pushInst(body_, spv::OpUnreachable, {});
                break;
            }
        }
        pushInst(body_, spv::OpFunctionEnd, {});
        return true;
    }

    // The NGG epilogue of the title's mesh shaders: when a group exports nothing, lane 0 of the first wave
    // sends GS_ALLOC_REQ, then (only in that wave) waits on s_barrier and exports a dummy primitive, before
    // the s_barrier every wave reaches. On the hardware the other waves end and release the extra barrier.
    // In a Vulkan mesh shader that barrier is in wave-divergent control flow, and the driver's own
    // barrier before its output allocation (RADV) then pairs with the wrong one: the first wave waits at
    // the driver's barrier while the others wait in their exports for its allocation, and the GPU hangs.
    // Output counts are declared up front (OpSetMeshOutputsEXT), so the barrier that follows GS_ALLOC_REQ
    // (only waits, scalar branches and nops between them) orders nothing here and is dropped.
    void SpirvEmitter::findAllocBarriers()
    {
        using Op = ir::OpKind;
        bool after_alloc = false;
        for (const auto& block : prog_.blocks)
        {
            for (const auto& ins : block.insts)
            {
                if (ins.op == Op::s_sendmsg)
                {
                    after_alloc = (static_cast<uint32_t>(ins.simm) & 0xFu) == ir::sendmsg::gs_alloc_req;
                    continue;
                }
                if (!after_alloc)
                {
                    continue;
                }
                switch (ins.op)
                {
                case Op::nop:
                case Op::wait_vscnt:
                case Op::branch:
                case Op::cbranch_scc0:
                case Op::cbranch_scc1:
                case Op::cbranch_vccz:
                case Op::cbranch_vccnz:
                case Op::cbranch_execz:
                case Op::cbranch_execnz: break;
                case Op::barrier:
                    alloc_barriers_.insert(ins.source_offset);
                    after_alloc = false;
                    break;
                default: after_alloc = false; break;
                }
            }
        }
    }

    std::optional<bool> SpirvEmitter::emitControlInstruction(const ir::Instruction& ins, std::string* error)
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
            return true;

        case Op::exp_export:
            return gfxExport(ins, error);

        case Op::interp_p1_f32:
        case Op::interp_p2_f32:
        case Op::interp_mov_f32:
        case Op::interp_p1ll_f16:
        case Op::interp_p1lv_f16:
        case Op::interp_p2_f16:
            return gfxInterp(ins, error);

        case Op::s_swappc_b64:
            if (opts_.stage != ShaderStage::vertex)
            {
                return failMsg(error, "Unsupported scalar instruction: s_swappc_b64 (subroutine call)");
            }
            // The only call in a hardware VS is to the fetch shader, which loads the attributes into their
            // table VGPRs; the return address it leaves behind is never used.
            gfxFetchAttributes();
            if (ins.dst.type == ir::ValueRef::Kind::sgpr)
            {
                storeSgprInit(ins.dst.reg, constU32(0u));
                storeSgprInit(ins.dst.reg + 1u, constU32(0u));
            }
            return true;

        case Op::s_sendmsg:
            if (opts_.stage == ShaderStage::geometry)
            {
                return emitGsMessage(ins, error);
            }
            // GS_ALLOC_REQ: mesh output counts are declared up front (gfxProlog); other messages have no
            // Vulkan-visible effect.
            return true;

        case Op::s_setpc_b64:
            // A legacy ES ends by jumping to the GS half of the merged wave (s6:s7); here the stages split.
            if (isLegacyEs())
            {
                return true;
            }
            return failMsg(error, "Unsupported scalar instruction: s_setpc_b64 (indirect jump)");

        case Op::barrier:
            // In a merged ES+GS wave the barrier orders ESGS ring writes before the GS reads them.
            if (legacyRingStage())
            {
                return true;
            }
            if (isGraphics() && opts_.stage != ShaderStage::mesh)
            {
                return failMsg(error, "s_barrier in a vertex/pixel shader");
            }
            if (alloc_barriers_.contains(ins.source_offset))
            {
                return true;
            }
            pushInst(body_, spv::OpControlBarrier,
                      {constU32(spv::ScopeWorkgroup), constU32(spv::ScopeWorkgroup),
                       constU32(kMemSemAcquireReleaseWorkgroup)});
            return true;

        case Op::wait_vscnt:
            if (has_device_coherence_)
            {
                pushInst(body_, spv::OpMemoryBarrier,
                         {constU32(spv::ScopeDevice), constU32(kMemSemAcquireReleaseDevice)});
            }
            return true;
        default: return std::nullopt;
        }
    }
} // namespace ame::shader::emit

namespace ame::shader
{

    std::optional<std::vector<uint32_t>> emitSpirv(const ir::Program& prog,
                                                    const CompileOptions& opts,
                                                    std::string* error,
                                                    const ResourcePlan* resources,
                                                    EmitInfo* info)
    {
        // Waterfall loops that run once under the identity lowering lose their back edge (single_trip_branches).
        std::optional<ir::Program> single_trip;
        if (resources != nullptr && !resources->single_trip_branches.empty())
        {
            single_trip = prog;
            const auto& latches = resources->single_trip_branches;
            for (auto& bb : single_trip->blocks)
            {
                if (!bb.insts.empty() && bb.insts.back().op == ir::OpKind::cbranch_execnz &&
                    std::find(latches.begin(), latches.end(), bb.insts.back().source_offset) != latches.end())
                {
                    bb.insts.pop_back();
                    bb.branch_target_block.reset();
                }
            }
        }
        emit::SpirvEmitter emitter(single_trip ? *single_trip : prog, opts, resources);
        std::vector<uint32_t> words;
        if (!emitter.build(words, error))
        {
            return std::nullopt;
        }
        if ((!prog.has_branches || emitter.structured()) && ssaPromotionEnabled())
        {
            auto promoted = promoteFunctionVariables(words, error);
            if (!promoted)
            {
                return std::nullopt;
            }
            words = std::move(*promoted);
        }
        if (info != nullptr)
        {
            info->dispatch_blocks = emitter.dispatchBlocks();
            info->form = !prog.has_branches  ? CfgForm::linear
                         : emitter.structured() ? CfgForm::structured
                                                : CfgForm::dispatch_loop;
            info->cfg_fallback = emitter.cfgFallbackReason();
            info->subgroup_size = emitter.subgroupSize();
            info->local_size = emitter.localSize();
            info->dual_bank = emitter.dualBank();
            info->half_wave = emitter.halfWave();
            info->thread_blockers = emitter.threadBlockers();
            info->per_thread = emitter.perThread();
            info->simt = emitter.simt();
        }
        return words;
    }
} // namespace ame::shader
