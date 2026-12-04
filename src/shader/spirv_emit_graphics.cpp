#include "shader/spirv_emitter.hpp"

namespace ame::shader::emit
{
    // Initial wave state per hardware stage (RDNA2 ISA 3.12 for the SGPR order; VGPR layouts verified on the
    // shaders.rpf corpus by registers read before written).
    void SpirvEmitter::gfxProlog()
    {
        const auto& g = gfx();
        switch (opts_.stage)
        {
        case ShaderStage::vertex:
        {
            // v0 = vertex id, v3 = instance id (D3D excludes the draw's base vertex / instance), attributes
            // pre-fetched into their table VGPRs.
            uint32_t vid = loadBuiltinU32(gfx_vertex_index_var_, ty_i32_);
            uint32_t iid = loadBuiltinU32(gfx_instance_index_var_, ty_i32_);
            if (gfx_base_vertex_var_ != 0u)
            {
                vid = emitBinop(spv::OpISub, ty_u32_, vid, loadBuiltinU32(gfx_base_vertex_var_, ty_i32_));
                iid = emitBinop(spv::OpISub, ty_u32_, iid, loadBuiltinU32(gfx_base_instance_var_, ty_i32_));
            }
            // A legacy ES runs as the first half of a merged ES+GS wave: the GS VGPRs v0-v4 come first,
            // so the vertex id is v5 and the instance id v8. s3 (merged wave info) reports a full wave.
            storeVgprInit(g.legacy_es ? 5u : 0u, vid);
            storeVgprInit(g.legacy_es ? 8u : 3u, iid);
            if (g.legacy_es)
            {
                storeSgprInit(3u, constU32(mergedWaveInfo()));
            }
            if (!prog_.uses_swappc)
            {
                gfxFetchAttributes();
            }
            break;
        }
        case ShaderStage::pixel:
        {
            // EXEC starts as the covered (non-helper) lanes; s_wqm re-enables the helpers.
            emitStore(exec_var_, emitUnop(spv::OpLogicalNot, ty_bool_, emitLoad(ty_bool_, gfx_helper_var_)));
            // VGPRs packed in SPI_PS_INPUT_ADDR bit order. Barycentrics stay 0: v_interp_* is lowered to
            // interpolated inputs, and the pre-scan rejects other reads of those VGPRs.
            static constexpr uint8_t kVgprs[16] = {2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1};
            const uint32_t coord = emitLoad(ty_vec4_f32_, gfx_frag_coord_var_);
            uint32_t reg = 0;
            for (uint32_t bit = 0; bit < 16u; ++bit)
            {
                if (((g.spi_ps_input_addr >> bit) & 1u) == 0u) continue;
                uint32_t value = 0;
                if (bit >= 8u && bit <= 11u)
                {
                    value = bitcastF32ToU32(extract(ty_f32_, coord, bit - 8u));
                }
                else if (bit == 12u)
                {
                    value = bitcastF32ToU32(emitSelect(ty_f32_, emitLoad(ty_bool_, gfx_front_facing_var_),
                                                           constF32(1.0f), constF32(-1.0f)));
                }
                else if (bit == 13u)
                {
                    value = (gfx_sample_id_var_ != 0u)
                                ? emitBinop(spv::OpShiftLeftLogical, ty_u32_,
                                             loadBuiltinU32(gfx_sample_id_var_, ty_i32_), constU32(8u))
                                : constU32(0u);
                }
                else if (bit == 14u)
                {
                    const uint32_t ptr = access(typePtr(spv::StorageClassInput, ty_i32_), gfx_sample_mask_in_var_,
                                                {constU32(0u)});
                    value = emitUnop(spv::OpBitcast, ty_u32_, emitLoad(ty_i32_, ptr));
                }
                else if (bit == 15u)
                {
                    const uint32_t x = emitUnop(spv::OpConvertFToU, ty_u32_, extract(ty_f32_, coord, 0u));
                    const uint32_t y = emitUnop(spv::OpConvertFToU, ty_u32_, extract(ty_f32_, coord, 1u));
                    value = packU16x2(x, y);
                }
                if (bit < 7u && gfx_bary_vars_[bit] != 0u)
                {
                    // Hardware I/J weight vertices 1 and 2 against P0 = vertex 0.
                    const uint32_t b = emitLoad(ty_vec3_f32_, gfx_bary_vars_[bit]);
                    storeVgprInit(reg, bitcastF32ToU32(extract(ty_f32_, b, 1u)));
                    storeVgprInit(reg + 1u, bitcastF32ToU32(extract(ty_f32_, b, 2u)));
                    reg += kVgprs[bit];
                    continue;
                }
                for (uint32_t k = 0; k < kVgprs[bit]; ++k)
                {
                    storeVgprInit(reg + k, (bit < 8u) ? constU32(0u) : value);
                }
                reg += kVgprs[bit];
            }
            break;
        }
        case ShaderStage::geometry:
        {
            // Merged ES+GS GS VGPRs: v0 = vtx0 | vtx1 << 16, v1 = vtx2 | vtx3 << 16, v2 = primitive id,
            // v3 = invocation id, v4 = vtx4 | vtx5 << 16, the vtx fields being ESGS ring offsets in dwords.
            // Vertex k's item is placed at k * item size, which ring loads decode back into (vertex, dword).
            const uint32_t item = g.esgs_item_dwords;
            auto pair = [&](uint32_t k) { return (k * item) | (((k + 1u) * item) << 16); };
            storeVgprInit(0u, constU32(pair(0u)));
            storeVgprInit(1u, constU32(pair(2u)));
            storeVgprInit(4u, constU32(pair(4u)));
            storeVgprInit(2u, loadBuiltinU32(gfx_prim_id_var_, ty_i32_));
            storeVgprInit(3u, loadBuiltinU32(gfx_invocation_id_var_, ty_i32_));
            storeSgprInit(3u, constU32(mergedWaveInfo()));
            break;
        }
        case ShaderStage::mesh:
        {
            // Every slot is declared up front and starts culled, so GS_ALLOC_REQ and partial primitive
            // exports need no ordering against the output writes.
            if (bank_ == 0u)
            {
                pushInst(body_, spv::OpSetMeshOutputsEXT,
                          {constU32(g.mesh_max_vertices), constU32(g.mesh_max_primitives)});
            }
            const uint32_t local = emitLocalIndex();
            const uint32_t max_prims = std::max<uint32_t>(1u, g.mesh_max_primitives);
            const uint32_t group_lanes = std::max<uint32_t>(1u, g.mesh_group_lanes);
            const uint32_t zero_tri = makeVector(ty_u32_, {constU32(0u), constU32(0u), constU32(0u)});
            for (uint32_t base = 0u; base < max_prims; base += group_lanes)
            {
                const uint32_t idx = base == 0u ? local : emitBinop(spv::OpIAdd, ty_u32_, local, constU32(base));
                const uint32_t slot = emitGlsl2(GLSLstd450UMin, ty_u32_, idx, constU32(max_prims - 1u));
                emitStore(access(typePtr(spv::StorageClassOutput, ty_bool_), gfx_cull_prim_var_, {slot}),
                          const_true_);
                emitStore(access(typePtr(spv::StorageClassOutput, ty_uvec3_), gfx_prim_indices_var_, {slot}),
                          zero_tri);
            }

            // s3 = {TGsize[31:28], WaveInSubgroup[27:24], ...}; v5 = the subgroup's first thread id plus the
            // thread index (the D3D group id is v5 >> log2(group size)).
            const uint32_t wave_bits = opts_.wave32 ? 5u : 6u;
            const uint32_t waves = (g.mesh_group_lanes + (1u << wave_bits) - 1u) >> wave_bits;
            const uint32_t wave_idx = emitBinop(spv::OpShiftRightLogical, ty_u32_, local, constU32(wave_bits));
            const uint32_t s3 = emitBinop(spv::OpBitwiseOr, ty_u32_, constU32((waves & 0xFu) << 28),
                                           emitBinop(spv::OpShiftLeftLogical, ty_u32_, wave_idx, constU32(24u)));
            storeSgprInit(3u, s3);
            // Console mesh launches are one-dimensional (DispatchMeshX takes only a group count). The runtime
            // folds a count above the device's X limit into a 2D or 3D grid, read back here as the flat index
            // x + X * (y + Y * z).
            const uint32_t wgid = emitLoad(ty_uvec3_, workgroup_id_var_);
            const uint32_t grid = emitLoad(ty_uvec3_, num_workgroups_var_);
            const uint32_t yz = emitBinop(spv::OpIAdd, ty_u32_, extract(ty_u32_, wgid, 1u),
                                          emitBinop(spv::OpIMul, ty_u32_, extract(ty_u32_, grid, 1u),
                                                    extract(ty_u32_, wgid, 2u)));
            const uint32_t wg = emitBinop(spv::OpIAdd, ty_u32_, extract(ty_u32_, wgid, 0u),
                                          emitBinop(spv::OpIMul, ty_u32_, extract(ty_u32_, grid, 0u), yz));
            storeVgprInit(5u, emitBinop(spv::OpIAdd, ty_u32_,
                                           emitBinop(spv::OpIMul, ty_u32_, wg, constU32(g.mesh_group_lanes)),
                                           local));
            break;
        }
        case ShaderStage::compute: break;
        }
    }

    // s3 of a merged ES+GS wave: ES thread count [7:0], GS thread count [15:8], GS wave id [23:16] and
    // wave in group [27:24]. A full wave of both keeps every lane active through the s_bfm_b64 prologue.
    uint32_t SpirvEmitter::mergedWaveInfo() const noexcept
    {
        const uint32_t lanes = opts_.wave32 ? 32u : 64u;
        return lanes | (lanes << 8);
    }

    void SpirvEmitter::gfxFetchAttributes()
    {
        const auto& g = gfx();
        for (size_t i = 0; i < g.vertex_attributes.size(); ++i)
        {
            const auto& a = g.vertex_attributes[i];
            const uint32_t vec = emitLoad(ioVec4Type(a.type), gfx_attr_in_vars_[i]);
            for (uint32_t c = 0; c < std::min<uint32_t>(a.channels, 4u); ++c)
            {
                uint32_t comp = extract(ioScalarType(a.type), vec, c);
                if (a.type != IoType::u32) comp = emitUnop(spv::OpBitcast, ty_u32_, comp);
                if (a.vgpr + c < num_vgprs_) writeVgprU32(static_cast<uint16_t>(a.vgpr + c), comp);
            }
        }
    }

    // (byte offset added to the address VGPR, data/destination VGPR) of each dword a DS ring access moves;
    // nullopt for DS operations that are not plain loads/stores.
    std::optional<std::vector<std::pair<uint32_t, uint32_t>>> SpirvEmitter::ringDwords(
            const ir::Instruction& ins, bool& is_load)
    {
        using Op = ir::OpKind;
        std::vector<std::pair<uint32_t, uint32_t>> out;
        const uint32_t off = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
        auto run = [&](uint32_t base, uint32_t reg, uint32_t n) {
            for (uint32_t k = 0; k < n; ++k) out.emplace_back(base + 4u * k, reg + k);
        };
        is_load = false;
        switch (ins.op)
        {
        case Op::ds_read_b32: is_load = true; run(off, ins.vdst, 1u); break;
        case Op::ds_read_b64: is_load = true; run(off, ins.vdst, 2u); break;
        case Op::ds_read_b128: is_load = true; run(off, ins.vdst, 4u); break;
        case Op::ds_write_b32: run(off, ins.vdata, 1u); break;
        case Op::ds_write_b64: run(off, ins.vdata, 2u); break;
        case Op::ds_write_b128: run(off, ins.vdata, 4u); break;
        case Op::ds_read2_b32:
        case Op::ds_read2st64_b32:
        {
            is_load = true;
            const uint32_t st = (ins.op == Op::ds_read2st64_b32) ? 256u : 4u;
            run(ins.ds_offset0 * st, ins.vdst, 1u);
            run(ins.ds_offset1 * st, ins.vdst + 1u, 1u);
            break;
        }
        case Op::ds_write2_b32:
        case Op::ds_write2st64_b32:
        {
            const uint32_t st = (ins.op == Op::ds_write2st64_b32) ? 256u : 4u;
            run(ins.ds_offset0 * st, ins.vdata, 1u);
            run(ins.ds_offset1 * st, ins.vdata1, 1u);
            break;
        }
        case Op::ds_read2_b64:
        case Op::ds_read2st64_b64:
        {
            is_load = true;
            const uint32_t st = (ins.op == Op::ds_read2st64_b64) ? 512u : 8u;
            run(ins.ds_offset0 * st, ins.vdst, 2u);
            run(ins.ds_offset1 * st, ins.vdst + 2u, 2u);
            break;
        }
        case Op::ds_write2_b64:
        case Op::ds_write2st64_b64:
        {
            const uint32_t st = (ins.op == Op::ds_write2st64_b64) ? 512u : 8u;
            run(ins.ds_offset0 * st, ins.vdata, 2u);
            run(ins.ds_offset1 * st, ins.vdata1, 2u);
            break;
        }
        default: return std::nullopt;
        }
        return out;
    }

    // ES stores go to its own ESGS item (address modulo the item size: the ring base and the lane's slot are
    // whole items). GS loads decode the synthesized vertex offsets into (input vertex, ESGS dword); GS stores
    // land in the invocation's GSVS slice at the offset compileGraphicsStage resolved.
    bool SpirvEmitter::emitRingDs(const ir::Instruction& ins, std::string* error)
    {
        const auto& g = gfx();
        bool is_load = false;
        const auto dwords = ringDwords(ins, is_load);
        if (!dwords)
        {
            return failMsg(error, "Unsupported LDS operation on the legacy ES/GS rings");
        }
        if (isLegacyEs() && is_load)
        {
            return failMsg(error, "legacy ES reads LDS");
        }
        const bool gsvs_store = !is_load && opts_.stage == ShaderStage::geometry;
        uint32_t gsvs_base = 0;
        if (gsvs_store)
        {
            const auto it = std::find_if(g.gsvs_write_offsets.begin(), g.gsvs_write_offsets.end(),
                                         [&](const auto& e) { return e.first == ins.source_offset; });
            if (it == g.gsvs_write_offsets.end())
            {
                return failMsg(error, "GS LDS store without a resolved GSVS offset");
            }
            gsvs_base = it->second;
            for (const auto& d : *dwords)
            {
                if (((gsvs_base + d.first) % 4u) != 0u || (gsvs_base + d.first) / 4u >= ring_dwords_)
                {
                    return failMsg(error, "GS LDS store outside the GSVS ring slice");
                }
            }
        }
        const uint32_t ptr_priv = typePtr(spv::StorageClassPrivate, ty_u32_);
        const uint32_t ptr_in = typePtr(spv::StorageClassInput, ty_u32_);
        uint32_t merge_lbl = 0;
        beginExecGuard(merge_lbl);
        for (const auto& [byte_off, reg] : *dwords)
        {
            if (gsvs_store)
            {
                emitStore(access(ptr_priv, ring_var_, {constU32((gsvs_base + byte_off) / 4u)}),
                           emitLoad(ty_u32_, v_regs_[reg]));
                continue;
            }
            uint32_t addr = emitLoad(ty_u32_, v_regs_[ins.vaddr]);
            if (byte_off != 0u) addr = emitBinop(spv::OpIAdd, ty_u32_, addr, constU32(byte_off));
            const uint32_t d = emitBinop(spv::OpShiftRightLogical, ty_u32_, addr, constU32(2u));
            const uint32_t item = constU32(g.esgs_item_dwords);
            if (!is_load)
            {
                emitStore(access(ptr_priv, ring_var_, {emitBinop(spv::OpUMod, ty_u32_, d, item)}),
                           emitLoad(ty_u32_, v_regs_[reg]));
                continue;
            }
            const uint32_t vtx = emitBinop(spv::OpUDiv, ty_u32_, d, item);
            const uint32_t rem = emitBinop(spv::OpUMod, ty_u32_, d, item);
            const uint32_t slot = emitBinop(spv::OpShiftRightLogical, ty_u32_, rem, constU32(2u));
            const uint32_t comp = laneAnd(rem, 3u);
            const uint32_t in_range = emitBinop(spv::OpULessThan, ty_bool_, vtx, constU32(g.gs_input_vertices));
            const uint32_t vtx_c = emitGlsl2(GLSLstd450UMin, ty_u32_, vtx, constU32(g.gs_input_vertices - 1u));
            uint32_t value = constU32(0u);
            for (uint32_t k = 0; k < g.esgs_item_dwords / 4u; ++k)
            {
                const uint32_t v = emitLoad(ty_u32_, access(ptr_in, gfx_esgs_vars_[k], {vtx_c, comp}));
                const uint32_t hit = emitBinop(spv::OpLogicalAnd, ty_bool_, in_range,
                                                emitBinop(spv::OpIEqual, ty_bool_, slot, constU32(k)));
                value = emitSelect(ty_u32_, hit, v, value);
            }
            emitStore(v_regs_[reg], value);
        }
        endExecGuard(merge_lbl);
        return true;
    }

    // s_sendmsg MSG_GS: CUT (op 1), EMIT (op 2) and EMIT_CUT (op 3) of stream SIMM16[9:8], for the lanes in
    // EXEC (ISA 12.5.1). Emits are counted per invocation and replayed from the GSVS slice at the end, as the
    // hardware's copy shader only reads the ring once the GS is done.
    bool SpirvEmitter::emitGsMessage(const ir::Instruction& ins, std::string* error)
    {
        const uint32_t simm = ins.src[0].imm;
        if ((simm & 0xFu) != ir::sendmsg::gs)
        {
            return true; // GS_DONE and the other messages have no Vulkan-visible effect
        }
        const uint32_t gs_op = (simm >> 4) & 7u;
        if (((simm >> 8) & 3u) != 0u)
        {
            return failMsg(error, "GS emit to a stream other than 0");
        }
        if (gs_op == 0u)
        {
            return true;
        }
        uint32_t merge_lbl = 0;
        beginExecGuard(merge_lbl);
        if (gs_op == 2u || gs_op == 3u)
        {
            const uint32_t c = emitLoad(ty_u32_, gs_count_var_);
            emitStore(gs_count_var_, emitGlsl2(GLSLstd450UMin, ty_u32_, emitBinop(spv::OpIAdd, ty_u32_, c, constU32(1u)),
                                                 constU32(gfx().gs_max_vertices)));
        }
        if (gs_op == 1u || gs_op == 3u)
        {
            // The last emitted vertex ends its strip (a cut before the first emit has nothing to end).
            const uint32_t c = emitLoad(ty_u32_, gs_count_var_);
            const uint32_t none = emitBinop(spv::OpIEqual, ty_bool_, c, constU32(0u));
            const uint32_t last = emitBinop(spv::OpISub, ty_u32_, c, constU32(1u));
            const uint32_t word = emitSelect(ty_u32_, none, constU32(0u),
                                              emitBinop(spv::OpShiftRightLogical, ty_u32_, last, constU32(5u)));
            const uint32_t bit = emitSelect(ty_u32_, none, constU32(0u),
                                             emitBinop(spv::OpShiftLeftLogical, ty_u32_, constU32(1u), laneAnd(last, 31u)));
            const uint32_t ptr = access(typePtr(spv::StorageClassPrivate, ty_u32_), gs_cut_var_, {word});
            emitStore(ptr, emitBinop(spv::OpBitwiseOr, ty_u32_, emitLoad(ty_u32_, ptr), bit));
        }
        endExecGuard(merge_lbl);
        return true;
    }

    // ES: the ESGS item leaves through the slot outputs.
    void SpirvEmitter::emitEsFlush()
    {
        const uint32_t ptr_priv = typePtr(spv::StorageClassPrivate, ty_u32_);
        for (uint32_t k = 0; k < gfx().esgs_item_dwords / 4u; ++k)
        {
            std::array<uint32_t, 4> c{};
            for (uint32_t i = 0; i < 4u; ++i) c[i] = emitLoad(ty_u32_, access(ptr_priv, ring_var_, {constU32(4u * k + i)}));
            const uint32_t v = allocId();
            pushInst(body_, spv::OpCompositeConstruct, {ty_uvec4_, v, c[0], c[1], c[2], c[3]});
            emitStore(gfx_esgs_vars_[k], v);
        }
    }

    // GS: emit the recorded vertices in order from the GSVS slice (signature row r at dwords 4r..4r+3),
    // ending a strip after each vertex marked by CUT.
    void SpirvEmitter::emitGsReplay()
    {
        const auto& g = gfx();
        const uint32_t ptr_priv = typePtr(spv::StorageClassPrivate, ty_u32_);
        const uint32_t i_var = allocId();
        pushInst(func_vars_, spv::OpVariable, {ty_ptr_fn_u32_, i_var, spv::StorageClassFunction, constU32(0u)});
        const uint32_t count = emitLoad(ty_u32_, gs_count_var_);
        const uint32_t header = allocId();
        const uint32_t check = allocId();
        const uint32_t body = allocId();
        const uint32_t cont = allocId();
        const uint32_t merge = allocId();
        pushInst(body_, spv::OpBranch, {header});
        pushInst(body_, spv::OpLabel, {header});
        pushInst(body_, spv::OpLoopMerge, {merge, cont, 0u});
        pushInst(body_, spv::OpBranch, {check});
        pushInst(body_, spv::OpLabel, {check});
        const uint32_t i = emitLoad(ty_u32_, i_var);
        pushInst(body_, spv::OpBranchConditional, {emitBinop(spv::OpULessThan, ty_bool_, i, count), body, merge});
        pushInst(body_, spv::OpLabel, {body});
        const uint32_t base = emitBinop(spv::OpIMul, ty_u32_, i, constU32(g.gsvs_vertex_dwords));
        auto row_vec4 = [&](uint32_t row) {
            std::array<uint32_t, 4> c{};
            for (uint32_t k = 0; k < 4u; ++k)
            {
                const uint32_t idx = emitBinop(spv::OpIAdd, ty_u32_, base, constU32(4u * row + k));
                c[k] = bitcastU32ToF32(emitLoad(ty_u32_, access(ptr_priv, ring_var_, {idx})));
            }
            const uint32_t v = allocId();
            pushInst(body_, spv::OpCompositeConstruct, {ty_vec4_f32_, v, c[0], c[1], c[2], c[3]});
            return v;
        };
        if (gfx_position_var_ != 0u) emitStore(gfx_position_var_, row_vec4(g.gs_position_row));
        for (size_t k = 0; k < g.gs_outputs.size(); ++k) emitStore(gfx_gs_out_vars_[k], row_vec4(g.gs_outputs[k].row));
        pushInst(body_, spv::OpEmitVertex, {});
        const uint32_t word = emitLoad(ty_u32_, access(ptr_priv, gs_cut_var_,
                                                        {emitBinop(spv::OpShiftRightLogical, ty_u32_, i, constU32(5u))}));
        const uint32_t cut = emitBinop(spv::OpINotEqual, ty_bool_,
                                        laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, word, laneAnd(i, 31u)), 1u),
                                        constU32(0u));
        const uint32_t end_lbl = allocId();
        const uint32_t after = allocId();
        pushInst(body_, spv::OpSelectionMerge, {after, 0u});
        pushInst(body_, spv::OpBranchConditional, {cut, end_lbl, after});
        pushInst(body_, spv::OpLabel, {end_lbl});
        pushInst(body_, spv::OpEndPrimitive, {});
        pushInst(body_, spv::OpBranch, {after});
        pushInst(body_, spv::OpLabel, {after});
        pushInst(body_, spv::OpBranch, {cont});
        pushInst(body_, spv::OpLabel, {cont});
        emitStore(i_var, emitBinop(spv::OpIAdd, ty_u32_, i, constU32(1u)));
        pushInst(body_, spv::OpBranch, {header});
        pushInst(body_, spv::OpLabel, {merge});
    }

    // Lanes without a `done` export under EXEC are killed, which is how the hardware discards.
    void SpirvEmitter::emitEpilogue()
    {
        if (isLegacyEs())
        {
            emitEsFlush();
        }
        if (opts_.stage == ShaderStage::geometry)
        {
            emitGsReplay();
        }
        if (ps_alive_var_ == 0u)
        {
            return;
        }
        const uint32_t dead = emitUnop(spv::OpLogicalNot, ty_bool_, emitLoad(ty_bool_, ps_alive_var_));
        const uint32_t kill_lbl = allocId();
        const uint32_t merge_lbl = allocId();
        pushInst(body_, spv::OpSelectionMerge, {merge_lbl, 0u});
        pushInst(body_, spv::OpBranchConditional, {dead, kill_lbl, merge_lbl});
        pushInst(body_, spv::OpLabel, {kill_lbl});
        pushInst(body_, spv::OpKill, {});
        pushInst(body_, spv::OpLabel, {merge_lbl});
    }

    // Stores `value` to `ptr` only on EXEC-active lanes (exports never write inactive lanes).
    void SpirvEmitter::storeActive(uint32_t ptr, uint32_t ty, uint32_t value, uint32_t active)
    {
        if (active == 0u)
        {
            // Inside an EXEC guard (mesh outputs cannot be read back for a select).
            emitStore(ptr, value);
            return;
        }
        const uint32_t old = emitLoad(ty, ptr);
        emitStore(ptr, emitSelect(ty, active, value, old));
    }

    // Component c of an export as raw u32 bits; compressed exports carry f16 pairs (expanded to f32).
    uint32_t SpirvEmitter::exportComponent(const ir::Instruction& ins, uint32_t c, bool as_f32_from_f16)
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

    uint32_t SpirvEmitter::u32As(IoType t, uint32_t u)
    {
        return (t == IoType::u32) ? u : emitUnop(spv::OpBitcast, ioScalarType(t), u);
    }

    uint32_t SpirvEmitter::vertexSlot()
    {
        return emitGlsl2(GLSLstd450UMin, ty_u32_, emitLocalIndex(),
                          constU32(std::max<uint32_t>(1u, gfx().mesh_max_vertices) - 1u));
    }

    // Pointer to component `c` of a per-vertex output (mesh outputs are indexed by the vertex slot).
    uint32_t SpirvEmitter::perVertexPtr(uint32_t var, uint32_t elem_ty, std::initializer_list<uint32_t> idx)
    {
        std::vector<uint32_t> chain;
        if (opts_.stage == ShaderStage::mesh) chain.push_back(vertexSlot());
        chain.insert(chain.end(), idx.begin(), idx.end());
        const uint32_t id = allocId();
        std::vector<uint32_t> ops{typePtr(spv::StorageClassOutput, elem_ty), id, var};
        ops.insert(ops.end(), chain.begin(), chain.end());
        body_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpAccessChain);
        body_.insert(body_.end(), ops.begin(), ops.end());
        return id;
    }

    bool SpirvEmitter::gfxExport(const ir::Instruction& ins, std::string* error)
    {
        if (!isGraphics())
        {
            return failMsg(error, "exp in a compute shader");
        }
        if (opts_.stage != ShaderStage::pixel)
        {
            uint32_t merge_lbl = 0;
            beginExecGuard(merge_lbl);
            const bool ok = gfxExportGeometry(ins, error);
            endExecGuard(merge_lbl);
            return ok;
        }
        const auto& g = gfx();
        const uint32_t active = emitLoad(ty_bool_, exec_var_);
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
                                       emitBinop(spv::OpShiftLeftLogical, ty_u32_, raw, constU32(16u)),
                                       constU32(16u));
                    }
                    const uint32_t ty = ioScalarType(t);
                    storeActive(access(typePtr(spv::StorageClassOutput, ty), gfx_mrt_vars_[tgt], {constU32(c)}), ty,
                                 u32As(t, v), active);
                    if (alpha_only)
                    {
                        // Alpha stays in .a too, for blend factors that read the source alpha.
                        storeActive(access(typePtr(spv::StorageClassOutput, ty), gfx_mrt_vars_[tgt], {constU32(0u)}),
                                     ty, u32As(t, v), active);
                    }
                }
            }
            else if (tgt == ir::exp_target::mrtz)
            {
                // 32-bit Z export layout: x = depth, y = stencil reference, z = sample mask.
                if (enabled(0) && gfx_frag_depth_var_ != 0u)
                {
                    storeActive(gfx_frag_depth_var_, ty_f32_, bitcastU32ToF32(exportComponent(ins, 0u, true)),
                                 active);
                }
                if (enabled(1) && gfx_stencil_var_ != 0u)
                {
                    storeActive(gfx_stencil_var_, ty_i32_,
                                 emitUnop(spv::OpBitcast, ty_i32_, exportComponent(ins, 1u, false)), active);
                }
                if (enabled(2) && gfx_sample_mask_out_var_ != 0u)
                {
                    storeActive(access(typePtr(spv::StorageClassOutput, ty_i32_), gfx_sample_mask_out_var_,
                                        {constU32(0u)}),
                                 ty_i32_, emitUnop(spv::OpBitcast, ty_i32_, exportComponent(ins, 2u, false)),
                                 active);
                }
            }
            else if (tgt != ir::exp_target::null_target)
            {
                return failMsg(error, "exp target " + std::to_string(tgt) + " in a pixel shader");
            }
            if (ins.exp_done && ps_alive_var_ != 0u)
            {
                emitStore(ps_alive_var_,
                           emitBinop(spv::OpLogicalOr, ty_bool_, emitLoad(ty_bool_, ps_alive_var_), active));
            }
            return true;
        }
        return failMsg(error, "unreachable");
    }

    // VS / mesh exports, emitted under an EXEC guard.
    bool SpirvEmitter::gfxExportGeometry(const ir::Instruction& ins, std::string* error)
    {
        const auto& g = gfx();
        const uint32_t active = 0u;
        const uint8_t tgt = ins.exp_tgt;
        auto enabled = [&](uint32_t c) { return ((ins.exp_en >> c) & 1u) != 0u; };

        if (tgt == ir::exp_target::pos0)
        {
            for (uint32_t c = 0; c < 4u; ++c)
            {
                if (!enabled(c)) continue;
                storeActive(perVertexPtr(gfx_position_var_, ty_f32_, {constU32(c)}), ty_f32_,
                             bitcastU32ToF32(exportComponent(ins, c, true)), active);
            }
            return true;
        }
        if (tgt > ir::exp_target::pos0 && tgt <= ir::exp_target::pos3)
        {
            if (((g.pa_cl_vs_out_cntl >> 21) & 1u) != 0u)
            {
                return failMsg(error, "Unsupported VS misc export vector (point size / layer / viewport)");
            }
            // pos1/pos2 hold clip/cull distances 0-3 / 4-7; each slot is clip or cull per PA_CL_VS_OUT_CNTL.
            const uint32_t base = (tgt - ir::exp_target::pos0 - 1u) * 4u;
            for (uint32_t c = 0; c < 4u; ++c)
            {
                const uint32_t d = base + c;
                if (!enabled(c) || d >= 8u) continue;
                const uint32_t value = bitcastU32ToF32(exportComponent(ins, c, true));
                if (((gfx_clip_mask_ >> d) & 1u) != 0u && gfx_clip_var_ != 0u)
                {
                    const uint32_t rank = popcount8(gfx_clip_mask_ & ((1u << d) - 1u));
                    storeActive(perVertexPtr(gfx_clip_var_, ty_f32_, {constU32(rank)}), ty_f32_, value, active);
                }
                if (((gfx_cull_mask_ >> d) & 1u) != 0u && gfx_cull_var_ != 0u)
                {
                    const uint32_t rank = popcount8(gfx_cull_mask_ & ((1u << d) - 1u));
                    storeActive(perVertexPtr(gfx_cull_var_, ty_f32_, {constU32(rank)}), ty_f32_, value, active);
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
                    storeActive(perVertexPtr(gfx_param_vars_[p][0], ty_f32_, {constU32(c)}), ty_f32_,
                                 bitcastU32ToF32(raw), active);
                    continue;
                }
                // f16 parameters travel as f32 so the rasterizer interpolates them; packed pairs split the
                // high halves into a second location.
                const auto [lo, hi] = emitUnpackHalf2x16(raw);
                storeActive(perVertexPtr(gfx_param_vars_[p][0], ty_f32_, {constU32(c)}), ty_f32_, lo, active);
                if (fp16 == 2u)
                {
                    storeActive(perVertexPtr(gfx_param_vars_[p][1], ty_f32_, {constU32(c)}), ty_f32_, hi,
                                 active);
                }
            }
            return true;
        }
        if (tgt == ir::exp_target::prim && opts_.stage == ShaderStage::mesh)
        {
            // {null[31], edge2[29], v2[28:20], edge1[19], v1[18:10], edge0[9], v0[8:0]}, one primitive per thread.
            const uint32_t raw = emitLoad(ty_u32_, v_regs_[ins.exp_vsrc[0]]);
            const uint32_t vmax = constU32(std::max<uint32_t>(1u, g.mesh_max_vertices) - 1u);
            std::vector<uint32_t> idx;
            for (uint32_t k = 0; k < 3u; ++k)
            {
                const uint32_t f = emitBinop(spv::OpBitwiseAnd, ty_u32_,
                                              emitBinop(spv::OpShiftRightLogical, ty_u32_, raw, constU32(10u * k)),
                                              constU32(0x1FFu));
                idx.push_back(emitGlsl2(GLSLstd450UMin, ty_u32_, f, vmax));
            }
            const uint32_t slot = emitGlsl2(GLSLstd450UMin, ty_u32_, emitLocalIndex(),
                                             constU32(std::max<uint32_t>(1u, g.mesh_max_primitives) - 1u));
            storeActive(access(typePtr(spv::StorageClassOutput, ty_uvec3_), gfx_prim_indices_var_, {slot}), ty_uvec3_,
                         makeVector(ty_u32_, idx), active);
            const uint32_t culled = emitBinop(spv::OpINotEqual, ty_bool_,
                                               emitBinop(spv::OpShiftRightLogical, ty_u32_, raw, constU32(31u)),
                                               constU32(0u));
            storeActive(access(typePtr(spv::StorageClassOutput, ty_bool_), gfx_cull_prim_var_, {slot}), ty_bool_,
                         culled, active);
            return true;
        }
        return failMsg(error, "exp target " + std::to_string(tgt) + " is not supported in this stage");
    }

    // Interpolated (or flat) attribute component; f16 attributes arrive widened to f32.
    uint32_t SpirvEmitter::psAttrComponent(uint32_t attr, uint32_t chan, bool high)
    {
        const uint32_t var = gfx_ps_attr_vars_[attr][high ? 1u : 0u];
        if (gfx().barycentric_fallback && gfx().attributes[attr].mode != InterpMode::flat)
        {
            return psVertexComponent(attr, chan, high, 0u);
        }
        return emitLoad(ty_f32_, access(typePtr(spv::StorageClassInput, ty_f32_), var, {constU32(chan)}));
    }

    uint32_t SpirvEmitter::psVertexComponent(uint32_t attr, uint32_t chan, bool high, uint32_t vertex)
    {
        const uint32_t var = gfx_ps_attr_vars_[attr][high ? 1u : 0u];
        return emitLoad(ty_f32_,
                         access(typePtr(spv::StorageClassInput, ty_f32_), var, {constU32(vertex), constU32(chan)}));
    }

    // Barycentric fallback: P0 + P10 * I (p1) and P20 * J + D (p2), as the hardware evaluates them.
    uint32_t SpirvEmitter::psInterpArith(const ir::Instruction& ins, bool second)
    {
        const uint32_t a = ins.interp_attr;
        const uint32_t p0 = psVertexComponent(a, ins.interp_chan, ins.interp_high, 0u);
        const uint32_t pk = psVertexComponent(a, ins.interp_chan, ins.interp_high, second ? 2u : 1u);
        const uint32_t delta = emitBinop(spv::OpFSub, ty_f32_, pk, p0);
        const uint32_t w = bitcastU32ToF32(readU32(ins.src[0]));
        uint32_t acc = p0;
        if (second)
        {
            // P2_F32 accumulates onto its destination, P2_F16 onto the P1LL result in src2.
            acc = (ins.op == ir::OpKind::interp_p2_f32) ? bitcastU32ToF32(readU32(ins.dst))
                                                         : bitcastU32ToF32(readU32(ins.src[1]));
        }
        return emitGlsl3(GLSLstd450Fma, ty_f32_, delta, w, acc);
    }

    bool SpirvEmitter::gfxInterp(const ir::Instruction& ins, std::string* error)
    {
        if (opts_.stage != ShaderStage::pixel)
        {
            return failMsg(error, "v_interp_* outside a pixel shader");
        }
        const auto& g = gfx();
        const uint32_t attr = ins.interp_attr;
        if (attr >= GraphicsEmitConfig::kMaxParams || gfx_ps_attr_vars_[attr][ins.interp_high ? 1u : 0u] == 0u)
        {
            return failMsg(error, "v_interp_* attribute " + std::to_string(attr) + " has no input");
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
            // The P1/P2 pair (or P1LL/P1LV + P2_F16) yields the attribute interpolated at the barycentric the
            // pre-scan mapped to the input's decoration; both halves write the final value.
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
                    return failMsg(error, "Unsupported v_interp_mov_f32 P10/P20 (per-vertex attribute deltas)");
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
                const uint32_t hi = (g.attr_fp16[attr] == 2u && gfx_ps_attr_vars_[attr][1] != 0u)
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
        return failMsg(error, "unexpected interpolation op");
    }
} // namespace ame::shader::emit
