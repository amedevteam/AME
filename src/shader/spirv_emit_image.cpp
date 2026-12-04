#include "shader/spirv_emitter.hpp"

namespace ame::shader::emit
{
    // Loads a descriptor (image / sampler / texel buffer) for an instruction, indexing bindless arrays.
    uint32_t SpirvEmitter::loadDescriptor(uint32_t binding, bool indexed, uint8_t head_sgpr, bool non_uniform)
    {
        const auto& di = descriptors_.at(binding);
        uint32_t ptr = di.var;
        if (di.is_array)
        {
            const uint32_t idx =
                indexed ? descriptorArrayIndex(head_sgpr, non_uniform, di.kind == ResourceKind::sampler)
                        : constU32(0u);
            ptr = allocId();
            pushInst(body_, spv::OpAccessChain, {di.elem_ptr_type, ptr, di.var, idx});
            if (non_uniform)
            {
                requireNonUniformCap(di.kind);
                decorateNonUniform(ptr);
            }
        }
        const uint32_t val = emitLoad(di.elem_type, ptr);
        if (di.is_array && non_uniform)
        {
            decorateNonUniform(val);
        }
        return val;
    }

    // Address component j following `whole` full-dword operands (offset/bias/z-compare). With A16 the
    // components are packed two per dword (16-bit ints, or f16 widened to f32 bits when as_float).
    uint32_t SpirvEmitter::mimgComp(const ir::Instruction& ins, uint32_t whole, uint32_t j, bool as_float)
    {
        if (!ins.mimg_a16)
        {
            return mimgAddr(ins, whole + j);
        }
        const uint32_t w = mimgAddr(ins, whole + j / 2u);
        if (as_float)
        {
            const auto [lo, hi] = emitUnpackHalf2x16(w);
            return bitcastF32ToU32(((j & 1u) != 0u) ? hi : lo);
        }
        return laneAnd(((j & 1u) != 0u) ? emitBinop(spv::OpShiftRightLogical, ty_u32_, w, constU32(16u)) : w,
                        0xFFFFu);
    }

    // GFX10 cube sampling takes face-projected (s, t, face) as produced by v_cube{sc,tc,ma,id}_f32
    // (s, t in [1, 2]); Vulkan wants a direction vector, so invert the projection per face.
    uint32_t SpirvEmitter::emitCubeDirection(const std::vector<uint32_t>& stf)
    {
        const uint32_t u = emitBinop(spv::OpFMul, ty_f32_, emitBinop(spv::OpFSub, ty_f32_, stf[0], constF32(1.5f)),
                                      constF32(2.0f));
        const uint32_t v = emitBinop(spv::OpFMul, ty_f32_, emitBinop(spv::OpFSub, ty_f32_, stf[1], constF32(1.5f)),
                                      constF32(2.0f));
        // Cube arrays encode slice * 8 + face; the array slice is dropped (non-arrayed cube view).
        const uint32_t face =
            laneAnd(emitUnop(spv::OpConvertFToU, ty_u32_, emitGlsl1(GLSLstd450RoundEven, ty_f32_, stf[2])), 7u);
        const uint32_t nu = emitUnop(spv::OpFNegate, ty_f32_, u);
        const uint32_t nv = emitUnop(spv::OpFNegate, ty_f32_, v);
        const uint32_t one = constF32(1.0f);
        const uint32_t mone = constF32(-1.0f);
        // Rows: +X, -X, +Y, -Y, +Z, -Z.
        const std::array<std::array<uint32_t, 3>, 6> dirs{{
            {one, nv, nu}, {mone, nv, u}, {u, one, v}, {u, mone, nv}, {u, nv, one}, {nu, nv, mone},
        }};
        std::array<uint32_t, 3> c{dirs[5][0], dirs[5][1], dirs[5][2]};
        for (int f = 4; f >= 0; --f)
        {
            const uint32_t is_f = emitBinop(spv::OpIEqual, ty_bool_, face, constU32(static_cast<uint32_t>(f)));
            for (size_t k = 0; k < 3; ++k)
            {
                c[k] = emitSelect(ty_f32_, is_f, dirs[static_cast<size_t>(f)][k], c[k]);
            }
        }
        return makeVector(ty_f32_, {c[0], c[1], c[2]});
    }

    // Direction-space gradient of a cube sample whose face-space (s, t) derivatives are (ds, dt). The direction
    // from emitCubeDirection has a unit major axis, so the in-face components move by 2 * ds / 2 * dt and
    // the major one not at all; the driver's projection back to face space (Mesa ac_nir prepare_cube_coords:
    // deriv_sc / |2 ma|, deriv_ma = 0) then recovers ds / dt exactly.
    uint32_t SpirvEmitter::emitCubeGradient(uint32_t face_coord, uint32_t ds, uint32_t dt)
    {
        const uint32_t du = emitBinop(spv::OpFMul, ty_f32_, ds, constF32(2.0f));
        const uint32_t dv = emitBinop(spv::OpFMul, ty_f32_, dt, constF32(2.0f));
        const uint32_t face =
            laneAnd(emitUnop(spv::OpConvertFToU, ty_u32_, emitGlsl1(GLSLstd450RoundEven, ty_f32_, face_coord)), 7u);
        const uint32_t ndu = emitUnop(spv::OpFNegate, ty_f32_, du);
        const uint32_t ndv = emitUnop(spv::OpFNegate, ty_f32_, dv);
        const uint32_t zero = constF32(0.0f);
        // Rows: +X, -X, +Y, -Y, +Z, -Z (the derivatives of emitCubeDirection's rows).
        const std::array<std::array<uint32_t, 3>, 6> rows{{
            {zero, ndv, ndu}, {zero, ndv, du}, {du, zero, dv}, {du, zero, ndv}, {du, ndv, zero}, {ndu, ndv, zero},
        }};
        std::array<uint32_t, 3> c{rows[5][0], rows[5][1], rows[5][2]};
        for (int f = 4; f >= 0; --f)
        {
            const uint32_t is_f = emitBinop(spv::OpIEqual, ty_bool_, face, constU32(static_cast<uint32_t>(f)));
            for (size_t k = 0; k < 3; ++k)
            {
                c[k] = emitSelect(ty_f32_, is_f, rows[static_cast<size_t>(f)][k], c[k]);
            }
        }
        return makeVector(ty_f32_, {c[0], c[1], c[2]});
    }

    uint32_t SpirvEmitter::constIvec(const std::vector<int32_t>& v)
    {
        if (v.size() == 1u)
        {
            return constI32(v[0]);
        }
        const uint32_t vty = (v.size() == 2u) ? ty_ivec2_ : ((v.size() == 3u) ? ty_ivec3_ : ty_ivec4_);
        std::vector<uint32_t> ops{vty, allocId()};
        for (const int32_t c : v)
        {
            ops.push_back(constI32(c));
        }
        types_consts_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | spv::OpConstantComposite);
        types_consts_.insert(types_consts_.end(), ops.begin(), ops.end());
        return ops[1];
    }

    // MIMG texel offsets: 6-bit signed fields at bits [5:0], [13:8], [21:16] of the offset dword.
    std::vector<uint32_t> SpirvEmitter::unpackTexelOffsetLanes(uint32_t offset_dw, uint32_t n)
    {
        std::vector<uint32_t> oc;
        for (uint32_t i = 0; i < n; ++i)
        {
            uint32_t f = emitBinop(spv::OpShiftLeftLogical, ty_u32_, offset_dw, constU32(26u - 8u * i));
            f = emitBinop(spv::OpShiftRightArithmetic, ty_u32_, f, constU32(26u));
            oc.push_back(emitUnop(spv::OpBitcast, ty_i32_, f));
        }
        return oc;
    }

    uint32_t SpirvEmitter::unpackTexelOffsets(uint32_t offset_dw, uint32_t n)
    {
        return makeVector(ty_i32_, unpackTexelOffsetLanes(offset_dw, n));
    }

    // The value `reg` holds at `at` when a v_mov_b32 of an immediate in the same block sets it and nothing in
    // between may overwrite it (sample offsets must be constants in Vulkan; the compiler materializes them so).
    std::optional<uint32_t> SpirvEmitter::constantVgprBefore(const ir::Instruction& at, uint32_t reg) const
    {
        for (const auto& bb : prog_.blocks)
        {
            const auto it = std::find_if(bb.insts.begin(), bb.insts.end(), [&](const ir::Instruction& i) {
                return i.source_offset == at.source_offset;
            });
            if (it == bb.insts.end())
            {
                continue;
            }
            for (auto p = std::make_reverse_iterator(it); p != bb.insts.rend(); ++p)
            {
                if (p->op == ir::OpKind::v_mov && p->dst.type == ir::ValueRef::Kind::vgpr && p->dst.reg == reg &&
                    p->src[0].type == ir::ValueRef::Kind::imm_u32 && !p->has_dpp16 && !p->has_dpp8 &&
                    !p->has_sdwa && !p->src[0].neg && !p->src[0].abs)
                {
                    return p->src[0].imm;
                }
                if (ir::mayWriteVgpr(*p, reg))
                {
                    return std::nullopt;
                }
            }
            return std::nullopt;
        }
        return std::nullopt;
    }

    // gather4 at a LOD other than 0 without VK_AMD_texture_gather_bias_lod: the 2x2 footprint at level
    // n = clamp(floor(lod + 0.5), 0, levels - 1) (the hardware's choice for fractional LODs too) is read with
    // four explicit-LOD samples at texel centers. Point and bilinear filtering return the texel unchanged
    // there; min/max reduction samplers and a sampler LOD bias or clamp on an explicit LOD do not match.
    std::array<uint32_t, 4> SpirvEmitter::emitGatherLodFallback(uint32_t si, uint32_t img,
                                                                const std::vector<uint32_t>& fc, uint32_t lod,
                                                                uint32_t offset_dw,
                                                                std::optional<uint32_t> const_offset,
                                                                uint32_t component, uint32_t vec4_ty, SampledType st,
                                                                bool non_uniform)
    {
        requireCap(spv::CapabilityImageQuery);
        const bool arrayed = fc.size() > 2u;
        const uint32_t levels = allocId();
        pushInst(body_, spv::OpImageQueryLevels, {ty_u32_, levels, img});
        const uint32_t rounded = emitGlsl1(GLSLstd450Floor, ty_f32_, emitBinop(spv::OpFAdd, ty_f32_, lod, constF32(0.5f)));
        const uint32_t level_f = emitGlsl3(GLSLstd450FClamp, ty_f32_, rounded, constF32(0.0f),
                                            emitUnop(spv::OpConvertUToF, ty_f32_,
                                                      emitBinop(spv::OpISub, ty_u32_, levels, constU32(1u))));
        const uint32_t level = emitUnop(spv::OpConvertFToU, ty_u32_, level_f);
        const uint32_t size = allocId();
        pushInst(body_, spv::OpImageQuerySizeLod, {arrayed ? ty_uvec3_ : ty_uvec2_, size, img, level});
        std::array<uint32_t, 2> centers0{};
        std::array<uint32_t, 2> centers1{};
        std::vector<uint32_t> off;
        if (const_offset.has_value())
        {
            for (uint32_t i = 0; i < 2u; ++i)
            {
                off.push_back(constF32(static_cast<float>(static_cast<int32_t>(sext6(*const_offset >> (8u * i))))));
            }
        }
        else if (offset_dw != 0u)
        {
            for (const uint32_t o : unpackTexelOffsetLanes(offset_dw, 2u))
            {
                off.push_back(emitUnop(spv::OpConvertSToF, ty_f32_, o));
            }
        }
        for (uint32_t i = 0; i < 2u; ++i)
        {
            const uint32_t extent = emitUnop(spv::OpConvertUToF, ty_f32_, extract(ty_u32_, size, i));
            const uint32_t scaled = emitBinop(spv::OpFSub, ty_f32_, emitBinop(spv::OpFMul, ty_f32_, fc[i], extent),
                                               constF32(0.5f));
            // The texture unit snaps texel-space coordinates to 1/256 before taking the footprint. Without
            // that, a texel center (i + 0.5) * rcp(w) lands just below i for many non-power-of-two w and
            // the footprint moves back a texel (the title's HiZ culling samples exactly there).
            const uint32_t snapped =
                emitGlsl1(GLSLstd450RoundEven, ty_f32_, emitBinop(spv::OpFMul, ty_f32_, scaled, constF32(256.0f)));
            uint32_t first = emitGlsl1(GLSLstd450Floor, ty_f32_,
                                       emitBinop(spv::OpFMul, ty_f32_, snapped, constF32(1.0f / 256.0f)));
            if (!off.empty())
            {
                first = emitBinop(spv::OpFAdd, ty_f32_, first, off[i]);
            }
            centers0[i] = emitBinop(spv::OpFDiv, ty_f32_, emitBinop(spv::OpFAdd, ty_f32_, first, constF32(0.5f)), extent);
            centers1[i] = emitBinop(spv::OpFDiv, ty_f32_, emitBinop(spv::OpFAdd, ty_f32_, first, constF32(1.5f)), extent);
        }
        // Gather order: x = (i0, j1), y = (i1, j1), z = (i1, j0), w = (i0, j0).
        const std::array<std::pair<uint32_t, uint32_t>, 4> taps{{
            {centers0[0], centers1[1]}, {centers1[0], centers1[1]}, {centers1[0], centers0[1]}, {centers0[0], centers0[1]},
        }};
        std::array<uint32_t, 4> out{};
        for (size_t t = 0; t < taps.size(); ++t)
        {
            std::vector<uint32_t> c{taps[t].first, taps[t].second};
            if (arrayed)
            {
                c.push_back(fc[2]);
            }
            const uint32_t texel = allocId();
            pushInst(body_, spv::OpImageSampleExplicitLod,
                      {vec4_ty, texel, si, makeVector(ty_f32_, c), spv::ImageOperandsLodMask, level_f});
            if (non_uniform)
            {
                decorateNonUniform(texel);
            }
            out[t] = texelToU32(texel, st)[component];
        }
        return out;
    }

    // Returns the address dword for MIMG address slot `slot`.
    uint32_t SpirvEmitter::mimgAddr(const ir::Instruction& ins, uint32_t slot)
    {
        const uint32_t reg = (slot < ins.mimg_addr_regs.size()) ? ins.mimg_addr_regs[slot] : 0u;
        return emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(reg, num_vgprs_ - 1u)]);
    }

    // Writes the dmask-selected channels of a 4-component texel result into consecutive VGPRs
    // (D16: two 16-bit channels per VGPR).
    void SpirvEmitter::storeTexelReg(uint32_t reg, uint32_t val)
    {
        const uint16_t r = static_cast<uint16_t>(std::min<uint32_t>(reg, num_vgprs_ - 1u));
        if (texel_write_mask_ != 0u)
        {
            emitStore(v_regs_[r], emitSelect(ty_u32_, texel_write_mask_, val, emitLoad(ty_u32_, v_regs_[r])));
        }
        else if (texel_write_masked_)
        {
            writeVgprU32(r, val);
        }
        else
        {
            emitStore(v_regs_[r], val);
        }
    }

    void SpirvEmitter::writeTexelResult(const ir::Instruction& ins, const std::array<uint32_t, 4>& comps_u32,
                                        bool is_float)
    {
        std::vector<uint32_t> vals;
        const uint8_t dmask = (ins.mimg_dmask != 0u) ? ins.mimg_dmask : 0x1u;
        for (uint32_t ch = 0; ch < 4u; ++ch)
        {
            if (((dmask >> ch) & 1u) != 0u)
            {
                vals.push_back(comps_u32[ch]);
            }
        }
        uint32_t reg = ins.vdata;
        if (!ins.mimg_d16)
        {
            for (const uint32_t v : vals)
            {
                storeTexelReg(reg++, v);
            }
        }
        else
        {
            for (size_t i = 0; i < vals.size(); i += 2)
            {
                const uint32_t lo = vals[i];
                const uint32_t hi = (i + 1 < vals.size()) ? vals[i + 1] : constU32(0u);
                uint32_t packed = 0;
                if (is_float)
                {
                    packed = emitPackHalf2x16(bitcastU32ToF32(lo), bitcastU32ToF32(hi));
                }
                else
                {
                    packed = packU16x2(lo, hi);
                }
                storeTexelReg(reg++, packed);
            }
        }
        // TFE/LWE status dword: report "resident" (0).
        const uint32_t channel_regs = ins.mimg_d16 ? static_cast<uint32_t>((vals.size() + 1u) / 2u)
                                                   : static_cast<uint32_t>(vals.size());
        if (ins.data_dwords > channel_regs)
        {
            storeTexelReg(reg, constU32(0u));
        }
    }

    // Reads the dmask-selected store data channels (missing channels are 0) as raw u32 bits.
    std::array<uint32_t, 4> SpirvEmitter::readTexelData(const ir::Instruction& ins, SampledType st)
    {
        std::array<uint32_t, 4> comps{constU32(0u), constU32(0u), constU32(0u), constU32(0u)};
        const uint8_t dmask = (ins.mimg_dmask != 0u) ? ins.mimg_dmask : 0x1u;
        uint32_t reg = ins.vdata;
        uint32_t half = 0;
        uint32_t cur = 0;
        for (uint32_t ch = 0; ch < 4u; ++ch)
        {
            if (((dmask >> ch) & 1u) == 0u)
            {
                continue;
            }
            if (!ins.mimg_d16)
            {
                comps[ch] = emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(reg++, num_vgprs_ - 1u)]);
                continue;
            }
            if (half == 0u)
            {
                cur = emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(reg++, num_vgprs_ - 1u)]);
            }
            if (st == SampledType::f32)
            {
                const auto [lo, hi] = emitUnpackHalf2x16(cur);
                comps[ch] = bitcastF32ToU32(half == 0u ? lo : hi);
            }
            else
            {
                // Integer formats take the 16-bit integer, sign-extended for a signed view.
                const uint32_t top = half == 0u ? emitBinop(spv::OpShiftLeftLogical, ty_u32_, cur, constU32(16u)) : cur;
                comps[ch] = emitBinop(st == SampledType::i32 ? spv::OpShiftRightArithmetic : spv::OpShiftRightLogical,
                                      ty_u32_, top, constU32(16u));
            }
            half ^= 1u;
        }
        return comps;
    }

    std::array<uint32_t, 4> SpirvEmitter::texelToU32(uint32_t texel, SampledType st)
    {
        std::array<uint32_t, 4> out{};
        for (uint32_t ch = 0; ch < 4u; ++ch)
        {
            const uint32_t c = extract(scalarTypeOf(st), texel, ch);
            out[ch] = (st == SampledType::u32) ? c : emitUnop(spv::OpBitcast, ty_u32_, c);
        }
        return out;
    }

    // MIMG lowering. Address dwords follow the GFX10 layout: [offset] [bias] [z-compare] coords... [lod].
    bool SpirvEmitter::emitImageOp(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        MimgAccess a{};
        if (!resolveImageAccess(ins, a, error))
        {
            return false;
        }

        // Implicit-LOD ops take derivatives across the quad, so they must run in uniform control flow for
        // every lane (like hardware WQM); results are EXEC-masked on write instead. Helper lanes take the result
        // too, as they do under WQM. That also keeps the write from being selected on HelperInvocation: NVIDIA
        // (620.73) then samples the Bink intro's chroma planes at a wrong coordinate (the bottom row).
        uint32_t merge_lbl = 0;
        texel_write_masked_ = a.implicit_lod;
        texel_write_mask_ = 0;
        if (a.implicit_lod && opts_.stage == ShaderStage::pixel && gfx_helper_var_ != 0u && !exec_known_)
        {
            texel_write_mask_ = emitBinop(spv::OpLogicalOr, ty_bool_, emitLoad(ty_bool_, exec_var_),
                                          emitLoad(ty_bool_, gfx_helper_var_));
        }
        if (!a.implicit_lod)
        {
            beginExecGuard(merge_lbl);
        }

        if (ins.op == Op::image_atomic)
        {
            emitImageAtomic(ins, a);
            endExecGuard(merge_lbl);
            return true;
        }

        const uint32_t img = loadDescriptor(a.info->binding, a.info->indexed, ins.srsrc, a.non_uniform);

        switch (ins.op)
        {
        case Op::image_get_resinfo: emitImageResinfo(ins, a, img); break;
        case Op::image_load:
        case Op::image_load_mip: emitImageLoad(ins, a, img); break;
        case Op::image_store: emitImageStore(ins, a, img); break;
        case Op::image_sample:
        case Op::image_gather4: emitImageSample(ins, a, img); break;
        default: break;
        }

        texel_write_masked_ = false;
        texel_write_mask_ = 0;
        if (merge_lbl != 0u)
        {
            endExecGuard(merge_lbl);
        }
        return true;
    }

    // The binding a MIMG instruction resolves to and the forms of access it needs; fails on combinations the
    // translation does not support.
    bool SpirvEmitter::resolveImageAccess(const ir::Instruction& ins, MimgAccess& a, std::string* error)
    {
        using Op = ir::OpKind;
        const auto* info = plan_.findInst(ins.source_offset);
        if (info == nullptr || !info->resolved || descriptors_.count(info->binding) == 0u)
        {
            return failMsg(error, "Unresolved MIMG image descriptor binding");
        }
        const DescriptorInfo& di = descriptors_.at(info->binding);
        if (!isImageKind(di.kind))
        {
            return failMsg(error, "MIMG resource is not bound as an image");
        }
        const bool storage = (di.kind == ResourceKind::storage_image);
        const ImageDim dim = static_cast<ImageDim>(ins.mimg_dim & 7u);
        const ImageShape shape = di.shape;
        if (dim == ImageDim::cube && ins.op != Op::image_sample && ins.op != Op::image_gather4 &&
            ins.op != Op::image_get_resinfo)
        {
            return failMsg(error, "Unsupported MIMG cube texel addressing (needs a 2D-array view)");
        }
        const uint16_t fl = ins.mimg_flags;
        const bool sampler_op = ins.op == Op::image_sample || ins.op == Op::image_gather4 ||
                                ins.op == Op::image_get_lod;
        if ((sampler_op || ins.op == Op::image_load_mip) && storage)
        {
            return failMsg(error, "MIMG sampling/mip access on a storage image binding");
        }
        if ((ins.op == Op::image_store || ins.op == Op::image_store_mip || ins.op == Op::image_atomic) && !storage)
        {
            return failMsg(error, "MIMG store/atomic on a sampled image binding");
        }
        if (ins.op == Op::image_store_mip)
        {
            return failMsg(error, "Unsupported image_store_mip (storage images bind a single mip level)");
        }
        const bool wide_atomic = ins.op == Op::image_atomic && ins.mem_bytes == 8u;
        if (wide_atomic != di.atomic64)
        {
            return failMsg(error, "MIMG access does not match the 64-bit atomic declaration of its binding");
        }
        if (wide_atomic && !opts_.features.image_int64_atomics)
        {
            return failMsg(error, "64-bit image atomic without VK_EXT_shader_image_atomic_int64");
        }
        if (wide_atomic && di.is_array)
        {
            return failMsg(error, "Unsupported 64-bit image atomic through a bindless array");
        }
        // Hardware image_gather4 / _b take the LOD from the quad's derivatives like image_sample; only _lz
        // reads the base level, which is all a plain OpImageGather can do.
        const bool gather_implicit =
            ins.op == Op::image_gather4 && (fl & (ir::mimg_flag::lz | ir::mimg_flag::lod)) == 0u;
        bool implicit_lod = (ins.op == Op::image_sample &&
                             (fl & (ir::mimg_flag::lz | ir::mimg_flag::lod | ir::mimg_flag::deriv)) == 0u) ||
                            ins.op == Op::image_get_lod || gather_implicit;
        if ((fl & ir::mimg_flag::deriv) != 0u && ins.mimg_a16)
        {
            return failMsg(error, "Unsupported image_sample_d with A16 coordinates");
        }
        if (implicit_lod && opts_.stage == ShaderStage::vertex)
        {
            // A hardware VS has no meaningful quads; sample the base level like the compiler does for VS.
            if (ins.op == Op::image_get_lod)
            {
                return failMsg(error, "image_get_lod in a vertex shader");
            }
            implicit_lod = false;
        }
        if (implicit_lod && opts_.stage != ShaderStage::pixel && !enableComputeDerivatives(error))
        {
            return false;
        }
        const bool gather_lod =
            ins.op == Op::image_gather4 && ((fl & ir::mimg_flag::lod) != 0u || (gather_implicit && implicit_lod));
        // Vulkan only takes a non-constant Offset on gathers; a sample's offset must be a compile-time constant.
        std::optional<uint32_t> const_offset{};
        if ((fl & ir::mimg_flag::offset) != 0u && ins.mimg_addr_count > 0u)
        {
            const_offset = constantVgprBefore(ins, ins.mimg_addr_regs[0]);
        }
        if (ins.op == Op::image_sample && (fl & ir::mimg_flag::offset) != 0u &&
            (!const_offset.has_value() || shape.spv_dim == spv::DimCube))
        {
            return failMsg(error, "Unsupported image_sample_*_o (non-constant texel offset)");
        }
        if (ins.op == Op::image_get_lod && dim == ImageDim::cube)
        {
            return failMsg(error, "Unsupported image_get_lod on a cube");
        }
        if ((fl & ir::mimg_flag::clamp) != 0u && ins.op != Op::image_sample)
        {
            return failMsg(error, "Unsupported MIMG LOD clamp on a gather");
        }
        if (gather_lod && !opts_.features.gather_bias_lod_amd &&
            ((fl & ir::mimg_flag::compare) != 0u || ins.mimg_unrm || shape.spv_dim != spv::Dim2D || shape.ms ||
             di.stype != SampledType::f32))
        {
            return failMsg(error, "Unsupported gather4 compare / non-2D with a LOD other than 0 without "
                                   "VK_AMD_texture_gather_bias_lod");
        }
        if (sampler_op && !info->has_sampler)
        {
            return failMsg(error, "MIMG sampling without a resolved sampler");
        }

        a.info = info;
        a.di = &di;
        a.shape = shape;
        a.st = di.stype;
        a.comp_ty = scalarTypeOf(a.st);
        a.vec4_ty = vec4TypeOf(a.st);
        a.storage = storage;
        a.is_float = (a.st == SampledType::f32);
        a.non_uniform = info->index_non_uniform;
        a.implicit_lod = implicit_lod;
        a.gather_lod = gather_lod;
        a.const_offset = const_offset;
        return true;
    }

    uint32_t SpirvEmitter::imageIntCoords(const ir::Instruction& ins, const ImageShape& shape)
    {
        std::vector<uint32_t> c;
        for (uint32_t i = 0; i < shape.coords; ++i)
        {
            c.push_back(mimgComp(ins, 0u, i, false));
        }
        return makeVector(ty_u32_, c);
    }

    void SpirvEmitter::emitImageAtomic(const ir::Instruction& ins, const MimgAccess& a)
    {
        const DescriptorInfo& di = *a.di;
        const ImageShape& shape = a.shape;
        // Atomics need the image pointer itself (OpImageTexelPointer), not a loaded image.
        uint32_t img_ptr = di.var;
        if (di.is_array)
        {
            const uint32_t idx =
                a.info->indexed ? descriptorArrayIndex(ins.srsrc, a.non_uniform, false) : constU32(0u);
            img_ptr = allocId();
            pushInst(body_, spv::OpAccessChain, {di.elem_ptr_type, img_ptr, di.var, idx});
            if (a.non_uniform)
            {
                requireNonUniformCap(di.kind);
                decorateNonUniform(img_ptr);
            }
        }
        const uint32_t coord = imageIntCoords(ins, shape);
        const uint32_t sample = shape.ms ? mimgComp(ins, 0u, shape.coords, false) : constU32(0u);
        // A 64-bit atomic (R64ui binding) takes each value from a register pair, low dword first, as the R32G32
        // texel holds it.
        const bool wide = di.atomic64;
        const uint32_t ity = wide ? u64Type() : ty_u32_;
        if (wide)
        {
            requireCap(spv::CapabilityInt64Atomics);
        }
        const uint32_t texel_ptr = allocId();
        pushInst(body_, spv::OpImageTexelPointer,
                  {typePtr(spv::StorageClassImage, ity), texel_ptr, img_ptr, coord, sample});
        if (a.non_uniform)
        {
            decorateNonUniform(texel_ptr);
        }
        const uint32_t words = wide ? 2u : 1u;
        auto operand = [&](uint32_t first) {
            const uint32_t lo = emitLoad(ty_u32_, v_regs_[ins.vdata + first]);
            return wide ? makeU64(lo, emitLoad(ty_u32_, v_regs_[ins.vdata + first + 1u])) : lo;
        };
        const uint32_t val = operand(0u);
        const uint32_t cmp = (ins.atomic == ir::AtomicKind::cmpswap) ? operand(words) : 0u;
        const uint32_t old_val = emitAtomicRmw(ins.atomic, texel_ptr, spv::ScopeDevice, val, cmp, ity, true);
        if (ins.glc && wide)
        {
            const auto [lo, hi] = splitU64(old_val);
            emitStore(v_regs_[ins.vdata], lo);
            emitStore(v_regs_[ins.vdata + 1u], hi);
        }
        else if (ins.glc)
        {
            emitStore(v_regs_[ins.vdata], old_val);
        }
    }

    void SpirvEmitter::emitImageResinfo(const ir::Instruction& ins, const MimgAccess& a, uint32_t img)
    {
        const ImageShape& shape = a.shape;
        requireCap(spv::CapabilityImageQuery);
        const uint32_t n = (shape.spv_dim == spv::DimCube) ? 2u : shape.coords;
        const uint32_t size_ty = (n == 1u) ? ty_u32_ : ((n == 2u) ? ty_uvec2_ : ty_uvec3_);
        const uint32_t size = allocId();
        if (a.storage || shape.ms)
        {
            pushInst(body_, spv::OpImageQuerySize, {size_ty, size, img});
        }
        else
        {
            pushInst(body_, spv::OpImageQuerySizeLod, {size_ty, size, img, mimgComp(ins, 0u, 0u, false)});
        }
        uint32_t levels = constU32(1u);
        if (!a.storage && !shape.ms)
        {
            levels = allocId();
            pushInst(body_, spv::OpImageQueryLevels, {ty_u32_, levels, img});
        }
        std::array<uint32_t, 4> comps{constU32(1u), constU32(1u), constU32(1u), levels};
        for (uint32_t i = 0; i < n; ++i)
        {
            comps[i] = (n == 1u) ? size : extract(ty_u32_, size, i);
        }
        writeTexelResult(ins, comps, false);
    }

    void SpirvEmitter::emitImageLoad(const ir::Instruction& ins, const MimgAccess& a, uint32_t img)
    {
        using Op = ir::OpKind;
        const ImageShape& shape = a.shape;
        const uint32_t coord = imageIntCoords(ins, shape);
        uint32_t slot = shape.coords;
        const uint32_t texel = allocId();
        if (a.storage)
        {
            if (shape.ms)
            {
                pushInst(body_, spv::OpImageRead,
                          {a.vec4_ty, texel, img, coord, spv::ImageOperandsSampleMask, mimgComp(ins, 0u, slot, false)});
            }
            else
            {
                pushInst(body_, spv::OpImageRead, {a.vec4_ty, texel, img, coord});
            }
        }
        else if (shape.ms)
        {
            pushInst(body_, spv::OpImageFetch,
                      {a.vec4_ty, texel, img, coord, spv::ImageOperandsSampleMask, mimgComp(ins, 0u, slot, false)});
        }
        else
        {
            const uint32_t lod = (ins.op == Op::image_load_mip) ? mimgComp(ins, 0u, slot, false) : constU32(0u);
            pushInst(body_, spv::OpImageFetch, {a.vec4_ty, texel, img, coord, spv::ImageOperandsLodMask, lod});
        }
        if (a.non_uniform)
        {
            decorateNonUniform(texel);
        }
        writeTexelResult(ins, texelToU32(texel, a.st), a.is_float);
    }

    void SpirvEmitter::emitImageStore(const ir::Instruction& ins, const MimgAccess& a, uint32_t img)
    {
        const ImageShape& shape = a.shape;
        const uint32_t coord = imageIntCoords(ins, shape);
        const auto data = readTexelData(ins, a.st);
        std::vector<uint32_t> comps;
        for (const uint32_t c : data)
        {
            comps.push_back((a.st == SampledType::u32) ? c : emitUnop(spv::OpBitcast, a.comp_ty, c));
        }
        const uint32_t texel = makeVector(a.comp_ty, comps);
        if (shape.ms)
        {
            pushInst(body_, spv::OpImageWrite,
                      {img, coord, texel, spv::ImageOperandsSampleMask, mimgComp(ins, 0u, shape.coords, false)});
        }
        else
        {
            pushInst(body_, spv::OpImageWrite, {img, coord, texel});
        }
    }

    // image_sample, image_gather4 and image_get_lod through a sampled image.
    void SpirvEmitter::emitImageSample(const ir::Instruction& ins, const MimgAccess& a, uint32_t img)
    {
        using Op = ir::OpKind;
        const auto* info = a.info;
        const SampledType st = a.st;
        const bool non_uniform = a.non_uniform;
        const uint32_t smp =
            loadDescriptor(info->sampler_binding, info->sampler_indexed, ins.mimg_ssamp, non_uniform);
        const uint32_t si = allocId();
        pushInst(body_, spv::OpSampledImage, {typeSampledImage(a.di->elem_type), si, img, smp});
        if (non_uniform)
        {
            decorateNonUniform(si);
        }
        const SampleAddress addr = readSampleAddress(ins, a.shape);
        const ImageOperands img_operands = sampleImageOperands(a, addr);
        const uint32_t component = static_cast<uint32_t>(
            std::countr_zero(static_cast<unsigned>((ins.mimg_dmask != 0u) ? ins.mimg_dmask : 1u)));

        const uint32_t result = allocId();
        std::array<uint32_t, 4> comps{};
        if (ins.op == Op::image_get_lod)
        {
            requireCap(spv::CapabilityImageQuery);
            pushInst(body_, spv::OpImageQueryLod, {ty_vec2_f32_, result, si, addr.coord});
            comps = {bitcastF32ToU32(extract(ty_f32_, result, 0u)), bitcastF32ToU32(extract(ty_f32_, result, 1u)),
                     constU32(0u), constU32(0u)};
        }
        else if (ins.op == Op::image_sample)
        {
            comps = emitSampleInst(a, si, addr, img_operands, result);
        }
        else if (a.gather_lod && !opts_.features.gather_bias_lod_amd)
        {
            uint32_t level = addr.lod;
            if (level == 0u)
            {
                requireCap(spv::CapabilityImageQuery);
                const uint32_t query = allocId();
                pushInst(body_, spv::OpImageQueryLod,
                          {ty_vec2_f32_, query, si, makeVector(ty_f32_, {addr.fc[0], addr.fc[1]})});
                if (non_uniform)
                {
                    decorateNonUniform(query);
                }
                // x already holds the sampler's bias and LOD clamp; the instruction's bias goes on top.
                level = extract(ty_f32_, query, 0u);
                if (addr.bias != 0u)
                {
                    level = emitBinop(spv::OpFAdd, ty_f32_, level, addr.bias);
                }
            }
            comps = emitGatherLodFallback(si, img, addr.fc, level, addr.offset_dw, a.const_offset, component,
                                          a.vec4_ty, st, non_uniform);
        }
        else
        {
            comps = emitGatherInst(a, si, addr, img_operands, component, result);
        }
        if (non_uniform && !(a.gather_lod && !opts_.features.gather_bias_lod_amd))
        {
            decorateNonUniform(result);
        }
        if (ins.op == Op::image_gather4)
        {
            // Gather always returns four texels regardless of DMASK (which selects the channel).
            ir::Instruction g = ins;
            g.mimg_dmask = 0xFu;
            writeTexelResult(g, comps, a.is_float);
        }
        else
        {
            writeTexelResult(ins, comps, a.is_float);
        }
    }

    // The address VGPRs of a sample or gather, in their hardware order: offset, bias, compare value, derivatives,
    // coordinates, then the LOD or LOD clamp.
    SpirvEmitter::SampleAddress SpirvEmitter::readSampleAddress(const ir::Instruction& ins, const ImageShape& shape)
    {
        const uint16_t fl = ins.mimg_flags;
        SampleAddress addr{};
        const bool is_cube = shape.spv_dim == spv::DimCube;
        uint32_t slot = 0;
        if ((fl & ir::mimg_flag::offset) != 0u)
        {
            addr.offset_dw = mimgAddr(ins, slot++);
        }
        if ((fl & ir::mimg_flag::bias) != 0u)
        {
            // With A16 the bias is an f16 in the low half of its dword (the PCF reference stays 32-bit).
            const uint32_t w = mimgAddr(ins, slot++);
            addr.bias = ins.mimg_a16 ? emitUnpackHalf2x16(w).first : bitcastU32ToF32(w);
        }
        if ((fl & ir::mimg_flag::compare) != 0u)
        {
            addr.dref = bitcastU32ToF32(mimgAddr(ins, slot++));
        }
        // _d: {dx[0..g), dy[0..g)} precede the coordinates; g excludes the array layer, and a cube takes
        // face-space (s, t) derivatives.
        std::vector<uint32_t> dx;
        std::vector<uint32_t> dy;
        if ((fl & ir::mimg_flag::deriv) != 0u)
        {
            const uint32_t g = is_cube ? 2u : shape.coords - (shape.arrayed ? 1u : 0u);
            for (uint32_t i = 0; i < g; ++i) dx.push_back(bitcastU32ToF32(mimgAddr(ins, slot + i)));
            for (uint32_t i = 0; i < g; ++i) dy.push_back(bitcastU32ToF32(mimgAddr(ins, slot + g + i)));
            slot += 2u * g;
        }
        const uint32_t whole = slot;
        for (uint32_t i = 0; i < shape.coords; ++i)
        {
            addr.fc.push_back(bitcastU32ToF32(mimgComp(ins, whole, i, true)));
        }
        addr.coord = is_cube ? emitCubeDirection(addr.fc) : makeVector(ty_f32_, addr.fc);
        if (!dx.empty())
        {
            addr.grad_x = is_cube ? emitCubeGradient(addr.fc[2], dx[0], dx[1]) : makeVector(ty_f32_, dx);
            addr.grad_y = is_cube ? emitCubeGradient(addr.fc[2], dy[0], dy[1]) : makeVector(ty_f32_, dy);
        }
        // _l / _cl: the LOD or the LOD clamp follows the coordinates.
        if ((fl & ir::mimg_flag::lod) != 0u)
        {
            addr.lod = bitcastU32ToF32(mimgComp(ins, whole, shape.coords, true));
        }
        if ((fl & ir::mimg_flag::clamp) != 0u)
        {
            requireCap(spv::CapabilityMinLod);
            addr.min_lod = bitcastU32ToF32(mimgComp(ins, whole, shape.coords, true));
        }
        return addr;
    }

    // The image operands every form of a sample or gather takes: the texel offset and the LOD clamp.
    SpirvEmitter::ImageOperands SpirvEmitter::sampleImageOperands(const MimgAccess& a, const SampleAddress& addr)
    {
        const ImageShape& shape = a.shape;
        const uint32_t n_off = shape.coords - (shape.arrayed ? 1u : 0u);

        // Image operands, keyed (and so ordered) by their mask bit as SPIR-V requires.
        ImageOperands img_operands;
        if (a.const_offset.has_value())
        {
            std::vector<int32_t> oc;
            for (uint32_t i = 0; i < n_off; ++i)
            {
                oc.push_back(static_cast<int32_t>(sext6(*a.const_offset >> (8u * i))));
            }
            img_operands[spv::ImageOperandsConstOffsetMask] = {constIvec(oc)};
        }
        else if (addr.offset_dw != 0u)
        {
            requireCap(spv::CapabilityImageGatherExtended);
            img_operands[spv::ImageOperandsOffsetMask] = {unpackTexelOffsets(addr.offset_dw, n_off)};
        }
        if (addr.min_lod != 0u)
        {
            img_operands[spv::ImageOperandsMinLodMask] = {addr.min_lod};
        }
        return img_operands;
    }

    // An image instruction `opc` with operands `ops` followed by the image operands of `common` and `extra`.
    void SpirvEmitter::pushImageInst(uint16_t opc, std::vector<uint32_t> ops, ImageOperands extra,
                                     const ImageOperands& common)
    {
        extra.insert(common.begin(), common.end());
        uint32_t mask = 0;
        for (const auto& [bit, ids] : extra)
        {
            mask |= bit;
        }
        if (mask != 0u)
        {
            ops.push_back(mask);
            for (const auto& [bit, ids] : extra)
            {
                ops.insert(ops.end(), ids.begin(), ids.end());
            }
        }
        body_.push_back((static_cast<uint32_t>(1u + ops.size()) << 16) | opc);
        body_.insert(body_.end(), ops.begin(), ops.end());
    }

    std::array<uint32_t, 4> SpirvEmitter::emitSampleInst(const MimgAccess& a, uint32_t si, const SampleAddress& addr,
                                                          const ImageOperands& img_operands, uint32_t result)
    {
        ImageOperands lod_ops;
        uint16_t opc = 0;
        if (a.implicit_lod)
        {
            if (addr.bias != 0u)
            {
                lod_ops[spv::ImageOperandsBiasMask] = {addr.bias};
            }
            opc = (addr.dref != 0u) ? spv::OpImageSampleDrefImplicitLod : spv::OpImageSampleImplicitLod;
        }
        else
        {
            if (addr.grad_x != 0u)
            {
                lod_ops[spv::ImageOperandsGradMask] = {addr.grad_x, addr.grad_y};
            }
            else
            {
                lod_ops[spv::ImageOperandsLodMask] = {(addr.lod != 0u) ? addr.lod : constF32(0.0f)};
            }
            opc = (addr.dref != 0u) ? spv::OpImageSampleDrefExplicitLod : spv::OpImageSampleExplicitLod;
        }
        if (addr.dref != 0u)
        {
            pushImageInst(opc, {a.comp_ty, result, si, addr.coord, addr.dref}, lod_ops, img_operands);
            return {(a.st == SampledType::u32) ? result : emitUnop(spv::OpBitcast, ty_u32_, result), constU32(0u),
                    constU32(0u), constU32(0u)};
        }
        pushImageInst(opc, {a.vec4_ty, result, si, addr.coord}, lod_ops, img_operands);
        return texelToU32(result, a.st);
    }

    std::array<uint32_t, 4> SpirvEmitter::emitGatherInst(const MimgAccess& a, uint32_t si, const SampleAddress& addr,
                                                          const ImageOperands& img_operands, uint32_t component,
                                                          uint32_t result)
    {
        ImageOperands lod_ops;
        if (a.gather_lod)
        {
            requireCap(spv::CapabilityImageGatherBiasLodAMD);
            extensions_.insert("SPV_AMD_texture_gather_bias_lod");
            if (addr.lod != 0u)
            {
                lod_ops[spv::ImageOperandsLodMask] = {addr.lod};
            }
            else
            {
                // With the extension a Bias operand makes the gather select its LOD implicitly.
                lod_ops[spv::ImageOperandsBiasMask] = {(addr.bias != 0u) ? addr.bias : constF32(0.0f)};
            }
        }
        if (addr.dref != 0u)
        {
            pushImageInst(spv::OpImageDrefGather, {a.vec4_ty, result, si, addr.coord, addr.dref}, lod_ops,
                          img_operands);
        }
        else
        {
            pushImageInst(spv::OpImageGather, {a.vec4_ty, result, si, addr.coord, constU32(component)}, lod_ops,
                          img_operands);
        }
        return texelToU32(result, a.st);
    }

    // Implicit LOD in compute: AMD quads are 4 consecutive lanes, i.e. a linear derivative group.
    bool SpirvEmitter::enableComputeDerivatives(std::string* error)
    {
        const uint64_t total = static_cast<uint64_t>(std::max<uint32_t>(1u, opts_.workgroup_size[0])) *
                               std::max<uint32_t>(1u, opts_.workgroup_size[1]) *
                               std::max<uint32_t>(1u, opts_.workgroup_size[2]);
        if ((total % 4u) != 0u)
        {
            return failMsg(error, "Implicit-LOD sampling needs a workgroup size that is a multiple of 4");
        }
        if (!derivatives_enabled_)
        {
            derivatives_enabled_ = true;
            requireCap(spv::CapabilityComputeDerivativeGroupLinearKHR);
            extensions_.insert("SPV_KHR_compute_shader_derivatives");
            pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeDerivativeGroupLinearKHR});
        }
        return true;
    }

    std::optional<bool> SpirvEmitter::emitImageInstruction(const ir::Instruction& ins, std::string* error)
    {
        using Op = ir::OpKind;
        switch (ins.op)
        {
        case Op::image_load:
        case Op::image_store:
        case Op::image_load_mip:
        case Op::image_store_mip:
        case Op::image_sample:
        case Op::image_gather4:
        case Op::image_get_lod:
        case Op::image_get_resinfo:
        case Op::image_atomic:
            return emitImageOp(ins, error);

        case Op::image_bvh_intersect_ray:
            return emitBvhIntersect(ins, error);
        default: return std::nullopt;
        }
    }
} // namespace ame::shader::emit
