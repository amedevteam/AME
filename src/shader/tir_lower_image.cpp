#include "shader/tir_lowerer.hpp"

namespace ame::shader::tir::lowering
{
    // The runtime's user-data dwords, read as the SGPRs' initial values (ResourcePlan::userData):
    uint32_t Lowerer::mimgComp(const ir::Instruction& ins, uint32_t whole, uint32_t j, bool as_float)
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
    uint32_t Lowerer::emitCubeDirection(const std::vector<uint32_t>& stf)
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
    uint32_t Lowerer::emitCubeGradient(uint32_t face_coord, uint32_t ds, uint32_t dt)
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

    std::vector<uint32_t> Lowerer::unpackTexelOffsetLanes(uint32_t offset_dw, uint32_t n)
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

    uint32_t Lowerer::unpackTexelOffsets(uint32_t offset_dw, uint32_t n)
    {
        return makeVector(ty_i32_, unpackTexelOffsetLanes(offset_dw, n));
    }

    // The value `reg` holds at `at` when a v_mov_b32 of an immediate in the same block sets it and nothing in
    // between may overwrite it (sample offsets must be constants in Vulkan; the compiler materializes them so).
    std::optional<uint32_t> Lowerer::constantVgprBefore(const ir::Instruction& at, uint32_t reg) const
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
    uint32_t Lowerer::mimgAddr(const ir::Instruction& ins, uint32_t slot)
    {
        const uint32_t reg = (slot < ins.mimg_addr_regs.size()) ? ins.mimg_addr_regs[slot] : 0u;
        return emitLoad(ty_u32_, v_regs_[std::min<uint32_t>(reg, num_vgprs_ - 1u)]);
    }

    void Lowerer::storeTexelReg(uint32_t reg, uint32_t val)
    {
        const uint16_t r = static_cast<uint16_t>(std::min<uint32_t>(reg, num_vgprs_ - 1u));
        if (texel_write_masked_)
        {
            writeVgprU32(r, val);
        }
        else
        {
            emitStore(v_regs_[r], val);
        }
    }

    void Lowerer::writeTexelResult(const ir::Instruction& ins, const std::array<uint32_t, 4>& comps_u32, bool is_float)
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
    std::array<uint32_t, 4> Lowerer::readTexelData(const ir::Instruction& ins, SampledType st)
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

    Lowerer::ImageShape Lowerer::shapeOf(ImageDim d) noexcept
    {
        switch (d)
        {
        case ImageDim::d1: return {spv::Dim1D, 1u, false, false};
        case ImageDim::d2: return {spv::Dim2D, 2u, false, false};
        case ImageDim::d3: return {spv::Dim3D, 3u, false, false};
        case ImageDim::cube: return {spv::DimCube, 3u, false, false};
        case ImageDim::d1_array: return {spv::Dim1D, 2u, true, false};
        case ImageDim::d2_array: return {spv::Dim2D, 3u, true, false};
        case ImageDim::d2_msaa: return {spv::Dim2D, 2u, false, true};
        case ImageDim::d2_msaa_array: return {spv::Dim2D, 3u, true, true};
        }
        return {};
    }

    uint32_t Lowerer::sext6(uint32_t v) noexcept
    {
        return static_cast<uint32_t>(static_cast<int32_t>((v & 0x3Fu) << 26) >> 26);
    }

    uint32_t Lowerer::emitImage(ImageInfo info, Type result, uint32_t pred, uint32_t res_index, uint32_t smp_index,
                                const std::vector<uint32_t>& direct,
                                const std::map<uint32_t, std::vector<uint32_t>>& extra)
    {
        std::vector<uint32_t> ops{pred};
        if (info.indexed) ops.push_back(res_index);
        if (info.sampler_indexed) ops.push_back(smp_index);
        ops.insert(ops.end(), direct.begin(), direct.end());
        info.direct_operands = static_cast<uint8_t>(direct.size());
        info.operand_mask = 0u;
        for (const auto& [bit, ids] : extra)
        {
            info.operand_mask |= bit;
            ops.insert(ops.end(), ids.begin(), ids.end());
        }
        fn_.images.push_back(info);
        const uint32_t id = fn_.add(Op::image, result, cur_, std::move(ops), static_cast<uint32_t>(fn_.images.size() - 1u));
        if (info.writes || info.atomic) fn_.at(id).d |= kWritesMemory;
        return id;
    }

    bool Lowerer::lowerImage(const ir::Instruction& ins)
    {
        using Op = ir::OpKind;
        if (ins.op == Op::image_bvh_intersect_ray && opts_.stage == ShaderStage::compute) return lowerBvh(ins);
        const auto* info = plan_.findInst(ins.source_offset);
        const ResourceBinding* rb = info != nullptr && info->resolved ? plan_.findBinding(info->binding) : nullptr;
        if (rb == nullptr) return fail(ins, "unresolved MIMG descriptor");
        if (!isImageKind(rb->kind)) return fail(ins, "MIMG resource is not an image");
        if (ins.op == Op::image_bvh_intersect_ray || ins.op == Op::image_store_mip)
        {
            return fail(ins, "image BVH / store_mip");
        }
        const bool storage = (rb->kind == ResourceKind::storage_image);
        const ImageDim dim = static_cast<ImageDim>(ins.mimg_dim & 7u);
        const ImageShape shape = shapeOf(rb->dim);
        if (dim == ImageDim::cube && ins.op != Op::image_sample && ins.op != Op::image_gather4 &&
            ins.op != Op::image_get_resinfo)
        {
            return fail(ins, "MIMG cube texel addressing");
        }
        const uint16_t fl = ins.mimg_flags;
        const bool sampler_op = ins.op == Op::image_sample || ins.op == Op::image_gather4 || ins.op == Op::image_get_lod;
        if ((sampler_op || ins.op == Op::image_load_mip) && storage) return fail(ins, "sampling a storage image");
        if ((ins.op == Op::image_store || ins.op == Op::image_atomic) && !storage)
        {
            return fail(ins, "image store / atomic to a sampled image");
        }
        const bool wide_atomic = ins.op == Op::image_atomic && ins.mem_bytes == 8u;
        if (wide_atomic != rb->atomic64) return fail(ins, "MIMG access not matching its binding's 64-bit atomic declaration");
        if (wide_atomic && !opts_.features.image_int64_atomics)
        {
            return fail(ins, "64-bit image atomic without VK_EXT_shader_image_atomic_int64");
        }
        if (wide_atomic && rb->is_array) return fail(ins, "64-bit image atomic through a bindless array");
        const bool gather_lod = ins.op == Op::image_gather4 && (fl & (ir::mimg_flag::lod | ir::mimg_flag::bias)) != 0u;
        bool implicit_lod = (ins.op == Op::image_sample &&
                             (fl & (ir::mimg_flag::lz | ir::mimg_flag::lod | ir::mimg_flag::deriv)) == 0u) ||
                            ins.op == Op::image_get_lod ||
                            (ins.op == Op::image_gather4 && (fl & ir::mimg_flag::bias) != 0u);
        if ((fl & ir::mimg_flag::deriv) != 0u && ins.mimg_a16) return fail(ins, "image_sample_d with A16");
        if (implicit_lod && opts_.stage == ShaderStage::vertex)
        {
            if (ins.op == Op::image_get_lod) return fail(ins, "image_get_lod in a vertex shader");
            implicit_lod = false;
        }
        if (implicit_lod && opts_.stage == ShaderStage::compute)
        {
            // AMD quads are 4 consecutive lanes: a linear derivative group.
            const uint64_t total = static_cast<uint64_t>(std::max<uint32_t>(1u, opts_.workgroup_size[0])) *
                                   std::max<uint32_t>(1u, opts_.workgroup_size[1]) *
                                   std::max<uint32_t>(1u, opts_.workgroup_size[2]);
            if ((total % 4u) != 0u) return fail(ins, "implicit-LOD sampling in a workgroup not a multiple of 4");
            fn_.derivatives = true;
        }
        std::optional<uint32_t> const_offset{};
        if ((fl & ir::mimg_flag::offset) != 0u && ins.mimg_addr_count > 0u)
        {
            const_offset = constantVgprBefore(ins, ins.mimg_addr_regs[0]);
        }
        if (ins.op == Op::image_sample && (fl & ir::mimg_flag::offset) != 0u &&
            (!const_offset.has_value() || shape.spv_dim == spv::DimCube))
        {
            return fail(ins, "image_sample_*_o with a non-constant offset");
        }
        if (ins.op == Op::image_get_lod && dim == ImageDim::cube) return fail(ins, "image_get_lod on a cube");
        if ((fl & ir::mimg_flag::clamp) != 0u && ins.op != Op::image_sample) return fail(ins, "MIMG LOD clamp on a gather");
        if (gather_lod && !opts_.features.gather_bias_lod_amd) return fail(ins, "gather4 with LOD / bias");
        if (sampler_op && !info->has_sampler) return fail(ins, "MIMG sampling without a sampler");

        const SampledType st = rb->stype;
        const uint32_t comp_ty = st == SampledType::u32 ? ty_u32_ : (st == SampledType::i32 ? ty_i32_ : ty_f32_);
        const Type vec4_ty = vec(typeOf(comp_ty), 4u);
        const bool is_float = (st == SampledType::f32);
        const bool non_uniform = info->index_non_uniform;

        ImageInfo ii{};
        ii.binding = info->binding;
        ii.non_uniform = non_uniform;
        ii.implicit_lod = implicit_lod;
        uint32_t res_index = 0;
        if (rb->is_array)
        {
            ii.indexed = true;
            res_index = info->indexed ? descriptorArrayIndex(ins.srsrc, non_uniform, false) : constU32(0u);
        }
        uint32_t smp_index = 0;
        if (sampler_op)
        {
            ii.sampled = true;
            ii.sampler_binding = info->sampler_binding;
            const auto* sb = plan_.findBinding(info->sampler_binding);
            if (sb == nullptr) return fail(ins, "missing sampler binding");
            if (sb->is_array)
            {
                ii.sampler_indexed = true;
                smp_index = info->sampler_indexed ? descriptorArrayIndex(ins.mimg_ssamp, non_uniform, true)
                                                  : constU32(0u);
            }
        }
        // Implicit-LOD ops take derivatives across the quad, so they run for every invocation (like
        // hardware WQM); results are EXEC-masked on write instead. The others are guarded by EXEC.
        const uint32_t pred = implicit_lod ? const_true_ : execValue();

        auto int_coords = [&](uint32_t first) {
            std::vector<uint32_t> c;
            for (uint32_t i = 0; i < shape.coords; ++i) c.push_back(mimgComp(ins, first, i, false));
            return makeVector(ty_u32_, c);
        };

        switch (ins.op)
        {
        case Op::image_atomic:
        {
            if (!simpleAtomic(ins.atomic)) return fail(ins, "image atomic kind without a single SPIR-V instruction");
            ImageInfo a = ii;
            a.atomic = true;
            a.atomic64 = wide_atomic;
            a.atomic_kind = static_cast<uint8_t>(ins.atomic);
            const uint32_t coord = int_coords(0u);
            const uint32_t sample = shape.ms ? mimgComp(ins, 0u, shape.coords, false) : constU32(0u);
            // 64-bit: each value is a register pair, low dword first.
            const uint32_t words = wide_atomic ? 2u : 1u;
            const uint32_t cmp_first = ins.atomic == ir::AtomicKind::cmpswap ? words : 0u;
            std::vector<uint32_t> ops{coord, sample};
            for (const uint32_t first : {0u, cmp_first})
            {
                for (uint32_t w = 0; w < words; ++w) ops.push_back(emitLoad(ty_u32_, v_regs_[ins.vdata + first + w]));
            }
            const uint32_t old_val = emitImage(a, vec(kU32, static_cast<uint8_t>(words)), execValue(), res_index, 0u,
                                               std::move(ops), {});
            if (ins.glc && wide_atomic)
            {
                writeVgprU32(ins.vdata, extract(ty_u32_, old_val, 0u));
                writeVgprU32(ins.vdata + 1u, extract(ty_u32_, old_val, 1u));
            }
            else if (ins.glc)
            {
                writeVgprU32(ins.vdata, old_val);
            }
            return true;
        }
        case Op::image_get_resinfo:
        {
            const uint32_t n = (shape.spv_dim == spv::DimCube) ? 2u : shape.coords;
            const Type size_ty = vec(kU32, static_cast<uint8_t>(n));
            ImageInfo q = ii;
            uint32_t size = 0;
            if (storage || shape.ms)
            {
                q.opcode = spv::OpImageQuerySize;
                size = emitImage(q, size_ty, pred, res_index, 0u, {}, {});
            }
            else
            {
                q.opcode = spv::OpImageQuerySizeLod;
                size = emitImage(q, size_ty, pred, res_index, 0u, {mimgComp(ins, 0u, 0u, false)}, {});
            }
            uint32_t levels = constU32(1u);
            if (!storage && !shape.ms)
            {
                ImageInfo l = ii;
                l.opcode = spv::OpImageQueryLevels;
                levels = emitImage(l, kU32, pred, res_index, 0u, {}, {});
            }
            std::array<uint32_t, 4> comps{constU32(1u), constU32(1u), constU32(1u), levels};
            for (uint32_t i = 0; i < n; ++i) comps[i] = (n == 1u) ? size : extract(ty_u32_, size, i);
            writeTexelResult(ins, comps, false);
            return true;
        }
        case Op::image_load:
        case Op::image_load_mip:
        {
            const uint32_t coord = int_coords(0u);
            const uint32_t slot = shape.coords;
            ImageInfo l = ii;
            l.decorate = non_uniform;
            std::map<uint32_t, std::vector<uint32_t>> extra;
            if (storage)
            {
                l.opcode = spv::OpImageRead;
                if (shape.ms) extra[spv::ImageOperandsSampleMask] = {mimgComp(ins, 0u, slot, false)};
            }
            else
            {
                l.opcode = spv::OpImageFetch;
                if (shape.ms)
                {
                    extra[spv::ImageOperandsSampleMask] = {mimgComp(ins, 0u, slot, false)};
                }
                else
                {
                    extra[spv::ImageOperandsLodMask] = {(ins.op == Op::image_load_mip) ? mimgComp(ins, 0u, slot, false)
                                                                                       : constU32(0u)};
                }
            }
            const uint32_t texel = emitImage(l, vec4_ty, pred, res_index, 0u, {coord}, extra);
            writeTexelResult(ins, texelToU32(texel, st), is_float);
            return true;
        }
        case Op::image_store:
        {
            const uint32_t coord = int_coords(0u);
            const auto data = readTexelData(ins, st);
            std::vector<uint32_t> comps;
            for (const uint32_t c : data)
            {
                comps.push_back((st == SampledType::u32) ? c : emitUnop(spv::OpBitcast, comp_ty, c));
            }
            const uint32_t texel = makeVector(comp_ty, comps);
            ImageInfo w = ii;
            w.opcode = spv::OpImageWrite;
            w.writes = true;
            std::map<uint32_t, std::vector<uint32_t>> extra;
            if (shape.ms) extra[spv::ImageOperandsSampleMask] = {mimgComp(ins, 0u, shape.coords, false)};
            emitImage(w, kVoid, execValue(), res_index, 0u, {coord, texel}, extra);
            return true;
        }
        case Op::image_sample:
        case Op::image_gather4:
        case Op::image_get_lod:
            break;
        default:
            return fail(ins, "MIMG op");
        }

        const bool is_cube = shape.spv_dim == spv::DimCube;
        uint32_t slot = 0;
        uint32_t offset_dw = 0;
        if ((fl & ir::mimg_flag::offset) != 0u) offset_dw = mimgAddr(ins, slot++);
        uint32_t bias = 0;
        // With A16 the bias is an f16 in the low half of its dword (the PCF reference stays 32-bit).
        if ((fl & ir::mimg_flag::bias) != 0u)
        {
            const uint32_t w = mimgAddr(ins, slot++);
            bias = ins.mimg_a16 ? emitUnpackHalf2x16(w).first : bitcastU32ToF32(w);
        }
        uint32_t dref = 0;
        if ((fl & ir::mimg_flag::compare) != 0u) dref = bitcastU32ToF32(mimgAddr(ins, slot++));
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
        std::vector<uint32_t> fc;
        for (uint32_t i = 0; i < shape.coords; ++i) fc.push_back(bitcastU32ToF32(mimgComp(ins, whole, i, true)));
        const uint32_t coord = is_cube ? emitCubeDirection(fc) : makeVector(ty_f32_, fc);
        uint32_t grad_x = 0;
        uint32_t grad_y = 0;
        if (!dx.empty())
        {
            grad_x = is_cube ? emitCubeGradient(fc[2], dx[0], dx[1]) : makeVector(ty_f32_, dx);
            grad_y = is_cube ? emitCubeGradient(fc[2], dy[0], dy[1]) : makeVector(ty_f32_, dy);
        }
        uint32_t lod = 0;
        if ((fl & ir::mimg_flag::lod) != 0u) lod = bitcastU32ToF32(mimgComp(ins, whole, shape.coords, true));
        uint32_t min_lod = 0;
        if ((fl & ir::mimg_flag::clamp) != 0u) min_lod = bitcastU32ToF32(mimgComp(ins, whole, shape.coords, true));
        const uint32_t n_off = shape.coords - (shape.arrayed ? 1u : 0u);

        std::map<uint32_t, std::vector<uint32_t>> img_operands;
        if (const_offset.has_value())
        {
            std::vector<int32_t> oc;
            for (uint32_t i = 0; i < n_off; ++i) oc.push_back(static_cast<int32_t>(sext6(*const_offset >> (8u * i))));
            img_operands[spv::ImageOperandsConstOffsetMask] = {constIvec(oc)};
        }
        else if (offset_dw != 0u)
        {
            img_operands[spv::ImageOperandsOffsetMask] = {unpackTexelOffsets(offset_dw, n_off)};
        }
        if (min_lod != 0u) img_operands[spv::ImageOperandsMinLodMask] = {min_lod};
        auto dref_comps = [&](uint32_t r) {
            return std::array<uint32_t, 4>{(st == SampledType::u32) ? r : emitUnop(spv::OpBitcast, ty_u32_, r),
                                           constU32(0u), constU32(0u), constU32(0u)};
        };
        const uint32_t component = static_cast<uint32_t>(
            std::countr_zero(static_cast<unsigned>((ins.mimg_dmask != 0u) ? ins.mimg_dmask : 1u)));

        ii.decorate = non_uniform;
        std::array<uint32_t, 4> comps{};
        if (ins.op == Op::image_get_lod)
        {
            ii.opcode = spv::OpImageQueryLod;
            const uint32_t r = emitImage(ii, vec(kF32, 2), pred, res_index, smp_index, {coord}, {});
            comps = {bitcastF32ToU32(extract(ty_f32_, r, 0u)), bitcastF32ToU32(extract(ty_f32_, r, 1u)), constU32(0u),
                     constU32(0u)};
        }
        else if (ins.op == Op::image_sample)
        {
            std::map<uint32_t, std::vector<uint32_t>> ops = img_operands;
            if (implicit_lod)
            {
                if (bias != 0u) ops[spv::ImageOperandsBiasMask] = {bias};
                ii.opcode = (dref != 0u) ? spv::OpImageSampleDrefImplicitLod : spv::OpImageSampleImplicitLod;
            }
            else
            {
                if (grad_x != 0u) ops[spv::ImageOperandsGradMask] = {grad_x, grad_y};
                else ops[spv::ImageOperandsLodMask] = {(lod != 0u) ? lod : constF32(0.0f)};
                ii.opcode = (dref != 0u) ? spv::OpImageSampleDrefExplicitLod : spv::OpImageSampleExplicitLod;
            }
            if (dref != 0u)
            {
                const uint32_t r = emitImage(ii, typeOf(comp_ty), pred, res_index, smp_index, {coord, dref}, ops);
                comps = dref_comps(r);
            }
            else
            {
                const uint32_t r = emitImage(ii, vec4_ty, pred, res_index, smp_index, {coord}, ops);
                comps = texelToU32(r, st);
            }
        }
        else
        {
            std::map<uint32_t, std::vector<uint32_t>> ops = img_operands;
            if (gather_lod)
            {
                if (lod != 0u) ops[spv::ImageOperandsLodMask] = {lod};
                else ops[spv::ImageOperandsBiasMask] = {bias};
                ii.amd_gather_lod = true;
            }
            uint32_t r = 0;
            if (dref != 0u)
            {
                ii.opcode = spv::OpImageDrefGather;
                r = emitImage(ii, vec4_ty, pred, res_index, smp_index, {coord, dref}, ops);
            }
            else
            {
                ii.opcode = spv::OpImageGather;
                r = emitImage(ii, vec4_ty, pred, res_index, smp_index, {coord, constU32(component)}, ops);
            }
            comps = texelToU32(r, st);
        }
        if (ins.op == Op::image_gather4)
        {
            // Gather always returns four texels regardless of DMASK (which selects the channel).
            ir::Instruction g = ins;
            g.mimg_dmask = 0xFu;
            writeTexelResult(g, comps, is_float);
        }
        else
        {
            writeTexelResult(ins, comps, is_float);
        }
        return true;
    }

    std::array<uint32_t, 4> Lowerer::texelToU32(uint32_t texel, SampledType st)
    {
        std::array<uint32_t, 4> out{};
        const uint32_t sty = st == SampledType::u32 ? ty_u32_ : (st == SampledType::i32 ? ty_i32_ : ty_f32_);
        for (uint32_t ch = 0; ch < 4u; ++ch)
        {
            const uint32_t c = extract(sty, texel, ch);
            out[ch] = (st == SampledType::u32) ? c : emitUnop(spv::OpBitcast, ty_u32_, c);
        }
        return out;
    }
} // namespace ame::shader::tir::lowering
