#include "shader/graphics.hpp"

#include "shader/gfx10_isa.hpp"
#include "shader/image_class_inference.hpp"
#include "shader/ir.hpp"
#include "shader/spirv_emit.hpp"
#include "shader/spirv_optimize.hpp"
#include "shader/tir.hpp"
#include "shader/xbox_container.hpp"

#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cstring>
#include <optional>

namespace ame::shader
{
    namespace
    {
        constexpr uint8_t kD3dPixel = 0;
        constexpr uint8_t kD3dVertex = 1;
        constexpr uint8_t kD3dGeometry = 2;
        constexpr uint8_t kD3dMesh = 13;

        // ISA 3.12: ES+GS (and NGG) waves get 8 system SGPRs ahead of the user data.
        constexpr uint8_t kMergedStageUserSgprBase = 8;

        bool fail(std::string* error, std::string msg)
        {
            if (error != nullptr) *error = std::move(msg);
            return false;
        }

        IoType ioTypeOf(uint32_t d3d_component_type) noexcept
        {
            switch (d3d_component_type)
            {
            case 1: return IoType::u32;
            case 2: return IoType::i32;
            default: return IoType::f32;
            }
        }

        std::vector<InterfaceSemantic> semanticsAt(const std::vector<SignatureElement>& sig, uint32_t reg)
        {
            std::vector<InterfaceSemantic> out;
            for (const auto& e : sig)
            {
                if (e.register_index == reg)
                {
                    out.push_back({e.semantic_name, e.semantic_index, e.mask, e.system_value});
                }
            }
            return out;
        }

        // One barycentric pair (I in `first`, J in `first + 1`) loaded per SPI_PS_INPUT_ADDR.
        struct Barycentric
        {
            uint32_t first{0};
            InterpMode mode{InterpMode::perspective};
            InterpLocation sampling{InterpLocation::center};
        };

        // Packing order of the PS input VGPRs (SPI_PS_INPUT_ADDR bits 0-6 are barycentrics).
        std::vector<Barycentric> barycentricLayout(uint32_t addr, std::array<bool, 256>& bary_vgpr)
        {
            static constexpr uint8_t kCount[7] = {2, 2, 2, 3, 2, 2, 2};
            std::vector<Barycentric> out;
            uint32_t reg = 0;
            for (uint32_t bit = 0; bit < 7u; ++bit)
            {
                if (((addr >> bit) & 1u) == 0u) continue;
                for (uint32_t k = 0; k < kCount[bit]; ++k) bary_vgpr[reg + k] = true;
                if (bit != 3u)
                {
                    const InterpMode mode = (bit < 3u) ? InterpMode::perspective : InterpMode::linear;
                    const uint32_t which = (bit < 3u) ? bit : bit - 4u;
                    const InterpLocation loc = (which == 0u)   ? InterpLocation::sample
                                                : (which == 1u) ? InterpLocation::center
                                                                : InterpLocation::centroid;
                    out.push_back({reg, mode, loc});
                }
                reg += kCount[bit];
            }
            return out;
        }

        using VgprSet = std::bitset<256>;

        void markWritten(const ir::ValueRef& r, VgprSet& written)
        {
            if (r.type != ir::ValueRef::Kind::vgpr) return;
            for (uint32_t d = 0; d < std::max<uint8_t>(r.dwords, 1); ++d)
            {
                if (r.reg + d < written.size()) written.set(r.reg + d);
            }
        }

        // VGPRs that may have been written on some path from the entry to the start of each block.
        std::vector<VgprSet> writtenOnEntry(const ir::Program& prog)
        {
            const size_t n = prog.blocks.size();
            std::vector<VgprSet> gen(n);
            for (size_t b = 0; b < n; ++b)
            {
                for (const auto& ins : prog.blocks[b].insts) markWritten(ins.dst, gen[b]);
            }
            std::vector<VgprSet> in(n);
            for (bool changed = true; changed;)
            {
                changed = false;
                for (size_t b = 0; b < n; ++b)
                {
                    const VgprSet out = in[b] | gen[b];
                    const auto& bb = prog.blocks[b];
                    for (const auto succ : {bb.fallthrough_block, bb.branch_target_block})
                    {
                        if (!succ || *succ >= n) continue;
                        const VgprSet merged = in[*succ] | out;
                        if (merged != in[*succ])
                        {
                            in[*succ] = merged;
                            changed = true;
                        }
                    }
                }
            }
            return in;
        }

        // Fills the interface usage of `cfg` from the lifted program and checks that every barycentric consumer
        // is a v_interp_* reading the untouched initial VGPRs (the only form lowered to decorated inputs).
        bool prescan(const ir::Program& prog, ShaderStage stage, uint32_t ps_input_addr, GraphicsEmitConfig& cfg,
                     std::string* error)
        {
            const bool fallback = cfg.barycentric_fallback;
            std::array<bool, 256> bary_vgpr{};
            const auto bary = (stage == ShaderStage::pixel) ? barycentricLayout(ps_input_addr, bary_vgpr)
                                                             : std::vector<Barycentric>{};
            std::array<bool, GraphicsEmitConfig::kMaxParams> mode_set{};
            const std::vector<VgprSet> entry_written = writtenOnEntry(prog);

            for (size_t bi = 0; bi < prog.blocks.size(); ++bi)
            {
                VgprSet written = entry_written[bi];
                for (const auto& ins : prog.blocks[bi].insts)
                {
                    using Op = ir::OpKind;
                    const bool is_interp = ins.op >= Op::interp_p1_f32 && ins.op <= Op::interp_p2_f16;
                    if (is_interp)
                    {
                        if (stage != ShaderStage::pixel)
                        {
                            return fail(error, "v_interp_* outside a pixel shader");
                        }
                        if (ins.interp_attr >= GraphicsEmitConfig::kMaxParams)
                        {
                            return fail(error, "v_interp_* attribute index out of range");
                        }
                        auto& use = cfg.attributes[ins.interp_attr];
                        InterpMode mode = InterpMode::flat;
                        InterpLocation loc = InterpLocation::center;
                        if (ins.op != Op::interp_mov_f32)
                        {
                            const auto& b = ins.src[0];
                            const bool j_side = (ins.op == Op::interp_p2_f32 || ins.op == Op::interp_p2_f16);
                            const auto it = std::find_if(bary.begin(), bary.end(), [&](const Barycentric& x) {
                                return b.type == ir::ValueRef::Kind::vgpr && b.reg == x.first + (j_side ? 1u : 0u);
                            });
                            if (!fallback && (it == bary.end() || written[b.reg]))
                            {
                                // Not provably the initial barycentric: evaluate v_interp_* arithmetically.
                                cfg.barycentric_fallback = true;
                                return fail(error, "retry");
                            }
                            if (it != bary.end())
                            {
                                mode = it->mode;
                                loc = it->sampling;
                            }
                            else
                            {
                                mode = InterpMode::perspective; // the barycentric is an operand; no decoration
                            }
                        }
                        // With per-vertex attributes the barycentric is an operand, so the modes may differ.
                        if (ins.op == Op::interp_mov_f32 && fallback && mode_set[ins.interp_attr])
                        {
                            mode = use.mode;
                            loc = use.location;
                        }
                        if (mode_set[ins.interp_attr] && (use.mode != mode || use.location != loc) && !fallback)
                        {
                            return fail(error, "PS attribute interpolated with two different modes");
                        }
                        mode_set[ins.interp_attr] = true;
                        use.mode = mode;
                        use.location = loc;
                        if (ins.interp_high)
                        {
                            use.high_used = true;
                        }
                        else
                        {
                            use.used = true;
                        }
                        // v_interp_mov of a packed f16 attribute returns both halves.
                        if (ins.op == Op::interp_mov_f32 && cfg.attr_fp16[ins.interp_attr] == 2u)
                        {
                            use.high_used = true;
                        }
                    }
                    else
                    {
                        for (uint8_t i = 0; i < ins.src_count; ++i)
                        {
                            const auto& r = ins.src[i];
                            if (r.type == ir::ValueRef::Kind::vgpr && bary_vgpr[r.reg] && !written[r.reg] && !fallback)
                            {
                                cfg.barycentric_fallback = true;
                                return fail(error, "retry");
                                return fail(error, "barycentric VGPR v" + std::to_string(r.reg) +
                                                       " read outside v_interp_* (custom interpolation) at offset " +
                                                       std::to_string(ins.source_offset));
                            }
                        }
                    }
                    if (ins.op == Op::exp_export)
                    {
                        const uint8_t t = ins.exp_tgt;
                        if (t <= ir::exp_target::mrt7) cfg.mrts_written |= static_cast<uint8_t>(1u << t);
                        if (t == ir::exp_target::mrtz) cfg.mrtz_components |= ins.exp_en;
                        if (t >= ir::exp_target::pos0 && t <= ir::exp_target::pos3)
                        {
                            cfg.pos_written |= static_cast<uint8_t>(1u << (t - ir::exp_target::pos0));
                        }
                        if (t >= ir::exp_target::param0 && t <= ir::exp_target::param31)
                        {
                            cfg.params_written |= 1u << (t - ir::exp_target::param0);
                        }
                        if (ins.exp_done && stage == ShaderStage::pixel &&
                            (t <= ir::exp_target::mrtz || t == ir::exp_target::null_target))
                        {
                            cfg.has_done_export = true;
                        }
                    }
                    markWritten(ins.dst, written);
                }
            }
            return true;
        }

        // Abstract VGPR contents for locating the GS's GSVS ring writes: the lane id (v_mbcnt), and the lane's GSVS
        // area base (v_mad_u32_u24 of the lane id and the per-lane ring stride) plus a constant.
        struct GsvsValue
        {
            enum class Kind : uint8_t
            {
                unknown,
                lane_lo, // v_mbcnt_lo_u32_b32(-1, 0)
                lane,
                gsvs,
            };
            Kind k{Kind::unknown};
            uint32_t offset{0};
            bool operator==(const GsvsValue&) const = default;
        };
        using GsvsState = std::array<GsvsValue, 256>;

        bool isLdsStore(ir::OpKind op) noexcept
        {
            using OpK = ir::OpKind;
            switch (op)
            {
            case OpK::ds_write_b32:
            case OpK::ds_write_b64:
            case OpK::ds_write_b128:
            case OpK::ds_write2_b32:
            case OpK::ds_write2st64_b32:
            case OpK::ds_write2_b64:
            case OpK::ds_write2st64_b64:
            case OpK::ds_write_b16:
            case OpK::ds_write_b8:
                return true;
            default:
                return false;
            }
        }

        // VGPRs an instruction writes outside `dst` (DS returns go to VDST, v_swap also writes src0).
        void clobber(const ir::Instruction& ins, GsvsState& st)
        {
            using OpK = ir::OpKind;
            auto kill = [&](uint32_t reg, uint32_t n) {
                for (uint32_t d = 0; d < n && reg + d < st.size(); ++d) st[reg + d] = {};
            };
            if (ins.dst.type == ir::ValueRef::Kind::vgpr) kill(ins.dst.reg, std::max<uint8_t>(ins.dst.dwords, 1));
            switch (ins.op)
            {
            case OpK::ds_read_b32:
            case OpK::ds_read_b64:
            case OpK::ds_read_b128:
            case OpK::ds_read2_b32:
            case OpK::ds_read2st64_b32:
            case OpK::ds_read2_b64:
            case OpK::ds_read2st64_b64:
            case OpK::ds_read_sub:
            case OpK::ds_add_rtn_u32:
            case OpK::ds_atomic_rtn:
            case OpK::ds_cmpst_rtn_b32:
            case OpK::ds_swizzle_b32:
            case OpK::ds_permute_b32:
            case OpK::ds_bpermute_b32:
                kill(ins.vdst, std::max<uint8_t>(ins.data_dwords, 1));
                break;
            case OpK::v_swap_b32:
                if (ins.src[0].type == ir::ValueRef::Kind::vgpr) kill(ins.src[0].reg, 1);
                break;
            case OpK::v_movreld_b32:
            case OpK::v_movrelsd_b32:
                st.fill({});
                break;
            default:
                break;
            }
        }

        void gsvsTransfer(const ir::Instruction& ins, uint32_t prim_bytes, bool wave32, GsvsState& st)
        {
            using OpK = ir::OpKind;
            using K = GsvsValue::Kind;
            auto vgpr_val = [&](const ir::ValueRef& r) {
                return (r.type == ir::ValueRef::Kind::vgpr && r.reg < st.size()) ? st[r.reg] : GsvsValue{};
            };
            auto is_imm = [](const ir::ValueRef& r, uint32_t v) {
                return r.type == ir::ValueRef::Kind::imm_u32 && r.imm == v;
            };
            GsvsValue result{};
            const bool plain = !ins.has_sdwa && !ins.has_dpp16 && !ins.has_dpp8 && ins.dst.type == ir::ValueRef::Kind::vgpr;
            if (plain)
            {
                switch (ins.op)
                {
                case OpK::v_mbcnt_lo_u32_b32:
                    if (is_imm(ins.src[0], 0xFFFFFFFFu) && is_imm(ins.src[1], 0u)) result.k = wave32 ? K::lane : K::lane_lo;
                    break;
                case OpK::v_mbcnt_hi_u32_b32:
                    if (is_imm(ins.src[0], 0xFFFFFFFFu) && vgpr_val(ins.src[1]).k == K::lane_lo) result.k = K::lane;
                    break;
                case OpK::v_mad_u32_u24:
                    if (((is_imm(ins.src[0], prim_bytes) && vgpr_val(ins.src[1]).k == K::lane) ||
                         (is_imm(ins.src[1], prim_bytes) && vgpr_val(ins.src[0]).k == K::lane)) &&
                        ins.src[2].type != ir::ValueRef::Kind::vgpr)
                    {
                        result.k = K::gsvs;
                    }
                    break;
                case OpK::v_add_u32:
                    if (!ins.has_carry_out)
                    {
                        for (uint32_t i = 0; i < 2u; ++i)
                        {
                            const GsvsValue a = vgpr_val(ins.src[i]);
                            const auto& b = ins.src[1u - i];
                            if (a.k == K::gsvs && b.type == ir::ValueRef::Kind::imm_u32) result = {K::gsvs, a.offset + b.imm};
                        }
                    }
                    break;
                case OpK::v_mov:
                    result = vgpr_val(ins.src[0]);
                    break;
                default:
                    break;
                }
            }
            clobber(ins, st);
            if (plain && result.k != K::unknown && ins.dst.reg < st.size()) st[ins.dst.reg] = result;
        }

        // The GS stores each vertex into its lane's slice of the on-chip GSVS ring, at base + lane * stride with a
        // base the driver chooses (gs2vs offset plus a value from its internal table). The lowering keeps one
        // GSVS slice per invocation, so every LDS store must address `base + constant`; that constant is resolved
        // here by a forward dataflow over the VGPRs.
        bool resolveGsvsWrites(const ir::Program& prog, uint32_t prim_bytes, bool wave32,
                                 std::vector<std::pair<size_t, uint32_t>>& out, std::string* error)
        {
            const size_t n = prog.blocks.size();
            std::vector<std::optional<GsvsState>> in(n);
            if (n == 0) return true;
            in[0] = GsvsState{};
            for (bool changed = true; changed;)
            {
                changed = false;
                for (size_t b = 0; b < n; ++b)
                {
                    if (!in[b]) continue;
                    GsvsState st = *in[b];
                    for (const auto& ins : prog.blocks[b].insts) gsvsTransfer(ins, prim_bytes, wave32, st);
                    const auto& bb = prog.blocks[b];
                    for (const auto succ : {bb.fallthrough_block, bb.branch_target_block})
                    {
                        if (!succ || *succ >= n) continue;
                        if (!in[*succ])
                        {
                            in[*succ] = st;
                            changed = true;
                            continue;
                        }
                        for (size_t r = 0; r < st.size(); ++r)
                        {
                            if ((*in[*succ])[r] != st[r] && (*in[*succ])[r].k != GsvsValue::Kind::unknown)
                            {
                                (*in[*succ])[r] = {};
                                changed = true;
                            }
                        }
                    }
                }
            }
            for (size_t b = 0; b < n; ++b)
            {
                GsvsState st = in[b].value_or(GsvsState{});
                for (const auto& ins : prog.blocks[b].insts)
                {
                    if (isLdsStore(ins.op))
                    {
                        const GsvsValue a = st[ins.vaddr];
                        if (a.k != GsvsValue::Kind::gsvs)
                        {
                            return fail(error, "GS LDS store at offset " + std::to_string(ins.source_offset) +
                                                   " does not address the lane's GSVS ring slice");
                        }
                        out.emplace_back(ins.source_offset, a.offset);
                    }
                    gsvsTransfer(ins, prim_bytes, wave32, st);
                }
            }
            return true;
        }

        // Geometry stage state: input/output primitive, vertex limit, ESGS item layout and the GSVS ring writes.
        bool configureGs(const GraphicsMetadata& md, const ir::Program& prog, bool wave32, GraphicsEmitConfig& cfg,
                          std::string* error)
        {
            switch (md.gs_input_primitive)
            {
            case 1: cfg.gs_input_vertices = 1; cfg.gs_input_mode = spv::ExecutionModeInputPoints; break;
            case 2: cfg.gs_input_vertices = 2; cfg.gs_input_mode = spv::ExecutionModeInputLines; break;
            case 3: cfg.gs_input_vertices = 3; cfg.gs_input_mode = spv::ExecutionModeTriangles; break;
            case 6: cfg.gs_input_vertices = 4; cfg.gs_input_mode = spv::ExecutionModeInputLinesAdjacency; break;
            case 7: cfg.gs_input_vertices = 6; cfg.gs_input_mode = spv::ExecutionModeInputTrianglesAdjacency; break;
            default: return fail(error, "GS input primitive " + std::to_string(md.gs_input_primitive) + " unsupported");
            }
            switch (md.gs_output_topology)
            {
            case 1: cfg.gs_output_mode = spv::ExecutionModeOutputPoints; break;
            case 3: cfg.gs_output_mode = spv::ExecutionModeOutputLineStrip; break;
            case 5: cfg.gs_output_mode = spv::ExecutionModeOutputTriangleStrip; break;
            default: return fail(error, "GS output topology " + std::to_string(md.gs_output_topology) + " unsupported");
            }
            if (md.gs_output_stream_mask != 1u)
            {
                return fail(error, "GS writes streams other than 0");
            }
            cfg.gs_max_vertices = md.gs_max_vertex_count;
            cfg.gs_instances = std::max<uint32_t>(1u, md.gs_instances);
            cfg.gsvs_vertex_dwords = md.gsvs_vertex_dwords;
            if (cfg.gs_max_vertices == 0u || cfg.gs_max_vertices != md.gs_max_vertices || cfg.gsvs_vertex_dwords == 0u ||
                md.gsvs_prim_dwords != cfg.gs_max_vertices * cfg.gsvs_vertex_dwords || cfg.gs_instances > 32u)
            {
                return fail(error, "inconsistent GS vertex limits or GSVS layout");
            }
            // ESGS item: one vec4 slot per input signature register (the ES writes slot = its output's table param).
            uint32_t slots = 0;
            for (const auto& e : md.input_signature) slots = std::max(slots, e.register_index + 1u);
            if (slots == 0u || slots > GraphicsEmitConfig::kMaxParams)
            {
                return fail(error, "GS input signature out of range");
            }
            cfg.esgs_item_dwords = 4u * slots;
            for (const auto& e : md.output_signature)
            {
                if (e.system_value == 1u && e.stream == 0u) cfg.gs_position_row = e.register_index;
            }
            for (const auto& o : md.outputs)
            {
                if (o.usage != 6u || o.flags != 0u || (o.param & 0x7Fu) >= GraphicsEmitConfig::kMaxParams)
                {
                    return fail(error, "GS output kind " + std::to_string(o.usage) + " unsupported");
                }
                cfg.gs_outputs.push_back({static_cast<uint32_t>(o.param & 0x7Fu), o.sig_row});
            }
            uint32_t rows = (cfg.gs_position_row != 0xFFFFFFFFu) ? cfg.gs_position_row + 1u : 0u;
            for (const auto& o : cfg.gs_outputs) rows = std::max(rows, o.row + 1u);
            if (4u * rows > cfg.gsvs_vertex_dwords)
            {
                return fail(error, "GS output rows exceed the GSVS vertex");
            }
            return resolveGsvsWrites(prog, md.gsvs_prim_dwords * 4u, wave32, cfg.gsvs_write_offsets, error);
        }

        uint32_t featuresOf(std::span<const uint32_t> words, std::vector<std::string>& extensions)
        {
            uint32_t f = 0;
            for (size_t i = 5; i < words.size();)
            {
                const uint32_t wc = words[i] >> 16;
                const uint32_t opc = words[i] & 0xFFFFu;
                if (wc == 0u || i + wc > words.size()) break;
                if (opc == 17u && wc >= 2u) // OpCapability
                {
                    switch (words[i + 1])
                    {
                    case spv::CapabilityMeshShadingEXT: f |= graphics_feature::mesh_shader; break;
                    case spv::CapabilityDrawParameters: f |= graphics_feature::draw_parameters; break;
                    case spv::CapabilityStencilExportEXT: f |= graphics_feature::stencil_export; break;
                    case spv::CapabilitySampleRateShading: f |= graphics_feature::sample_rate_shading; break;
                    case spv::CapabilityClipDistance: f |= graphics_feature::clip_distance; break;
                    case spv::CapabilityCullDistance: f |= graphics_feature::cull_distance; break;
                    case spv::CapabilityComputeDerivativeGroupLinearKHR: f |= graphics_feature::mesh_derivatives; break;
                    case spv::CapabilityGeometry: f |= graphics_feature::geometry_shader; break;
                    case spv::CapabilityFloat16: f |= graphics_feature::float16; break;
                    default: break;
                    }
                }
                else if (opc == 10u && wc >= 2u) // OpExtension
                {
                    const auto* chars = reinterpret_cast<const char*>(&words[i + 1]);
                    extensions.emplace_back(chars, strnlen(chars, (wc - 1u) * 4u));
                }
                else if (opc == 15u) // OpEntryPoint: capabilities and extensions precede it
                {
                    break;
                }
                i += wc;
            }
            return f;
        }
    } // namespace

    std::optional<CompiledGraphicsStage> compileGraphicsStage(const NativeProgram& program,
                                                                  const GraphicsCompileOptions& options,
                                                                  std::string* error, const ImageClasses& image_classes)
    {
        const GraphicsMetadata& md = program.graphics;
        ShaderStage stage{};
        switch (program.stage)
        {
        case HwStage::vs: stage = ShaderStage::vertex; break;
        case HwStage::ps: stage = ShaderStage::pixel; break;
        case HwStage::ms:
            if (md.d3d_shader_kind != kD3dMesh || md.mesh_output_topology != 2u)
            {
                fail(error, "NGG program is not a triangle D3D12 mesh shader");
                return std::nullopt;
            }
            stage = ShaderStage::mesh;
            break;
        case HwStage::es: stage = ShaderStage::vertex; break;
        case HwStage::gs: stage = ShaderStage::geometry; break;
        default:
            fail(error, std::string("Unsupported graphics hardware stage ") + hwStageName(program.stage));
            return std::nullopt;
        }
        const bool legacy_es = program.stage == HwStage::es;
        if ((stage == ShaderStage::vertex && md.d3d_shader_kind != kD3dVertex) ||
            (stage == ShaderStage::geometry && md.d3d_shader_kind != kD3dGeometry) ||
            (stage == ShaderStage::pixel && md.d3d_shader_kind != kD3dPixel))
        {
            fail(error, "FSSM stage slot does not match the PSV0 shader kind");
            return std::nullopt;
        }

        // Colour exports ship with the FP16 variant baked in; 32_ABGR exports the raw 32-bit channels and leaves
        // the conversion to the Vulkan attachment format.
        std::vector<uint32_t> code = program.code;
        if (stage == ShaderStage::pixel)
        {
            for (const auto& patch : md.mrt_patches)
            {
                if (patch.offset_dwords == 0xFFFFFFFFu) continue;
                if (static_cast<size_t>(patch.offset_dwords) + md.export_patch_dwords > code.size())
                {
                    fail(error, "PS export patch out of range");
                    return std::nullopt;
                }
                std::copy_n(patch.variants[kPsExportVariant32Abgr].begin(), md.export_patch_dwords,
                            code.begin() + patch.offset_dwords);
            }
        }

        auto decoded = gfx10::decodeProgram(code, error);
        if (!decoded) return std::nullopt;

        // ES, GS and NGG programs run as merged-stage waves: 8 system SGPRs precede the user data.
        const bool merged_stage = stage == ShaderStage::mesh || stage == ShaderStage::geometry || legacy_es;
        CompiledGraphicsStage out{};
        out.resources = analyzeResources(*decoded, program.root_layout, program.used_resources, 0u,
                                          merged_stage ? kMergedStageUserSgprBase : uint8_t{0});
        lowerPlanForTarget(out.resources, options.features);

        auto lifted = ir::liftProgram(*decoded, error);
        if (!lifted) return std::nullopt;
        applyImageClasses(out.resources,
                          overrideImageClasses(inferImageClasses(*lifted, out.resources), image_classes));
        if (lifted->uses_getpc) lifted->code_words = code;

        GraphicsEmitConfig cfg{};
        cfg.spi_ps_input_addr = md.spi_ps_input_addr;
        cfg.db_shader_control = md.db_shader_control;
        cfg.rt_types = options.render_target_types;
        cfg.rt_alpha_only = options.render_target_alpha_only;
        cfg.vertex_id_includes_base = options.vertex_id_includes_base;
        cfg.pa_cl_vs_out_cntl = md.pa_cl_vs_out_cntl;
        cfg.mesh_group_lanes = md.mesh_group_lanes;
        cfg.mesh_max_vertices = md.mesh_max_vertices;
        cfg.mesh_max_primitives = md.mesh_max_primitives;
        cfg.uses_sample_id = ((md.spi_ps_input_addr >> 13) & 1u) != 0u;

        // Locations: attribute / param N at N; high halves of packed f16 pairs after the last slot.
        uint32_t ps_slots = 0;
        for (const auto& in : md.ps_inputs)
        {
            if (in.attr >= GraphicsEmitConfig::kMaxParams) continue;
            cfg.attr_fp16[in.attr] = ((in.flags >> 3) & 1u) == 0u ? 0u : (((in.flags >> 4) & 1u) != 0u ? 2u : 1u);
            ps_slots = std::max<uint32_t>(ps_slots, in.attr + 1u);
        }
        uint32_t out_slots = 0;
        for (const auto& o : md.outputs)
        {
            const uint32_t p = o.param & 0x7Fu;
            if (p >= GraphicsEmitConfig::kMaxParams) continue;
            cfg.param_fp16[p] = (o.flags & 1u) == 0u ? 0u : ((o.flags & 2u) != 0u ? 2u : 1u);
            out_slots = std::max<uint32_t>(out_slots, p + 1u);
        }
        for (uint32_t i = 0, hi = 0, phi = 0; i < GraphicsEmitConfig::kMaxParams; ++i)
        {
            cfg.attr_location[i] = i;
            cfg.attr_high_location[i] = (cfg.attr_fp16[i] == 2u) ? ps_slots + hi++ : 0u;
            cfg.param_location[i] = i;
            cfg.param_high_location[i] = (cfg.param_fp16[i] == 2u) ? out_slots + phi++ : 0u;
        }
        for (const auto& in : md.vs_inputs)
        {
            GraphicsEmitConfig::VertexAttribute a{};
            a.location = in.sig_row;
            a.vgpr = in.vgpr;
            a.channels = static_cast<uint8_t>(std::min<uint32_t>(in.last_channel + 1u, 4u));
            for (const auto& e : md.input_signature)
            {
                if (e.register_index == in.sig_row) a.type = ioTypeOf(e.component_type);
            }
            cfg.vertex_attributes.push_back(a);
        }

        {
            const GraphicsEmitConfig base = cfg;
            if (!prescan(*lifted, stage, md.spi_ps_input_addr, cfg, error))
            {
                if (!cfg.barycentric_fallback) return std::nullopt;
                // Barycentrics escape v_interp_*: evaluate interpolation from per-vertex attributes instead.
                cfg = base;
                cfg.barycentric_fallback = true;
                if (!prescan(*lifted, stage, md.spi_ps_input_addr, cfg, error)) return std::nullopt;
            }
        }
        for (uint32_t p = 0; p < GraphicsEmitConfig::kMaxParams; ++p)
        {
            if (((cfg.params_written >> p) & 1u) != 0u && cfg.param_fp16[p] == 0u)
            {
                bool listed = std::any_of(md.outputs.begin(), md.outputs.end(),
                                          [&](const VsOutputEntry& o) { return (o.param & 0x7Fu) == p; });
                // The hardware requires one parameter export even without outputs; that dummy has no table row.
                if (!listed && !md.outputs.empty())
                {
                    fail(error, "exp param" + std::to_string(p) + " missing from the FSSM output table");
                    return std::nullopt;
                }
            }
        }
        for (uint32_t a = 0; a < GraphicsEmitConfig::kMaxParams; ++a)
        {
            const auto& use = cfg.attributes[a];
            if (use.high_used && cfg.attr_fp16[a] != 2u)
            {
                fail(error, "f16 high-half interpolation of an attribute that is not a packed f16 pair");
                return std::nullopt;
            }
        }

        // PA_CL_VS_OUT_CNTL USE_VTX_POINT_SIZE / EDGE_FLAG / RENDER_TARGET_INDX / VIEWPORT_INDX / KILL_FLAG /
        // VS_OUT_MISC_VEC_ENA: a misc vector would occupy pos1 ahead of the clip/cull vectors. No shaders.rpf VS or
        // mesh program sets them (only CCDIST0_VEC_ENA), so they are rejected rather than lowered.
        if ((stage == ShaderStage::vertex || stage == ShaderStage::mesh) && ((md.pa_cl_vs_out_cntl >> 16) & 0x3Fu) != 0u)
        {
            fail(error, "VS misc export vector (point size / edge / layer / viewport) is not lowered");
            return std::nullopt;
        }
        if (legacy_es)
        {
            cfg.legacy_es = true;
            cfg.esgs_item_dwords = md.esgs_item_dwords;
            if (cfg.esgs_item_dwords == 0u || (cfg.esgs_item_dwords % 4u) != 0u ||
                cfg.esgs_item_dwords > 4u * GraphicsEmitConfig::kMaxParams)
            {
                fail(error, "ES without a usable ESGS item size");
                return std::nullopt;
            }
            for (const auto& o : md.outputs)
            {
                if ((o.param & 0x7Fu) >= cfg.esgs_item_dwords / 4u || o.flags != 0u)
                {
                    fail(error, "ES output outside its ESGS item or packed f16");
                    return std::nullopt;
                }
            }
        }
        if (stage == ShaderStage::geometry && !configureGs(md, *lifted, program.wave32, cfg, error))
        {
            return std::nullopt;
        }

        CompileOptions opts{};
        opts.features = options.features;
        opts.program_tag = programCodeHash(program.code);
        opts.stage = stage;
        opts.graphics = &cfg;
        opts.wave32 = program.wave32;
        // The legacy stages' LDS traffic is the ESGS / GSVS rings, which become stage interfaces.
        opts.lds_bytes = (legacy_es || stage == ShaderStage::geometry) ? 0u : program.lds_bytes;
        opts.tgid_x_en = false;
        opts.user_sgprs = 16;
        opts.user_data_offset_dwords = graphicsUserDataOffsetDwords(stage);
        opts.workgroup_size = {std::max<uint32_t>(1u, cfg.mesh_group_lanes), 1u, 1u};
        if (stage == ShaderStage::mesh &&
            (cfg.mesh_group_lanes < cfg.mesh_max_primitives || cfg.mesh_max_vertices == 0u ||
             cfg.mesh_max_primitives == 0u))
        {
            fail(error, "mesh group smaller than its primitive count");
            return std::nullopt;
        }

        EmitInfo info{};
        std::optional<std::vector<uint32_t>> words;
        if (options.shader_ir == kShaderIrOn ||
            (options.shader_ir == kShaderIrEnvironment && tir::enabledByEnvironment()))
        {
            tir::Decline decline{};
            words = tir::compileGraphics(*lifted, opts, out.resources, &info, &decline);
            out.tir = words.has_value();
            if (!out.tir)
            {
                out.tir_decline = decline.reason;
                const auto it = std::find_if(decoded->begin(), decoded->end(), [&](const gfx10::Instruction& i) {
                    return i.offset_bytes == decline.source_offset;
                });
                if (it != decoded->end()) out.tir_decline += std::string(": ") + std::string(it->name);
            }
        }
        if (!words) words = emitSpirv(*lifted, opts, error, &out.resources, &info);
        if (!words) return std::nullopt;
        optimizeForDriver(*words);
        out.spirv = std::move(*words);
        out.dispatch_blocks = info.dispatch_blocks;
        out.cfg = info.form;
        out.cfg_fallback = std::move(info.cfg_fallback);
        out.per_thread = info.per_thread;
        out.thread_blockers = info.thread_blockers;
        out.disassembly = gfx10::disassembleProgram(*decoded);

        // Interface description.
        GraphicsInterface& gi = out.interface;
        gi.stage = stage;
        gi.wave32 = program.wave32;
        gi.subgroup_size = info.subgroup_size;
        if (stage == ShaderStage::vertex)
        {
            for (const auto& a : cfg.vertex_attributes)
            {
                InterfaceLocation l{};
                l.location = a.location;
                l.hw_slot = a.location;
                l.type = a.type;
                l.semantics = semanticsAt(md.input_signature, a.location);
                gi.inputs.push_back(std::move(l));
            }
        }
        if (stage == ShaderStage::pixel)
        {
            for (uint32_t a = 0; a < GraphicsEmitConfig::kMaxParams; ++a)
            {
                const auto& use = cfg.attributes[a];
                const auto it = std::find_if(md.ps_inputs.begin(), md.ps_inputs.end(),
                                             [&](const PsInputEntry& e) { return e.attr == a; });
                for (uint32_t h = 0; h < 2u; ++h)
                {
                    if (!(h == 0u ? use.used : use.high_used)) continue;
                    InterfaceLocation l{};
                    l.location = (h != 0u) ? cfg.attr_high_location[a] : cfg.attr_location[a];
                    l.hw_slot = a;
                    l.high_half = (h != 0u);
                    l.mode = use.mode;
                    l.sampling = use.location;
                    if (it != md.ps_inputs.end()) l.semantics = semanticsAt(md.input_signature, it->sig_row);
                    gi.inputs.push_back(std::move(l));
                }
            }
            for (uint32_t m = 0; m < 8u; ++m)
            {
                if (((cfg.mrts_written >> m) & 1u) == 0u) continue;
                gi.render_targets.push_back({m, cfg.rt_types[m], static_cast<uint8_t>((md.cb_shader_mask >> (4u * m)) & 0xFu)});
            }
            gi.writes_depth = (cfg.mrtz_components & 1u) != 0u && (md.db_shader_control & 1u) != 0u;
            gi.writes_stencil = (cfg.mrtz_components & 2u) != 0u && (md.db_shader_control & 2u) != 0u;
            gi.writes_sample_mask = (cfg.mrtz_components & 4u) != 0u && ((md.db_shader_control >> 8) & 1u) != 0u;
            gi.may_discard = ((md.db_shader_control >> 6) & 1u) != 0u;
            gi.early_fragment_tests = ((md.db_shader_control >> 12) & 1u) != 0u && !gi.writes_depth;
        }
        if (stage == ShaderStage::vertex || stage == ShaderStage::mesh)
        {
            gi.writes_position = (cfg.pos_written & 1u) != 0u;
            for (uint32_t p = 0; p < GraphicsEmitConfig::kMaxParams; ++p)
            {
                if (((cfg.params_written >> p) & 1u) == 0u) continue;
                const auto it = std::find_if(md.outputs.begin(), md.outputs.end(),
                                             [&](const VsOutputEntry& o) { return (o.param & 0x7Fu) == p; });
                for (uint32_t h = 0; h < (cfg.param_fp16[p] == 2u ? 2u : 1u); ++h)
                {
                    InterfaceLocation l{};
                    l.location = (h != 0u) ? cfg.param_high_location[p] : cfg.param_location[p];
                    l.hw_slot = p;
                    l.high_half = (h != 0u);
                    if (it != md.outputs.end()) l.semantics = semanticsAt(md.output_signature, it->sig_row);
                    gi.outputs.push_back(std::move(l));
                }
            }
            if ((cfg.pos_written & 0xEu) != 0u)
            {
                gi.clip_distances = static_cast<uint32_t>(std::popcount(md.pa_cl_vs_out_cntl & 0xFFu));
                gi.cull_distances = static_cast<uint32_t>(std::popcount((md.pa_cl_vs_out_cntl >> 8) & 0xFFu));
            }
        }
        if (stage == ShaderStage::mesh)
        {
            gi.mesh_workgroup_size = info.local_size[0];
            gi.mesh_max_vertices = cfg.mesh_max_vertices;
            gi.mesh_max_primitives = cfg.mesh_max_primitives;
        }
        if (legacy_es)
        {
            // ESGS slot k leaves as uvec4 location k, carrying the ES output whose table param is k.
            gi.legacy_es = true;
            gi.esgs_slots = cfg.esgs_item_dwords / 4u;
            for (uint32_t k = 0; k < gi.esgs_slots; ++k)
            {
                InterfaceLocation l{};
                l.location = k;
                l.hw_slot = k;
                l.type = IoType::u32;
                for (const auto& o : md.outputs)
                {
                    if ((o.param & 0x7Fu) == k) l.semantics = semanticsAt(md.output_signature, o.sig_row);
                }
                gi.outputs.push_back(std::move(l));
            }
        }
        if (stage == ShaderStage::geometry)
        {
            gi.esgs_slots = cfg.esgs_item_dwords / 4u;
            gi.gs_input_vertices = cfg.gs_input_vertices;
            gi.gs_max_output_vertices = cfg.gs_max_vertices;
            gi.gs_invocations = cfg.gs_instances;
            gi.gs_output_topology = md.gs_output_topology;
            gi.writes_position = cfg.gs_position_row != 0xFFFFFFFFu;
            for (uint32_t k = 0; k < gi.esgs_slots; ++k)
            {
                InterfaceLocation l{};
                l.location = k;
                l.hw_slot = k;
                l.type = IoType::u32;
                l.semantics = semanticsAt(md.input_signature, k);
                gi.inputs.push_back(std::move(l));
            }
            for (const auto& o : cfg.gs_outputs)
            {
                InterfaceLocation l{};
                l.location = o.location;
                l.hw_slot = o.location;
                l.semantics = semanticsAt(md.output_signature, o.row);
                gi.outputs.push_back(std::move(l));
            }
        }
        gi.required_features = featuresOf(out.spirv, gi.spirv_extensions);
        return out;
    }

    std::vector<uint32_t> rectListGeometryShader(std::span<const uint32_t> locations, uint32_t clip_distances,
                                                    uint32_t cull_distances)
    {
        std::vector<uint32_t> head, decorations, types, body;
        uint32_t next_id = 1;
        auto id = [&] { return next_id++; };
        auto inst = [](std::vector<uint32_t>& out, spv::Op op, std::initializer_list<uint32_t> operands) {
            out.push_back(static_cast<uint32_t>((1 + operands.size()) << 16) | static_cast<uint32_t>(op));
            out.insert(out.end(), operands.begin(), operands.end());
        };
        auto op_result = [&](spv::Op op, uint32_t type, std::initializer_list<uint32_t> operands) {
            const uint32_t r = id();
            body.push_back(static_cast<uint32_t>((3 + operands.size()) << 16) | static_cast<uint32_t>(op));
            body.push_back(type);
            body.push_back(r);
            body.insert(body.end(), operands.begin(), operands.end());
            return r;
        };

        const uint32_t ty_void = id(), ty_fn = id(), ty_bool = id(), ty_u32 = id(), ty_f32 = id(), ty_vec2 = id(),
                       ty_vec4 = id();
        inst(types, spv::OpTypeVoid, {ty_void});
        inst(types, spv::OpTypeFunction, {ty_fn, ty_void});
        inst(types, spv::OpTypeBool, {ty_bool});
        inst(types, spv::OpTypeInt, {ty_u32, 32, 0});
        inst(types, spv::OpTypeFloat, {ty_f32, 32});
        inst(types, spv::OpTypeVector, {ty_vec2, ty_f32, 2});
        inst(types, spv::OpTypeVector, {ty_vec4, ty_f32, 4});
        std::array<uint32_t, 4> c{};
        for (uint32_t i = 0; i < c.size(); ++i)
        {
            c[i] = id();
            inst(types, spv::OpConstant, {ty_u32, c[i], i});
        }
        auto array_of = [&](uint32_t element, uint32_t length) {
            const uint32_t len = id(), arr = id();
            inst(types, spv::OpConstant, {ty_u32, len, length});
            inst(types, spv::OpTypeArray, {arr, element, len});
            return arr;
        };
        auto pointer = [&](spv::StorageClass sc, uint32_t pointee) {
            const uint32_t p = id();
            inst(types, spv::OpTypePointer, {p, static_cast<uint32_t>(sc), pointee});
            return p;
        };
        const uint32_t ptr_in_vec4 = pointer(spv::StorageClassInput, ty_vec4);
        const uint32_t ptr_out_vec4 = pointer(spv::StorageClassOutput, ty_vec4);
        const uint32_t ptr_in_f32 = pointer(spv::StorageClassInput, ty_f32);
        const uint32_t ptr_out_f32 = pointer(spv::StorageClassOutput, ty_f32);
        const uint32_t ptr_in_vec4_x3 = pointer(spv::StorageClassInput, array_of(ty_vec4, 3));

        // One per-vertex attribute: `in` is its arrayed input, `out` the output; `scalars` > 0 for the distance
        // arrays, which are copied and extrapolated element by element.
        struct Attribute
        {
            uint32_t in{0}, out{0}, scalars{0};
        };
        std::vector<Attribute> attributes;
        std::vector<uint32_t> interface;
        auto variable = [&](uint32_t ptr_type, spv::StorageClass sc) {
            const uint32_t v = id();
            inst(types, spv::OpVariable, {ptr_type, v, static_cast<uint32_t>(sc)});
            interface.push_back(v);
            return v;
        };
        auto add_vec4 = [&](std::optional<uint32_t> location) {
            Attribute a{variable(ptr_in_vec4_x3, spv::StorageClassInput), variable(ptr_out_vec4, spv::StorageClassOutput)};
            for (const uint32_t v : {a.in, a.out})
            {
                if (location)
                {
                    inst(decorations, spv::OpDecorate, {v, spv::DecorationLocation, *location});
                }
                else
                {
                    inst(decorations, spv::OpDecorate, {v, spv::DecorationBuiltIn, spv::BuiltInPosition});
                }
            }
            attributes.push_back(a);
        };
        auto add_distances = [&](uint32_t count, spv::BuiltIn builtin) {
            if (count == 0)
            {
                return;
            }
            const uint32_t arr = array_of(ty_f32, count);
            Attribute a{variable(pointer(spv::StorageClassInput, array_of(arr, 3)), spv::StorageClassInput),
                        variable(pointer(spv::StorageClassOutput, arr), spv::StorageClassOutput), count};
            for (const uint32_t v : {a.in, a.out})
            {
                inst(decorations, spv::OpDecorate, {v, spv::DecorationBuiltIn, static_cast<uint32_t>(builtin)});
            }
            attributes.push_back(a);
        };
        add_vec4(std::nullopt);
        add_distances(clip_distances, spv::BuiltInClipDistance);
        add_distances(cull_distances, spv::BuiltInCullDistance);
        for (const uint32_t location : locations)
        {
            add_vec4(location);
        }
        auto const_u32 = [&](uint32_t value) {
            if (value < c.size())
            {
                return c[value];
            }
            const uint32_t k = id();
            inst(types, spv::OpConstant, {ty_u32, k, value});
            return k;
        };

        const uint32_t main_fn = id();
        inst(body, spv::OpFunction, {ty_void, main_fn, spv::FunctionControlMaskNone, ty_fn});
        inst(body, spv::OpLabel, {id()});

        // The diagonal is the longest edge in clip-space xy (screen-aligned rectangles keep it the longest under
        // the viewport transform); `o` is the corner opposite it.
        const uint32_t pos_in = attributes[0].in;
        std::array<uint32_t, 3> xy{};
        for (uint32_t k = 0; k < 3; ++k)
        {
            const uint32_t p = op_result(spv::OpLoad, ty_vec4, {op_result(spv::OpAccessChain, ptr_in_vec4, {pos_in, c[k]})});
            xy[k] = op_result(spv::OpVectorShuffle, ty_vec2, {p, p, 0, 1});
        }
        auto length_sq = [&](uint32_t a, uint32_t b) {
            const uint32_t d = op_result(spv::OpFSub, ty_vec2, {xy[b], xy[a]});
            return op_result(spv::OpDot, ty_f32, {d, d});
        };
        const uint32_t d01 = length_sq(0, 1), d02 = length_sq(0, 2), d12 = length_sq(1, 2);
        const uint32_t diag12 = op_result(spv::OpLogicalAnd, ty_bool,
                                          {op_result(spv::OpFOrdGreaterThanEqual, ty_bool, {d12, d01}),
                                           op_result(spv::OpFOrdGreaterThanEqual, ty_bool, {d12, d02})});
        const uint32_t diag02 = op_result(spv::OpFOrdGreaterThanEqual, ty_bool, {d02, d01});
        auto pick = [&](uint32_t if12, uint32_t if02, uint32_t if01) {
            return op_result(spv::OpSelect, ty_u32,
                             {diag12, c[if12], op_result(spv::OpSelect, ty_u32, {diag02, c[if02], c[if01]})});
        };
        // A rotation of (0, 1, 2), so the first triangle keeps the input winding.
        const uint32_t o = pick(0, 1, 2), a = pick(1, 2, 0), b = pick(2, 0, 1);

        auto in_ptr = [&](const Attribute& at, uint32_t vertex, std::optional<uint32_t> element) {
            return element ? op_result(spv::OpAccessChain, ptr_in_f32, {at.in, vertex, const_u32(*element)})
                           : op_result(spv::OpAccessChain, ptr_in_vec4, {at.in, vertex});
        };
        auto out_ptr = [&](const Attribute& at, std::optional<uint32_t> element) {
            return element ? op_result(spv::OpAccessChain, ptr_out_f32, {at.out, const_u32(*element)}) : at.out;
        };
        auto for_each_value = [&](auto&& fn) {
            for (const auto& at : attributes)
            {
                if (at.scalars == 0)
                {
                    fn(at, std::optional<uint32_t>{}, ty_vec4);
                }
                for (uint32_t e = 0; e < at.scalars; ++e)
                {
                    fn(at, std::optional<uint32_t>{e}, ty_f32);
                }
            }
        };
        // Strip o, a, b, then the fourth corner a + b - o: both triangles share the diagonal a-b. The fourth vertex is
        // never a triangle's provoking vertex, so flat attributes come from the inputs unchanged.
        for (const uint32_t vertex : {o, a, b})
        {
            for_each_value([&](const Attribute& at, std::optional<uint32_t> e, uint32_t ty) {
                inst(body, spv::OpStore, {out_ptr(at, e), op_result(spv::OpLoad, ty, {in_ptr(at, vertex, e)})});
            });
            inst(body, spv::OpEmitVertex, {});
        }
        for_each_value([&](const Attribute& at, std::optional<uint32_t> e, uint32_t ty) {
            const uint32_t va = op_result(spv::OpLoad, ty, {in_ptr(at, a, e)});
            const uint32_t vb = op_result(spv::OpLoad, ty, {in_ptr(at, b, e)});
            const uint32_t vo = op_result(spv::OpLoad, ty, {in_ptr(at, o, e)});
            const uint32_t sum = op_result(spv::OpFAdd, ty, {va, vb});
            inst(body, spv::OpStore, {out_ptr(at, e), op_result(spv::OpFSub, ty, {sum, vo})});
        });
        inst(body, spv::OpEmitVertex, {});
        inst(body, spv::OpEndPrimitive, {});
        inst(body, spv::OpReturn, {});
        inst(body, spv::OpFunctionEnd, {});

        inst(head, spv::OpCapability, {spv::CapabilityShader});
        inst(head, spv::OpCapability, {spv::CapabilityGeometry});
        if (clip_distances)
        {
            inst(head, spv::OpCapability, {spv::CapabilityClipDistance});
        }
        if (cull_distances)
        {
            inst(head, spv::OpCapability, {spv::CapabilityCullDistance});
        }
        inst(head, spv::OpMemoryModel, {spv::AddressingModelLogical, spv::MemoryModelGLSL450});
        // "main" as a literal string: 'm' 'a' 'i' 'n' then a terminating zero word.
        std::vector<uint32_t> entry{static_cast<uint32_t>(spv::ExecutionModelGeometry), main_fn, 0x6E69616Du, 0u};
        entry.insert(entry.end(), interface.begin(), interface.end());
        head.push_back(static_cast<uint32_t>((1 + entry.size()) << 16) | static_cast<uint32_t>(spv::OpEntryPoint));
        head.insert(head.end(), entry.begin(), entry.end());
        inst(head, spv::OpExecutionMode, {main_fn, spv::ExecutionModeTriangles});
        inst(head, spv::OpExecutionMode, {main_fn, spv::ExecutionModeInvocations, 1});
        inst(head, spv::OpExecutionMode, {main_fn, spv::ExecutionModeOutputTriangleStrip});
        inst(head, spv::OpExecutionMode, {main_fn, spv::ExecutionModeOutputVertices, 4});

        std::vector<uint32_t> out{spv::MagicNumber, 0x00010500u, 0u, next_id, 0u};
        for (const auto* section : {&head, &decorations, &types, &body})
        {
            out.insert(out.end(), section->begin(), section->end());
        }
        return out;
    }

    bool remapLocations(std::vector<uint32_t>& spirv, std::span<const LocationRemap> remap, std::string* error)
    {
        if (spirv.size() < 5 || spirv[0] != spv::MagicNumber)
        {
            return fail(error, "not a SPIR-V module");
        }
        // Only rewrite OpVariable outputs: a vertex shader carries OpDecorate Location on both StorageClassInput
        // (vertex attributes) and StorageClassOutput (stage varyings), and annotations precede variable declarations.
        std::vector<uint32_t> output_vars;
        for (size_t i = 5; i < spirv.size();)
        {
            const uint32_t wc = spirv[i] >> 16;
            if (wc == 0u || i + wc > spirv.size())
            {
                return fail(error, "malformed SPIR-V instruction stream");
            }
            if ((spirv[i] & 0xFFFFu) == static_cast<uint32_t>(spv::OpVariable) && wc >= 4u &&
                spirv[i + 3] == static_cast<uint32_t>(spv::StorageClassOutput))
            {
                output_vars.push_back(spirv[i + 2]);
            }
            i += wc;
        }
        for (size_t i = 5; i < spirv.size();)
        {
            const uint32_t wc = spirv[i] >> 16;
            if ((spirv[i] & 0xFFFFu) == static_cast<uint32_t>(spv::OpDecorate) && wc == 4u &&
                spirv[i + 2] == static_cast<uint32_t>(spv::DecorationLocation) &&
                std::find(output_vars.begin(), output_vars.end(), spirv[i + 1]) != output_vars.end())
            {
                for (const auto& r : remap)
                {
                    if (spirv[i + 3] == r.from)
                    {
                        spirv[i + 3] = r.to;
                        break;
                    }
                }
            }
            i += wc;
        }
        return true;
    }
} // namespace ame::shader
