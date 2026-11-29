#include "shader/xbox_container.hpp"
#include "common/byte_reader.hpp"
#include "common/hash.hpp"

#include <algorithm>
#include <cstring>
#include <zlib.h>

namespace ame::shader
{
    namespace
    {
        constexpr uint64_t kAbsentSlot = 0xDEADBEEFDEADBEEFULL;
        constexpr uint64_t kMaxUnpackedBytes = 16ULL << 20;

        std::optional<std::vector<uint8_t>> zlibInflate(std::span<const uint8_t> compressed, uint64_t expected_size)
        {
            if (expected_size == 0 || expected_size > kMaxUnpackedBytes)
            {
                return std::nullopt;
            }
            std::vector<uint8_t> out(static_cast<size_t>(expected_size));
            uLongf dst_len = static_cast<uLongf>(out.size());
            const int rc = ::uncompress(out.data(), &dst_len, compressed.data(), static_cast<uLong>(compressed.size()));
            if (rc != Z_OK)
            {
                return std::nullopt;
            }
            out.resize(dst_len);
            return out;
        }

        // Graphics stage data following the stage record (see GraphicsMetadata). Out-of-range tables are dropped,
        // which compileGraphicsStage reports as missing metadata.
        void parseGraphicsStageData(const ByteReader& pr, size_t e, NativeProgram& prog)
        {
            GraphicsMetadata& g = prog.graphics;
            auto u8_at = [&](size_t off) { return pr.readAt<uint8_t>(e + off).value_or(0); };
            auto u32_at = [&](size_t off) { return pr.readAt<uint32_t>(e + off).value_or(0); };

            if (prog.stage == HwStage::ps && pr.inBounds(e, 0x14C + 8 * 404))
            {
                const uint32_t n = u32_at(0x124);
                for (uint32_t i = 0; i < std::min<uint32_t>(n, 32u); ++i)
                {
                    const size_t b = 0x24 + static_cast<size_t>(i) * 8;
                    g.ps_inputs.push_back({u8_at(b + 0), u8_at(b + 1), u8_at(b + 2), u8_at(b + 3), u8_at(b + 4),
                                           u8_at(b + 5), u8_at(b + 6), u8_at(b + 7)});
                }
                g.spi_ps_input_addr = u32_at(0x134);
                g.db_shader_control = u32_at(0x138);
                g.cb_shader_mask = u32_at(0x13C);
                g.export_patch_dwords = std::min<uint32_t>(u32_at(0x148), 10u);
                for (size_t m = 0; m < g.mrt_patches.size(); ++m)
                {
                    const size_t b = 0x14C + m * 404;
                    auto& patch = g.mrt_patches[m];
                    patch.offset_dwords = u32_at(b);
                    for (size_t v = 0; v < patch.variants.size(); ++v)
                    {
                        for (size_t w = 0; w < patch.variants[v].size(); ++w)
                        {
                            patch.variants[v][w] = u32_at(b + 4 + v * 40 + w * 4);
                        }
                    }
                }
            }
            else if (prog.stage == HwStage::gs && pr.inBounds(e, 0x290))
            {
                const uint32_t n = u32_at(0x210);
                for (uint32_t i = 0; i < std::min<uint32_t>(n, 32u); ++i)
                {
                    const size_t b = 0x150 + static_cast<size_t>(i) * 6;
                    g.outputs.push_back(
                        {u8_at(b + 0), u8_at(b + 1), u8_at(b + 2), u8_at(b + 3), u8_at(b + 4), u8_at(b + 5)});
                }
                g.gsvs_prim_dwords = u32_at(0x27C);
                g.gs_instances = u32_at(0x280);
                g.gs_max_vertices = u32_at(0x284);
                g.gsvs_vertex_dwords = u32_at(0x28C);
            }
            else if ((prog.stage == HwStage::vs || prog.stage == HwStage::ms || prog.stage == HwStage::es) &&
                     pr.inBounds(e, prog.stage == HwStage::es ? 0x1B0 : 0x1A0))
            {
                if (prog.stage == HwStage::es)
                {
                    g.esgs_item_dwords = u32_at(0x1AC);
                }
                if (prog.stage == HwStage::vs || prog.stage == HwStage::es)
                {
                    const uint32_t n = u32_at(0xC4);
                    for (uint32_t i = 0; i < std::min<uint32_t>(n, 32u); ++i)
                    {
                        const size_t b = 0x24 + static_cast<size_t>(i) * 5;
                        g.vs_inputs.push_back({u8_at(b + 0), u8_at(b + 1), u8_at(b + 2), u8_at(b + 3), u8_at(b + 4)});
                    }
                }
                const uint32_t n = u32_at(0x188);
                for (uint32_t i = 0; i < std::min<uint32_t>(n, 32u); ++i)
                {
                    const size_t b = 0xC8 + static_cast<size_t>(i) * 6;
                    g.outputs.push_back(
                        {u8_at(b + 0), u8_at(b + 1), u8_at(b + 2), u8_at(b + 3), u8_at(b + 4), u8_at(b + 5)});
                }
                // The hardware VS keeps three extra words ahead of SPI_VS_OUT_CONFIG; the ES exports nothing.
                if (prog.stage != HwStage::es)
                {
                    const size_t regs = (prog.stage == HwStage::vs) ? 0x198 : 0x18C;
                    g.spi_vs_out_config = u32_at(regs + 0);
                    g.spi_shader_pos_format = u32_at(regs + 4);
                    g.pa_cl_vs_out_cntl = u32_at(regs + 8);
                }
                if (prog.stage == HwStage::ms && pr.inBounds(e + 0x448, 8))
                {
                    g.mesh_group_lanes = pr.readAt<uint16_t>(e + 0x448).value_or(0);
                    g.mesh_max_vertices = pr.readAt<uint16_t>(e + 0x44A).value_or(0);
                    g.mesh_max_primitives = pr.readAt<uint16_t>(e + 0x44C).value_or(0);
                    g.mesh_output_topology = u8_at(0x44F);
                }
            }
        }

        bool parseFssm(std::span<const uint8_t> unpacked, std::vector<NativeProgram>& out_programs, std::string* error)
        {
            auto fail = [&](std::string msg) -> bool {
                if (error) *error = std::move(msg);
                return false;
            };

            if (unpacked.size() < 0x10 || std::memcmp(unpacked.data(), "FSSM", 4) != 0)
            {
                return fail("expected FSSM header");
            }
            ByteReader hdr(unpacked);
            const uint32_t version = hdr.readAt<uint32_t>(4).value_or(0);
            const uint64_t payload_size = hdr.readAt<uint64_t>(8).value_or(0);
            if (version != 0x101 || payload_size + 0x10 > unpacked.size())
            {
                return fail("unsupported FSSM version or truncated payload");
            }

            const auto payload = unpacked.subspan(0x10, static_cast<size_t>(payload_size));
            ByteReader pr(payload);

            struct SlotDef
            {
                HwStage stage;
                size_t offset;
            };
            static constexpr SlotDef kSlots[] = {
                {HwStage::ls, 0x08}, {HwStage::hs, 0x10}, {HwStage::es, 0x18}, {HwStage::gs, 0x20},
                {HwStage::vs, 0x28}, {HwStage::ps, 0x30}, {HwStage::ms, 0x48}, {HwStage::cs, 0x60},
            };

            for (const auto& s : kSlots)
            {
                auto rec_off_opt = pr.readAt<uint64_t>(s.offset);
                if (!rec_off_opt || *rec_off_opt == kAbsentSlot || *rec_off_opt == 0)
                {
                    continue;
                }
                const size_t rec = static_cast<size_t>(*rec_off_opt);
                if (!pr.inBounds(rec, 0x54))
                {
                    return fail("FSSM stage record out of bounds");
                }

                const uint64_t code_off = pr.readAt<uint64_t>(rec + 0x00).value_or(0);
                const uint64_t code_size = pr.readAt<uint64_t>(rec + 0x08).value_or(0);
                const uint32_t flags = pr.readAt<uint32_t>(rec + 0x14).value_or(0);
                const uint64_t layout_off = pr.readAt<uint64_t>(rec + 0x28).value_or(0);
                const uint64_t used_off = pr.readAt<uint64_t>(rec + 0x30).value_or(0);
                const uint32_t layout_cnt = pr.readAt<uint32_t>(rec + 0x38).value_or(0);
                const uint32_t used_cnt = pr.readAt<uint32_t>(rec + 0x3C).value_or(0);
                const uint32_t lds_bytes = pr.readAt<uint32_t>(rec + 0x4C).value_or(0);
                const uint32_t reg_word = pr.readAt<uint32_t>(rec + 0x50).value_or(0);

                if ((code_size % 4) != 0 || !pr.inBounds(static_cast<size_t>(code_off), static_cast<size_t>(code_size)))
                {
                    return fail("FSSM code slice out of bounds");
                }

                NativeProgram prog{};
                prog.stage = s.stage;
                prog.wave32 = (flags & (1u << 5)) != 0;
                prog.vgpr_count = reg_word & 0x3FF;
                prog.sgpr_count = (reg_word >> 20) & 0xFF;
                prog.lds_bytes = lds_bytes;

                const size_t num_dwords = static_cast<size_t>(code_size / 4);
                prog.code.resize(num_dwords);
                std::memcpy(prog.code.data(), payload.data() + code_off, static_cast<size_t>(code_size));

                // One entry per descriptor range element of the root signature: GTA 6 graphics layouts often exceed 256.
                if (layout_cnt <= 4096 && pr.inBounds(static_cast<size_t>(layout_off), static_cast<size_t>(layout_cnt) * 20))
                {
                    prog.root_layout.reserve(layout_cnt);
                    for (uint32_t i = 0; i < layout_cnt; ++i)
                    {
                        const size_t e = static_cast<size_t>(layout_off) + static_cast<size_t>(i) * 20;
                        RootLayoutEntry rl{};
                        rl.root_type = pr.readAt<uint32_t>(e + 0).value_or(0);
                        rl.table_offset_dwords = pr.readAt<uint32_t>(e + 4).value_or(0);
                        rl.user_sgprs = pr.readAt<uint32_t>(e + 8).value_or(0);
                        rl.base_register = pr.readAt<uint32_t>(e + 12).value_or(0);
                        rl.first_user_data_dword = pr.readAt<uint8_t>(e + 16).value_or(0);
                        rl.root_slot = pr.readAt<uint8_t>(e + 17).value_or(0);
                        prog.root_layout.push_back(rl);
                    }
                }

                if (used_cnt <= 1024 && pr.inBounds(static_cast<size_t>(used_off), static_cast<size_t>(used_cnt) * 20))
                {
                    prog.used_resources.reserve(used_cnt);
                    for (uint32_t i = 0; i < used_cnt; ++i)
                    {
                        const size_t e = static_cast<size_t>(used_off) + static_cast<size_t>(i) * 20;
                        UsedResourceEntry ur{};
                        ur.resource_type = pr.readAt<uint8_t>(e + 0).value_or(0);
                        ur.root_type = pr.readAt<uint8_t>(e + 1).value_or(0);
                        ur.table_offset_dwords = pr.readAt<uint32_t>(e + 4).value_or(0);
                        ur.lower_bound = pr.readAt<uint32_t>(e + 8).value_or(0);
                        ur.stride = pr.readAt<uint32_t>(e + 12).value_or(0);
                        ur.descriptor_dwords = pr.readAt<uint8_t>(e + 16).value_or(0);
                        ur.first_user_data_dword = pr.readAt<uint8_t>(e + 17).value_or(0);
                        ur.root_slot = pr.readAt<uint8_t>(e + 18).value_or(0);
                        prog.used_resources.push_back(ur);
                    }
                }

                const size_t stage_end = rec + 0x54;
                if (s.stage == HwStage::cs && pr.inBounds(stage_end + 0x24, 16))
                {
                    prog.compute_pgm_rsrc2 = pr.readAt<uint32_t>(stage_end + 0x24).value_or(0);
                    prog.threadgroup_size[0] = pr.readAt<uint32_t>(stage_end + 0x28).value_or(1);
                    prog.threadgroup_size[1] = pr.readAt<uint32_t>(stage_end + 0x2C).value_or(1);
                    prog.threadgroup_size[2] = pr.readAt<uint32_t>(stage_end + 0x30).value_or(1);
                }

                parseGraphicsStageData(pr, stage_end, prog);
                out_programs.push_back(std::move(prog));
            }
            return true;
        }

        bool parseFspx(std::span<const uint8_t> part, std::vector<NativeProgram>& out_programs, std::string* error)
        {
            auto fail = [&](std::string msg) -> bool {
                if (error) *error = std::move(msg);
                return false;
            };

            if (part.size() < 0x10 || std::memcmp(part.data(), "FSPX", 4) != 0)
            {
                return fail("expected FSPX header in ACCC part");
            }
            ByteReader r(part);
            const uint32_t ver = r.readAt<uint32_t>(4).value_or(0);
            const uint32_t count = r.readAt<uint32_t>(8).value_or(0);
            if (ver != 1 || count > 64 || !r.inBounds(0x10, static_cast<size_t>(count) * 16))
            {
                return fail("unsupported FSPX version or entry count");
            }

            auto find_entry = [&](uint32_t kind) -> std::optional<std::span<const uint8_t>> {
                for (uint32_t i = 0; i < count; ++i)
                {
                    const size_t at = 0x10 + static_cast<size_t>(i) * 16;
                    if (r.readAt<uint32_t>(at).value_or(0xFFFFFFFFu) == kind)
                    {
                        const uint32_t off = r.readAt<uint32_t>(at + 4).value_or(0);
                        const uint32_t sz = r.readAt<uint32_t>(at + 8).value_or(0);
                        return r.slice(off, sz);
                    }
                }
                return std::nullopt;
            };

            auto packet = find_entry(0);
            auto code = find_entry(6);
            auto meta = find_entry(7);
            if (!packet || !code || !meta || (code->size() % 4) != 0)
            {
                return fail("missing FSPX packet/code/metadata entries");
            }

            ByteReader pr(*packet);
            const uint16_t flags = pr.readAt<uint16_t>(0x12).value_or(0);
            const uint32_t rsrc1 = pr.readAt<uint32_t>(0x14).value_or(0);
            const uint32_t rsrc2 = pr.readAt<uint32_t>(0x18).value_or(0);

            NativeProgram prog{};
            prog.stage = HwStage::cs;
            prog.wave32 = (flags & (1u << 4)) != 0;
            const uint32_t granules = (rsrc1 & 0x3Fu) + 1u;
            prog.vgpr_count = std::min<uint32_t>(granules * (prog.wave32 ? 8u : 4u), 256u);
            prog.lds_bytes = ((rsrc2 >> 15) & 0x1FFu) * 512u;
            prog.compute_pgm_rsrc2 = rsrc2;
            prog.threadgroup_size[0] = pr.readAt<uint16_t>(0x0C).value_or(1);
            prog.threadgroup_size[1] = pr.readAt<uint16_t>(0x0E).value_or(1);
            prog.threadgroup_size[2] = pr.readAt<uint16_t>(0x10).value_or(1);
            prog.code.resize(code->size() / 4);
            std::memcpy(prog.code.data(), code->data(), code->size());

            // Entry kind 7 holds the compiler metadata block: a 0x14-byte header (magic 0x403, payload size, code
            // dword count), a 0x40 block header word (payload dword count in bits [31:12]), and 32-byte tagged
            // records. Tag 0x41 carries the same 20-byte UsedResourceEntry layout as FSSM at offset +4.
            ByteReader mr(*meta);
            if (mr.inBounds(0, 0x18))
            {
                const uint32_t block_hdr = mr.readAt<uint32_t>(0x14).value_or(0);
                if ((block_hdr & 0xFFu) == 0x40u)
                {
                    const size_t records_bytes =
                        std::min<size_t>(static_cast<size_t>(block_hdr >> 12) * 4u, meta->size() - 0x18);
                    for (size_t off = 0x18; off + 0x20 <= 0x18 + records_bytes; off += 0x20)
                    {
                        if (mr.readAt<uint32_t>(off).value_or(0) != 0x41u)
                        {
                            continue;
                        }
                        const size_t e = off + 4u;
                        UsedResourceEntry ur{};
                        ur.resource_type = mr.readAt<uint8_t>(e + 0).value_or(0);
                        ur.root_type = mr.readAt<uint8_t>(e + 1).value_or(0);
                        ur.table_offset_dwords = mr.readAt<uint32_t>(e + 4).value_or(0);
                        ur.lower_bound = mr.readAt<uint32_t>(e + 8).value_or(0);
                        ur.stride = mr.readAt<uint32_t>(e + 12).value_or(0);
                        ur.descriptor_dwords = mr.readAt<uint8_t>(e + 16).value_or(0);
                        ur.first_user_data_dword = mr.readAt<uint8_t>(e + 17).value_or(0);
                        ur.root_slot = mr.readAt<uint8_t>(e + 18).value_or(0);
                        prog.used_resources.push_back(ur);

                        RootLayoutEntry rl{};
                        rl.root_type = ur.root_type;
                        rl.table_offset_dwords = ur.table_offset_dwords;
                        rl.base_register = ur.lower_bound;
                        rl.first_user_data_dword = ur.first_user_data_dword;
                        rl.root_slot = ur.root_slot;
                        switch (ur.root_type)
                        {
                        case 0: rl.user_sgprs = ur.descriptor_dwords; break;
                        case 1: rl.user_sgprs = 2u; break;
                        case 3:
                        case 5:
                        case 6: rl.user_sgprs = 1u; break;
                        default: rl.user_sgprs = 0u; break;
                        }
                        prog.root_layout.push_back(rl);
                    }
                }
            }

            out_programs.push_back(std::move(prog));
            return true;
        }
    } // namespace

    uint64_t programCodeHash(std::span<const uint32_t> code) noexcept
    {
        return fnv1a(code);
    }

    const char* hwStageName(HwStage stage) noexcept
    {
        switch (stage)
        {
        case HwStage::ls: return "LS";
        case HwStage::hs: return "HS";
        case HwStage::es: return "ES";
        case HwStage::gs: return "GS";
        case HwStage::vs: return "VS";
        case HwStage::ps: return "PS";
        case HwStage::ms: return "MS";
        case HwStage::cs: return "CS";
        }
        return "?";
    }

    std::optional<std::vector<NativeProgram>> extractXboxPrograms(const DxbcContainer& container, std::string* error)
    {
        auto fail = [&](std::string msg) -> std::optional<std::vector<NativeProgram>> {
            if (error) *error = std::move(msg);
            return std::nullopt;
        };

        if (const DxbcPart* accc = container.findPart(kFourccAccc))
        {
            std::vector<NativeProgram> programs;
            if (!parseFspx(accc->data, programs, error))
            {
                return std::nullopt;
            }
            return programs;
        }

        const DxbcPart* dxil = container.findPart(kFourccDxil);
        if (!dxil)
        {
            return fail("DXBC container has no DXIL part");
        }

        ByteReader r(dxil->data);
        if (dxil->data.size() < 0x24 || std::memcmp(dxil->data.data() + 0x18, "XDAT", 4) != 0)
        {
            return fail("DXIL part does not contain Xbox XDAT table");
        }

        const uint32_t entry_count = r.readAt<uint32_t>(0x1C).value_or(0);
        if (entry_count > 64 || !r.inBounds(0x24, static_cast<size_t>(entry_count) * 12))
        {
            return fail("invalid XDAT entry count");
        }

        std::vector<NativeProgram> programs;
        for (uint32_t i = 0; i < entry_count; ++i)
        {
            const size_t eo = 0x24 + static_cast<size_t>(i) * 12;
            const uint32_t kind = r.readAt<uint32_t>(eo + 0).value_or(0);
            const uint32_t off = r.readAt<uint32_t>(eo + 4).value_or(0);
            const uint32_t sz = r.readAt<uint32_t>(eo + 8).value_or(0);
            if (kind != 0x0D)
            {
                continue;
            }
            auto blob = r.slice(off, sz);
            if (!blob || blob->size() < 0x18 || std::memcmp(blob->data(), "XBCH", 4) != 0)
            {
                return fail("invalid XBCH native blob");
            }
            ByteReader br(*blob);
            const uint32_t xbch_ver = br.readAt<uint32_t>(4).value_or(0);
            const uint64_t packed_sz = br.readAt<uint64_t>(8).value_or(0);
            const uint64_t unpacked_sz = br.readAt<uint64_t>(16).value_or(0);
            if (xbch_ver != 3 || 0x18 + packed_sz > blob->size())
            {
                return fail("unsupported XBCH version or size");
            }
            auto inflated = zlibInflate(blob->subspan(0x18, static_cast<size_t>(packed_sz)), unpacked_sz);
            if (!inflated)
            {
                return fail("zlib inflation of XBCH failed");
            }
            if (!parseFssm(*inflated, programs, error))
            {
                return std::nullopt;
            }
        }

        // Signatures and the D3D stage are per container; every program it holds shares them.
        GraphicsMetadata shared{};
        auto load_sig = [&](Fourcc id, std::vector<SignatureElement>& out) {
            if (const DxbcPart* part = container.findPart(id))
            {
                out = parseSignature(part->data).value_or(std::vector<SignatureElement>{});
            }
        };
        load_sig(kFourccIsg1, shared.input_signature);
        load_sig(kFourccOsg1, shared.output_signature);
        load_sig(kFourccPsg1, shared.primitive_signature);
        if (const DxbcPart* psv = container.findPart(kFourccPsv0))
        {
            ByteReader pv(psv->data);
            if (pv.readAt<uint32_t>(0).value_or(0) >= 28u)
            {
                shared.d3d_shader_kind = pv.readAt<uint8_t>(0x1C).value_or(0xFF);
            }
            // PSVRuntimeInfo0 GSInfo {InputPrimitive, OutputTopology, OutputStreamMask} and PSVRuntimeInfo1
            // MaxVertexCount.
            if (shared.d3d_shader_kind == 2u && pv.readAt<uint32_t>(0).value_or(0) >= 32u)
            {
                shared.gs_input_primitive = pv.readAt<uint32_t>(0x04).value_or(0);
                shared.gs_output_topology = pv.readAt<uint32_t>(0x08).value_or(0);
                shared.gs_output_stream_mask = pv.readAt<uint32_t>(0x0C).value_or(0);
                shared.gs_max_vertex_count = pv.readAt<uint16_t>(0x1E).value_or(0);
            }
        }
        for (auto& prog : programs)
        {
            prog.graphics.d3d_shader_kind = shared.d3d_shader_kind;
            prog.graphics.gs_input_primitive = shared.gs_input_primitive;
            prog.graphics.gs_output_topology = shared.gs_output_topology;
            prog.graphics.gs_output_stream_mask = shared.gs_output_stream_mask;
            prog.graphics.gs_max_vertex_count = shared.gs_max_vertex_count;
            prog.graphics.input_signature = shared.input_signature;
            prog.graphics.output_signature = shared.output_signature;
            prog.graphics.primitive_signature = shared.primitive_signature;
        }
        return programs;
    }
} // namespace ame::shader
