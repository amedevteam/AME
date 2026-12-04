#pragma once

#include "shader/xbox_container.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>
#include <zlib.h>

// Builders of the Xbox shader containers the d3d12 tests hand to d3d12_xs: a DXBC whose DXIL part holds an XDAT
// directory with one XBCH entry, whose zlib-compressed payload is an FSSM with one program record.
namespace ame::test
{
    template <class T>
    void writeAt(std::vector<uint8_t>& buf, size_t off, const T& val)
    {
        if (buf.size() < off + sizeof(T))
        {
            buf.resize(off + sizeof(T), 0u);
        }
        std::memcpy(buf.data() + off, &val, sizeof(T));
    }

    inline std::vector<uint8_t> wrapDxbcParts(const std::vector<std::pair<const char*, std::vector<uint8_t>>>& parts)
    {
        const size_t header_bytes = 32u + parts.size() * 4u;
        std::vector<uint8_t> dxbc(header_bytes, 0u);
        std::memcpy(dxbc.data(), "DXBC", 4);
        writeAt<uint32_t>(dxbc, 20, 1u);
        writeAt<uint32_t>(dxbc, 28, static_cast<uint32_t>(parts.size()));
        for (size_t i = 0; i < parts.size(); ++i)
        {
            const uint32_t off = static_cast<uint32_t>(dxbc.size());
            writeAt<uint32_t>(dxbc, 32u + i * 4u, off);
            dxbc.insert(dxbc.end(), parts[i].first, parts[i].first + 4);
            const uint32_t sz = static_cast<uint32_t>(parts[i].second.size());
            writeAt<uint32_t>(dxbc, dxbc.size(), sz);
            dxbc.insert(dxbc.end(), parts[i].second.begin(), parts[i].second.end());
        }
        writeAt<uint32_t>(dxbc, 24, static_cast<uint32_t>(dxbc.size()));
        return dxbc;
    }

    inline std::vector<uint8_t> wrapFssmAsDxil(const std::vector<uint8_t>& fssm)
    {
        uLongf packed_len = ::compressBound(static_cast<uLong>(fssm.size()));
        std::vector<uint8_t> packed(packed_len);
        ::compress(packed.data(), &packed_len, fssm.data(), static_cast<uLong>(fssm.size()));
        packed.resize(packed_len);

        std::vector<uint8_t> xbch(0x18 + packed.size(), 0u);
        std::memcpy(xbch.data(), "XBCH", 4);
        writeAt<uint32_t>(xbch, 4, 3u);
        writeAt<uint64_t>(xbch, 8, packed.size());
        writeAt<uint64_t>(xbch, 16, fssm.size());
        std::memcpy(xbch.data() + 0x18, packed.data(), packed.size());

        std::vector<uint8_t> dxil(0x30 + xbch.size(), 0u);
        std::memcpy(dxil.data() + 0x18, "XDAT", 4);
        writeAt<uint32_t>(dxil, 0x1C, 1u);
        writeAt<uint32_t>(dxil, 0x24, 0x0Du);
        writeAt<uint32_t>(dxil, 0x28, 0x30u);
        writeAt<uint32_t>(dxil, 0x2C, static_cast<uint32_t>(xbch.size()));
        std::memcpy(dxil.data() + 0x30, xbch.data(), xbch.size());
        return dxil;
    }

    // FSSM header with every stage slot absent except the one at `active_slot_off`, whose record is at `rec`.
    inline void initFssmHeader(std::vector<uint8_t>& fssm, size_t payload_size, size_t active_slot_off, size_t rec)
    {
        constexpr uint64_t kAbsent = 0xDEADBEEFDEADBEEFull;
        fssm.assign(0x10 + payload_size, 0u);
        std::memcpy(fssm.data(), "FSSM", 4);
        writeAt<uint32_t>(fssm, 4, 0x101u);
        writeAt<uint64_t>(fssm, 8, payload_size);
        const size_t p = 0x10;
        for (size_t off : {size_t{0x08}, size_t{0x10}, size_t{0x18}, size_t{0x20}, size_t{0x28}, size_t{0x30},
                           size_t{0x48}, size_t{0x60}})
        {
            writeAt<uint64_t>(fssm, p + off, off == active_slot_off ? rec : kAbsent);
        }
    }

    inline void writeRootLayout(std::vector<uint8_t>& fssm, size_t base,
                                const std::vector<ame::shader::RootLayoutEntry>& layout)
    {
        for (size_t i = 0; i < layout.size(); ++i)
        {
            const size_t e = base + i * 20u;
            writeAt<uint32_t>(fssm, e + 0, layout[i].root_type);
            writeAt<uint32_t>(fssm, e + 4, layout[i].table_offset_dwords);
            writeAt<uint32_t>(fssm, e + 8, layout[i].user_sgprs);
            writeAt<uint32_t>(fssm, e + 12, layout[i].base_register);
            writeAt<uint8_t>(fssm, e + 16, layout[i].first_user_data_dword);
            writeAt<uint8_t>(fssm, e + 17, layout[i].root_slot);
        }
    }

    inline void writeUsedResources(std::vector<uint8_t>& fssm, size_t base,
                                   const std::vector<ame::shader::UsedResourceEntry>& used)
    {
        for (size_t i = 0; i < used.size(); ++i)
        {
            const size_t e = base + i * 20u;
            writeAt<uint8_t>(fssm, e + 0, used[i].resource_type);
            writeAt<uint8_t>(fssm, e + 1, used[i].root_type);
            writeAt<uint32_t>(fssm, e + 4, used[i].table_offset_dwords);
            writeAt<uint32_t>(fssm, e + 8, used[i].lower_bound);
            writeAt<uint32_t>(fssm, e + 12, used[i].stride);
            writeAt<uint8_t>(fssm, e + 16, used[i].descriptor_dwords);
            writeAt<uint8_t>(fssm, e + 17, used[i].first_user_data_dword);
            writeAt<uint8_t>(fssm, e + 18, used[i].root_slot);
        }
    }

    // A wave32 compute program with `user_sgprs` user-data SGPRs (no TGID) and a threads_x x 1 x 1 group.
    inline std::vector<uint8_t> buildComputeDxbc(const std::vector<uint32_t>& code,
                                                 const std::vector<ame::shader::RootLayoutEntry>& layout,
                                                 uint32_t user_sgprs, uint32_t threads_x = 1u,
                                                 const std::vector<ame::shader::UsedResourceEntry>& used = {},
                                                 uint32_t rsrc2_extra = 0u) // e.g. TGID_X/Y/Z_EN (bits 7..9)
    {
        const size_t rec = 0x80;
        const size_t rec_total = 0x54 + 0x34;
        const size_t code_off = rec + rec_total;
        const size_t code_size = code.size() * sizeof(uint32_t);
        const size_t layout_off = code_off + code_size;
        const size_t used_off = layout_off + layout.size() * 20u;
        const size_t payload_size = used_off + used.size() * 20u;

        std::vector<uint8_t> fssm;
        initFssmHeader(fssm, payload_size, 0x60, rec);
        const size_t p = 0x10;
        writeAt<uint64_t>(fssm, p + rec + 0x00, code_off);
        writeAt<uint64_t>(fssm, p + rec + 0x08, code_size);
        writeAt<uint32_t>(fssm, p + rec + 0x14, 1u << 5); // wave32
        writeAt<uint64_t>(fssm, p + rec + 0x28, layout_off);
        writeAt<uint64_t>(fssm, p + rec + 0x30, used_off);
        writeAt<uint32_t>(fssm, p + rec + 0x38, static_cast<uint32_t>(layout.size()));
        writeAt<uint32_t>(fssm, p + rec + 0x3C, static_cast<uint32_t>(used.size()));
        writeAt<uint32_t>(fssm, p + rec + 0x50, (64u << 20) | 32u); // 64 SGPRs, 32 VGPRs
        const size_t ext = p + rec + 0x54;
        writeAt<uint32_t>(fssm, ext + 0x24, ((user_sgprs & 0x1Fu) << 1) | rsrc2_extra); // COMPUTE_PGM_RSRC2
        writeAt<uint32_t>(fssm, ext + 0x28, threads_x);
        writeAt<uint32_t>(fssm, ext + 0x2C, 1u);
        writeAt<uint32_t>(fssm, ext + 0x30, 1u);
        std::memcpy(fssm.data() + p + code_off, code.data(), code_size);
        writeRootLayout(fssm, p + layout_off, layout);
        writeUsedResources(fssm, p + used_off, used);
        return wrapDxbcParts({{"DXIL", wrapFssmAsDxil(fssm)}});
    }

    // Graphics programs as the mesh and pixel shader tests build them: a wave64 NGG mesh shader exporting pos0 (and
    // param0 with `has_param0`) and a wave64 pixel shader interpolating attr0 into MRT0, with their signature parts.
    struct SigEntrySpec
    {
        const char* name;
        uint32_t sem_index;
        uint32_t sys_val;
        uint32_t comp_type;
        uint32_t reg;
        uint8_t mask;
    };

    inline std::vector<uint8_t> buildSignaturePart(const std::vector<SigEntrySpec>& entries)
    {
        std::vector<uint8_t> out(8u + entries.size() * 32u, 0u);
        writeAt<uint32_t>(out, 0, static_cast<uint32_t>(entries.size()));
        writeAt<uint32_t>(out, 4, 8u);
        for (size_t i = 0; i < entries.size(); ++i)
        {
            const uint32_t name_off = static_cast<uint32_t>(out.size());
            const size_t nlen = std::strlen(entries[i].name) + 1u;
            out.insert(out.end(), entries[i].name, entries[i].name + nlen);
            while ((out.size() & 3u) != 0u)
            {
                out.push_back(0u);
            }
            const size_t e = 8u + i * 32u;
            writeAt<uint32_t>(out, e + 0, 0u);
            writeAt<uint32_t>(out, e + 4, name_off);
            writeAt<uint32_t>(out, e + 8, entries[i].sem_index);
            writeAt<uint32_t>(out, e + 12, entries[i].sys_val);
            writeAt<uint32_t>(out, e + 16, entries[i].comp_type);
            writeAt<uint32_t>(out, e + 20, entries[i].reg);
            writeAt<uint8_t>(out, e + 24, entries[i].mask);
            writeAt<uint8_t>(out, e + 25, entries[i].mask);
        }
        return out;
    }

    inline std::vector<uint8_t> buildPsv0Part(uint8_t d3d_shader_kind)
    {
        std::vector<uint8_t> out(36u, 0u);
        writeAt<uint32_t>(out, 0, 28u);
        writeAt<uint8_t>(out, 0x1C, d3d_shader_kind);
        return out;
    }

    inline std::vector<uint8_t> buildMeshDxbc(const std::vector<uint32_t>& code,
                                       const std::vector<ame::shader::RootLayoutEntry>& layout,
                                       const std::vector<ame::shader::UsedResourceEntry>& used,
                                       bool has_param0)
    {
        const size_t rec = 0x80;
        const size_t ext_size = 0x450;
        const size_t code_off = rec + 0x54 + ext_size;
        const size_t code_size = code.size() * sizeof(uint32_t);
        const size_t layout_off = code_off + code_size;
        const size_t used_off = layout_off + layout.size() * 20u;
        const size_t payload_size = used_off + used.size() * 20u;

        std::vector<uint8_t> fssm;
        initFssmHeader(fssm, payload_size, 0x48, rec);
        const size_t p = 0x10;
        writeAt<uint64_t>(fssm, p + rec + 0x00, code_off);
        writeAt<uint64_t>(fssm, p + rec + 0x08, code_size);
        writeAt<uint32_t>(fssm, p + rec + 0x14, 0u); // wave64
        writeAt<uint64_t>(fssm, p + rec + 0x28, layout_off);
        writeAt<uint64_t>(fssm, p + rec + 0x30, used_off);
        writeAt<uint32_t>(fssm, p + rec + 0x38, static_cast<uint32_t>(layout.size()));
        writeAt<uint32_t>(fssm, p + rec + 0x3C, static_cast<uint32_t>(used.size()));
        writeAt<uint32_t>(fssm, p + rec + 0x50, (64u << 20) | 32u);

        const size_t ext = p + rec + 0x54;
        if (has_param0)
        {
            writeAt<uint32_t>(fssm, ext + 0x188, 1u); // 1 param output
            // Output entry 0: kind=6 (param), reg=0, param=0, packed=0, chan=0, type=0 (f32)
            writeAt<uint8_t>(fssm, ext + 0xC8 + 0, 6u);
            writeAt<uint8_t>(fssm, ext + 0xC8 + 1, 0u);
            writeAt<uint8_t>(fssm, ext + 0xC8 + 2, 0u);
            writeAt<uint8_t>(fssm, ext + 0xC8 + 3, 0u);
            writeAt<uint8_t>(fssm, ext + 0xC8 + 4, 0u);
            writeAt<uint8_t>(fssm, ext + 0xC8 + 5, 0u);
        }
        writeAt<uint32_t>(fssm, ext + 0x190, 4u); // spi_shader_pos_format: pos0
        writeAt<uint16_t>(fssm, ext + 0x448, 128u); // mesh_group_lanes
        writeAt<uint16_t>(fssm, ext + 0x44A, 128u); // mesh_max_vertices
        writeAt<uint16_t>(fssm, ext + 0x44C, 128u); // mesh_max_primitives
        writeAt<uint8_t>(fssm, ext + 0x44F, 2u);    // triangles

        std::memcpy(fssm.data() + p + code_off, code.data(), code_size);
        writeRootLayout(fssm, p + layout_off, layout);
        writeUsedResources(fssm, p + used_off, used);

        std::vector<SigEntrySpec> osg;
        if (has_param0)
        {
            osg.push_back({"TEXCOORD", 0, 0, 3, 0, 0xF});
            osg.push_back({"SV_Position", 0, 1, 3, 1, 0xF});
        }
        else
        {
            osg.push_back({"SV_Position", 0, 1, 3, 0, 0xF});
        }
        return wrapDxbcParts({
            {"OSG1", buildSignaturePart(osg)},
            {"PSV0", buildPsv0Part(13u)},
            {"DXIL", wrapFssmAsDxil(fssm)},
        });
    }

    inline std::vector<uint8_t> buildPixelDxbc(const std::vector<uint32_t>& code,
                                        const std::vector<ame::shader::RootLayoutEntry>& layout = {},
                                        const std::vector<ame::shader::UsedResourceEntry>& used = {})
    {
        const size_t rec = 0x80;
        const size_t ext_size = 0x14C + 8u * 404u;
        const size_t code_off = rec + 0x54 + ext_size;
        const size_t code_size = code.size() * sizeof(uint32_t);
        const size_t layout_off = code_off + code_size;
        const size_t used_off = layout_off + layout.size() * 20u;
        const size_t payload_size = used_off + used.size() * 20u;

        std::vector<uint8_t> fssm;
        initFssmHeader(fssm, payload_size, 0x30, rec);
        const size_t p = 0x10;
        writeAt<uint64_t>(fssm, p + rec + 0x00, code_off);
        writeAt<uint64_t>(fssm, p + rec + 0x08, code_size);
        writeAt<uint32_t>(fssm, p + rec + 0x14, 0u); // wave64
        if (!layout.empty() || !used.empty())
        {
            writeAt<uint64_t>(fssm, p + rec + 0x28, layout_off);
            writeAt<uint64_t>(fssm, p + rec + 0x30, used_off);
            writeAt<uint32_t>(fssm, p + rec + 0x38, static_cast<uint32_t>(layout.size()));
            writeAt<uint32_t>(fssm, p + rec + 0x3C, static_cast<uint32_t>(used.size()));
        }
        writeAt<uint32_t>(fssm, p + rec + 0x50, (64u << 20) | 32u);

        const size_t ext = p + rec + 0x54;
        writeAt<uint32_t>(fssm, ext + 0x124, 1u); // 1 PS input
        // Input entry 0: kind=6, reg=0, attr=0, packed=0, chan=0, type=0 (f32), flat=0, interp=2 (persp center)
        writeAt<uint8_t>(fssm, ext + 0x24 + 0, 6u);
        writeAt<uint8_t>(fssm, ext + 0x24 + 1, 0u);
        writeAt<uint8_t>(fssm, ext + 0x24 + 2, 0u);
        writeAt<uint8_t>(fssm, ext + 0x24 + 7, 2u);
        writeAt<uint32_t>(fssm, ext + 0x134, 0x2u); // SPI_PS_INPUT_ADDR: PERSP_CENTER (v0, v1)
        writeAt<uint32_t>(fssm, ext + 0x13C, 0xFu); // CB_SHADER_MASK: MRT0 RGBA

        std::memcpy(fssm.data() + p + code_off, code.data(), code_size);
        writeRootLayout(fssm, p + layout_off, layout);
        writeUsedResources(fssm, p + used_off, used);

        const std::vector<SigEntrySpec> isg = {{"TEXCOORD", 0, 0, 3, 0, 0xF}};
        const std::vector<SigEntrySpec> osg = {{"SV_Target", 0, 0, 3, 0, 0xF}};
        return wrapDxbcParts({
            {"ISG1", buildSignaturePart(isg)},
            {"OSG1", buildSignaturePart(osg)},
            {"PSV0", buildPsv0Part(0u)},
            {"DXIL", wrapFssmAsDxil(fssm)},
        });
    }
} // namespace ame::test
