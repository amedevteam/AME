// Pins gfx10::kOpcodeInfo to the mnemonic rules the decoder used before OpId. The legacy namespace is the
// reference.

#include "shader/gfx10_isa.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    using namespace ame::shader::gfx10;

    namespace legacy
    {
        bool isVop3b(std::string_view name) noexcept
        {
            return name == "v_add_co_u32" || name == "v_sub_co_u32" || name == "v_subrev_co_u32" ||
                   name == "v_add_co_ci_u32" || name == "v_sub_co_ci_u32" || name == "v_subrev_co_ci_u32" ||
                   name == "v_div_scale_f32" || name == "v_div_scale_f64" ||
                   name == "v_mad_u64_u32" || name == "v_mad_i64_i32";
        }

        bool isVop3TwoSources(std::string_view name) noexcept
        {
            static constexpr std::string_view kTwoSrc[] = {
                "v_add_f64",             "v_mul_f64",             "v_min_f64",
                "v_max_f64",             "v_ldexp_f64",           "v_mul_lo_u32",
                "v_mul_hi_u32",          "v_mul_lo_i32",          "v_mul_hi_i32",
                "v_trig_preop_f64",      "v_lshlrev_b64",         "v_lshrrev_b64",
                "v_ashrrev_i64",         "v_add_nc_u16",          "v_sub_nc_u16",
                "v_mul_lo_u16",          "v_lshrrev_b16",         "v_ashrrev_i16",
                "v_max_u16",             "v_max_i16",             "v_min_u16",
                "v_min_i16",             "v_add_nc_i16",          "v_sub_nc_i16",
                "v_add_co_u32",          "v_sub_co_u32",          "v_subrev_co_u32",
                "v_pack_b32_f16",        "v_cvt_pknorm_i16_f16",  "v_cvt_pknorm_u16_f16",
                "v_lshlrev_b16",         "v_interp_p1ll_f16",     "v_readlane_b32",
                "v_writelane_b32",       "v_ldexp_f32",           "v_bfm_b32",
                "v_bcnt_u32_b32",        "v_mbcnt_lo_u32_b32",    "v_mbcnt_hi_u32_b32",
                "v_cvt_pknorm_i16_f32",  "v_cvt_pknorm_u16_f32",  "v_cvt_pk_u16_u32",
                "v_cvt_pk_i16_i32",      "v_sub_nc_i32",          "v_add_nc_i32",
            };
            for (const auto s : kTwoSrc)
            {
                if (name == s)
                {
                    return true;
                }
            }
            return false;
        }

        bool isVop2LiteralOp(std::string_view name) noexcept
        {
            return name == "v_madmk_f32" || name == "v_madak_f32" ||
                   name == "v_fmamk_f32" || name == "v_fmaak_f32" ||
                   name == "v_madmk_f16" || name == "v_madak_f16" ||
                   name == "v_fmamk_f16" || name == "v_fmaak_f16";
        }

        uint8_t typeDwords(std::string_view token) noexcept
        {
            if (token == "b64" || token == "u64" || token == "i64" || token == "f64")
            {
                return 2;
            }
            return 1;
        }

        std::string_view lastToken(std::string_view name) noexcept
        {
            const auto pos = name.rfind('_');
            return pos == std::string_view::npos ? name : name.substr(pos + 1);
        }

        std::array<uint8_t, 3> saluDwords(std::string_view name) noexcept
        {
            if (name == "s_lshl_b64" || name == "s_lshr_b64" || name == "s_ashr_i64" ||
                name == "s_bfe_u64" || name == "s_bfe_i64" ||
                name == "s_bitcmp0_b64" || name == "s_bitcmp1_b64")
            {
                return {2, 2, 1};
            }
            if (name == "s_bfm_b64" || name == "s_bitset0_b64" || name == "s_bitset1_b64" ||
                name == "s_bitreplicate_b64_b32")
            {
                return {2, 1, 1};
            }
            if (name == "s_bcnt0_i32_b64" || name == "s_bcnt1_i32_b64" ||
                name == "s_ff0_i32_b64" || name == "s_ff1_i32_b64" ||
                name == "s_flbit_i32_b64" || name == "s_flbit_i32_i64")
            {
                return {1, 2, 2};
            }
            const uint8_t n = typeDwords(lastToken(name));
            return {n, n, n};
        }

        std::pair<uint8_t, std::array<uint8_t, 3>> valuDwords(std::string_view name) noexcept
        {
            if (name == "v_lshlrev_b64" || name == "v_lshrrev_b64" || name == "v_ashrrev_i64")
            {
                return {2, {1, 2, 2}};
            }
            if (name == "v_ldexp_f64" || name == "v_trig_preop_f64" ||
                name == "v_cmp_class_f64" || name == "v_cmpx_class_f64")
            {
                return {2, {2, 1, 2}};
            }
            if (name == "v_mad_u64_u32" || name == "v_mad_i64_i32")
            {
                return {2, {1, 1, 2}};
            }
            if (name == "v_qsad_pk_u16_u8" || name == "v_mqsad_pk_u16_u8")
            {
                return {2, {2, 1, 2}};
            }
            if (name == "v_mqsad_u32_u8")
            {
                return {4, {2, 1, 4}};
            }
            if (name == "v_frexp_exp_i32_f64")
            {
                return {1, {2, 2, 2}};
            }
            if (name.starts_with("v_cvt_"))
            {
                const auto rest = name.substr(6);
                const auto sep = rest.find('_');
                if (sep != std::string_view::npos && rest.find('_', sep + 1) == std::string_view::npos)
                {
                    const uint8_t dst_n = typeDwords(rest.substr(0, sep));
                    const uint8_t src_n = typeDwords(rest.substr(sep + 1));
                    return {dst_n, {src_n, src_n, src_n}};
                }
            }
            const uint8_t n = typeDwords(lastToken(name));
            return {n, {n, n, n}};
        }

        uint8_t computeDataDwords(std::string_view name) noexcept
        {
            uint8_t n = 1;
            size_t pos = 0;
            while (pos < name.size())
            {
                size_t next = name.find('_', pos);
                if (next == std::string_view::npos)
                {
                    next = name.size();
                }
                const auto tok = name.substr(pos, next - pos);
                if (tok == "dwordx2" || tok == "x2" || tok == "xy" || tok == "b64" ||
                    tok == "u64" || tok == "i64" || tok == "f64")
                {
                    n = 2;
                }
                else if (tok == "dwordx3" || tok == "xyz" || tok == "b96")
                {
                    n = 3;
                }
                else if (tok == "dwordx4" || tok == "xyzw" || tok == "b128")
                {
                    n = 4;
                }
                else if (tok == "dwordx8")
                {
                    n = 8;
                }
                else if (tok == "dwordx16")
                {
                    n = 16;
                }
                pos = next + 1;
            }
            if (name.find("cmpswap") != std::string_view::npos)
            {
                n = static_cast<uint8_t>(n * 2);
            }
            if (name.find("format_d16") != std::string_view::npos)
            {
                n = static_cast<uint8_t>((n + 1) / 2);
            }
            return n;
        }

        bool isDsPair(std::string_view name) noexcept
        {
            size_t pos = 0;
            while (pos < name.size())
            {
                size_t next = name.find('_', pos);
                if (next == std::string_view::npos)
                {
                    next = name.size();
                }
                const auto tok = name.substr(pos, next - pos);
                if (tok.starts_with("read2") || tok.starts_with("write2") || tok.starts_with("wrxchg2"))
                {
                    return true;
                }
                pos = next + 1;
            }
            return false;
        }

        uint8_t imageAddrDwords(std::string_view name, uint8_t dim, bool a16) noexcept
        {
            if (name == "image_bvh_intersect_ray") return a16 ? 8 : 11;
            if (name == "image_bvh64_intersect_ray") return a16 ? 9 : 12;
            if (name == "image_get_resinfo") return 1;

            static constexpr std::array<std::pair<uint8_t, uint8_t>, 8> kDims = {{
                {1, 1}, {2, 2}, {3, 3}, {3, 2}, {2, 1}, {3, 2}, {3, 2}, {4, 2},
            }};
            const auto [coords, grads] = kDims[dim & 7u];
            uint8_t whole = 0;
            uint8_t derivs = 0;
            uint8_t packed = coords;

            std::string_view rest{};
            if (name.starts_with("image_sample")) rest = name.substr(12);
            else if (name.starts_with("image_gather4")) rest = name.substr(13);

            if (!rest.empty())
            {
                size_t pos = 0;
                while (pos < rest.size())
                {
                    size_t next = rest.find('_', pos);
                    if (next == std::string_view::npos)
                    {
                        next = rest.size();
                    }
                    const auto tok = rest.substr(pos, next - pos);
                    if (tok == "o" || tok == "b" || tok == "c") whole += 1;
                    else if (tok == "d" || tok == "cd") derivs = grads;
                    else if (tok == "l" || tok == "cl") packed += 1;
                    pos = next + 1;
                }
            }
            else if (name.find("_mip") != std::string_view::npos)
            {
                packed += 1;
            }

            if (a16)
            {
                return static_cast<uint8_t>(whole + 2 * ((derivs + 1) / 2) + ((packed + 1) / 2));
            }
            return static_cast<uint8_t>(whole + 2 * derivs + packed);
        }

        // Rules that decodeOne, decodeProgram and format() spelled out inline.
        bool sopkReadsSdst(std::string_view name)
        {
            return name.starts_with("s_cmpk_") || name.starts_with("s_waitcnt_") || name == "s_setreg_b32";
        }

        bool endsProgram(std::string_view name)
        {
            return name == "s_endpgm" || name == "s_endpgm_saved" || name == "s_endpgm_ordered_ps_done" ||
                   name == "s_code_end";
        }

        bool smemNoData(std::string_view name)
        {
            return name == "s_gl1_inv" || name == "s_dcache_inv" || name == "s_dcache_wb" ||
                   name.starts_with("s_dcache_discard");
        }

        bool dsReturns(std::string_view name)
        {
            return name.find("read") != std::string_view::npos || name.find("_rtn") != std::string_view::npos ||
                   name == "ds_swizzle_b32" || name == "ds_permute_b32" || name == "ds_bpermute_b32" ||
                   name == "ds_append" || name == "ds_consume" || name == "ds_ordered_count";
        }

        bool dsNoAddr(std::string_view name)
        {
            return name.starts_with("ds_gws") || name.find("addtid") != std::string_view::npos || name == "ds_nop" ||
                   name == "ds_append" || name == "ds_consume";
        }

        uint8_t dsDataCount(std::string_view name)
        {
            if (name.find("read") != std::string_view::npos || name.find("src2") != std::string_view::npos ||
                name == "ds_swizzle_b32" || name == "ds_nop" || name == "ds_append" || name == "ds_consume" ||
                name == "ds_ordered_count" || name == "ds_gws_sema_v" || name == "ds_gws_sema_p" ||
                name == "ds_gws_sema_release_all")
            {
                return 0;
            }
            if (isDsPair(name) || name.find("cmpst") != std::string_view::npos ||
                name.find("mskor") != std::string_view::npos)
            {
                return 2;
            }
            return 1;
        }

        bool contains(std::string_view name, std::string_view s)
        {
            return name.find(s) != std::string_view::npos;
        }
    } // namespace legacy

    struct Checker
    {
        int failures{0};

        void expect(bool ok, const OpcodeInfo& info, std::string_view what)
        {
            if (!ok)
            {
                if (failures < 50)
                {
                    std::cerr << "[FAIL] gfx10_opcode_table: " << (info.name.empty() ? "<invalid>" : info.name)
                              << ": " << what << "\n";
                }
                ++failures;
            }
        }

        void flag(const OpcodeInfo& info, uint64_t f, bool expected, std::string_view what)
        {
            expect(info.has(f) == expected, info, what);
        }
    };

    // Decoded MIMG address dwords for every dim and A16 setting.
    void checkImageAddress(Checker& c, const OpcodeInfo& info, uint16_t opcode)
    {
        for (uint32_t dim = 0; dim < 8; ++dim)
        {
            for (uint32_t a16 = 0; a16 < 2; ++a16)
            {
                const uint32_t w0 = (0x3Cu << 26) | ((opcode & 0x7Fu) << 18) | ((opcode >> 7) & 1u) | (1u << 8) |
                                    (dim << 3);
                const uint32_t w1 = a16 << 30;
                const std::vector<uint32_t> code{w0, w1, 0xBF810000u};
                const auto insts = decodeProgram(code);
                const uint8_t expected = legacy::imageAddrDwords(info.name, static_cast<uint8_t>(dim), a16 != 0);
                c.expect(insts && !insts->empty() && (*insts)[0].id == lookupOpcode(Encoding::mimg, opcode) &&
                             (*insts)[0].mimg_addr_dwords == expected,
                         info, "mimg address dwords");
            }
        }
    }

    void checkRow(Checker& c, const OpcodeInfo& info)
    {
        const std::string_view name = info.name;
        c.expect(name == opcodeName(info.id), info, "name");
        c.expect(lookupOpcode(info.table, info.opcode) == info.id, info, "lookup");
        if (info.table == Encoding::vopc)
        {
            c.expect(lookupOpcode(Encoding::vop3, info.opcode) == info.id, info, "VOP3 alias lookup");
        }
        else if (info.table == Encoding::vop2)
        {
            c.expect(lookupOpcode(Encoding::vop3, static_cast<uint16_t>(0x100 + info.opcode)) == info.id, info,
                     "VOP3 alias lookup");
        }
        else if (info.table == Encoding::vop1)
        {
            c.expect(lookupOpcode(Encoding::vop3, static_cast<uint16_t>(0x180 + info.opcode)) == info.id, info,
                     "VOP3 alias lookup");
        }

        switch (info.table)
        {
        case Encoding::sop2:
        case Encoding::sop1:
        case Encoding::sopc:
        {
            const auto d = legacy::saluDwords(name);
            c.expect(info.dst_dwords == d[0] && info.src_dwords[0] == d[1] && info.src_dwords[1] == d[2], info,
                     "salu dwords");
            break;
        }
        case Encoding::sopk:
            c.expect(info.dst_dwords == ((name == "s_call_b64") ? 2 : 1), info, "sopk dst dwords");
            c.flag(info, op_flag::sopk_src, legacy::sopkReadsSdst(name), "sopk_src");
            break;
        case Encoding::sopp:
            c.flag(info, op_flag::ends_program, legacy::endsProgram(name), "ends_program");
            c.flag(info, op_flag::cond_branch, name.starts_with("s_cbranch_"), "cond_branch");
            break;
        case Encoding::smem:
            c.flag(info, op_flag::load, legacy::contains(name, "_load_"), "load");
            c.flag(info, op_flag::store, legacy::contains(name, "_store_"), "store");
            c.flag(info, op_flag::atomic, legacy::contains(name, "_atomic_"), "atomic");
            c.flag(info, op_flag::smem_probe, name == "s_atc_probe" || name == "s_atc_probe_buffer", "smem_probe");
            c.flag(info, op_flag::smem_no_data, legacy::smemNoData(name), "smem_no_data");
            c.flag(info, op_flag::smem_counter,
                   name == "s_memtime" || name == "s_memrealtime" || name == "s_get_waveid_in_workgroup",
                   "smem_counter");
            c.flag(info, op_flag::smem_buffer, name.starts_with("s_buffer_") || name == "s_atc_probe_buffer",
                   "smem_buffer");
            c.expect(info.data_dwords == legacy::computeDataDwords(name), info, "data dwords");
            break;
        case Encoding::vop2:
        case Encoding::vop1:
        case Encoding::vopc:
        case Encoding::vop3:
        case Encoding::vop3p:
        case Encoding::vintrp:
        {
            const auto [dst_n, src_n] = legacy::valuDwords(name);
            c.expect(info.dst_dwords == dst_n && info.src_dwords == src_n, info, "valu dwords");
            c.flag(info, op_flag::valu_nop, name == "v_nop" || name == "v_pipeflush" || name == "v_clrexcp",
                   "valu_nop");
            c.flag(info, op_flag::carry_in, name.ends_with("_co_ci_u32") || name == "v_cndmask_b32", "carry_in");
            c.flag(info, op_flag::carry_out, name.ends_with("_co_ci_u32"), "carry_out");
            c.flag(info, op_flag::cmpx, name.starts_with("v_cmpx"), "cmpx");
            c.flag(info, op_flag::vop3b, legacy::isVop3b(name), "vop3b");
            c.flag(info, op_flag::two_src, legacy::isVop3TwoSources(name), "two_src");
            c.flag(info, op_flag::pk_two_src,
                   name.starts_with("v_pk_") && name.find("_fma_") == std::string_view::npos &&
                       name.find("_mad_") == std::string_view::npos,
                   "pk_two_src");
            c.flag(info, op_flag::fma_mix, name.starts_with("v_fma_mix"), "fma_mix");
            c.flag(info, op_flag::interp_attr, name.starts_with("v_interp_"), "interp_attr");
            c.flag(info, op_flag::literal_k_src1, name.ends_with("mk_f32") || name.ends_with("mk_f16"), "mk");
            c.flag(info, op_flag::literal_k_src2, name.ends_with("ak_f32") || name.ends_with("ak_f16"), "ak");
            if (info.table == Encoding::vop2)
            {
                // The VOP2 length rule used its own list; both must agree.
                c.flag(info, op_flag::literal_k_src1 | op_flag::literal_k_src2, legacy::isVop2LiteralOp(name),
                       "VOP2 literal K");
            }
            break;
        }
        case Encoding::ds:
            c.expect(info.data_dwords == legacy::computeDataDwords(name), info, "data dwords");
            c.flag(info, op_flag::ds_pair, legacy::isDsPair(name), "ds_pair");
            c.flag(info, op_flag::load, legacy::contains(name, "read"), "load");
            c.flag(info, op_flag::store, legacy::contains(name, "write"), "store");
            c.flag(info, op_flag::ds_returns, legacy::dsReturns(name), "ds_returns");
            c.flag(info, op_flag::ds_no_addr, legacy::dsNoAddr(name), "ds_no_addr");
            c.expect(info.ds_data_count == legacy::dsDataCount(name), info, "ds data count");
            break;
        case Encoding::mubuf:
        case Encoding::mtbuf:
            c.flag(info, op_flag::load, legacy::contains(name, "_load_"), "load");
            c.flag(info, op_flag::store, legacy::contains(name, "_store_"), "store");
            c.flag(info, op_flag::atomic, legacy::contains(name, "_atomic_"), "atomic");
            c.flag(info, op_flag::cache_inv, name.ends_with("_inv"), "cache_inv");
            c.flag(info, op_flag::buffer_format, legacy::contains(name, "_format_"), "buffer_format");
            c.expect(info.data_dwords == legacy::computeDataDwords(name), info, "data dwords");
            break;
        case Encoding::mimg:
            c.flag(info, op_flag::store, name.starts_with("image_store"), "store");
            c.flag(info, op_flag::atomic, name.starts_with("image_atomic"), "atomic");
            c.flag(info, op_flag::image_gather4, name.starts_with("image_gather4"), "image_gather4");
            c.flag(info, op_flag::image_sampler,
                   name.starts_with("image_sample") || name.starts_with("image_gather4") ||
                       name.starts_with("image_get_lod"),
                   "image_sampler");
            checkImageAddress(c, info, info.opcode);
            break;
        case Encoding::flat:
        case Encoding::global:
        case Encoding::scratch:
            c.flag(info, op_flag::load, legacy::contains(name, "_load_"), "load");
            c.flag(info, op_flag::store, legacy::contains(name, "_store_"), "store");
            c.flag(info, op_flag::atomic, legacy::contains(name, "_atomic_"), "atomic");
            c.flag(info, op_flag::cmpswap, legacy::contains(name, "cmpswap"), "cmpswap");
            c.expect(info.data_dwords == legacy::computeDataDwords(name), info, "data dwords");
            break;
        case Encoding::exp:
            c.expect(info.flags == 0, info, "exp flags");
            break;
        }
    }

    // An unknown opcode decodes with the invalid row, which must match what every rule gave an empty name.
    void checkInvalidRow(Checker& c)
    {
        const OpcodeInfo& info = opcodeInfoOf(OpId::invalid);
        const auto s = legacy::saluDwords({});
        const auto [dst_n, src_n] = legacy::valuDwords({});
        c.expect(info.name.empty() && info.flags == 0, info, "invalid row flags");
        c.expect(info.dst_dwords == s[0] && info.src_dwords[0] == s[1] && info.src_dwords[1] == s[2], info,
                 "invalid row salu dwords");
        c.expect(info.dst_dwords == dst_n && info.src_dwords == src_n, info, "invalid row valu dwords");
        c.expect(info.data_dwords == legacy::computeDataDwords({}), info, "invalid row data dwords");
        c.expect(info.ds_data_count == legacy::dsDataCount({}), info, "invalid row ds data count");
        c.expect(lookupOpcode(Encoding::mimg, 0x006) == OpId::invalid, info, "unknown MIMG opcode");
        checkImageAddress(c, info, 0x006);
        c.expect(lookupOpcode(Encoding::vop3, 0x13F) == OpId::invalid, info, "unknown VOP3 opcode");
    }
} // namespace

int main()
{
    Checker c;
    checkInvalidRow(c);
    for (size_t i = 1; i < kOpIdCount; ++i)
    {
        const OpcodeInfo& info = opcodeInfoOf(static_cast<OpId>(i));
        c.expect(static_cast<size_t>(info.id) == i, info, "id");
        checkRow(c, info);
    }
    if (c.failures != 0)
    {
        std::cerr << "gfx10 opcode table: " << c.failures << " mismatches against the legacy name rules.\n";
        return 1;
    }
    std::cout << "[PASS] gfx10_opcode_table (" << (kOpIdCount - 1) << " opcodes)\n";
    return 0;
}
