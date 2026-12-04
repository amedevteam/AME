#include "shader/gfx10_isa.hpp"

#include <dragonbox/dragonbox_to_chars.h>

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <map>
#include <set>
#include <sstream>
#include <utility>

namespace ame::shader::gfx10
{
    namespace
    {
        struct OpcodeRow
        {
            Encoding table;
            uint16_t opcode;
            std::string_view name;
        };

        // Indexed by OpId; row 0 is OpId::invalid.
        constexpr OpcodeRow kOpcodeRows[] = {
            {Encoding::sopp, 0, {}},
#define AME_GFX10_OPCODE(table, opcode, mnemonic) {Encoding::table, opcode, #mnemonic},
#include "shader/gfx10_opcodes.inc"
#undef AME_GFX10_OPCODE
        };
        static_assert(std::size(kOpcodeRows) == kOpIdCount);

        // Mnemonic rules. They only run at compile time to fill kOpcodeInfo; tests/test_gfx10_opcodes.cpp pins the
        // result against the string checks the decoder used to run per instruction.
        constexpr bool contains(std::string_view s, std::string_view sub) noexcept
        {
            return s.find(sub) != std::string_view::npos;
        }

        constexpr bool isAnyOf(std::string_view s, std::initializer_list<std::string_view> list) noexcept
        {
            for (const auto e : list)
            {
                if (s == e)
                {
                    return true;
                }
            }
            return false;
        }

        // Calls fn for each '_'-separated token of s.
        template <typename Fn>
        constexpr void forEachToken(std::string_view s, Fn&& fn)
        {
            size_t pos = 0;
            while (pos < s.size())
            {
                size_t next = s.find('_', pos);
                if (next == std::string_view::npos)
                {
                    next = s.size();
                }
                fn(s.substr(pos, next - pos));
                pos = next + 1;
            }
        }

        constexpr uint8_t typeDwords(std::string_view token) noexcept
        {
            return isAnyOf(token, {"b64", "u64", "i64", "f64"}) ? 2 : 1;
        }

        constexpr std::string_view lastToken(std::string_view name) noexcept
        {
            const auto pos = name.rfind('_');
            return pos == std::string_view::npos ? name : name.substr(pos + 1);
        }

        // {dst, src0, src1} dwords of a SOP1/SOP2/SOPC opcode.
        constexpr std::array<uint8_t, 3> saluDwords(std::string_view name) noexcept
        {
            if (isAnyOf(name, {"s_lshl_b64", "s_lshr_b64", "s_ashr_i64", "s_bfe_u64", "s_bfe_i64",
                                 "s_bitcmp0_b64", "s_bitcmp1_b64"}))
            {
                return {2, 2, 1};
            }
            if (isAnyOf(name, {"s_bfm_b64", "s_bitset0_b64", "s_bitset1_b64", "s_bitreplicate_b64_b32"}))
            {
                return {2, 1, 1};
            }
            if (isAnyOf(name, {"s_bcnt0_i32_b64", "s_bcnt1_i32_b64", "s_ff0_i32_b64", "s_ff1_i32_b64",
                                 "s_flbit_i32_b64", "s_flbit_i32_i64"}))
            {
                return {1, 2, 2};
            }
            const uint8_t n = typeDwords(lastToken(name));
            return {n, n, n};
        }

        // {dst, {src0, src1, src2}} dwords of a VALU opcode.
        constexpr std::pair<uint8_t, std::array<uint8_t, 3>> valuDwords(std::string_view name) noexcept
        {
            if (isAnyOf(name, {"v_lshlrev_b64", "v_lshrrev_b64", "v_ashrrev_i64"}))
            {
                return {2, {1, 2, 2}};
            }
            if (isAnyOf(name, {"v_ldexp_f64", "v_trig_preop_f64", "v_cmp_class_f64", "v_cmpx_class_f64"}))
            {
                return {2, {2, 1, 2}};
            }
            if (isAnyOf(name, {"v_mad_u64_u32", "v_mad_i64_i32"}))
            {
                return {2, {1, 1, 2}};
            }
            if (isAnyOf(name, {"v_qsad_pk_u16_u8", "v_mqsad_pk_u16_u8"}))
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
                // v_cvt_<dst>_<src>: each side sized by its own type token.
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

        // Memory data dwords from the width token (dwordxN, x2, xyzw, b64, ...), doubled for cmpswap and halved
        // for packed D16 formats.
        constexpr uint8_t memoryDataDwords(std::string_view name) noexcept
        {
            uint8_t n = 1;
            forEachToken(name, [&](std::string_view tok) {
                if (isAnyOf(tok, {"dwordx2", "x2", "xy", "b64", "u64", "i64", "f64"})) n = 2;
                else if (isAnyOf(tok, {"dwordx3", "xyz", "b96"})) n = 3;
                else if (isAnyOf(tok, {"dwordx4", "xyzw", "b128"})) n = 4;
                else if (tok == "dwordx8") n = 8;
                else if (tok == "dwordx16") n = 16;
            });
            if (contains(name, "cmpswap"))
            {
                n = static_cast<uint8_t>(n * 2);
            }
            if (contains(name, "format_d16"))
            {
                n = static_cast<uint8_t>((n + 1) / 2);
            }
            return n;
        }

        constexpr bool isDsPair(std::string_view name) noexcept
        {
            bool pair = false;
            forEachToken(name, [&](std::string_view tok) {
                pair = pair || tok.starts_with("read2") || tok.starts_with("write2") || tok.starts_with("wrxchg2");
            });
            return pair;
        }

        constexpr bool isVop3b(std::string_view name) noexcept
        {
            return isAnyOf(name, {"v_add_co_u32", "v_sub_co_u32", "v_subrev_co_u32", "v_add_co_ci_u32",
                                    "v_sub_co_ci_u32", "v_subrev_co_ci_u32", "v_div_scale_f32", "v_div_scale_f64",
                                    "v_mad_u64_u32", "v_mad_i64_i32"});
        }

        constexpr bool isVop3TwoSources(std::string_view name) noexcept
        {
            return isAnyOf(name, {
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
            });
        }

        // Address dwords a MIMG opcode adds to its dim's coordinates (see imageAddrDwords).
        constexpr void deriveImageAddress(std::string_view name, OpcodeInfo& info) noexcept
        {
            if (name == "image_bvh_intersect_ray")
            {
                info.mimg_addr_fixed = 11;
                info.mimg_addr_fixed_a16 = 8;
                return;
            }
            if (name == "image_bvh64_intersect_ray")
            {
                info.mimg_addr_fixed = 12;
                info.mimg_addr_fixed_a16 = 9;
                return;
            }
            if (name == "image_get_resinfo")
            {
                info.mimg_addr_fixed = 1;
                info.mimg_addr_fixed_a16 = 1;
                return;
            }

            std::string_view rest{};
            if (name.starts_with("image_sample")) rest = name.substr(12);
            else if (name.starts_with("image_gather4")) rest = name.substr(13);

            if (!rest.empty())
            {
                forEachToken(rest, [&](std::string_view tok) {
                    if (tok == "o" || tok == "b" || tok == "c") ++info.mimg_addr_whole;
                    else if (tok == "d" || tok == "cd") info.flags |= op_flag::image_derivs;
                    else if (tok == "l" || tok == "cl") ++info.mimg_addr_packed;
                });
            }
            else if (contains(name, "_mip"))
            {
                ++info.mimg_addr_packed;
            }
        }

        constexpr OpcodeInfo deriveOpcodeInfo(OpId id, const OpcodeRow& row) noexcept
        {
            const std::string_view name = row.name;
            OpcodeInfo info{};
            info.id = id;
            info.table = row.table;
            info.opcode = row.opcode;
            info.name = name;
            auto set = [&info](uint64_t flag, bool on) {
                if (on) info.flags |= flag;
            };
            auto set_memory_access = [&] {
                set(op_flag::load, contains(name, "_load_"));
                set(op_flag::store, contains(name, "_store_"));
                set(op_flag::atomic, contains(name, "_atomic_"));
                info.data_dwords = memoryDataDwords(name);
            };

            switch (row.table)
            {
            case Encoding::sop2:
            case Encoding::sop1:
            case Encoding::sopc:
            {
                const auto d = saluDwords(name);
                info.dst_dwords = d[0];
                info.src_dwords = {d[1], d[2], 1};
                break;
            }
            case Encoding::sopk:
                info.dst_dwords = (name == "s_call_b64") ? 2 : 1;
                set(op_flag::sopk_src,
                    name.starts_with("s_cmpk_") || name.starts_with("s_waitcnt_") || name == "s_setreg_b32");
                break;
            case Encoding::sopp:
                set(op_flag::ends_program,
                    isAnyOf(name, {"s_endpgm", "s_endpgm_saved", "s_endpgm_ordered_ps_done", "s_code_end"}));
                set(op_flag::cond_branch, name.starts_with("s_cbranch_"));
                break;
            case Encoding::smem:
                set_memory_access();
                set(op_flag::smem_probe, name == "s_atc_probe" || name == "s_atc_probe_buffer");
                set(op_flag::smem_no_data, isAnyOf(name, {"s_gl1_inv", "s_dcache_inv", "s_dcache_wb"}) ||
                                               name.starts_with("s_dcache_discard"));
                set(op_flag::smem_counter,
                    isAnyOf(name, {"s_memtime", "s_memrealtime", "s_get_waveid_in_workgroup"}));
                set(op_flag::smem_buffer, name.starts_with("s_buffer_") || name == "s_atc_probe_buffer");
                break;
            case Encoding::vop2:
            case Encoding::vop1:
            case Encoding::vopc:
            case Encoding::vop3:
            case Encoding::vop3p:
            case Encoding::vintrp:
            {
                const auto [dst_n, src_n] = valuDwords(name);
                info.dst_dwords = dst_n;
                info.src_dwords = src_n;
                set(op_flag::valu_nop, isAnyOf(name, {"v_nop", "v_pipeflush", "v_clrexcp"}));
                set(op_flag::carry_in, name.ends_with("_co_ci_u32") || name == "v_cndmask_b32");
                set(op_flag::carry_out, name.ends_with("_co_ci_u32"));
                set(op_flag::cmpx, name.starts_with("v_cmpx"));
                set(op_flag::vop3b, isVop3b(name));
                set(op_flag::two_src, isVop3TwoSources(name));
                set(op_flag::pk_two_src,
                    name.starts_with("v_pk_") && !contains(name, "_fma_") && !contains(name, "_mad_"));
                set(op_flag::fma_mix, name.starts_with("v_fma_mix"));
                set(op_flag::interp_attr, name.starts_with("v_interp_"));
                set(op_flag::literal_k_src1, name.ends_with("mk_f32") || name.ends_with("mk_f16"));
                set(op_flag::literal_k_src2, name.ends_with("ak_f32") || name.ends_with("ak_f16"));
                break;
            }
            case Encoding::ds:
            {
                const bool pair = isDsPair(name);
                info.data_dwords = memoryDataDwords(name);
                set(op_flag::ds_pair, pair);
                set(op_flag::load, contains(name, "read"));
                set(op_flag::store, contains(name, "write"));
                set(op_flag::ds_returns, contains(name, "read") || contains(name, "_rtn") ||
                                             isAnyOf(name, {"ds_swizzle_b32", "ds_permute_b32", "ds_bpermute_b32",
                                                              "ds_append", "ds_consume", "ds_ordered_count"}));
                set(op_flag::ds_no_addr, name.starts_with("ds_gws") || contains(name, "addtid") ||
                                             isAnyOf(name, {"ds_nop", "ds_append", "ds_consume"}));
                if (contains(name, "read") || contains(name, "src2") ||
                    isAnyOf(name, {"ds_swizzle_b32", "ds_nop", "ds_append", "ds_consume", "ds_ordered_count",
                                     "ds_gws_sema_v", "ds_gws_sema_p", "ds_gws_sema_release_all"}))
                {
                    info.ds_data_count = 0;
                }
                else if (pair || contains(name, "cmpst") || contains(name, "mskor"))
                {
                    info.ds_data_count = 2;
                }
                break;
            }
            case Encoding::mubuf:
            case Encoding::mtbuf:
                set_memory_access();
                set(op_flag::cache_inv, name.ends_with("_inv"));
                set(op_flag::buffer_format, contains(name, "_format_"));
                break;
            case Encoding::mimg:
                set(op_flag::store, name.starts_with("image_store"));
                set(op_flag::atomic, name.starts_with("image_atomic"));
                set(op_flag::cmpswap, contains(name, "cmpswap"));
                set(op_flag::image_gather4, name.starts_with("image_gather4"));
                set(op_flag::image_sampler, name.starts_with("image_sample") || name.starts_with("image_gather4") ||
                                                name.starts_with("image_get_lod"));
                deriveImageAddress(name, info);
                break;
            case Encoding::flat:
            case Encoding::global:
            case Encoding::scratch:
                set_memory_access();
                set(op_flag::cmpswap, contains(name, "cmpswap"));
                break;
            case Encoding::exp:
                break;
            }
            return info;
        }

        // One constant evaluation per row: deriving the whole table in one would exceed Clang's constexpr step limit.
        template <size_t I>
        constexpr OpcodeInfo kDerivedOpcodeInfo = deriveOpcodeInfo(static_cast<OpId>(I), kOpcodeRows[I]);

        template <size_t... Is>
        constexpr std::array<OpcodeInfo, kOpIdCount> buildOpcodeInfo(std::index_sequence<Is...>) noexcept
        {
            return {kDerivedOpcodeInfo<Is>...};
        }

        constexpr size_t kOpcodeSlots = 0x400; // VOP3 has the widest opcode field (10 bits)
        constexpr size_t kEncodingCount = static_cast<size_t>(Encoding::scratch) + 1;
        using OpcodeLookup = std::array<std::array<OpId, kOpcodeSlots>, kEncodingCount>;

        // VOP3 opcodes 0x000-0x0FF, 0x100-0x13F and 0x180-0x1FF are the VOP3 forms of VOPC, VOP2 and VOP1.
        constexpr OpcodeLookup buildOpcodeLookup() noexcept
        {
            OpcodeLookup lookup{};
            auto& vop3 = lookup[static_cast<size_t>(Encoding::vop3)];
            for (size_t i = 1; i < kOpIdCount; ++i)
            {
                const OpcodeRow& row = kOpcodeRows[i];
                const auto id = static_cast<OpId>(i);
                lookup[static_cast<size_t>(row.table)][row.opcode] = id;
                if (row.table == Encoding::vopc) vop3[row.opcode] = id;
                else if (row.table == Encoding::vop2) vop3[0x100u + row.opcode] = id;
                else if (row.table == Encoding::vop1) vop3[0x180u + row.opcode] = id;
            }
            return lookup;
        }

        // The direct-index lookup needs every row to fit its slot range and VOP3-only rows to stay clear of the
        // ranges shared with VOPC/VOP2/VOP1.
        constexpr bool opcodeRowsFit() noexcept
        {
            for (size_t i = 1; i < kOpIdCount; ++i)
            {
                const OpcodeRow& row = kOpcodeRows[i];
                const bool shared_vop3 = row.opcode < 0x140u || (row.opcode >= 0x180u && row.opcode < 0x200u);
                if (row.opcode >= kOpcodeSlots || (row.table == Encoding::vop3 && shared_vop3) ||
                    (row.table == Encoding::vop2 && row.opcode >= 0x40u) ||
                    (row.table == Encoding::vop1 && row.opcode >= 0x80u))
                {
                    return false;
                }
            }
            return true;
        }
        static_assert(opcodeRowsFit());

        constexpr OpcodeLookup kOpcodeLookup = buildOpcodeLookup();

        constexpr uint8_t kVccLo = 106;
        constexpr uint8_t kNull = 125;
        constexpr uint8_t kExecLo = 126;


        const char* encodingName(Encoding enc) noexcept
        {
            switch (enc)
            {
            case Encoding::sop2: return "SOP2";
            case Encoding::sopk: return "SOPK";
            case Encoding::sop1: return "SOP1";
            case Encoding::sopc: return "SOPC";
            case Encoding::sopp: return "SOPP";
            case Encoding::smem: return "SMEM";
            case Encoding::vop2: return "VOP2";
            case Encoding::vop1: return "VOP1";
            case Encoding::vopc: return "VOPC";
            case Encoding::vop3: return "VOP3";
            case Encoding::vop3p: return "VOP3P";
            case Encoding::vintrp: return "VINTRP";
            case Encoding::ds: return "DS";
            case Encoding::mubuf: return "MUBUF";
            case Encoding::mtbuf: return "MTBUF";
            case Encoding::mimg: return "MIMG";
            case Encoding::exp: return "EXP";
            case Encoding::flat: return "FLAT";
            case Encoding::global: return "GLOBAL";
            case Encoding::scratch: return "SCRATCH";
            }
            return "?";
        }

        constexpr bool bit(uint32_t word, uint32_t n) noexcept
        {
            return ((word >> n) & 1u) != 0;
        }

        uint8_t imageAddrDwords(const OpcodeInfo& info, uint8_t dim, bool a16) noexcept
        {
            if (info.mimg_addr_fixed != 0)
            {
                return a16 ? info.mimg_addr_fixed_a16 : info.mimg_addr_fixed;
            }

            static constexpr std::array<std::pair<uint8_t, uint8_t>, 8> kDims = {{
                {1, 1}, {2, 2}, {3, 3}, {3, 2}, {2, 1}, {3, 2}, {3, 2}, {4, 2},
            }};
            const auto [coords, grads] = kDims[dim & 7u];
            const uint8_t whole = info.mimg_addr_whole;
            const uint8_t derivs = info.has(op_flag::image_derivs) ? grads : 0;
            const uint8_t packed = static_cast<uint8_t>(coords + info.mimg_addr_packed);

            if (a16)
            {
                return static_cast<uint8_t>(whole + 2 * ((derivs + 1) / 2) + ((packed + 1) / 2));
            }
            return static_cast<uint8_t>(whole + 2 * derivs + packed);
        }

        bool isSaddrOff(uint8_t saddr) noexcept
        {
            return saddr == kNull || saddr == 0x7Fu;
        }

        std::string formatHex(uint32_t v, int width = 0)
        {
            char buf[32];
            if (width > 0)
            {
                std::snprintf(buf, sizeof(buf), "0x%0*x", width, v);
            }
            else
            {
                std::snprintf(buf, sizeof(buf), "0x%x", v);
            }
            return buf;
        }

        std::string formatLabel(size_t target)
        {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "label_%04zX", target);
            return buf;
        }

        std::string formatFltBits(uint32_t bits)
        {
            if (bits == 0x3E22F983u)
            {
                return "0.15915494";
            }
            float val = 0.0f;
            std::memcpy(&val, &bits, sizeof(val));
            char buf[64]{};
            char* end = jkj::dragonbox::to_chars(val, buf);
            return std::string(buf, static_cast<size_t>(end - buf));
        }

        std::string formatOperand(const Operand& op)
        {
            std::string s;
            switch (op.type)
            {
            case Operand::Kind::sgpr:
                if (op.reg <= 105)
                {
                    if (op.dwords <= 1)
                    {
                        s = "s" + std::to_string(op.reg);
                    }
                    else
                    {
                        s = "s[" + std::to_string(op.reg) + ":" +
                            std::to_string(static_cast<uint32_t>(op.reg) + op.dwords - 1) + "]";
                    }
                }
                else if (op.reg >= 108 && op.reg <= 123)
                {
                    const uint32_t base = op.reg - 108u;
                    if (op.dwords <= 1)
                    {
                        s = "ttmp" + std::to_string(base);
                    }
                    else
                    {
                        s = "ttmp[" + std::to_string(base) + ":" +
                            std::to_string(base + op.dwords - 1) + "]";
                    }
                }
                else
                {
                    s = "s" + std::to_string(op.reg);
                }
                break;
            case Operand::Kind::vcc_lo:
                s = (op.dwords == 2) ? "vcc" : "vcc_lo";
                break;
            case Operand::Kind::vcc_hi:
                s = "vcc_hi";
                break;
            case Operand::Kind::m0:
                s = "m0";
                break;
            case Operand::Kind::null_reg:
                s = "null";
                break;
            case Operand::Kind::exec_lo:
                s = (op.dwords == 2) ? "exec" : "exec_lo";
                break;
            case Operand::Kind::exec_hi:
                s = "exec_hi";
                break;
            case Operand::Kind::inline_int:
                s = std::to_string(static_cast<int32_t>(op.imm_u32));
                break;
            case Operand::Kind::inline_flt:
                s = formatFltBits(op.imm_u32);
                break;
            case Operand::Kind::scc:
                s = "src_scc";
                break;
            case Operand::Kind::vccz:
                s = "src_vccz";
                break;
            case Operand::Kind::execz:
                s = "src_execz";
                break;
            case Operand::Kind::literal:
                s = formatHex(op.imm_u32, 8);
                break;
            case Operand::Kind::vgpr:
                if (op.dwords <= 1)
                {
                    s = "v" + std::to_string(op.reg);
                }
                else
                {
                    s = "v[" + std::to_string(op.reg) + ":" +
                        std::to_string(static_cast<uint32_t>(op.reg) + op.dwords - 1) + "]";
                }
                break;
            case Operand::Kind::none:
                switch (op.reg)
                {
                case 235: s = "src_shared_base"; break;
                case 236: s = "src_shared_limit"; break;
                case 237: s = "src_private_base"; break;
                case 238: s = "src_private_limit"; break;
                case 239: s = "src_pops_exiting_wave_id"; break;
                case 254: s = "src_lds_direct"; break;
                default: s = "?"; break;
                }
                break;
            }
            if (op.abs)
            {
                s = "abs(" + s + ")";
            }
            if (op.neg)
            {
                s = "-" + s;
            }
            return s;
        }

        std::string formatHwreg(uint16_t imm)
        {
            const uint32_t id = imm & 0x3Fu;
            const uint32_t offset = (imm >> 6) & 0x1Fu;
            const uint32_t size = ((imm >> 11) & 0x1Fu) + 1u;
            std::string name;
            switch (id)
            {
            case 1: name = "HW_REG_MODE"; break;
            case 20: name = "HW_REG_SHADER_FLAT_SCRATCH_LO"; break;
            case 21: name = "HW_REG_SHADER_FLAT_SCRATCH_HI"; break;
            case 25: name = "HW_REG_POPS_PACKER"; break;
            default: name = std::to_string(id); break;
            }
            if (offset == 0 && size == 32)
            {
                return "hwreg(" + name + ")";
            }
            return "hwreg(" + name + ", " + std::to_string(offset) + ", " + std::to_string(size) + ")";
        }

        std::string formatWaitcnt(uint16_t imm)
        {
            const uint32_t vm = (imm & 0xFu) | ((imm >> 14) << 4);
            const uint32_t exp = (imm >> 4) & 0x7u;
            const uint32_t lgkm = (imm >> 8) & 0x3Fu;
            std::vector<std::string> parts;
            if (vm != 0x3Fu) parts.push_back("vmcnt(" + std::to_string(vm) + ")");
            if (exp != 7u) parts.push_back("expcnt(" + std::to_string(exp) + ")");
            if (lgkm != 0x3Fu) parts.push_back("lgkmcnt(" + std::to_string(lgkm) + ")");
            if (parts.empty() || parts.size() == 3)
            {
                return formatHex(imm, 4);
            }
            std::string out;
            for (size_t i = 0; i < parts.size(); ++i)
            {
                if (i) out += " & ";
                out += parts[i];
            }
            return out;
        }

        std::string formatSendmsg(uint16_t imm)
        {
            const uint32_t msg = imm & 0xFu;
            const uint32_t op = (imm >> 4) & 7u;
            const uint32_t stream = (imm >> 8) & 3u;
            std::string msg_name;
            switch (msg)
            {
            case 2: msg_name = "MSG_GS"; break;
            case 3: msg_name = "MSG_GS_DONE"; break;
            case 7: msg_name = "MSG_ORDERED_PS_DONE"; break;
            case 9: msg_name = "MSG_GS_ALLOC_REQ"; break;
            default: msg_name = std::to_string(msg); break;
            }
            static constexpr const char* kOps[4] = {
                "GS_OP_NOP", "GS_OP_CUT", "GS_OP_EMIT", "GS_OP_EMIT_CUT",
            };
            const std::string op_name = (op < 4) ? std::string(kOps[op]) : std::to_string(op);
            if (msg == 3 && op == 0)
            {
                return "sendmsg(" + msg_name + ", " + op_name + ")";
            }
            return "sendmsg(" + msg_name + ", " + op_name + ", " + std::to_string(stream) + ")";
        }

        void appendCacheFlags(std::string& out, bool glc, bool slc, bool dlc, bool dlc_first)
        {
            auto add = [&](const char* f) {
                if (!out.empty()) out += ' ';
                out += f;
            };
            if (dlc_first && dlc) add("dlc");
            if (glc) add("glc");
            if (slc) add("slc");
            if (!dlc_first && dlc) add("dlc");
        }

        std::string joinComma(const std::vector<std::string>& parts)
        {
            std::string r;
            for (size_t i = 0; i < parts.size(); ++i)
            {
                if (i) r += ", ";
                r += parts[i];
            }
            return r;
        }

        std::string formatAttr(uint8_t idx, uint8_t chan)
        {
            static constexpr char kChans[4] = {'x', 'y', 'z', 'w'};
            return "attr" + std::to_string(idx) + "." + kChans[chan & 3u];
        }

        void decodeSop2(Instruction& inst, uint32_t w0, uint32_t w1)
        {
            const OpcodeInfo& info = inst.info();
            const uint8_t len = inst.word_count;
            const uint8_t ssrc0 = static_cast<uint8_t>(w0 & 0xFFu);
            const uint8_t ssrc1 = static_cast<uint8_t>((w0 >> 8) & 0xFFu);
            const uint8_t sdst_code = static_cast<uint8_t>((w0 >> 16) & 0x7Fu);
            if (len == 2)
            {
                inst.has_literal = true;
                inst.literal = w1;
            }
            const auto lit_opt = inst.has_literal ? std::optional<uint32_t>(w1) : std::nullopt;
            inst.dst = Operand::decodeSdst(sdst_code, info.dst_dwords);
            inst.sdst = inst.dst;
            inst.src[0] = Operand::decodeSrc(ssrc0, lit_opt, info.src_dwords[0]);
            inst.src[1] = Operand::decodeSrc(ssrc1, lit_opt, info.src_dwords[1]);
            inst.src_count = 2;
        }

        void decodeSopk(Instruction& inst, uint32_t w0, uint32_t w1)
        {
            const OpcodeInfo& info = inst.info();
            const uint8_t sdst_code = static_cast<uint8_t>((w0 >> 16) & 0x7Fu);
            inst.simm = static_cast<int32_t>(static_cast<int16_t>(w0 & 0xFFFFu));
            if (inst.id == OpId::s_setreg_imm32_b32)
            {
                inst.has_literal = true;
                inst.literal = w1;
                inst.src[0] = Operand::decodeSrc(255, w1, 1);
                inst.src_count = 1;
            }
            else if (inst.id == OpId::s_version)
            {
                // No register operands.
            }
            else if (info.has(op_flag::sopk_src))
            {
                inst.src[0] = Operand::decodeSdst(sdst_code, 1);
                inst.src_count = 1;
            }
            else
            {
                inst.dst = Operand::decodeSdst(sdst_code, info.dst_dwords);
                inst.sdst = inst.dst;
            }
        }

        void decodeSop1(Instruction& inst, uint32_t w0, uint32_t w1)
        {
            const OpcodeInfo& info = inst.info();
            const uint8_t len = inst.word_count;
            const uint8_t dst_dw = info.dst_dwords;
            const uint8_t s0_dw = info.src_dwords[0];
            const uint8_t ssrc0 = static_cast<uint8_t>(w0 & 0xFFu);
            const uint8_t sdst_code = static_cast<uint8_t>((w0 >> 16) & 0x7Fu);
            if (len == 2)
            {
                inst.has_literal = true;
                inst.literal = w1;
            }
            const auto lit_opt = inst.has_literal ? std::optional<uint32_t>(w1) : std::nullopt;
            if (inst.id == OpId::s_getpc_b64)
            {
                inst.dst = Operand::decodeSdst(sdst_code, dst_dw);
                inst.sdst = inst.dst;
            }
            else if (inst.id == OpId::s_setpc_b64 || inst.id == OpId::s_rfe_b64)
            {
                inst.src[0] = Operand::decodeSrc(ssrc0, lit_opt, s0_dw);
                inst.src_count = 1;
            }
            else
            {
                inst.dst = Operand::decodeSdst(sdst_code, dst_dw);
                inst.sdst = inst.dst;
                inst.src[0] = Operand::decodeSrc(ssrc0, lit_opt, s0_dw);
                inst.src_count = 1;
            }
        }

        void decodeSopc(Instruction& inst, uint32_t w0, uint32_t w1)
        {
            const OpcodeInfo& info = inst.info();
            const uint8_t len = inst.word_count;
            const uint8_t ssrc0 = static_cast<uint8_t>(w0 & 0xFFu);
            const uint8_t ssrc1 = static_cast<uint8_t>((w0 >> 8) & 0xFFu);
            if (len == 2)
            {
                inst.has_literal = true;
                inst.literal = w1;
            }
            const auto lit_opt = inst.has_literal ? std::optional<uint32_t>(w1) : std::nullopt;
            inst.src[0] = Operand::decodeSrc(ssrc0, lit_opt, info.src_dwords[0]);
            inst.src[1] = Operand::decodeSrc(ssrc1, lit_opt, info.src_dwords[1]);
            inst.src_count = 2;
        }

        void decodeSopp(Instruction& inst, uint32_t w0)
        {
            inst.simm = static_cast<int32_t>(static_cast<int16_t>(w0 & 0xFFFFu));
        }

        void decodeSmem(Instruction& inst, uint32_t w0, uint32_t w1)
        {
            const OpcodeInfo& info = inst.info();
            const uint8_t sbase_reg = static_cast<uint8_t>((w0 & 0x3Fu) << 1);
            const uint8_t sdata_code = static_cast<uint8_t>((w0 >> 6) & 0x7Fu);
            const uint8_t soffset_code = static_cast<uint8_t>((w1 >> 25) & 0x7Fu);
            int32_t off21 = static_cast<int32_t>(w1 & 0x1FFFFFu);
            if ((off21 & 0x100000) != 0)
            {
                off21 |= ~0x1FFFFF;
            }
            inst.simm = off21;
            inst.saddr = sbase_reg;
            inst.sbase = sbase_reg;
            inst.sdata = sdata_code;
            inst.soffset = soffset_code;
            inst.glc = bit(w0, 16);
            inst.is_load = info.has(op_flag::load);
            inst.is_store = info.has(op_flag::store);
            inst.is_atomic = info.has(op_flag::atomic);

            const bool probe = info.has(op_flag::smem_probe);
            const bool no_data = info.has(op_flag::smem_no_data);
            const bool counter = info.has(op_flag::smem_counter);

            if (probe)
            {
                inst.data_dwords = 1;
                inst.dst = Operand::decodeSrc(255, sdata_code, 1);
            }
            else if (no_data)
            {
                inst.data_dwords = 0;
            }
            else if (inst.id == OpId::s_memtime || inst.id == OpId::s_memrealtime)
            {
                inst.data_dwords = 2;
                inst.dst = Operand::decodeSdst(sdata_code, 2);
                inst.sdst = inst.dst;
            }
            else
            {
                inst.data_dwords = info.data_dwords;
                inst.dst = Operand::decodeSdst(sdata_code, inst.data_dwords);
                inst.sdst = inst.dst;
            }

            if (!counter && !no_data)
            {
                const uint8_t base_dw = info.has(op_flag::smem_buffer) ? 4 : 2;
                inst.src[0] = Operand::decodeSdst(sbase_reg, base_dw);
                inst.src[1] = Operand::decodeSdst(soffset_code, 1);
                inst.src_count = 2;
            }
        }

        void decodeVop(Instruction& inst, uint32_t w0, uint32_t w1)
        {
            const OpcodeInfo& info = inst.info();
            const Encoding enc = inst.enc;
            const uint8_t len = inst.word_count;
            if (info.has(op_flag::valu_nop))
            {
                return;
            }
            const uint8_t dst_n = info.dst_dwords;
            const auto& src_n = info.src_dwords;
            const bool compare = (enc == Encoding::vopc);
            const bool carry_in = info.has(op_flag::carry_in);

            uint16_t src0_code = static_cast<uint16_t>(w0 & 0x1FFu);
            const uint16_t vsrc1_code = static_cast<uint16_t>(256u + ((w0 >> 9) & 0xFFu));
            uint16_t src1_code = vsrc1_code;
            uint8_t abs_mask = 0;
            uint8_t neg_mask = 0;
            bool has_sdwa_cmp_dst = false;
            Operand sdwa_cmp_dst{};

            if (src0_code == 0xF9u)
            {
                // SDWA
                inst.has_sdwa = true;
                inst.sdwa_src0_sel = static_cast<uint8_t>((w1 >> 16) & 7u);
                inst.sdwa_src1_sel = static_cast<uint8_t>((w1 >> 24) & 7u);
                inst.sdwa_src0_sext = bit(w1, 19);
                inst.sdwa_src1_sext = bit(w1, 27);
                inst.sdwa_src0_neg = bit(w1, 20);
                inst.sdwa_src0_abs = bit(w1, 21);
                inst.sdwa_src1_neg = bit(w1, 28);
                inst.sdwa_src1_abs = bit(w1, 29);

                src0_code = static_cast<uint16_t>((w1 & 0xFFu) | (bit(w1, 23) ? 0u : 256u));
                if (bit(w1, 31))
                {
                    src1_code = static_cast<uint16_t>(vsrc1_code - 256u);
                }
                neg_mask = static_cast<uint8_t>((inst.sdwa_src0_neg ? 1u : 0u) | (inst.sdwa_src1_neg ? 2u : 0u));
                abs_mask = static_cast<uint8_t>((inst.sdwa_src0_abs ? 1u : 0u) | (inst.sdwa_src1_abs ? 2u : 0u));
                if (compare)
                {
                    inst.sdwa_dst_sel = 6u;
                    inst.sdwa_dst_unused = 0u;
                    inst.sdwa_clamp = false;
                    inst.sdwa_omod = 0u;
                    if (bit(w1, 15))
                    {
                        has_sdwa_cmp_dst = true;
                        sdwa_cmp_dst = Operand::decodeSdst(static_cast<uint8_t>((w1 >> 8) & 0x7Fu), 1);
                    }
                }
                else
                {
                    inst.sdwa_dst_sel = static_cast<uint8_t>((w1 >> 8) & 7u);
                    inst.sdwa_dst_unused = static_cast<uint8_t>((w1 >> 11) & 3u);
                    inst.sdwa_clamp = bit(w1, 13);
                    inst.sdwa_omod = static_cast<uint8_t>((w1 >> 14) & 3u);
                    inst.clamp = inst.sdwa_clamp;
                    inst.omod = inst.sdwa_omod;
                }
            }
            else if (src0_code == 0xFAu)
            {
                // DPP16
                inst.has_dpp16 = true;
                inst.dpp_ctrl = static_cast<uint16_t>((w1 >> 8) & 0x1FFu);
                inst.dpp_fi = bit(w1, 18);
                inst.dpp_bound_ctrl = bit(w1, 19);
                inst.dpp_bank_mask = static_cast<uint8_t>((w1 >> 24) & 0xFu);
                inst.dpp_row_mask = static_cast<uint8_t>((w1 >> 28) & 0xFu);
                src0_code = static_cast<uint16_t>(256u + (w1 & 0xFFu));
                neg_mask = static_cast<uint8_t>(((w1 >> 20) & 1u) | ((w1 >> 21) & 2u));
                abs_mask = static_cast<uint8_t>(((w1 >> 21) & 1u) | ((w1 >> 22) & 2u));
            }
            else if (src0_code == 0xE9u || src0_code == 0xEAu)
            {
                // DPP8
                inst.has_dpp8 = true;
                inst.dpp_fi = (src0_code == 0xEAu);
                inst.dpp8_sel = w1 >> 8;
                src0_code = static_cast<uint16_t>(256u + (w1 & 0xFFu));
            }
            else if (len == 2)
            {
                inst.has_literal = true;
                inst.literal = w1;
            }

            const auto lit_opt = inst.has_literal ? std::optional<uint32_t>(w1) : std::nullopt;
            Operand op0 = Operand::decodeSrc(src0_code, lit_opt, src_n[0]);
            Operand op1 = Operand::decodeSrc(src1_code, lit_opt, src_n[1]);
            op0.abs = (abs_mask & 1u) != 0;
            op0.neg = (neg_mask & 1u) != 0;
            op1.abs = (abs_mask & 2u) != 0;
            op1.neg = (neg_mask & 2u) != 0;

            if (enc == Encoding::vopc)
            {
                if (has_sdwa_cmp_dst)
                {
                    inst.sdst = sdwa_cmp_dst;
                }
                else
                {
                    const uint8_t mask = info.has(op_flag::cmpx) ? kExecLo : kVccLo;
                    inst.sdst = Operand::decodeSdst(mask, 1);
                }
                inst.dst = inst.sdst;
                inst.src[0] = op0;
                inst.src[1] = op1;
                inst.src_count = 2;
            }
            else if (enc == Encoding::vop1)
            {
                const uint8_t vdst = static_cast<uint8_t>((w0 >> 17) & 0xFFu);
                if (inst.id == OpId::v_readfirstlane_b32)
                {
                    inst.dst = Operand::decodeSdst(static_cast<uint8_t>(vdst & 0x7Fu), 1);
                    inst.sdst = inst.dst;
                }
                else
                {
                    inst.dst = Operand::makeVgpr(vdst, dst_n);
                }
                inst.src[0] = op0;
                inst.src_count = 1;
            }
            else
            {
                // VOP2
                const uint8_t vdst = static_cast<uint8_t>((w0 >> 17) & 0xFFu);
                inst.dst = Operand::makeVgpr(vdst, dst_n);
                if (info.has(op_flag::literal_k_src1))
                {
                    inst.src[0] = op0;
                    inst.src[1] = Operand::decodeSrc(255, w1, 1);
                    inst.src[2] = op1;
                    inst.src_count = 3;
                }
                else if (info.has(op_flag::literal_k_src2))
                {
                    inst.src[0] = op0;
                    inst.src[1] = op1;
                    inst.src[2] = Operand::decodeSrc(255, w1, 1);
                    inst.src_count = 3;
                }
                else
                {
                    inst.src[0] = op0;
                    inst.src[1] = op1;
                    inst.src_count = 2;
                    if (carry_in)
                    {
                        inst.src[2] = Operand::decodeSdst(kVccLo, 1);
                        inst.src_count = 3;
                    }
                    if (info.has(op_flag::carry_out))
                    {
                        inst.sdst = Operand::decodeSdst(kVccLo, 1);
                    }
                }
            }
        }

        void decodeVop3(Instruction& inst, uint32_t w0, uint32_t w1, uint32_t w2)
        {
            const OpcodeInfo& info = inst.info();
            const Encoding enc = inst.enc;
            const uint8_t len = inst.word_count;
            if (info.has(op_flag::valu_nop))
            {
                return;
            }
            const uint8_t dst_n = info.dst_dwords;
            const auto& src_n = info.src_dwords;
            const bool compare = (enc == Encoding::vop3 && inst.opcode < 0x100);
            const bool vop3b = (enc == Encoding::vop3) && info.has(op_flag::vop3b);
            const bool carry_in = info.has(op_flag::carry_in);

            if (len == 3)
            {
                inst.has_literal = true;
                inst.literal = w2;
            }
            const auto lit_opt = inst.has_literal ? std::optional<uint32_t>(w2) : std::nullopt;

            uint8_t count = 3;
            if (enc == Encoding::vop3p)
            {
                count = info.has(op_flag::pk_two_src) ? 2 : 3;
            }
            else if (inst.opcode < 0x100)
            {
                count = 2;
            }
            else if (inst.opcode < 0x140)
            {
                count = static_cast<uint8_t>(2 + (carry_in ? 1 : 0));
            }
            else if (inst.opcode >= 0x180 && inst.opcode < 0x200)
            {
                count = 1;
            }
            else if (info.has(op_flag::two_src))
            {
                count = 2;
            }

            inst.clamp = bit(w0, 15);
            const uint8_t neg_mask = static_cast<uint8_t>((w1 >> 29) & 7u);
            uint8_t abs_mask = 0;

            if (enc == Encoding::vop3p)
            {
                inst.vop3p_neg_hi = static_cast<uint8_t>((w0 >> 8) & 7u);
                inst.vop3p_opsel = static_cast<uint8_t>((w0 >> 11) & 7u);
                inst.vop3p_opsel_hi = static_cast<uint8_t>(((w1 >> 27) & 3u) | ((w0 >> 12) & 4u));
                inst.vop3p_neg_lo = neg_mask;
                if (info.has(op_flag::fma_mix))
                {
                    abs_mask = static_cast<uint8_t>((w0 >> 8) & 7u);
                }
            }
            else
            {
                inst.omod = static_cast<uint8_t>((w1 >> 27) & 3u);
                if (vop3b)
                {
                    inst.sdst = Operand::decodeSdst(static_cast<uint8_t>((w0 >> 8) & 0x7Fu), 1);
                }
                else
                {
                    abs_mask = static_cast<uint8_t>((w0 >> 8) & 7u);
                    inst.vop3_opsel = static_cast<uint8_t>((w0 >> 11) & 0xFu);
                }
            }

            inst.src_count = count;
            for (uint8_t i = 0; i < count; ++i)
            {
                const uint16_t code_i = static_cast<uint16_t>((w1 >> (9u * i)) & 0x1FFu);
                if (i == 0 && info.has(op_flag::interp_attr))
                {
                    inst.simm = static_cast<int32_t>(code_i);
                    Operand attr_op{};
                    attr_op.type = Operand::Kind::inline_int;
                    attr_op.imm_u32 = code_i;
                    attr_op.dwords = 1;
                    inst.src[i] = attr_op;
                }
                else
                {
                    const uint8_t dw = (i == 2 && carry_in) ? 1 : src_n[i];
                    Operand op = Operand::decodeSrc(code_i, lit_opt, dw);
                    op.abs = ((abs_mask >> i) & 1u) != 0;
                    op.neg = ((neg_mask >> i) & 1u) != 0;
                    inst.src[i] = op;
                }
            }

            const uint8_t vdst = static_cast<uint8_t>(w0 & 0xFFu);
            if (compare)
            {
                const uint8_t cmp_code = info.has(op_flag::cmpx) ? kExecLo : static_cast<uint8_t>(vdst & 0x7Fu);
                inst.dst = Operand::decodeSdst(cmp_code, 1);
                inst.sdst = inst.dst;
            }
            else if (inst.id == OpId::v_readlane_b32 || inst.id == OpId::v_readfirstlane_b32)
            {
                inst.dst = Operand::decodeSdst(static_cast<uint8_t>(vdst & 0x7Fu), 1);
                inst.sdst = inst.dst;
            }
            else
            {
                inst.dst = Operand::makeVgpr(vdst, dst_n);
            }
        }

        void decodeVintrp(Instruction& inst, uint32_t w0)
        {
            const uint8_t vsrc = static_cast<uint8_t>(w0 & 0xFFu);
            const uint8_t vdst = static_cast<uint8_t>((w0 >> 18) & 0xFFu);
            const uint8_t attr_chan = static_cast<uint8_t>((w0 >> 8) & 3u);
            const uint8_t attr_idx = static_cast<uint8_t>((w0 >> 10) & 0x3Fu);
            inst.dst = Operand::makeVgpr(vdst, 1);
            if (inst.id == OpId::v_interp_mov_f32)
            {
                Operand p{};
                p.type = Operand::Kind::inline_int;
                p.imm_u32 = vsrc;
                p.dwords = 1;
                inst.src[0] = p;
            }
            else
            {
                inst.src[0] = Operand::makeVgpr(vsrc, 1);
            }
            inst.src_count = 1;
            inst.simm = static_cast<int32_t>((static_cast<uint32_t>(attr_idx) << 2) | attr_chan);
        }

        void decodeDs(Instruction& inst, uint32_t w0, uint32_t w1)
        {
            const OpcodeInfo& info = inst.info();
            const uint8_t ty = info.data_dwords;
            const bool pair = info.has(op_flag::ds_pair);
            const bool returns = info.has(op_flag::ds_returns);
            const bool no_addr = info.has(op_flag::ds_no_addr);
            const uint8_t data_cnt = info.ds_data_count;

            inst.vaddr = static_cast<uint8_t>(w1 & 0xFFu);
            inst.vdata = static_cast<uint8_t>((w1 >> 8) & 0xFFu);
            inst.vdata1 = static_cast<uint8_t>((w1 >> 16) & 0xFFu);
            inst.vdst = static_cast<uint8_t>((w1 >> 24) & 0xFFu);
            inst.ds_offset0 = static_cast<uint8_t>(w0 & 0xFFu);
            inst.ds_offset1 = static_cast<uint8_t>((w0 >> 8) & 0xFFu);
            inst.ds_gds = bit(w0, 17);
            inst.data_dwords = static_cast<uint8_t>(ty * (pair ? 2 : 1));
            inst.is_load = info.has(op_flag::load);
            inst.is_store = info.has(op_flag::store);

            inst.simm = pair ? static_cast<int32_t>(inst.ds_offset0)
                             : static_cast<int32_t>((static_cast<uint32_t>(inst.ds_offset1) << 8) | inst.ds_offset0);

            if (returns)
            {
                inst.dst = Operand::makeVgpr(inst.vdst, inst.data_dwords);
            }
            uint8_t si = 0;
            if (!no_addr)
            {
                inst.src[si++] = Operand::makeVgpr(inst.vaddr, 1);
            }
            for (uint8_t i = 0; i < data_cnt && si < 3; ++i)
            {
                inst.src[si++] = Operand::makeVgpr(static_cast<uint8_t>((w1 >> (8 + 8 * i)) & 0xFFu), ty);
            }
            inst.src_count = si;
        }

        void decodeMubuf(Instruction& inst, uint32_t w0, uint32_t w1)
        {
            const OpcodeInfo& info = inst.info();
            const Encoding enc = inst.enc;
            const bool offen = bit(w0, 12);
            const bool idxen = bit(w0, 13);
            const bool glc = bit(w0, 14);
            const bool lds = (enc == Encoding::mubuf) && bit(w0, 16);
            const bool tfe = bit(w1, 23);
            const bool is_inv = info.has(op_flag::cache_inv);

            inst.mubuf_offset = static_cast<uint16_t>(w0 & 0xFFFu);
            inst.mubuf_offen = offen;
            inst.mubuf_idxen = idxen;
            inst.mubuf_lds = lds;
            inst.glc = glc;
            if (enc == Encoding::mtbuf)
            {
                inst.mtbuf_format = static_cast<uint8_t>((w0 >> 19) & 0x7Fu);
            }
            inst.simm = static_cast<int32_t>(inst.mubuf_offset);
            inst.vaddr = static_cast<uint8_t>(w1 & 0xFFu);
            inst.vdata = static_cast<uint8_t>((w1 >> 8) & 0xFFu);
            const uint8_t srsrc = static_cast<uint8_t>(((w1 >> 16) & 0x1Fu) << 2);
            const uint8_t soffset = static_cast<uint8_t>((w1 >> 24) & 0xFFu);
            inst.saddr = srsrc;
            inst.srsrc = srsrc;
            inst.soffset = soffset;
            inst.is_load = info.has(op_flag::load);
            inst.is_store = info.has(op_flag::store);
            const bool is_atomic = info.has(op_flag::atomic);
            inst.is_atomic = is_atomic;

            if (is_inv)
            {
                inst.data_dwords = 0;
            }
            else
            {
                inst.data_dwords = static_cast<uint8_t>(info.data_dwords + (tfe ? 1 : 0));
                if (inst.is_load || (is_atomic && glc))
                {
                    inst.dst = Operand::makeVgpr(inst.vdata, inst.data_dwords);
                }
                inst.src[0] = Operand::makeVgpr(inst.vaddr, (offen && idxen) ? 2 : 1);
                inst.src[1] = Operand::decodeSdst(srsrc, 4);
                inst.src[2] = Operand::decodeSrc(soffset, std::nullopt, 1);
                inst.src_count = 3;
            }
        }

        void decodeMimg(Instruction& inst, uint32_t w0, uint32_t w1)
        {
            const OpcodeInfo& info = inst.info();
            const uint8_t dim = static_cast<uint8_t>((w0 >> 3) & 7u);
            const uint8_t dmask = static_cast<uint8_t>((w0 >> 8) & 0xFu);
            const bool unorm = bit(w0, 12);
            const bool glc = bit(w0, 13);
            const bool r128 = bit(w0, 15);
            const bool tfe = bit(w0, 16);
            const bool lwe = bit(w0, 17);
            const bool a16 = bit(w1, 30);
            const bool d16 = bit(w1, 31);

            uint8_t data_n = info.has(op_flag::image_gather4)
                                 ? 4
                                 : static_cast<uint8_t>(std::max<int>(1, std::popcount(dmask)));
            if (d16)
            {
                data_n = static_cast<uint8_t>((data_n + 1) / 2);
            }
            data_n = static_cast<uint8_t>(data_n + ((tfe || lwe) ? 1 : 0));

            const uint8_t addr_cnt = imageAddrDwords(info, dim, a16);
            const uint8_t nsa_words = static_cast<uint8_t>((w0 >> 1) & 3u);
            const bool nsa = nsa_words != 0u;
            const uint8_t srsrc = static_cast<uint8_t>(((w1 >> 16) & 0x1Fu) << 2);
            const uint8_t ssamp = static_cast<uint8_t>(((w1 >> 21) & 0x1Fu) << 2);

            inst.vaddr = static_cast<uint8_t>(w1 & 0xFFu);
            inst.vdata = static_cast<uint8_t>((w1 >> 8) & 0xFFu);
            inst.saddr = srsrc;
            inst.srsrc = srsrc;
            inst.mimg_dmask = dmask;
            inst.mimg_dim = dim;
            inst.mimg_unrm = unorm;
            inst.mimg_r128 = r128;
            inst.mimg_a16 = a16;
            inst.mimg_d16 = d16;
            inst.mimg_nsa = nsa_words;
            inst.mimg_ssamp = ssamp;
            inst.mimg_addr_dwords = addr_cnt;
            inst.glc = glc;
            inst.data_dwords = data_n;
            inst.is_store = info.has(op_flag::store);
            const bool is_atomic = info.has(op_flag::atomic);
            inst.is_atomic = is_atomic;
            inst.is_load = !inst.is_store && !is_atomic;

            if (inst.is_load || (is_atomic && glc))
            {
                const bool half = is_atomic && info.has(op_flag::cmpswap);
                inst.dst = Operand::makeVgpr(inst.vdata, half ? std::max<uint8_t>(1u, data_n / 2u) : data_n);
            }
            inst.src[0] = Operand::makeVgpr(inst.vaddr, nsa ? 1 : addr_cnt);
            inst.src[1] = Operand::decodeSdst(srsrc, r128 ? 4 : 8);
            inst.src_count = 2;
            if (info.has(op_flag::image_sampler))
            {
                inst.src[2] = Operand::decodeSdst(ssamp, 4);
                inst.src_count = 3;
            }
        }

        void decodeFlat(Instruction& inst, uint32_t w0, uint32_t w1)
        {
            const OpcodeInfo& info = inst.info();
            const Encoding enc = inst.enc;
            const uint8_t saddr_raw = static_cast<uint8_t>((w1 >> 16) & 0x7Fu);
            const bool saddr_none = (enc == Encoding::flat) || isSaddrOff(saddr_raw);
            const bool glc = bit(w0, 16);
            const uint8_t n = info.data_dwords;

            inst.vaddr = static_cast<uint8_t>(w1 & 0xFFu);
            inst.vdata = static_cast<uint8_t>((w1 >> 8) & 0xFFu);
            inst.saddr = (enc == Encoding::flat) ? kNull : saddr_raw;
            inst.data_dwords = n;
            inst.is_load = info.has(op_flag::load);
            inst.is_store = info.has(op_flag::store);
            const bool is_atomic = info.has(op_flag::atomic);
            inst.is_atomic = is_atomic;
            inst.glc = glc;

            if (enc == Encoding::flat)
            {
                // GFX10 FLAT offsets are 11-bit unsigned (hardware ignores bit 11).
                inst.simm = static_cast<int32_t>(w0 & 0x7FFu);
            }
            else
            {
                // GLOBAL / SCRATCH offsets are signed 12-bit in dw0[11:0].
                inst.simm = static_cast<int32_t>(static_cast<int16_t>((w0 & 0xFFFu) << 4) >> 4);
            }

            const uint8_t ret_dw =
                (is_atomic && info.has(op_flag::cmpswap))
                    ? static_cast<uint8_t>(n / 2)
                    : n;
            if (inst.is_load || (is_atomic && glc))
            {
                inst.dst = Operand::makeVgpr(static_cast<uint8_t>((w1 >> 24) & 0xFFu), ret_dw);
            }

            uint8_t si = 0;
            if (enc == Encoding::flat)
            {
                inst.src[si++] = Operand::makeVgpr(inst.vaddr, 2);
            }
            else if (enc == Encoding::global)
            {
                inst.src[si++] = Operand::makeVgpr(inst.vaddr, saddr_none ? 2 : 1);
            }
            else if (saddr_none)
            {
                inst.src[si++] = Operand::makeVgpr(inst.vaddr, 1);
            }

            if (!inst.is_load)
            {
                inst.src[si++] = Operand::makeVgpr(inst.vdata, n);
            }

            if (enc != Encoding::flat && !saddr_none && si < 3)
            {
                inst.src[si++] = Operand::decodeSdst(saddr_raw, enc == Encoding::global ? 2 : 1);
            }
            inst.src_count = si;
        }

        void decodeExp(Instruction& inst, uint32_t w0, uint32_t w1)
        {
            const uint8_t target = static_cast<uint8_t>((w0 >> 4) & 0x3Fu);
            const bool compr = bit(w0, 10);
            inst.simm = static_cast<int32_t>(target);
            inst.is_store = true;
            uint8_t si = 0;
            for (uint8_t i = 0; i < 4 && si < 3; ++i)
            {
                if (bit(w0, i))
                {
                    const uint8_t slot = compr ? static_cast<uint8_t>(i / 2) : i;
                    inst.src[si++] = Operand::makeVgpr(static_cast<uint8_t>((w1 >> (8u * slot)) & 0xFFu), 1);
                }
            }
            inst.src_count = si;
        }

        std::optional<Instruction> decodeOne(std::span<const uint32_t> code,
                                              size_t byte_offset,
                                              std::string* error)
        {
            auto fail = [&](std::string msg) -> std::optional<Instruction> {
                if (error) *error = std::move(msg);
                return std::nullopt;
            };

            if ((byte_offset % 4) != 0)
            {
                return fail("instruction offset not 4-byte aligned");
            }
            const size_t base_idx = byte_offset / 4;
            if (base_idx >= code.size())
            {
                return fail("instruction offset past end of code");
            }

            auto get_word = [&](size_t i) -> std::optional<uint32_t> {
                if (base_idx + i >= code.size()) return std::nullopt;
                return code[base_idx + i];
            };

            const uint32_t w0 = *get_word(0);
            Encoding enc = Encoding::sopp;
            uint32_t opcode = 0;
            uint8_t len = 1;

            if ((w0 >> 31) == 0)
            {
                const uint32_t src0 = w0 & 0x1FFu;
                const uint8_t extra =
                    (src0 == 0xFFu || src0 == 0xF9u || src0 == 0xFAu || src0 == 0xE9u || src0 == 0xEAu) ? 1 : 0;
                const uint32_t top = w0 >> 25;
                if (top == 0x3Fu)
                {
                    enc = Encoding::vop1;
                    opcode = (w0 >> 9) & 0xFFu;
                    len = static_cast<uint8_t>(1 + extra);
                }
                else if (top == 0x3Eu)
                {
                    enc = Encoding::vopc;
                    opcode = (w0 >> 17) & 0xFFu;
                    len = static_cast<uint8_t>(1 + extra);
                }
                else
                {
                    enc = Encoding::vop2;
                    opcode = top;
                    const auto& vop2 = opcodeInfoOf(lookupOpcode(Encoding::vop2, static_cast<uint16_t>(opcode)));
                    const uint8_t mk_ak = vop2.has(op_flag::literal_k_src1 | op_flag::literal_k_src2) ? 1 : 0;
                    len = static_cast<uint8_t>(1 + std::max(extra, mk_ak));
                }
            }
            else if ((w0 >> 30) == 0b10u)
            {
                const uint32_t top9 = w0 >> 23;
                if (top9 == 0x17Du)
                {
                    enc = Encoding::sop1;
                    opcode = (w0 >> 8) & 0xFFu;
                    len = ((w0 & 0xFFu) == 0xFFu) ? 2 : 1;
                }
                else if (top9 == 0x17Eu)
                {
                    enc = Encoding::sopc;
                    opcode = (w0 >> 16) & 0x7Fu;
                    len = (((w0 & 0xFFu) == 0xFFu) || (((w0 >> 8) & 0xFFu) == 0xFFu)) ? 2 : 1;
                }
                else if (top9 == 0x17Fu)
                {
                    enc = Encoding::sopp;
                    opcode = (w0 >> 16) & 0x7Fu;
                    len = 1;
                }
                else if ((w0 >> 28) == 0b1011u)
                {
                    enc = Encoding::sopk;
                    opcode = (w0 >> 23) & 0x1Fu;
                    len = (lookupOpcode(Encoding::sopk, static_cast<uint16_t>(opcode)) == OpId::s_setreg_imm32_b32)
                              ? 2
                              : 1;
                }
                else
                {
                    enc = Encoding::sop2;
                    opcode = (w0 >> 23) & 0x7Fu;
                    len = (((w0 & 0xFFu) == 0xFFu) || (((w0 >> 8) & 0xFFu) == 0xFFu)) ? 2 : 1;
                }
            }
            else
            {
                const uint32_t top6 = w0 >> 26;
                auto vop3_len = [](uint32_t w1) -> uint8_t {
                    const bool lit = ((w1 & 0x1FFu) == 0xFFu) ||
                                     (((w1 >> 9) & 0x1FFu) == 0xFFu) ||
                                     (((w1 >> 18) & 0x1FFu) == 0xFFu);
                    return lit ? 3 : 2;
                };
                switch (top6)
                {
                case 0x32u:
                    enc = Encoding::vintrp;
                    opcode = (w0 >> 16) & 0x3u;
                    len = 1;
                    break;
                case 0x33u:
                {
                    const auto w1 = get_word(1);
                    if (!w1) return fail("truncated VOP3P instruction");
                    enc = Encoding::vop3p;
                    opcode = (w0 >> 16) & 0x7Fu;
                    len = vop3_len(*w1);
                    break;
                }
                case 0x35u:
                {
                    const auto w1 = get_word(1);
                    if (!w1) return fail("truncated VOP3 instruction");
                    enc = Encoding::vop3;
                    opcode = (w0 >> 16) & 0x3FFu;
                    len = vop3_len(*w1);
                    break;
                }
                case 0x36u:
                    enc = Encoding::ds;
                    opcode = (w0 >> 18) & 0xFFu;
                    len = 2;
                    break;
                case 0x37u:
                {
                    const uint32_t seg = (w0 >> 14) & 3u;
                    if (seg == 0) enc = Encoding::flat;
                    else if (seg == 1) enc = Encoding::scratch;
                    else if (seg == 2) enc = Encoding::global;
                    else return fail("reserved FLAT segment encoding");
                    opcode = (w0 >> 18) & 0x7Fu;
                    len = 2;
                    break;
                }
                case 0x38u:
                    enc = Encoding::mubuf;
                    opcode = ((w0 >> 18) & 0x7Fu) | (((w0 >> 25) & 1u) << 7);
                    len = 2;
                    break;
                case 0x3Au:
                {
                    const auto w1 = get_word(1);
                    if (!w1) return fail("truncated MTBUF instruction");
                    enc = Encoding::mtbuf;
                    opcode = ((w0 >> 16) & 0x7u) | (((*w1 >> 21) & 1u) << 3);
                    len = 2;
                    break;
                }
                case 0x3Cu:
                    enc = Encoding::mimg;
                    opcode = ((w0 >> 18) & 0x7Fu) | ((w0 & 1u) << 7);
                    len = static_cast<uint8_t>(2 + ((w0 >> 1) & 3u));
                    break;
                case 0x3Du:
                    enc = Encoding::smem;
                    opcode = (w0 >> 18) & 0xFFu;
                    len = 2;
                    break;
                case 0x3Eu:
                    enc = Encoding::exp;
                    opcode = 0;
                    len = 2;
                    break;
                default:
                    return fail("unknown GFX10 encoding " + formatHex(top6));
                }
            }

            if (base_idx + len > code.size())
            {
                return fail("instruction runs past end of code at offset " + std::to_string(byte_offset));
            }

            Instruction inst{};
            inst.offset_bytes = byte_offset;
            inst.enc = enc;
            inst.opcode = static_cast<uint16_t>(opcode);
            inst.id = lookupOpcode(enc, inst.opcode);
            const OpcodeInfo& info = inst.info();
            inst.name = info.name;
            inst.word_count = len;
            for (uint8_t i = 0; i < len && i < inst.words.size(); ++i)
            {
                inst.words[i] = code[base_idx + i];
            }

            const uint32_t w1 = (len > 1) ? inst.words[1] : 0u;
            const uint32_t w2 = (len > 2) ? inst.words[2] : 0u;

            switch (enc)
            {
            case Encoding::sop2:
                decodeSop2(inst, w0, w1);
                break;
            case Encoding::sopk:
                decodeSopk(inst, w0, w1);
                break;
            case Encoding::sop1:
                decodeSop1(inst, w0, w1);
                break;
            case Encoding::sopc:
                decodeSopc(inst, w0, w1);
                break;
            case Encoding::sopp:
                decodeSopp(inst, w0);
                break;
            case Encoding::smem:
                decodeSmem(inst, w0, w1);
                break;
            case Encoding::vop1:
            case Encoding::vop2:
            case Encoding::vopc:
                decodeVop(inst, w0, w1);
                break;
            case Encoding::vop3:
            case Encoding::vop3p:
                decodeVop3(inst, w0, w1, w2);
                break;
            case Encoding::vintrp:
                decodeVintrp(inst, w0);
                break;
            case Encoding::ds:
                decodeDs(inst, w0, w1);
                break;
            case Encoding::mubuf:
            case Encoding::mtbuf:
                decodeMubuf(inst, w0, w1);
                break;
            case Encoding::mimg:
                decodeMimg(inst, w0, w1);
                break;
            case Encoding::flat:
            case Encoding::global:
            case Encoding::scratch:
                decodeFlat(inst, w0, w1);
                break;
            case Encoding::exp:
                decodeExp(inst, w0, w1);
                break;
            }

            return inst;
        }

        enum class FlowKind : uint8_t
        {
            next,
            stop,
            jump,
            branch,
        };

        struct FlowResult
        {
            FlowKind kind{FlowKind::next};
            size_t target{0};
        };

        std::optional<size_t> computeBranchTarget(const Instruction& inst,
                                                    size_t code_bytes,
                                                    std::string* error)
        {
            const size_t next = inst.offset_bytes + 4u * inst.word_count;
            const int64_t delta = 4LL * static_cast<int64_t>(inst.simm);
            const int64_t target = static_cast<int64_t>(next) + delta;
            if (target < 0 || static_cast<size_t>(target) >= code_bytes || (target % 4) != 0)
            {
                if (error)
                {
                    *error = "branch target outside code at offset " + std::to_string(inst.offset_bytes);
                }
                return std::nullopt;
            }
            return static_cast<size_t>(target);
        }

        std::optional<size_t> resolveFarJump(const std::map<size_t, Instruction>& found,
                                               const Instruction& setpc,
                                               size_t code_bytes,
                                               std::string* error)
        {
            const uint32_t reg = setpc.words[0] & 0xFFu;
            std::optional<int64_t> delta;
            size_t at = setpc.offset_bytes;
            for (int step = 0; step < 4; ++step)
            {
                auto it = found.lower_bound(at);
                if (it == found.begin()) break;
                --it;
                const auto& prev = it->second;
                if (prev.offset_bytes + 4u * prev.word_count != at) break;

                const uint32_t w = prev.words[0];
                const uint32_t sdst = (w >> 16) & 0x7Fu;
                const uint32_t ssrc0 = w & 0xFFu;
                const uint32_t ssrc1 = (w >> 8) & 0xFFu;

                if ((prev.id == OpId::s_add_u32 || prev.id == OpId::s_sub_u32) &&
                    sdst == reg && ssrc0 == reg && ssrc1 == 0xFFu && !delta)
                {
                    const int64_t lit = static_cast<int32_t>(prev.words[1]);
                    delta = (prev.id == OpId::s_add_u32) ? lit : -lit;
                }
                else if (prev.id == OpId::s_getpc_b64 && sdst == reg)
                {
                    if (!delta) break;
                    const int64_t target = static_cast<int64_t>(prev.offset_bytes) + 4 + *delta;
                    if (target < 0 || static_cast<size_t>(target) >= code_bytes || (target % 4) != 0)
                    {
                        if (error) *error = "far jump target outside code";
                        return std::nullopt;
                    }
                    return static_cast<size_t>(target);
                }
                at = prev.offset_bytes;
            }
            return std::nullopt;
        }
    } // namespace

    constexpr std::array<OpcodeInfo, kOpIdCount> kOpcodeInfo =
        buildOpcodeInfo(std::make_index_sequence<kOpIdCount>{});

    OpId lookupOpcode(Encoding enc, uint16_t opcode) noexcept
    {
        if (enc == Encoding::exp)
        {
            return OpId::exp;
        }
        if (opcode >= kOpcodeSlots)
        {
            return OpId::invalid;
        }
        return kOpcodeLookup[static_cast<size_t>(enc)][opcode];
    }

    std::string_view lookupOpcodeName(Encoding enc, uint16_t opcode) noexcept
    {
        return opcodeName(lookupOpcode(enc, opcode));
    }

    Operand Operand::makeVgpr(uint8_t reg, uint8_t dwords) noexcept
    {
        Operand op{};
        op.type = Kind::vgpr;
        op.reg = reg;
        op.dwords = dwords;
        return op;
    }

    Operand Operand::decodeSdst(uint8_t code, uint8_t dwords) noexcept
    {
        Operand op{};
        op.dwords = dwords;
        op.reg = code;
        if (code <= 105)
        {
            op.type = Kind::sgpr;
        }
        else if (code == 106)
        {
            op.type = Kind::vcc_lo;
        }
        else if (code == 107)
        {
            op.type = Kind::vcc_hi;
        }
        else if (code >= 108 && code <= 123)
        {
            op.type = Kind::sgpr;
        }
        else if (code == 124)
        {
            op.type = Kind::m0;
        }
        else if (code == 125)
        {
            op.type = Kind::null_reg;
        }
        else if (code == 126)
        {
            op.type = Kind::exec_lo;
        }
        else if (code == 127)
        {
            op.type = Kind::exec_hi;
        }
        else
        {
            op.type = Kind::none;
        }
        return op;
    }

    Operand Operand::decodeSrc(uint16_t code, std::optional<uint32_t> literal_word, uint8_t dwords) noexcept
    {
        if (code <= 127)
        {
            return decodeSdst(static_cast<uint8_t>(code), dwords);
        }
        if (code >= 256 && code <= 511)
        {
            return makeVgpr(static_cast<uint8_t>(code - 256), dwords);
        }

        Operand op{};
        op.dwords = dwords;
        if (code >= 128 && code <= 192)
        {
            op.type = Kind::inline_int;
            op.imm_u32 = static_cast<uint32_t>(code - 128);
            return op;
        }
        if (code >= 193 && code <= 208)
        {
            op.type = Kind::inline_int;
            op.imm_u32 = static_cast<uint32_t>(192 - static_cast<int32_t>(code));
            return op;
        }
        switch (code)
        {
        case 240: op.type = Kind::inline_flt; op.imm_u32 = 0x3F000000u; return op; //  0.5f
        case 241: op.type = Kind::inline_flt; op.imm_u32 = 0xBF000000u; return op; // -0.5f
        case 242: op.type = Kind::inline_flt; op.imm_u32 = 0x3F800000u; return op; //  1.0f
        case 243: op.type = Kind::inline_flt; op.imm_u32 = 0xBF800000u; return op; // -1.0f
        case 244: op.type = Kind::inline_flt; op.imm_u32 = 0x40000000u; return op; //  2.0f
        case 245: op.type = Kind::inline_flt; op.imm_u32 = 0xC0000000u; return op; // -2.0f
        case 246: op.type = Kind::inline_flt; op.imm_u32 = 0x40800000u; return op; //  4.0f
        case 247: op.type = Kind::inline_flt; op.imm_u32 = 0xC0800000u; return op; // -4.0f
        case 248: op.type = Kind::inline_flt; op.imm_u32 = 0x3E22F983u; return op; //  1/(2*pi)
        case 251: op.type = Kind::vccz; return op;
        case 252: op.type = Kind::execz; return op;
        case 253: op.type = Kind::scc; return op;
        case 255:
            op.type = Kind::literal;
            op.imm_u32 = literal_word.value_or(0u);
            return op;
        default:
            op.type = Kind::none;
            op.reg = code;
            return op;
        }
    }

    std::optional<std::vector<Instruction>> decodeProgram(std::span<const uint32_t> code,
                                                           std::string* error)
    {
        if (code.empty())
        {
            return std::vector<Instruction>{};
        }

        const size_t code_bytes = code.size() * 4;
        std::map<size_t, Instruction> found;
        std::vector<size_t> pending{0};

        while (!pending.empty())
        {
            size_t offset = pending.back();
            pending.pop_back();

            while (found.find(offset) == found.end())
            {
                auto inst_opt = decodeOne(code, offset, error);
                if (!inst_opt)
                {
                    return std::nullopt;
                }
                Instruction inst = std::move(*inst_opt);
                const size_t next = inst.offset_bytes + 4u * inst.word_count;

                FlowResult fr{FlowKind::next, next};
                if (inst.info().has(op_flag::ends_program))
                {
                    fr.kind = FlowKind::stop;
                }
                else if (inst.id == OpId::s_branch)
                {
                    const auto t = computeBranchTarget(inst, code_bytes, error);
                    if (!t) return std::nullopt;
                    fr = {FlowKind::jump, *t};
                }
                else if (inst.info().has(op_flag::cond_branch) || inst.id == OpId::s_call_b64)
                {
                    const auto t = computeBranchTarget(inst, code_bytes, error);
                    if (!t) return std::nullopt;
                    fr = {FlowKind::branch, *t};
                }
                else if (inst.id == OpId::s_setpc_b64)
                {
                    std::string fj_err;
                    const auto t = resolveFarJump(found, inst, code_bytes, &fj_err);
                    if (!fj_err.empty())
                    {
                        if (error) *error = std::move(fj_err);
                        return std::nullopt;
                    }
                    if (t)
                    {
                        fr = {FlowKind::jump, *t};
                        inst.far_jump_target = *t;
                    }
                    else
                    {
                        fr.kind = FlowKind::stop;
                    }
                }

                found.emplace(offset, std::move(inst));

                if (fr.kind == FlowKind::next)
                {
                    if (next >= code_bytes) break;
                    offset = next;
                }
                else if (fr.kind == FlowKind::stop)
                {
                    break;
                }
                else if (fr.kind == FlowKind::jump)
                {
                    offset = fr.target;
                }
                else if (fr.kind == FlowKind::branch)
                {
                    pending.push_back(fr.target);
                    if (next >= code_bytes) break;
                    offset = next;
                }
            }
        }

        std::vector<Instruction> result;
        result.reserve(found.size());
        for (auto& [off, inst] : found)
        {
            if (!result.empty())
            {
                const auto& prev = result.back();
                if (prev.offset_bytes + 4u * prev.word_count > off)
                {
                    if (error)
                    {
                        *error = "branch lands inside an instruction at offset " + std::to_string(off);
                    }
                    return std::nullopt;
                }
            }
            result.push_back(std::move(inst));
        }
        return result;
    }

    std::string Instruction::format() const
    {
        const std::string mnem = name.empty()
                                     ? (std::string(encodingName(enc)) + "_" + formatHex(opcode))
                                     : std::string(name);
        const OpcodeInfo& opinfo = info();
        const uint32_t w0 = words[0];
        const uint32_t w1 = (word_count > 1) ? words[1] : 0u;
        const size_t next = offset_bytes + 4u * word_count;
        std::string ops;

        switch (enc)
        {
        case Encoding::sop2:
        case Encoding::sop1:
        case Encoding::sopc:
        {
            std::vector<std::string> parts;
            if (dst.type != Operand::Kind::none) parts.push_back(formatOperand(dst));
            for (uint8_t i = 0; i < src_count; ++i) parts.push_back(formatOperand(src[i]));
            ops = joinComma(parts);
            break;
        }
        case Encoding::sopk:
        {
            const uint16_t imm16 = static_cast<uint16_t>(simm);
            std::vector<std::string> parts;
            if (dst.type != Operand::Kind::none) parts.push_back(formatOperand(dst));
            for (uint8_t i = 0; i < src_count; ++i) parts.push_back(formatOperand(src[i]));
            const std::string regs = joinComma(parts);

            if (id == OpId::s_getreg_b32)
            {
                ops = regs + ", " + formatHwreg(imm16);
            }
            else if (id == OpId::s_setreg_b32 || id == OpId::s_setreg_imm32_b32)
            {
                ops = formatHwreg(imm16) + ", " + regs;
            }
            else if (id == OpId::s_call_b64)
            {
                const int64_t tgt = static_cast<int64_t>(next) + 4LL * static_cast<int64_t>(simm);
                ops = regs + ", " + formatLabel(static_cast<size_t>(std::max<int64_t>(0, tgt)));
            }
            else if (regs.empty())
            {
                ops = formatHex(imm16, 4);
            }
            else
            {
                ops = regs + ", " + formatHex(imm16, 4);
            }
            break;
        }
        case Encoding::sopp:
        {
            const uint16_t imm16 = static_cast<uint16_t>(simm);
            switch (id)
            {
            case OpId::s_endpgm:
            case OpId::s_barrier:
            case OpId::s_code_end:
            case OpId::s_endpgm_saved:
            case OpId::s_endpgm_ordered_ps_done:
            case OpId::s_wakeup:
            case OpId::s_icache_inv:
            case OpId::s_ttracedata:
                ops.clear();
                break;
            case OpId::s_waitcnt:
                ops = formatWaitcnt(imm16);
                break;
            case OpId::s_sendmsg:
            case OpId::s_sendmsghalt:
                ops = formatSendmsg(imm16);
                break;
            default:
                if (id == OpId::s_branch || opinfo.has(op_flag::cond_branch))
                {
                    const int64_t tgt = static_cast<int64_t>(next) + 4LL * static_cast<int64_t>(simm);
                    ops = formatLabel(static_cast<size_t>(std::max<int64_t>(0, tgt)));
                }
                else
                {
                    ops = formatHex(imm16, 4);
                }
                break;
            }
            break;
        }
        case Encoding::smem:
        {
            const bool probe = opinfo.has(op_flag::smem_probe);
            if (dst.type != Operand::Kind::none)
            {
                if (opinfo.has(op_flag::smem_counter))
                {
                    ops = formatOperand(dst);
                }
                else
                {
                    std::string data_str;
                    if (probe && dst.type == Operand::Kind::literal)
                    {
                        data_str = (dst.imm_u32 <= 64) ? std::to_string(dst.imm_u32) : formatHex(dst.imm_u32);
                    }
                    else
                    {
                        data_str = formatOperand(dst);
                    }
                    std::string off_str;
                    const uint32_t off21 = static_cast<uint32_t>(simm) & 0x1FFFFFu;
                    if (src[1].type == Operand::Kind::null_reg && simm != 0)
                    {
                        off_str = formatHex(off21, 6);
                    }
                    else if (simm == 0)
                    {
                        off_str = formatOperand(src[1]);
                    }
                    else
                    {
                        off_str = formatOperand(src[1]) + " offset:" + formatHex(off21, 6);
                    }
                    ops = data_str + ", " + formatOperand(src[0]) + ", " + off_str;
                }
            }
            if (!probe)
            {
                appendCacheFlags(ops, bit(w0, 16), false, bit(w0, 14), false);
            }
            break;
        }
        case Encoding::vop1:
        case Encoding::vop2:
        case Encoding::vopc:
        case Encoding::vop3:
        case Encoding::vop3p:
        {
            std::vector<std::string> parts;
            const bool compare = (enc == Encoding::vopc) || (enc == Encoding::vop3 && opcode < 0x100);
            if (compare)
            {
                if (sdst.type != Operand::Kind::none) parts.push_back(formatOperand(sdst));
            }
            else
            {
                if (dst.type != Operand::Kind::none) parts.push_back(formatOperand(dst));
                if (sdst.type != Operand::Kind::none &&
                    (enc == Encoding::vop3 ? opinfo.has(op_flag::vop3b)
                                           : (enc == Encoding::vop2 && opinfo.has(op_flag::carry_out))))
                {
                    parts.push_back(formatOperand(sdst));
                }
            }

            if (enc == Encoding::vop3 && opinfo.has(op_flag::interp_attr) && src_count >= 2)
            {
                const uint32_t attr_code = static_cast<uint32_t>(simm);
                parts.push_back(formatOperand(src[1]));
                parts.push_back(formatAttr(static_cast<uint8_t>(attr_code & 0x3Fu),
                                            static_cast<uint8_t>((attr_code >> 6) & 3u)));
                for (uint8_t i = 2; i < src_count; ++i)
                {
                    parts.push_back(formatOperand(src[i]));
                }
            }
            else
            {
                for (uint8_t i = 0; i < src_count; ++i)
                {
                    parts.push_back(formatOperand(src[i]));
                }
            }

            ops = joinComma(parts);
            if (enc == Encoding::vop3 && opinfo.has(op_flag::interp_attr) && ((simm >> 8) & 1) != 0)
            {
                ops += " high";
            }
            if (omod == 1) ops += " mul:2";
            else if (omod == 2) ops += " mul:4";
            else if (omod == 3) ops += " div:2";
            if (clamp) ops += " clamp";

            if (enc == Encoding::vop1 || enc == Encoding::vop2 || enc == Encoding::vopc)
            {
                const uint32_t raw_src0 = w0 & 0x1FFu;
                if (raw_src0 == 0xF9u) ops += " sdwa";
                else if (raw_src0 == 0xFAu) ops += " dpp16";
                else if (raw_src0 == 0xE9u || raw_src0 == 0xEAu) ops += " dpp8";
            }
            break;
        }
        case Encoding::vintrp:
        {
            std::string src_str;
            if (id == OpId::v_interp_mov_f32)
            {
                static constexpr const char* kParams[3] = {"p10", "p20", "p0"};
                const uint32_t p = src[0].imm_u32;
                src_str = (p < 3) ? kParams[p] : "p?";
            }
            else
            {
                src_str = formatOperand(src[0]);
            }
            const uint8_t attr_idx = static_cast<uint8_t>((simm >> 2) & 0x3Fu);
            const uint8_t attr_chan = static_cast<uint8_t>(simm & 3u);
            ops = formatOperand(dst) + ", " + src_str + ", " + formatAttr(attr_idx, attr_chan);
            break;
        }
        case Encoding::ds:
        {
            std::vector<std::string> parts;
            if (dst.type != Operand::Kind::none) parts.push_back(formatOperand(dst));
            for (uint8_t i = 0; i < src_count; ++i) parts.push_back(formatOperand(src[i]));
            ops = joinComma(parts);
            const uint8_t off0 = static_cast<uint8_t>(w0 & 0xFFu);
            const uint8_t off1 = static_cast<uint8_t>((w0 >> 8) & 0xFFu);
            if (opinfo.has(op_flag::ds_pair))
            {
                if (off0 != 0) ops += " offset0:" + std::to_string(off0);
                if (off1 != 0) ops += " offset1:" + std::to_string(off1);
            }
            else
            {
                const uint16_t off = static_cast<uint16_t>((static_cast<uint16_t>(off1) << 8) | off0);
                if (off != 0) ops += " offset:" + std::to_string(off);
            }
            if (bit(w0, 17)) ops += " gds";
            break;
        }
        case Encoding::mubuf:
        case Encoding::mtbuf:
        {
            const bool mtbuf = (enc == Encoding::mtbuf);
            const bool offen = bit(w0, 12);
            const bool idxen = bit(w0, 13);
            const bool lds = !mtbuf && bit(w0, 16);
            const bool tfe = bit(w1, 23);
            if (!opinfo.has(op_flag::cache_inv))
            {
                const Operand data_op = Operand::makeVgpr(vdata, data_dwords);
                if (lds && is_load)
                {
                    ops = formatOperand(src[0]) + ", " + formatOperand(src[1]) + ", " + formatOperand(src[2]);
                }
                else
                {
                    ops = formatOperand(data_op) + ", " + formatOperand(src[0]) + ", " +
                          formatOperand(src[1]) + ", " + formatOperand(src[2]);
                }
                if (idxen) ops += " idxen";
                if (offen) ops += " offen";
                if (simm != 0) ops += " offset:" + std::to_string(simm);
                if (mtbuf) ops += " format:" + std::to_string((w0 >> 19) & 0x7Fu);
            }
            appendCacheFlags(ops, bit(w0, 14), bit(w1, 22), bit(w0, 15), false);
            if (lds) ops += " lds";
            if (tfe) ops += " tfe";
            break;
        }
        case Encoding::mimg:
        {
            const uint8_t dim = static_cast<uint8_t>((w0 >> 3) & 7u);
            const uint8_t dmask = static_cast<uint8_t>((w0 >> 8) & 0xFu);
            const bool unorm = bit(w0, 12);
            const bool r128 = bit(w0, 15);
            const bool tfe = bit(w0, 16);
            const bool lwe = bit(w0, 17);
            const bool a16 = bit(w1, 30);
            const bool d16 = bit(w1, 31);
            const bool nsa = ((w0 >> 1) & 3u) != 0;

            std::string addr_str;
            if (!nsa)
            {
                addr_str = formatOperand(src[0]);
            }
            else
            {
                const uint8_t addr_cnt = imageAddrDwords(opinfo, dim, a16);
                addr_str = "[";
                for (uint8_t i = 0; i < addr_cnt; ++i)
                {
                    if (i) addr_str += ",";
                    uint8_t reg = vaddr;
                    if (i > 0)
                    {
                        const size_t wi = 2 + (i - 1) / 4;
                        const uint32_t ew = (wi < word_count) ? words[wi] : 0u;
                        reg = static_cast<uint8_t>((ew >> (8u * ((i - 1) % 4))) & 0xFFu);
                    }
                    addr_str += "v" + std::to_string(reg);
                }
                addr_str += "]";
            }

            std::vector<std::string> parts{
                formatOperand(Operand::makeVgpr(vdata, data_dwords)),
                addr_str,
                formatOperand(src[1]),
            };
            if (src_count >= 3)
            {
                parts.push_back(formatOperand(src[2]));
            }
            ops = joinComma(parts);
            if (dmask != 1) ops += " dmask:" + formatHex(dmask);
            static constexpr const char* kDimNames[8] = {
                "1D", "2D", "3D", "CUBE", "1D_ARRAY", "2D_ARRAY", "2D_MSAA", "2D_MSAA_ARRAY",
            };
            ops += " dim:SQ_RSRC_IMG_" + std::string(kDimNames[dim & 7u]);
            if (r128) ops += " r128";
            if (unorm) ops += " unorm";
            appendCacheFlags(ops, bit(w0, 13), bit(w0, 25), bit(w0, 7), true);
            if (a16) ops += " a16";
            if (d16) ops += " d16";
            if (tfe) ops += " tfe";
            if (lwe) ops += " lwe";
            break;
        }
        case Encoding::flat:
        case Encoding::global:
        case Encoding::scratch:
        {
            const bool saddr_none = (enc == Encoding::flat) || isSaddrOff(saddr);
            std::vector<std::string> parts;
            if (dst.type != Operand::Kind::none) parts.push_back(formatOperand(dst));
            if (enc == Encoding::flat)
            {
                parts.push_back(formatOperand(Operand::makeVgpr(vaddr, 2)));
            }
            else if (enc == Encoding::global)
            {
                parts.push_back(formatOperand(Operand::makeVgpr(vaddr, saddr_none ? 2 : 1)));
            }
            else
            {
                parts.push_back(saddr_none ? formatOperand(Operand::makeVgpr(vaddr, 1)) : "off");
            }
            if (!is_load)
            {
                parts.push_back(formatOperand(Operand::makeVgpr(vdata, data_dwords)));
            }
            if (enc != Encoding::flat)
            {
                parts.push_back(saddr_none ? "off"
                                           : formatOperand(Operand::decodeSdst(saddr, enc == Encoding::global ? 2 : 1)));
            }
            ops = joinComma(parts);
            if (simm != 0) ops += " inst_offset:" + std::to_string(simm);
            appendCacheFlags(ops, bit(w0, 16), bit(w0, 17), bit(w0, 12), false);
            if (bit(w0, 13)) ops += " lds";
            break;
        }
        case Encoding::exp:
        {
            const uint8_t target = static_cast<uint8_t>((w0 >> 4) & 0x3Fu);
            const bool compr = bit(w0, 10);
            const bool done = bit(w0, 11);
            const bool vm = bit(w0, 12);
            std::string tgt;
            if (target <= 7) tgt = "mrt" + std::to_string(target);
            else if (target == 8) tgt = "mrtz";
            else if (target == 9) tgt = "null";
            else if (target >= 12 && target <= 15) tgt = "pos" + std::to_string(target - 12);
            else if (target == 20) tgt = "prim";
            else if (target >= 32 && target <= 63) tgt = "param" + std::to_string(target - 32);
            else tgt = "target_" + std::to_string(target);

            std::vector<std::string> parts{tgt};
            for (uint8_t i = 0; i < 4; ++i)
            {
                if (bit(w0, i))
                {
                    const uint8_t slot = compr ? static_cast<uint8_t>(i / 2) : i;
                    const uint8_t reg = static_cast<uint8_t>((w1 >> (8u * slot)) & 0xFFu);
                    parts.push_back("v" + std::to_string(reg));
                }
                else
                {
                    parts.push_back("off");
                }
            }
            ops = joinComma(parts);
            if (done) ops += " done";
            if (compr) ops += " compr";
            if (vm) ops += " vm";
            break;
        }
        }

        if (ops.empty())
        {
            return mnem;
        }
        return mnem + " " + ops;
    }

    std::string disassembleProgram(std::span<const Instruction> insts)
    {
        std::set<size_t> labels;
        for (const auto& inst : insts)
        {
            const bool is_rel_branch = inst.id == OpId::s_branch || inst.id == OpId::s_call_b64 ||
                                       inst.info().has(op_flag::cond_branch);
            if (is_rel_branch)
            {
                const int64_t next = static_cast<int64_t>(inst.offset_bytes + 4u * inst.word_count);
                const int64_t t = next + 4LL * static_cast<int64_t>(inst.simm);
                if (t >= 0)
                {
                    labels.insert(static_cast<size_t>(t));
                }
            }
        }

        std::ostringstream os;
        for (const auto& inst : insts)
        {
            if (labels.count(inst.offset_bytes) != 0)
            {
                os << formatLabel(inst.offset_bytes) << ":\n";
            }
            char hdr[32];
            std::snprintf(hdr, sizeof(hdr), "  /* %04zX */ ", inst.offset_bytes);
            os << hdr << inst.format() << '\n';
        }
        return os.str();
    }
} // namespace ame::shader::gfx10
