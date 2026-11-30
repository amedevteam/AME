#include "shader/ir.hpp"

#include <algorithm>
#include <array>
#include <map>
#include <set>
#include <string_view>
#include <utility>

namespace ame::shader::ir
{
    namespace
    {
        bool fail(std::string* error, std::string msg)
        {
            if (error != nullptr)
            {
                *error = std::move(msg);
            }
            return false;
        }

        ValueRef pickScalarDst(const gfx10::Instruction& g) noexcept
        {
            if (g.dst.type != gfx10::Operand::Kind::none)
            {
                return ValueRef::fromGfx10(g.dst);
            }
            if (g.sdst.type != gfx10::Operand::Kind::none)
            {
                return ValueRef::fromGfx10(g.sdst);
            }
            return {};
        }

        size_t computeBranchTarget(const gfx10::Instruction& g) noexcept
        {
            const int64_t next_off =
                static_cast<int64_t>(g.offset_bytes) + static_cast<int64_t>(g.word_count) * 4LL;
            const int16_t rel_dwords = (g.word_count >= 1 && g.words[0] != 0)
                                           ? static_cast<int16_t>(g.words[0] & 0xFFFFu)
                                           : static_cast<int16_t>(g.simm);
            const int64_t target = next_off + 4LL * static_cast<int64_t>(rel_dwords);
            return target >= 0 ? static_cast<size_t>(target) : 0u;
        }

        bool isBranchOp(OpKind op) noexcept
        {
            switch (op)
            {
            case OpKind::branch:
            case OpKind::cbranch_scc0:
            case OpKind::cbranch_scc1:
            case OpKind::cbranch_vccz:
            case OpKind::cbranch_vccnz:
            case OpKind::cbranch_execz:
            case OpKind::cbranch_execnz:
                return true;
            default:
                return false;
            }
        }

        constexpr bool parseCmpPred(std::string_view p, CmpPred& out) noexcept
        {
            if (p == "f") { out = CmpPred::f; return true; }
            if (p == "lt") { out = CmpPred::lt; return true; }
            if (p == "eq") { out = CmpPred::eq; return true; }
            if (p == "le") { out = CmpPred::le; return true; }
            if (p == "gt") { out = CmpPred::gt; return true; }
            if (p == "lg" || p == "ne") { out = CmpPred::lg; return true; }
            if (p == "ge") { out = CmpPred::ge; return true; }
            if (p == "o") { out = CmpPred::o; return true; }
            if (p == "u") { out = CmpPred::u; return true; }
            if (p == "nge") { out = CmpPred::nge; return true; }
            if (p == "nlg") { out = CmpPred::nlg; return true; }
            if (p == "ngt") { out = CmpPred::ngt; return true; }
            if (p == "nle") { out = CmpPred::nle; return true; }
            if (p == "neq") { out = CmpPred::neq; return true; }
            if (p == "nlt") { out = CmpPred::nlt; return true; }
            if (p == "tru" || p == "t") { out = CmpPred::tru; return true; }
            return false;
        }

        constexpr bool parseCmpType(std::string_view t, CmpType& out) noexcept
        {
            if (t == "f32") { out = CmpType::f32; return true; }
            if (t == "i32") { out = CmpType::i32; return true; }
            if (t == "u32") { out = CmpType::u32; return true; }
            if (t == "f16") { out = CmpType::f16; return true; }
            if (t == "i16") { out = CmpType::i16; return true; }
            if (t == "u16") { out = CmpType::u16; return true; }
            if (t == "i64") { out = CmpType::i64; return true; }
            if (t == "u64") { out = CmpType::u64; return true; }
            if (t == "f64") { out = CmpType::f64; return true; }
            return false;
        }

        constexpr bool parseVcmpName(std::string_view name, bool& is_cmpx, CmpPred& pred, CmpType& type) noexcept
        {
            std::string_view rest;
            if (name.starts_with("v_cmpx_"))
            {
                is_cmpx = true;
                rest = name.substr(7);
            }
            else if (name.starts_with("v_cmp_"))
            {
                is_cmpx = false;
                rest = name.substr(6);
            }
            else
            {
                return false;
            }
            const size_t sep = rest.find('_');
            if (sep == std::string_view::npos)
            {
                return false;
            }
            return parseCmpPred(rest.substr(0, sep), pred) && parseCmpType(rest.substr(sep + 1), type);
        }

        constexpr bool parseScmpName(std::string_view name, bool& is_cmpk, CmpPred& pred, CmpType& type) noexcept
        {
            std::string_view rest;
            if (name.starts_with("s_cmpk_"))
            {
                is_cmpk = true;
                rest = name.substr(7);
            }
            else if (name.starts_with("s_cmp_"))
            {
                is_cmpk = false;
                rest = name.substr(6);
            }
            else
            {
                return false;
            }
            const size_t sep = rest.find('_');
            if (sep == std::string_view::npos)
            {
                return false;
            }
            return parseCmpPred(rest.substr(0, sep), pred) && parseCmpType(rest.substr(sep + 1), type);
        }

        // MIMG sample/gather suffix tokens ("_c_lz_o") into mimg_flag bits.
        constexpr bool parseMimgSuffix(std::string_view rest, uint16_t& flags) noexcept
        {
            while (!rest.empty())
            {
                if (rest.front() != '_')
                {
                    return false;
                }
                rest.remove_prefix(1);
                const size_t next = rest.find('_');
                const std::string_view tok = rest.substr(0, next);
                if (tok == "l") flags |= mimg_flag::lod;
                else if (tok == "lz") flags |= mimg_flag::lz;
                else if (tok == "b") flags |= mimg_flag::bias;
                else if (tok == "c") flags |= mimg_flag::compare;
                else if (tok == "o") flags |= mimg_flag::offset;
                else if (tok == "d") flags |= mimg_flag::deriv;
                else if (tok == "cl") flags |= mimg_flag::clamp;
                else return false;
                rest.remove_prefix(tok.size());
            }
            return true;
        }

        constexpr bool parseAtomicKind(std::string_view k, AtomicKind& out) noexcept
        {
            if (k == "add") out = AtomicKind::add;
            else if (k == "sub") out = AtomicKind::sub;
            else if (k == "and") out = AtomicKind::and_;
            else if (k == "or") out = AtomicKind::or_;
            else if (k == "xor") out = AtomicKind::xor_;
            else if (k == "umin") out = AtomicKind::umin;
            else if (k == "umax") out = AtomicKind::umax;
            else if (k == "smin") out = AtomicKind::smin;
            else if (k == "smax") out = AtomicKind::smax;
            else if (k == "swap") out = AtomicKind::swap;
            else if (k == "cmpswap") out = AtomicKind::cmpswap;
            else if (k == "inc") out = AtomicKind::inc;
            else if (k == "dec") out = AtomicKind::dec;
            else if (k == "csub") out = AtomicKind::csub;
            else if (k == "fmin") out = AtomicKind::fmin;
            else if (k == "fmax") out = AtomicKind::fmax;
            else if (k == "fcmpswap") out = AtomicKind::fcmpswap;
            else return false;
            return true;
        }

        // Lift properties parsed from the mnemonic, evaluated per OpId at compile time (kLiftTraits).
        struct LiftTraits
        {
            bool scalar{false}; // "s_" mnemonic
            bool vector{false}; // "v_" mnemonic
            bool vcmp{false};   // v_cmp[x]_<pred>_<type> with a supported predicate and type
            bool cmpx{false};
            bool scmp{false};   // s_cmp[k]_<pred>_<type>
            bool cmpk{false};
            CmpPred pred{};
            CmpType ctype{};
            uint8_t global_dwords{0}; // GLOBAL: x2/x3/x4 suffix width, 0 to use the decoded data dwords
            bool global_sub{false};   // global_{load,store}_{u,s}{byte,short}[_d16[_hi]] (mem_* fields)
            bool mem_atomic{false};   // {buffer,global}_atomic_<kind>[_x2] with a supported kind (atomic, mem_bytes)
            bool buffer_sub{false};    // buffer_{load,store}_{u,s}{byte,short}[_d16[_hi]]
            bool buffer_format{false}; // [t]buffer_{load,store}_format[_d16][_hi]_{x,xy,xyz,xyzw}
            bool buffer_load{false};   // load form of buffer_sub / buffer_format
            bool tbuffer{false};
            uint8_t mem_bytes{0};
            bool mem_signed{false};
            bool mem_d16{false};
            bool mem_d16_hi{false};
            uint8_t fmt_channels{0};
            bool image_sample{false};  // image_sample* (incl. _d explicit derivatives)
            bool image_gather4{false}; // image_gather4* (not gather4h) without derivatives
            uint16_t mimg_flags{0};
            bool image_atomic{false};  // image_atomic_* (atomic_known: kind parsed)
            bool atomic_known{false};
            bool ds_atomic{false};     // ds_<op>[_rtn]_<type> atomics in kDsAtomics
            bool ds_atomic_rtn{false};
            bool ds_sub{false};        // ds_read_{u,i}{8,16}[_d16[_hi]], ds_write_b{8,16}[_d16_hi]
            bool ds_sub_load{false};
            // VOP3 OPSEL is honoured (ISA table 21, plus the i16 add/sub forms and v_permlane*); the hardware ignores
            // it on VOP1, VOP2 and VOPC opcodes in VOP3 encoding (verified on the Radeon).
            bool vop3_opsel{false};
            AtomicKind atomic{};
        };

        constexpr void deriveBufferTraits(std::string_view name, LiftTraits& t) noexcept
        {
            // Sub-dword loads/stores: buffer_{load,store}_{u,s}{byte,short}[_d16[_hi]]
            {
                std::string_view rest{};
                bool is_load = false;
                const bool global = name.starts_with("global_");
                const std::string_view tail = global ? name.substr(7) : (name.starts_with("buffer_") ? name.substr(7) : "");
                if (tail.starts_with("load_"))
                {
                    rest = tail.substr(5);
                    is_load = true;
                }
                else if (tail.starts_with("store_"))
                {
                    rest = tail.substr(6);
                }
                LiftTraits s{};
                bool matched = true;
                if (rest.starts_with("ubyte")) { s.mem_bytes = 1; s.mem_signed = false; rest.remove_prefix(5); }
                else if (rest.starts_with("sbyte")) { s.mem_bytes = 1; s.mem_signed = true; rest.remove_prefix(5); }
                else if (rest.starts_with("ushort")) { s.mem_bytes = 2; s.mem_signed = false; rest.remove_prefix(6); }
                else if (rest.starts_with("sshort")) { s.mem_bytes = 2; s.mem_signed = true; rest.remove_prefix(6); }
                else if (rest.starts_with("short")) { s.mem_bytes = 2; s.mem_signed = false; rest.remove_prefix(5); }
                else if (rest.starts_with("byte")) { s.mem_bytes = 1; s.mem_signed = false; rest.remove_prefix(4); }
                else matched = false;
                if (matched)
                {
                    if (rest == "_d16") { s.mem_d16 = true; }
                    else if (rest == "_d16_hi") { s.mem_d16 = true; s.mem_d16_hi = true; }
                    else if (!rest.empty()) { matched = false; }
                }
                if (matched)
                {
                    t.buffer_sub = !global;
                    t.global_sub = global;
                    t.buffer_load = is_load;
                    t.mem_bytes = s.mem_bytes;
                    t.mem_signed = s.mem_signed;
                    t.mem_d16 = s.mem_d16;
                    t.mem_d16_hi = s.mem_d16_hi;
                    return;
                }
            }

            // Typed loads/stores: [t]buffer_{load,store}_format[_d16][_hi]_{x,xy,xyz,xyzw}
            {
                const bool is_tbuf = name.starts_with("tbuffer_");
                std::string_view rest = is_tbuf ? name.substr(1) : name;
                LiftTraits s{};
                bool is_load = false;
                bool matched = true;
                if (rest.starts_with("buffer_load_format_")) { is_load = true; rest.remove_prefix(19); }
                else if (rest.starts_with("buffer_store_format_")) { rest.remove_prefix(20); }
                else matched = false;
                if (matched)
                {
                    if (rest.starts_with("d16_hi_")) { s.mem_d16 = true; s.mem_d16_hi = true; rest.remove_prefix(7); }
                    else if (rest.starts_with("d16_")) { s.mem_d16 = true; rest.remove_prefix(4); }
                    if (rest == "x") s.fmt_channels = 1;
                    else if (rest == "xy") s.fmt_channels = 2;
                    else if (rest == "xyz") s.fmt_channels = 3;
                    else if (rest == "xyzw") s.fmt_channels = 4;
                    else matched = false;
                }
                if (matched)
                {
                    t.buffer_format = true;
                    t.buffer_load = is_load;
                    t.tbuffer = is_tbuf;
                    t.mem_d16 = s.mem_d16;
                    t.mem_d16_hi = s.mem_d16_hi;
                    t.fmt_channels = s.fmt_channels;
                }
            }
        }

        constexpr void deriveImageTraits(std::string_view name, LiftTraits& t) noexcept
        {
            uint16_t flags = 0;
            if (name.starts_with("image_sample") && parseMimgSuffix(name.substr(12), flags))
            {
                t.image_sample = true;
                t.mimg_flags = flags;
                return;
            }
            flags = 0;
            if (name.starts_with("image_gather4") && !name.starts_with("image_gather4h") &&
                parseMimgSuffix(name.substr(13), flags) && (flags & mimg_flag::deriv) == 0u)
            {
                t.image_gather4 = true;
                t.mimg_flags = flags;
                return;
            }
            if (name.starts_with("image_atomic_"))
            {
                t.image_atomic = true;
                // The image path declares R32ui/R32i views only, so the float kinds stay unsupported there.
                t.atomic_known = parseAtomicKind(name.substr(13), t.atomic) && t.atomic <= AtomicKind::dec;
            }
        }

        // e.g. "ds_or_rtn_b32" -> rtn + "or_b32", "ds_min_u32" -> "min_u32".
        constexpr void deriveDsTraits(std::string_view name, LiftTraits& t) noexcept
        {
            struct DsAtomicEntry
            {
                std::string_view stem;
                AtomicKind kind;
            };
            constexpr DsAtomicEntry kDsAtomics[] = {
                {"add_u32", AtomicKind::add},  {"sub_u32", AtomicKind::sub},  {"and_b32", AtomicKind::and_},
                {"or_b32", AtomicKind::or_},   {"xor_b32", AtomicKind::xor_}, {"min_u32", AtomicKind::umin},
                {"max_u32", AtomicKind::umax}, {"min_i32", AtomicKind::smin}, {"max_i32", AtomicKind::smax},
                {"inc_u32", AtomicKind::inc},  {"dec_u32", AtomicKind::dec},  {"wrxchg_b32", AtomicKind::swap},
            };
            if (!name.starts_with("ds_"))
            {
                return;
            }
            {
                // Sub-dword LDS access: ds_read_{u,i}{8,16}[_d16[_hi]] and ds_write_b{8,16}[_d16_hi].
                std::string_view sub = name.substr(3);
                LiftTraits s{};
                bool matched = true;
                if (sub.starts_with("read_u8")) { s.ds_sub_load = true; s.mem_bytes = 1; sub.remove_prefix(7); }
                else if (sub.starts_with("read_i8")) { s.ds_sub_load = true; s.mem_bytes = 1; s.mem_signed = true; sub.remove_prefix(7); }
                else if (sub.starts_with("read_u16")) { s.ds_sub_load = true; s.mem_bytes = 2; sub.remove_prefix(8); }
                else if (sub.starts_with("read_i16")) { s.ds_sub_load = true; s.mem_bytes = 2; s.mem_signed = true; sub.remove_prefix(8); }
                else if (sub.starts_with("write_b8")) { s.mem_bytes = 1; sub.remove_prefix(8); }
                else if (sub.starts_with("write_b16")) { s.mem_bytes = 2; sub.remove_prefix(9); }
                else matched = false;
                if (matched)
                {
                    if (sub == "_d16") { s.mem_d16 = true; matched = s.ds_sub_load; }
                    else if (sub == "_d16_hi") { s.mem_d16 = true; s.mem_d16_hi = true; }
                    else if (!sub.empty()) { matched = false; }
                }
                if (matched)
                {
                    t.ds_sub = true;
                    t.ds_sub_load = s.ds_sub_load;
                    t.mem_bytes = s.mem_bytes;
                    t.mem_signed = s.mem_signed;
                    t.mem_d16 = s.mem_d16;
                    t.mem_d16_hi = s.mem_d16_hi;
                    return;
                }
            }
            const std::string_view rest = name.substr(3);
            const size_t p = rest.find("_rtn");
            const bool rtn = p != std::string_view::npos;
            // stem == rest with its first "_rtn" removed
            auto stem_is = [&](std::string_view s) {
                if (!rtn) return rest == s;
                return s.size() + 4 == rest.size() && s.substr(0, p) == rest.substr(0, p) &&
                       s.substr(p) == rest.substr(p + 4);
            };
            for (const auto& e : kDsAtomics)
            {
                if (stem_is(e.stem) && (rtn || e.kind != AtomicKind::swap))
                {
                    t.ds_atomic = true;
                    t.ds_atomic_rtn = rtn;
                    t.atomic = e.kind;
                    return;
                }
            }
        }

        constexpr LiftTraits deriveLiftTraits(std::string_view name) noexcept
        {
            LiftTraits t{};
            t.scalar = name.starts_with("s_");
            t.vector = name.starts_with("v_");
            t.vcmp = parseVcmpName(name, t.cmpx, t.pred, t.ctype);
            if (!t.vcmp)
            {
                t.cmpx = false;
                t.scmp = parseScmpName(name, t.cmpk, t.pred, t.ctype);
            }
            if (name.starts_with("global_"))
            {
                if (name.ends_with("x4")) t.global_dwords = 4;
                else if (name.ends_with("x3")) t.global_dwords = 3;
                else if (name.ends_with("x2")) t.global_dwords = 2;
            }
            if (name.starts_with("global_atomic_") || name.starts_with("buffer_atomic_"))
            {
                std::string_view k = name.substr(14);
                t.mem_bytes = 4;
                if (k.ends_with("_x2"))
                {
                    t.mem_bytes = 8;
                    k.remove_suffix(3);
                }
                t.mem_atomic = parseAtomicKind(k, t.atomic);
            }
            deriveBufferTraits(name, t);
            deriveImageTraits(name, t);
            deriveDsTraits(name, t);
            constexpr std::string_view kOpselOpcodes[] = {
                "v_mad_i16",         "v_mad_u16",         "v_fma_f16",       "v_alignbit_b32",       "v_alignbyte_b32",
                "v_div_fixup_f16",   "v_interp_p2_f16",   "v_cvt_pknorm_i16_f16", "v_cvt_pknorm_u16_f16", "v_mad_u32_u16",
                "v_mad_i32_i16",     "v_min3_f16",        "v_min3_i16",      "v_min3_u16",           "v_max3_f16",
                "v_max3_i16",        "v_max3_u16",        "v_med3_f16",      "v_med3_i16",           "v_med3_u16",
                "v_pack_b32_f16",    "v_add_nc_u16",      "v_sub_nc_u16",    "v_add_nc_i16",         "v_sub_nc_i16",
                "v_mul_lo_u16",      "v_lshlrev_b16",     "v_lshrrev_b16",   "v_ashrrev_i16",        "v_max_u16",
                "v_max_i16",         "v_min_u16",         "v_min_i16",
                // OPSEL[1:0] encode FI and BOUND_CTRL here.
                "v_permlane16_b32",  "v_permlanex16_b32",
            };
            for (const auto n : kOpselOpcodes)
            {
                t.vop3_opsel = t.vop3_opsel || n == name;
            }
            return t;
        }

        // One constant evaluation per opcode keeps each within Clang's constexpr step limit.
        template <size_t I>
        constexpr LiftTraits kDerivedLiftTraits = deriveLiftTraits(gfx10::kOpcodeNames[I]);

        template <size_t... Is>
        constexpr std::array<LiftTraits, gfx10::kOpIdCount> buildLiftTraits(std::index_sequence<Is...>) noexcept
        {
            return {kDerivedLiftTraits<Is>...};
        }

        constexpr std::array<LiftTraits, gfx10::kOpIdCount> kLiftTraits =
            buildLiftTraits(std::make_index_sequence<gfx10::kOpIdCount>{});

        const LiftTraits& liftTraitsOf(gfx10::OpId id) noexcept
        {
            return kLiftTraits[static_cast<size_t>(id)];
        }

        void trackRef(const ValueRef& ref, Program& prog) noexcept
        {
            const uint32_t span = std::max<uint32_t>(1u, ref.dwords);
            if (ref.type == ValueRef::Kind::vgpr)
            {
                prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ref.reg) + span - 1u);
            }
            else if (ref.type == ValueRef::Kind::sgpr)
            {
                prog.max_sgpr = std::max(prog.max_sgpr, static_cast<uint32_t>(ref.reg) + span - 1u);
            }
            else if (ref.isExec())
            {
                prog.uses_exec_mask = true;
            }
        }

        bool isDsOp(OpKind op) noexcept
        {
            switch (op)
            {
            case OpKind::ds_write_b32:
            case OpKind::ds_read_b32:
            case OpKind::ds_write2_b32:
            case OpKind::ds_read2_b32:
            case OpKind::ds_write2st64_b32:
            case OpKind::ds_read2st64_b32:
            case OpKind::ds_write_b64:
            case OpKind::ds_read_b64:
            case OpKind::ds_write_b128:
            case OpKind::ds_read_b128:
            case OpKind::ds_add_u32:
            case OpKind::ds_add_rtn_u32:
            case OpKind::ds_atomic:
            case OpKind::ds_atomic_rtn:
            case OpKind::ds_write_b16:
            case OpKind::ds_write_b8:
            case OpKind::ds_read_sub:
            case OpKind::ds_write2_b64:
            case OpKind::ds_write2st64_b64:
            case OpKind::ds_read2_b64:
            case OpKind::ds_read2st64_b64:
            case OpKind::ds_cmpst_rtn_b32:
                return true;
            default:
                return false;
            }
        }

        bool isGlobalOp(OpKind op) noexcept
        {
            return op == OpKind::global_load || op == OpKind::global_store || op == OpKind::global_load_sub ||
                   op == OpKind::global_store_sub || op == OpKind::global_atomic;
        }

        bool isMubufOp(OpKind op) noexcept
        {
            switch (op)
            {
            case OpKind::buffer_load:
            case OpKind::buffer_store:
            case OpKind::buffer_atomic_add:
            case OpKind::buffer_atomic_sub:
            case OpKind::buffer_atomic_and:
            case OpKind::buffer_atomic_or:
            case OpKind::buffer_atomic_xor:
            case OpKind::buffer_atomic_umin:
            case OpKind::buffer_atomic_umax:
            case OpKind::buffer_atomic_smin:
            case OpKind::buffer_atomic_smax:
            case OpKind::buffer_atomic_swap:
            case OpKind::buffer_atomic_cmpswap:
            case OpKind::buffer_atomic_inc:
            case OpKind::buffer_atomic_dec:
            case OpKind::buffer_atomic:
            case OpKind::buffer_load_sub:
            case OpKind::buffer_store_sub:
            case OpKind::buffer_load_format:
            case OpKind::buffer_store_format:
                return true;
            default:
                return false;
            }
        }

        bool isImageOp(OpKind op) noexcept
        {
            switch (op)
            {
            case OpKind::image_load:
            case OpKind::image_store:
            case OpKind::image_load_mip:
            case OpKind::image_store_mip:
            case OpKind::image_sample:
            case OpKind::image_gather4:
            case OpKind::image_get_lod:
            case OpKind::image_get_resinfo:
            case OpKind::image_atomic:
            case OpKind::image_bvh_intersect_ray:
                return true;
            default:
                return false;
            }
        }

        void trackInstRegs(const Instruction& ins, Program& prog) noexcept
        {
            trackRef(ins.dst, prog);
            trackRef(ins.sdst, prog);
            for (uint8_t i = 0; i < ins.src_count; ++i)
            {
                trackRef(ins.src[i], prog);
            }
            if (ins.op == OpKind::s_getpc_b64)
            {
                prog.uses_getpc = true;
            }
            if (ins.op == OpKind::s_swappc_b64)
            {
                prog.uses_swappc = true;
            }
            if (ins.op == OpKind::exp_export)
            {
                prog.uses_exports = true;
                for (uint32_t i = 0; i < 4u; ++i)
                {
                    if (((ins.exp_en >> i) & 1u) != 0u)
                    {
                        const uint32_t slot = ins.exp_compr ? i / 2u : i;
                        prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ins.exp_vsrc[slot]));
                    }
                }
            }
            if (ins.op >= OpKind::interp_p1_f32 && ins.op <= OpKind::interp_p2_f16)
            {
                prog.uses_interp = true;
            }
            if (ins.op == OpKind::v_readfirstlane_b32)
            {
                prog.uses_subgroup_broadcast = true;
            }
            if (isGlobalOp(ins.op))
            {
                const uint32_t dw = std::max<uint32_t>(1u, ins.data_dwords);
                // saddr off: vaddr is a 64-bit address in a VGPR pair.
                prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ins.vaddr) + (ins.saddr >= 106u ? 1u : 0u));
                prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ins.vdata) + dw - 1u);
                if (ins.saddr < 106u)
                {
                    prog.max_sgpr = std::max(prog.max_sgpr, static_cast<uint32_t>(ins.saddr) + 1u);
                }
            }
            if (ins.op == OpKind::s_load || ins.op == OpKind::s_buffer_load)
            {
                const uint32_t dw = std::max<uint32_t>(1u, ins.data_dwords);
                if (ins.sdata < 106u)
                {
                    prog.max_sgpr = std::max(prog.max_sgpr, static_cast<uint32_t>(ins.sdata) + dw - 1u);
                }
                if (ins.sbase < 106u)
                {
                    const uint32_t base_span = (ins.op == OpKind::s_buffer_load) ? 4u : 2u;
                    prog.max_sgpr = std::max(prog.max_sgpr, static_cast<uint32_t>(ins.sbase) + base_span - 1u);
                }
            }
            if (isMubufOp(ins.op))
            {
                const uint32_t dw = std::max<uint32_t>(1u, ins.data_dwords);
                const uint32_t addr_span = (ins.mubuf_offen && ins.mubuf_idxen) ? 2u : 1u;
                if (ins.mubuf_offen || ins.mubuf_idxen)
                {
                    prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ins.vaddr) + addr_span - 1u);
                }
                prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ins.vdata) + dw - 1u);
                if (ins.srsrc < 106u)
                {
                    prog.max_sgpr = std::max(prog.max_sgpr, static_cast<uint32_t>(ins.srsrc) + 3u);
                }
            }
            if (isImageOp(ins.op))
            {
                prog.uses_images = true;
                const uint32_t dw = std::max<uint32_t>(1u, ins.data_dwords);
                prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ins.vdata) + dw - 1u);
                for (uint32_t c = 0; c < ins.mimg_addr_count; ++c)
                {
                    prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ins.mimg_addr_regs[c]));
                }
                if (ins.srsrc < 106u)
                {
                    prog.max_sgpr = std::max(prog.max_sgpr, static_cast<uint32_t>(ins.srsrc) + 7u);
                }
            }
            if (ins.op == OpKind::ds_swizzle_b32 || ins.op == OpKind::ds_permute_b32 ||
                ins.op == OpKind::ds_bpermute_b32)
            {
                prog.max_vgpr = std::max({prog.max_vgpr, static_cast<uint32_t>(ins.vaddr),
                                          static_cast<uint32_t>(ins.vdata), static_cast<uint32_t>(ins.vdst)});
            }
            if (isDsOp(ins.op))
            {
                prog.uses_lds = true;
                const uint32_t dw = std::max<uint32_t>(1u, ins.data_dwords);
                prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ins.vaddr));
                if (ins.op == OpKind::ds_write_b32 || ins.op == OpKind::ds_write_b64 ||
                    ins.op == OpKind::ds_write_b128 || ins.op == OpKind::ds_add_u32 ||
                    ins.op == OpKind::ds_add_rtn_u32 || ins.op == OpKind::ds_atomic ||
                    ins.op == OpKind::ds_atomic_rtn || ins.op == OpKind::ds_write_b16 ||
                    ins.op == OpKind::ds_write_b8)
                {
                    prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ins.vdata) + dw - 1u);
                }
                if (ins.op == OpKind::ds_write2_b32 || ins.op == OpKind::ds_write2st64_b32)
                {
                    prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ins.vdata));
                    prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ins.vdata1));
                }
                if (ins.op == OpKind::ds_write2_b64 || ins.op == OpKind::ds_write2st64_b64 ||
                    ins.op == OpKind::ds_cmpst_rtn_b32)
                {
                    prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ins.vdata) + dw - 1u);
                    prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ins.vdata1) + dw - 1u);
                }
                if (ins.op == OpKind::ds_read_b32 || ins.op == OpKind::ds_read2_b32 ||
                    ins.op == OpKind::ds_read2st64_b32 || ins.op == OpKind::ds_read_b64 ||
                    ins.op == OpKind::ds_read_b128 || ins.op == OpKind::ds_add_rtn_u32 ||
                    ins.op == OpKind::ds_atomic_rtn || ins.op == OpKind::ds_read_sub ||
                    ins.op == OpKind::ds_read2_b64 || ins.op == OpKind::ds_read2st64_b64 ||
                    ins.op == OpKind::ds_cmpst_rtn_b32)
                {
                    prog.max_vgpr = std::max(prog.max_vgpr, static_cast<uint32_t>(ins.vdst) + dw - 1u);
                }
            }
            if (ins.updates_exec ||
                ins.op == OpKind::s_and_saveexec || ins.op == OpKind::s_or_saveexec ||
                ins.op == OpKind::s_xor_saveexec || ins.op == OpKind::s_andn2_saveexec ||
                ins.op == OpKind::s_orn2_saveexec || ins.op == OpKind::s_nand_saveexec ||
                ins.op == OpKind::s_nor_saveexec || ins.op == OpKind::s_xnor_saveexec ||
                ins.op == OpKind::s_andn1_saveexec || ins.op == OpKind::s_orn1_saveexec)
            {
                prog.uses_exec_mask = true;
            }
        }

        bool liftSingle(const gfx10::Instruction& g, Instruction& out, std::string* error)
        {
            out = {};
            out.source_offset = g.offset_bytes;
            out.clamp = g.clamp;
            out.omod = g.omod;
            out.simm = g.simm;
            out.has_sdwa = g.has_sdwa;
            out.sdwa_dst_sel = g.sdwa_dst_sel;
            out.sdwa_dst_unused = g.sdwa_dst_unused;
            out.sdwa_src_sel = {g.sdwa_src0_sel, g.sdwa_src1_sel};
            out.sdwa_src_sext = {g.sdwa_src0_sext, g.sdwa_src1_sext};
            out.vop3_opsel = liftTraitsOf(g.id).vop3_opsel ? g.vop3_opsel : uint8_t{0};
            out.vop3p_opsel = g.vop3p_opsel;
            out.vop3p_opsel_hi = g.vop3p_opsel_hi;
            out.vop3p_neg_lo = g.vop3p_neg_lo;
            out.vop3p_neg_hi = g.vop3p_neg_hi;
            out.has_dpp16 = g.has_dpp16;
            out.has_dpp8 = g.has_dpp8;
            out.dpp_ctrl = g.dpp_ctrl;
            out.dpp_fi = g.dpp_fi;
            out.dpp_bound_ctrl = g.dpp_bound_ctrl;
            out.dpp_bank_mask = g.dpp_bank_mask;
            out.dpp_row_mask = g.dpp_row_mask;
            out.dpp8_sel = g.dpp8_sel;

            using gfx10::OpId;
            const std::string_view name = g.name; // diagnostics only
            const LiftTraits& traits = liftTraitsOf(g.id);

            switch (g.id)
            {
            case OpId::s_nop:
            case OpId::s_waitcnt:
            case OpId::s_waitcnt_depctr:
            case OpId::s_clause:
            case OpId::s_wait_idle:
            case OpId::s_inst_prefetch:
            case OpId::s_waitcnt_vscnt:
            {
                // s_waitcnt_vscnt null, 0 orders prior vector stores before subsequent cross-workgroup atomics.
                if ((static_cast<uint32_t>(g.simm) & 0x3Fu) == 0u)
                {
                    out.op = OpKind::wait_vscnt;
                }
                else
                {
                    out.op = OpKind::nop;
                }
                return true;
            }
            case OpId::s_waitcnt_vmcnt:
            case OpId::s_waitcnt_expcnt:
            case OpId::s_waitcnt_lgkmcnt:
            case OpId::s_setreg_imm32_b32:
            case OpId::s_setreg_b32:
            case OpId::s_ttracedata_imm:
            case OpId::s_ttracedata:
            case OpId::s_round_mode:
            case OpId::s_denorm_mode:
            case OpId::s_sleep:
            case OpId::s_setprio:
            case OpId::s_icache_inv:
            case OpId::s_version:
            case OpId::s_code_end:
            case OpId::v_nop:
            case OpId::v_pipeflush:
            case OpId::v_clrexcp:
            case OpId::ds_nop:
            {
                out.op = OpKind::nop;
                return true;
            }
            case OpId::s_endpgm:
            case OpId::s_endpgm_saved:
            case OpId::s_endpgm_ordered_ps_done:
            {
                out.op = OpKind::endpgm;
                return true;
            }
            case OpId::s_barrier:
            {
                out.op = OpKind::barrier;
                return true;
            }
            case OpId::s_sendmsg:
            case OpId::s_sendmsghalt:
            {
                out.op = OpKind::s_sendmsg;
                out.src[0] = ValueRef::makeImm(static_cast<uint32_t>(g.simm) & 0xFFFFu);
                out.src_count = 1;
                return true;
            }
            case OpId::s_swappc_b64:
            {
                out.op = OpKind::s_swappc_b64;
                out.dst = ValueRef::fromGfx10(g.dst);
                return true;
            }
            case OpId::exp:
            {
                const uint32_t w0 = g.words[0];
                const uint32_t w1 = g.words[1];
                out.op = OpKind::exp_export;
                out.exp_en = static_cast<uint8_t>(w0 & 0xFu);
                out.exp_tgt = static_cast<uint8_t>((w0 >> 4) & 0x3Fu);
                out.exp_compr = ((w0 >> 10) & 1u) != 0u;
                out.exp_done = ((w0 >> 11) & 1u) != 0u;
                out.exp_vm = ((w0 >> 12) & 1u) != 0u;
                for (uint32_t i = 0; i < 4u; ++i)
                {
                    out.exp_vsrc[i] = static_cast<uint8_t>((w1 >> (8u * i)) & 0xFFu);
                }
                return true;
            }
            case OpId::v_interp_p1_f32:
            case OpId::v_interp_p2_f32:
            case OpId::v_interp_mov_f32:
            {
                out.op = (g.id == OpId::v_interp_p1_f32)   ? OpKind::interp_p1_f32
                         : (g.id == OpId::v_interp_p2_f32) ? OpKind::interp_p2_f32
                                                            : OpKind::interp_mov_f32;
                out.dst = ValueRef::fromGfx10(g.dst);
                out.src[0] = ValueRef::fromGfx10(g.src[0]); // barycentric VGPR, or the P10/P20/P0 selector
                out.src_count = 1;
                out.interp_attr = static_cast<uint8_t>((static_cast<uint32_t>(g.simm) >> 2) & 0x3Fu);
                out.interp_chan = static_cast<uint8_t>(static_cast<uint32_t>(g.simm) & 3u);
                return true;
            }
            case OpId::v_interp_p1ll_f16:
            case OpId::v_interp_p1lv_f16:
            case OpId::v_interp_p2_f16:
            {
                out.op = (g.id == OpId::v_interp_p1ll_f16)   ? OpKind::interp_p1ll_f16
                         : (g.id == OpId::v_interp_p1lv_f16) ? OpKind::interp_p1lv_f16
                                                              : OpKind::interp_p2_f16;
                out.dst = ValueRef::fromGfx10(g.dst);
                // src0 is the attribute code {high[8], chan[7:6], attr[5:0]}; src1 the barycentric; src2 P0 / P1 result.
                const uint32_t attr_code = static_cast<uint32_t>(g.simm);
                out.interp_attr = static_cast<uint8_t>(attr_code & 0x3Fu);
                out.interp_chan = static_cast<uint8_t>((attr_code >> 6) & 3u);
                out.interp_high = ((attr_code >> 8) & 1u) != 0u;
                out.src[0] = ValueRef::fromGfx10(g.src[1]);
                out.src[1] = ValueRef::fromGfx10(g.src[2]);
                out.src_count = 2;
                return true;
            }
            case OpId::s_branch:
            {
                out.op = OpKind::branch;
                out.target_offset = computeBranchTarget(g);
                return true;
            }
            case OpId::s_cbranch_scc0:
            {
                out.op = OpKind::cbranch_scc0;
                out.target_offset = computeBranchTarget(g);
                return true;
            }
            case OpId::s_cbranch_scc1:
            {
                out.op = OpKind::cbranch_scc1;
                out.target_offset = computeBranchTarget(g);
                return true;
            }
            case OpId::s_cbranch_vccz:
            {
                out.op = OpKind::cbranch_vccz;
                out.target_offset = computeBranchTarget(g);
                return true;
            }
            case OpId::s_cbranch_vccnz:
            {
                out.op = OpKind::cbranch_vccnz;
                out.target_offset = computeBranchTarget(g);
                return true;
            }
            case OpId::s_cbranch_execz:
            {
                out.op = OpKind::cbranch_execz;
                out.target_offset = computeBranchTarget(g);
                return true;
            }
            case OpId::s_cbranch_execnz:
            {
                out.op = OpKind::cbranch_execnz;
                out.target_offset = computeBranchTarget(g);
                return true;
            }
            default:
                break;
            }

            if (g.enc == gfx10::Encoding::global)
            {
                const uint8_t dw = traits.global_dwords != 0 ? traits.global_dwords
                                                             : std::max<uint8_t>(1u, g.data_dwords);

                out.saddr = g.saddr;
                out.vaddr = g.vaddr;
                out.data_dwords = dw;
                out.simm = g.simm;
                out.glc = g.glc;

                if (g.is_atomic)
                {
                    if (!traits.mem_atomic)
                    {
                        return fail(error, "Unsupported GLOBAL instruction: " + std::string(name));
                    }
                    out.op = OpKind::global_atomic;
                    out.atomic = traits.atomic;
                    out.mem_bytes = traits.mem_bytes;
                    out.vdata = g.vdata;
                    out.data_dwords = std::max<uint8_t>(1u, g.data_dwords);
                    out.src[0] = ValueRef::makeVgpr(out.vdata, out.data_dwords);
                    out.src_count = 1;
                    if (g.dst.type == gfx10::Operand::Kind::vgpr)
                    {
                        out.vdst = static_cast<uint8_t>(g.dst.reg);
                        out.dst = ValueRef::makeVgpr(out.vdst, g.dst.dwords);
                    }
                    return true;
                }
                if (traits.global_sub)
                {
                    out.op = traits.buffer_load ? OpKind::global_load_sub : OpKind::global_store_sub;
                    out.mem_bytes = traits.mem_bytes;
                    out.mem_signed = traits.mem_signed;
                    out.mem_d16 = traits.mem_d16;
                    out.mem_d16_hi = traits.mem_d16_hi;
                    out.data_dwords = 1;
                    if (traits.buffer_load)
                    {
                        out.vdata = (g.dst.type == gfx10::Operand::Kind::vgpr) ? static_cast<uint8_t>(g.dst.reg) : g.vdata;
                        out.dst = ValueRef::makeVgpr(out.vdata, 1);
                    }
                    else
                    {
                        out.vdata = g.vdata;
                        out.src[0] = ValueRef::makeVgpr(out.vdata, 1);
                        out.src_count = 1;
                    }
                    return true;
                }
                if (g.id == OpId::global_load_dword_addtid || g.id == OpId::global_store_dword_addtid)
                {
                    return fail(error, "Unsupported GLOBAL instruction: " + std::string(name));
                }

                if (g.is_load)
                {
                    out.op = OpKind::global_load;
                    out.vdata = (g.dst.type == gfx10::Operand::Kind::vgpr)
                                    ? static_cast<uint8_t>(g.dst.reg)
                                    : g.vdata;
                    out.dst = ValueRef::makeVgpr(out.vdata, dw);
                    return true;
                }
                if (g.is_store)
                {
                    out.op = OpKind::global_store;
                    out.vdata = g.vdata;
                    out.src[0] = ValueRef::makeVgpr(out.vdata, dw);
                    out.src_count = 1;
                    return true;
                }
                return fail(error, "Unsupported GLOBAL instruction: " + std::string(name));
            }

            if (g.enc == gfx10::Encoding::smem)
            {
                if (g.info().has(gfx10::op_flag::smem_no_data))
                {
                    out.op = OpKind::nop;
                    return true;
                }
                switch (g.id)
                {
                case OpId::s_load_dword:
                case OpId::s_load_dwordx2:
                case OpId::s_load_dwordx4:
                case OpId::s_load_dwordx8:
                case OpId::s_load_dwordx16:
                {
                    out.op = OpKind::s_load;
                    out.sbase = g.sbase;
                    out.sdata = g.sdata;
                    out.simm = g.simm;
                    out.data_dwords = std::max<uint8_t>(1u, g.data_dwords);
                    out.dst = ValueRef::makeSgpr(out.sdata, out.data_dwords);
                    out.src[0] = ValueRef::makeSgpr(out.sbase, 2);
                    out.src[1] = (g.src_count >= 2) ? ValueRef::fromGfx10(g.src[1]) : ValueRef::makeImm(0u);
                    out.src_count = 2;
                    return true;
                }
                case OpId::s_buffer_load_dword:
                case OpId::s_buffer_load_dwordx2:
                case OpId::s_buffer_load_dwordx4:
                case OpId::s_buffer_load_dwordx8:
                case OpId::s_buffer_load_dwordx16:
                {
                    out.op = OpKind::s_buffer_load;
                    out.sbase = g.sbase;
                    out.sdata = g.sdata;
                    out.srsrc = g.sbase;
                    out.simm = g.simm;
                    out.data_dwords = std::max<uint8_t>(1u, g.data_dwords);
                    out.dst = ValueRef::makeSgpr(out.sdata, out.data_dwords);
                    out.src[0] = ValueRef::makeSgpr(out.sbase, 4);
                    out.src[1] = (g.src_count >= 2) ? ValueRef::fromGfx10(g.src[1]) : ValueRef::makeImm(0u);
                    out.src_count = 2;
                    return true;
                }
                default:
                    return fail(error, "Unsupported SMEM instruction: " + std::string(name));
                }
            }

            if (g.enc == gfx10::Encoding::mubuf || g.enc == gfx10::Encoding::mtbuf)
            {
                if (g.id == OpId::buffer_gl0_inv || g.id == OpId::buffer_gl1_inv)
                {
                    out.op = OpKind::nop;
                    return true;
                }
                if (g.mubuf_lds)
                {
                    return fail(error, "Unsupported MUBUF LDS-direct load: " + std::string(name));
                }
                out.vaddr = g.vaddr;
                out.vdata = g.vdata;
                out.srsrc = g.srsrc;
                out.saddr = g.srsrc;
                out.mubuf_offset = g.mubuf_offset;
                out.mubuf_offen = g.mubuf_offen;
                out.mubuf_idxen = g.mubuf_idxen;
                out.glc = g.glc;
                out.simm = static_cast<int32_t>(g.mubuf_offset);
                out.data_dwords = std::max<uint8_t>(1u, g.data_dwords);
                out.src[0] = ValueRef::makeVgpr(out.vaddr, (out.mubuf_offen && out.mubuf_idxen) ? 2 : 1);
                out.src[1] = ValueRef::makeSgpr(out.srsrc, 4);
                out.src[2] = (g.src_count >= 3) ? ValueRef::fromGfx10(g.src[2]) : ValueRef::makeImm(0u);
                out.src_count = 3;

                switch (g.id)
                {
                case OpId::buffer_load_dword:
                case OpId::buffer_load_dwordx2:
                case OpId::buffer_load_dwordx3:
                case OpId::buffer_load_dwordx4:
                {
                    out.op = OpKind::buffer_load;
                    out.dst = ValueRef::makeVgpr(out.vdata, out.data_dwords);
                    return true;
                }
                case OpId::buffer_store_dword:
                case OpId::buffer_store_dwordx2:
                case OpId::buffer_store_dwordx3:
                case OpId::buffer_store_dwordx4:
                {
                    out.op = OpKind::buffer_store;
                    return true;
                }
                case OpId::buffer_atomic_add: out.op = OpKind::buffer_atomic_add; out.data_dwords = 1; return true;
                case OpId::buffer_atomic_sub: out.op = OpKind::buffer_atomic_sub; out.data_dwords = 1; return true;
                case OpId::buffer_atomic_and: out.op = OpKind::buffer_atomic_and; out.data_dwords = 1; return true;
                case OpId::buffer_atomic_or: out.op = OpKind::buffer_atomic_or; out.data_dwords = 1; return true;
                case OpId::buffer_atomic_xor: out.op = OpKind::buffer_atomic_xor; out.data_dwords = 1; return true;
                case OpId::buffer_atomic_umin: out.op = OpKind::buffer_atomic_umin; out.data_dwords = 1; return true;
                case OpId::buffer_atomic_umax: out.op = OpKind::buffer_atomic_umax; out.data_dwords = 1; return true;
                case OpId::buffer_atomic_smin: out.op = OpKind::buffer_atomic_smin; out.data_dwords = 1; return true;
                case OpId::buffer_atomic_smax: out.op = OpKind::buffer_atomic_smax; out.data_dwords = 1; return true;
                case OpId::buffer_atomic_swap: out.op = OpKind::buffer_atomic_swap; out.data_dwords = 1; return true;
                case OpId::buffer_atomic_cmpswap: out.op = OpKind::buffer_atomic_cmpswap; out.data_dwords = 2; return true;
                case OpId::buffer_atomic_inc: out.op = OpKind::buffer_atomic_inc; out.data_dwords = 1; return true;
                case OpId::buffer_atomic_dec: out.op = OpKind::buffer_atomic_dec; out.data_dwords = 1; return true;
                default: break;
                }
                if (traits.mem_atomic)
                {
                    out.op = OpKind::buffer_atomic;
                    out.atomic = traits.atomic;
                    out.mem_bytes = traits.mem_bytes;
                    return true;
                }

                if (traits.buffer_sub)
                {
                    out.op = traits.buffer_load ? OpKind::buffer_load_sub : OpKind::buffer_store_sub;
                    out.mem_bytes = traits.mem_bytes;
                    out.mem_signed = traits.mem_signed;
                    out.mem_d16 = traits.mem_d16;
                    out.mem_d16_hi = traits.mem_d16_hi;
                    out.data_dwords = 1;
                    if (traits.buffer_load)
                    {
                        out.dst = ValueRef::makeVgpr(out.vdata, 1);
                    }
                    return true;
                }
                if (traits.buffer_format)
                {
                    out.op = traits.buffer_load ? OpKind::buffer_load_format : OpKind::buffer_store_format;
                    out.mem_d16 = traits.mem_d16;
                    out.mem_d16_hi = traits.mem_d16_hi;
                    out.fmt_channels = traits.fmt_channels;
                    out.buf_fmt_static = traits.tbuffer;
                    out.buf_fmt = traits.tbuffer ? g.mtbuf_format : 0u;
                    out.data_dwords = out.mem_d16 ? static_cast<uint8_t>((out.fmt_channels + 1u) / 2u)
                                                  : out.fmt_channels;
                    if (traits.buffer_load)
                    {
                        out.dst = ValueRef::makeVgpr(out.vdata, out.data_dwords);
                    }
                    return true;
                }

                return fail(error, "Unsupported MUBUF/MTBUF instruction: " + std::string(name));
            }

            if (g.enc == gfx10::Encoding::mimg)
            {
                out.vaddr = g.vaddr;
                out.vdata = g.vdata;
                out.srsrc = g.srsrc;
                out.saddr = g.srsrc;
                out.data_dwords = std::max<uint8_t>(1u, g.data_dwords);
                out.mimg_dmask = g.mimg_dmask;
                out.mimg_dim = g.mimg_dim;
                out.mimg_unrm = g.mimg_unrm;
                out.mimg_a16 = g.mimg_a16;
                out.mimg_d16 = g.mimg_d16;
                out.mimg_nsa = g.mimg_nsa;
                out.mimg_ssamp = g.mimg_ssamp;
                out.glc = g.glc;
                out.mimg_addr_count = std::min<uint8_t>(g.mimg_addr_dwords, static_cast<uint8_t>(out.mimg_addr_regs.size()));
                for (uint8_t i = 0; i < out.mimg_addr_regs.size(); ++i)
                {
                    out.mimg_addr_regs[i] = static_cast<uint8_t>(g.vaddr + i);
                }
                if (g.mimg_nsa > 0u)
                {
                    // NSA: address dword i>0 comes from byte (i-1) of the trailing NSA dwords.
                    for (uint8_t i = 1; i < out.mimg_addr_regs.size(); ++i)
                    {
                        const size_t wi = 2u + (i - 1u) / 4u;
                        const uint32_t ew = (wi < g.word_count) ? g.words[wi] : 0u;
                        out.mimg_addr_regs[i] = static_cast<uint8_t>((ew >> (8u * ((i - 1u) % 4u))) & 0xFFu);
                    }
                }
                if (g.id == OpId::image_bvh_intersect_ray || g.id == OpId::image_bvh64_intersect_ray)
                {
                    out.op = OpKind::image_bvh_intersect_ray;
                    out.mimg_bvh64 = g.id == OpId::image_bvh64_intersect_ray;
                    out.data_dwords = 4;
                    out.dst = ValueRef::makeVgpr(out.vdata, 4);
                    return true;
                }
                if (g.mimg_r128)
                {
                    return fail(error, "Unsupported MIMG R128 (128-bit T#) form: " + std::string(name));
                }

                switch (g.id)
                {
                case OpId::image_store:
                {
                    out.op = OpKind::image_store;
                    return true;
                }
                case OpId::image_store_mip:
                {
                    out.op = OpKind::image_store_mip;
                    return true;
                }
                case OpId::image_load:
                case OpId::image_load_mip:
                {
                    out.op = (g.id == OpId::image_load) ? OpKind::image_load : OpKind::image_load_mip;
                    out.dst = ValueRef::makeVgpr(out.vdata, out.data_dwords);
                    return true;
                }
                case OpId::image_get_resinfo:
                {
                    out.op = OpKind::image_get_resinfo;
                    out.dst = ValueRef::makeVgpr(out.vdata, out.data_dwords);
                    return true;
                }
                case OpId::image_get_lod:
                {
                    out.op = OpKind::image_get_lod;
                    out.dst = ValueRef::makeVgpr(out.vdata, out.data_dwords);
                    return true;
                }
                default:
                    break;
                }
                if (traits.image_sample || traits.image_gather4)
                {
                    out.op = traits.image_sample ? OpKind::image_sample : OpKind::image_gather4;
                    out.mimg_flags = traits.mimg_flags;
                    out.dst = ValueRef::makeVgpr(out.vdata, out.data_dwords);
                    return true;
                }
                if (traits.image_atomic)
                {
                    if (!traits.atomic_known)
                    {
                        return fail(error, "Unsupported MIMG atomic: " + std::string(name));
                    }
                    out.op = OpKind::image_atomic;
                    out.atomic = traits.atomic;
                    out.data_dwords = (traits.atomic == AtomicKind::cmpswap) ? 2 : 1;
                    if (out.glc)
                    {
                        out.dst = ValueRef::makeVgpr(out.vdata, 1);
                    }
                    return true;
                }
                return fail(error, "Unsupported MIMG instruction: " + std::string(name));
            }

            if (g.enc == gfx10::Encoding::ds)
            {
                out.vaddr = g.vaddr;
                out.vdata = g.vdata;
                out.vdata1 = g.vdata1;
                out.vdst = (g.dst.type == gfx10::Operand::Kind::vgpr)
                               ? static_cast<uint8_t>(g.dst.reg)
                               : g.vdst;
                out.ds_offset0 = g.ds_offset0;
                out.ds_offset1 = g.ds_offset1;
                out.data_dwords = std::max<uint8_t>(1u, g.data_dwords);

                switch (g.id)
                {
                case OpId::ds_write_b32: out.op = OpKind::ds_write_b32; out.data_dwords = 1; return true;
                case OpId::ds_read_b32: out.op = OpKind::ds_read_b32; out.data_dwords = 1; return true;
                case OpId::ds_write2_b32: out.op = OpKind::ds_write2_b32; out.data_dwords = 2; return true;
                case OpId::ds_read2_b32: out.op = OpKind::ds_read2_b32; out.data_dwords = 2; return true;
                case OpId::ds_write2st64_b32: out.op = OpKind::ds_write2st64_b32; out.data_dwords = 2; return true;
                case OpId::ds_read2st64_b32: out.op = OpKind::ds_read2st64_b32; out.data_dwords = 2; return true;
                case OpId::ds_write_b64: out.op = OpKind::ds_write_b64; out.data_dwords = 2; return true;
                case OpId::ds_read_b64: out.op = OpKind::ds_read_b64; out.data_dwords = 2; return true;
                case OpId::ds_write_b128: out.op = OpKind::ds_write_b128; out.data_dwords = 4; return true;
                case OpId::ds_read_b128: out.op = OpKind::ds_read_b128; out.data_dwords = 4; return true;
                case OpId::ds_add_u32: out.op = OpKind::ds_add_u32; out.data_dwords = 1; return true;
                case OpId::ds_add_rtn_u32: out.op = OpKind::ds_add_rtn_u32; out.data_dwords = 1; return true;
                case OpId::ds_write_b16: out.op = OpKind::ds_write_b16; out.data_dwords = 1; return true;
                case OpId::ds_write_b8: out.op = OpKind::ds_write_b8; out.data_dwords = 1; return true;
                case OpId::ds_swizzle_b32: out.op = OpKind::ds_swizzle_b32; out.data_dwords = 1; return true;
                case OpId::ds_permute_b32: out.op = OpKind::ds_permute_b32; out.data_dwords = 1; return true;
                case OpId::ds_bpermute_b32: out.op = OpKind::ds_bpermute_b32; out.data_dwords = 1; return true;
                case OpId::ds_write2_b64: out.op = OpKind::ds_write2_b64; out.data_dwords = 2; return true;
                case OpId::ds_write2st64_b64: out.op = OpKind::ds_write2st64_b64; out.data_dwords = 2; return true;
                case OpId::ds_read2_b64: out.op = OpKind::ds_read2_b64; out.data_dwords = 4; return true;
                case OpId::ds_read2st64_b64: out.op = OpKind::ds_read2st64_b64; out.data_dwords = 4; return true;
                case OpId::ds_cmpst_rtn_b32: out.op = OpKind::ds_cmpst_rtn_b32; out.data_dwords = 1; return true;
                default: break;
                }
                if (traits.ds_sub)
                {
                    // b8/b16 stores without _d16_hi were matched above.
                    out.op = traits.ds_sub_load ? OpKind::ds_read_sub
                                                : (traits.mem_bytes == 2u ? OpKind::ds_write_b16 : OpKind::ds_write_b8);
                    out.mem_bytes = traits.mem_bytes;
                    out.mem_signed = traits.mem_signed;
                    out.mem_d16 = traits.mem_d16;
                    out.mem_d16_hi = traits.mem_d16_hi;
                    out.data_dwords = 1;
                    return true;
                }
                if (traits.ds_atomic)
                {
                    out.op = traits.ds_atomic_rtn ? OpKind::ds_atomic_rtn : OpKind::ds_atomic;
                    out.atomic = traits.atomic;
                    out.data_dwords = 1;
                    return true;
                }
                return fail(error, "Unsupported DS instruction: " + std::string(name));
            }

            if (traits.vcmp)
            {
                out.op = OpKind::v_cmp;
                out.pred = traits.pred;
                out.ctype = traits.ctype;
                out.updates_exec = traits.cmpx;
                if (traits.cmpx)
                {
                    out.sdst = ValueRef::makeExec();
                }
                else if (g.sdst.type != gfx10::Operand::Kind::none)
                {
                    out.sdst = ValueRef::fromGfx10(g.sdst);
                }
                else if (g.dst.type != gfx10::Operand::Kind::none)
                {
                    out.sdst = ValueRef::fromGfx10(g.dst);
                }
                else
                {
                    out.sdst = ValueRef::makeVcc();
                }
                out.src[0] = ValueRef::fromGfx10(g.src[0]);
                out.src[1] = ValueRef::fromGfx10(g.src[1]);
                out.src_count = 2;
                return true;
            }

            if (traits.scmp)
            {
                out.op = OpKind::s_cmp;
                out.pred = traits.pred;
                out.ctype = traits.ctype;
                if (traits.cmpk)
                {
                    const ValueRef lhs = (g.src_count > 0 && g.src[0].type != gfx10::Operand::Kind::none)
                                              ? ValueRef::fromGfx10(g.src[0])
                                              : pickScalarDst(g);
                    const int16_t raw16 = (g.word_count >= 1 && g.words[0] != 0)
                                              ? static_cast<int16_t>(g.words[0] & 0xFFFFu)
                                              : static_cast<int16_t>(g.simm);
                    const uint32_t imm = (traits.ctype == CmpType::u32)
                                             ? static_cast<uint32_t>(static_cast<uint16_t>(raw16))
                                             : static_cast<uint32_t>(static_cast<int32_t>(raw16));
                    out.src[0] = lhs;
                    out.src[1] = ValueRef::makeImm(imm);
                    out.src_count = 2;
                }
                else
                {
                    out.src[0] = ValueRef::fromGfx10(g.src[0]);
                    out.src[1] = ValueRef::fromGfx10(g.src[1]);
                    out.src_count = 2;
                }
                return true;
            }

            if (g.enc == gfx10::Encoding::sopk)
            {
                const ValueRef dst = pickScalarDst(g);
                const int16_t raw16 = (g.word_count >= 1 && g.words[0] != 0)
                                          ? static_cast<int16_t>(g.words[0] & 0xFFFFu)
                                          : static_cast<int16_t>(g.simm);
                const uint32_t sext_imm = static_cast<uint32_t>(static_cast<int32_t>(raw16));
                out.dst = dst;
                switch (g.id)
                {
                case OpId::s_movk_i32:
                {
                    out.op = OpKind::s_mov;
                    out.src[0] = ValueRef::makeImm(sext_imm);
                    out.src_count = 1;
                    return true;
                }
                case OpId::s_cmovk_i32:
                {
                    out.op = OpKind::s_cmov;
                    out.src[0] = ValueRef::makeImm(sext_imm);
                    out.src_count = 1;
                    return true;
                }
                case OpId::s_addk_i32:
                {
                    out.op = OpKind::s_add_i32;
                    out.src[0] = dst;
                    out.src[1] = ValueRef::makeImm(sext_imm);
                    out.src_count = 2;
                    return true;
                }
                case OpId::s_mulk_i32:
                {
                    out.op = OpKind::s_mul_i32;
                    out.src[0] = dst;
                    out.src[1] = ValueRef::makeImm(sext_imm);
                    out.src_count = 2;
                    return true;
                }
                default:
                    return fail(error, "Unsupported SOPK instruction: " + std::string(name));
                }
            }

            if (traits.scalar)
            {
                out.dst = pickScalarDst(g);
                out.src_count = std::min<uint8_t>(g.src_count, 3u);
                for (uint8_t i = 0; i < out.src_count; ++i)
                {
                    out.src[i] = ValueRef::fromGfx10(g.src[i]);
                }

                switch (g.id)
                {
                case OpId::s_mov_b32: out.op = OpKind::s_mov; return true;
                case OpId::s_mov_b64: out.op = OpKind::s_mov_b64; return true;
                case OpId::s_cmov_b32:
                case OpId::s_cmov_b64: out.op = OpKind::s_cmov; return true;
                case OpId::s_cselect_b32:
                case OpId::s_cselect_b64: out.op = OpKind::s_cselect; return true;
                case OpId::s_not_b32:
                case OpId::s_not_b64: out.op = OpKind::s_not; return true;
                case OpId::s_abs_i32: out.op = OpKind::s_abs_i32; return true;
                case OpId::s_brev_b32: out.op = OpKind::s_brev; return true;
                case OpId::s_add_u32: out.op = OpKind::s_add_u32; return true;
                case OpId::s_sub_u32: out.op = OpKind::s_sub_u32; return true;
                case OpId::s_add_i32: out.op = OpKind::s_add_i32; return true;
                case OpId::s_sub_i32: out.op = OpKind::s_sub_i32; return true;
                case OpId::s_addc_u32: out.op = OpKind::s_addc_u32; return true;
                case OpId::s_subb_u32: out.op = OpKind::s_subb_u32; return true;
                case OpId::s_mul_i32: out.op = OpKind::s_mul_i32; return true;
                case OpId::s_mul_hi_u32: out.op = OpKind::s_mul_hi_u32; return true;
                case OpId::s_mul_hi_i32: out.op = OpKind::s_mul_hi_i32; return true;
                case OpId::s_min_i32: out.op = OpKind::s_min_i32; return true;
                case OpId::s_min_u32: out.op = OpKind::s_min_u32; return true;
                case OpId::s_max_i32: out.op = OpKind::s_max_i32; return true;
                case OpId::s_max_u32: out.op = OpKind::s_max_u32; return true;
                case OpId::s_and_b32:
                case OpId::s_and_b64: out.op = OpKind::s_and; return true;
                case OpId::s_or_b32:
                case OpId::s_or_b64: out.op = OpKind::s_or; return true;
                case OpId::s_xor_b32:
                case OpId::s_xor_b64: out.op = OpKind::s_xor; return true;
                case OpId::s_andn2_b32:
                case OpId::s_andn2_b64: out.op = OpKind::s_andn2; return true;
                case OpId::s_orn2_b32:
                case OpId::s_orn2_b64: out.op = OpKind::s_orn2; return true;
                case OpId::s_nand_b32:
                case OpId::s_nand_b64: out.op = OpKind::s_nand; return true;
                case OpId::s_nor_b32:
                case OpId::s_nor_b64: out.op = OpKind::s_nor; return true;
                case OpId::s_xnor_b32:
                case OpId::s_xnor_b64: out.op = OpKind::s_xnor; return true;
                case OpId::s_and_saveexec_b32:
                case OpId::s_and_saveexec_b64: out.op = OpKind::s_and_saveexec; return true;
                case OpId::s_or_saveexec_b32:
                case OpId::s_or_saveexec_b64: out.op = OpKind::s_or_saveexec; return true;
                case OpId::s_xor_saveexec_b32:
                case OpId::s_xor_saveexec_b64: out.op = OpKind::s_xor_saveexec; return true;
                case OpId::s_andn2_saveexec_b32:
                case OpId::s_andn2_saveexec_b64: out.op = OpKind::s_andn2_saveexec; return true;
                case OpId::s_orn2_saveexec_b32:
                case OpId::s_orn2_saveexec_b64: out.op = OpKind::s_orn2_saveexec; return true;
                case OpId::s_nand_saveexec_b32:
                case OpId::s_nand_saveexec_b64: out.op = OpKind::s_nand_saveexec; return true;
                case OpId::s_nor_saveexec_b32:
                case OpId::s_nor_saveexec_b64: out.op = OpKind::s_nor_saveexec; return true;
                case OpId::s_xnor_saveexec_b32:
                case OpId::s_xnor_saveexec_b64: out.op = OpKind::s_xnor_saveexec; return true;
                case OpId::s_andn1_saveexec_b32:
                case OpId::s_andn1_saveexec_b64: out.op = OpKind::s_andn1_saveexec; return true;
                case OpId::s_orn1_saveexec_b32:
                case OpId::s_orn1_saveexec_b64: out.op = OpKind::s_orn1_saveexec; return true;
                case OpId::s_lshl_b32: out.op = OpKind::s_lshl; return true;
                case OpId::s_lshr_b32: out.op = OpKind::s_lshr; return true;
                case OpId::s_ashr_i32: out.op = OpKind::s_ashr; return true;
                case OpId::s_lshl1_add_u32: out.op = OpKind::s_lshl1_add_u32; return true;
                case OpId::s_lshl2_add_u32: out.op = OpKind::s_lshl2_add_u32; return true;
                case OpId::s_lshl3_add_u32: out.op = OpKind::s_lshl3_add_u32; return true;
                case OpId::s_lshl4_add_u32: out.op = OpKind::s_lshl4_add_u32; return true;
                case OpId::s_bfe_u32: out.op = OpKind::s_bfe_u32; return true;
                case OpId::s_bfe_i32: out.op = OpKind::s_bfe_i32; return true;
                case OpId::s_bfm_b32: out.op = OpKind::s_bfm_b32; return true;
                case OpId::s_sext_i32_i8: out.op = OpKind::s_sext_i32_i8; return true;
                case OpId::s_sext_i32_i16: out.op = OpKind::s_sext_i32_i16; return true;
                case OpId::s_bcnt1_i32_b32: out.op = OpKind::s_bcnt1_i32_b32; return true;
                case OpId::s_ff1_i32_b32: out.op = OpKind::s_ff1_i32_b32; return true;
                case OpId::s_flbit_i32_b32: out.op = OpKind::s_flbit_i32_b32; return true;
                case OpId::s_bitcmp0_b32: out.op = OpKind::s_bitcmp0_b32; return true;
                case OpId::s_bitcmp1_b32: out.op = OpKind::s_bitcmp1_b32; return true;
                case OpId::s_bitset0_b32:
                case OpId::s_bitset1_b32:
                {
                    out.op = (g.id == OpId::s_bitset0_b32) ? OpKind::s_bitset0_b32 : OpKind::s_bitset1_b32;
                    out.src[1] = out.dst;
                    out.src_count = 2;
                    return true;
                }
                case OpId::s_wqm_b32:
                case OpId::s_wqm_b64: out.op = OpKind::s_wqm; return true;
                case OpId::s_bcnt1_i32_b64: out.op = OpKind::s_bcnt1_i32_b64; return true;
                case OpId::s_ff1_i32_b64: out.op = OpKind::s_ff1_i32_b64; return true;
                case OpId::s_andn2_wrexec_b32:
                case OpId::s_andn2_wrexec_b64: out.op = OpKind::s_andn2_wrexec; return true;
                case OpId::s_andn1_wrexec_b32:
                case OpId::s_andn1_wrexec_b64: out.op = OpKind::s_andn1_wrexec; return true;
                case OpId::s_getpc_b64:
                {
                    out.op = OpKind::s_getpc_b64;
                    out.simm = static_cast<int32_t>(g.offset_bytes + 4u * g.word_count);
                    return true;
                }
                case OpId::s_lshl_b64: out.op = OpKind::s_lshl_b64; return true;
                case OpId::s_lshr_b64: out.op = OpKind::s_lshr_b64; return true;
                case OpId::s_bfm_b64: out.op = OpKind::s_bfm_b64; return true;
                case OpId::s_setpc_b64:
                {
                    // A far jump resolved at decode time (s_getpc + s_add + s_setpc) is an ordinary branch.
                    if (g.far_jump_target)
                    {
                        out.op = OpKind::branch;
                        out.target_offset = *g.far_jump_target;
                        out.src_count = 0;
                        return true;
                    }
                    out.op = OpKind::s_setpc_b64;
                    return true;
                }
                default:
                    return fail(error, "Unsupported scalar instruction: " + std::string(name));
                }
            }

            if (traits.vector)
            {
                out.dst = ValueRef::fromGfx10(g.dst);
                out.sdst = ValueRef::fromGfx10(g.sdst);
                out.src_count = std::min<uint8_t>(g.src_count, 3u);
                for (uint8_t i = 0; i < out.src_count; ++i)
                {
                    out.src[i] = ValueRef::fromGfx10(g.src[i]);
                }

                switch (g.id)
                {
                // Special source fixups for VOP2 literal / implicit mask forms
                case OpId::v_cndmask_b32:
                {
                    out.op = OpKind::v_cndmask;
                    if (out.src_count < 3 || out.src[2].type == ValueRef::Kind::none)
                    {
                        out.src[2] = ValueRef::makeVcc();
                        out.src_count = 3;
                    }
                    return true;
                }
                case OpId::v_fmamk_f32:
                case OpId::v_madmk_f32:
                {
                    out.op = (g.id == OpId::v_fmamk_f32) ? OpKind::v_fma_f32 : OpKind::v_mad_f32;
                    if (out.src_count == 2 && g.has_literal)
                    {
                        out.src[2] = out.src[1];
                        out.src[1] = ValueRef::makeImm(g.literal);
                        out.src_count = 3;
                    }
                    return true;
                }
                case OpId::v_fmaak_f32:
                case OpId::v_madak_f32:
                {
                    out.op = (g.id == OpId::v_fmaak_f32) ? OpKind::v_fma_f32 : OpKind::v_mad_f32;
                    if (out.src_count == 2 && g.has_literal)
                    {
                        out.src[2] = ValueRef::makeImm(g.literal);
                        out.src_count = 3;
                    }
                    return true;
                }

                case OpId::v_fmamk_f16:
                {
                    out.op = OpKind::v_fma_f16;
                    if (out.src_count == 2 && g.has_literal)
                    {
                        out.src[2] = out.src[1];
                        out.src[1] = ValueRef::makeImm(g.literal);
                        out.src_count = 3;
                    }
                    return true;
                }
                case OpId::v_fmaak_f16:
                {
                    out.op = OpKind::v_fma_f16;
                    if (out.src_count == 2 && g.has_literal)
                    {
                        out.src[2] = ValueRef::makeImm(g.literal);
                        out.src_count = 3;
                    }
                    return true;
                }

                case OpId::v_mov_b32: out.op = OpKind::v_mov; return true;
                case OpId::v_add_f32: out.op = OpKind::v_add_f32; return true;
                case OpId::v_sub_f32: out.op = OpKind::v_sub_f32; return true;
                case OpId::v_subrev_f32: out.op = OpKind::v_subrev_f32; return true;
                case OpId::v_mul_f32: out.op = OpKind::v_mul_f32; return true;
                case OpId::v_mul_legacy_f32: out.op = OpKind::v_mul_legacy_f32; return true;
                case OpId::v_fma_f32: out.op = OpKind::v_fma_f32; return true;
                case OpId::v_mad_f32: out.op = OpKind::v_mad_f32; return true;
                case OpId::v_mad_legacy_f32: out.op = OpKind::v_mad_legacy_f32; return true;
                case OpId::v_fmac_f32: out.op = OpKind::v_fmac_f32; return true;
                case OpId::v_mac_f32: out.op = OpKind::v_mac_f32; return true;
                case OpId::v_mac_legacy_f32: out.op = OpKind::v_mac_legacy_f32; return true;
                case OpId::v_min_f32: out.op = OpKind::v_min_f32; return true;
                case OpId::v_max_f32: out.op = OpKind::v_max_f32; return true;
                case OpId::v_min3_f32: out.op = OpKind::v_min3_f32; return true;
                case OpId::v_max3_f32: out.op = OpKind::v_max3_f32; return true;
                case OpId::v_med3_f32: out.op = OpKind::v_med3_f32; return true;
                case OpId::v_trunc_f32: out.op = OpKind::v_trunc_f32; return true;
                case OpId::v_ceil_f32: out.op = OpKind::v_ceil_f32; return true;
                case OpId::v_floor_f32: out.op = OpKind::v_floor_f32; return true;
                case OpId::v_rndne_f32: out.op = OpKind::v_rndne_f32; return true;
                case OpId::v_fract_f32: out.op = OpKind::v_fract_f32; return true;
                case OpId::v_sqrt_f32: out.op = OpKind::v_sqrt_f32; return true;
                case OpId::v_rcp_f32:
                case OpId::v_rcp_iflag_f32: out.op = OpKind::v_rcp_f32; return true;
                case OpId::v_rsq_f32: out.op = OpKind::v_rsq_f32; return true;
                case OpId::v_exp_f32: out.op = OpKind::v_exp_f32; return true;
                case OpId::v_log_f32: out.op = OpKind::v_log_f32; return true;
                case OpId::v_sin_f32: out.op = OpKind::v_sin_f32; return true;
                case OpId::v_cos_f32: out.op = OpKind::v_cos_f32; return true;
                case OpId::v_ldexp_f32: out.op = OpKind::v_ldexp_f32; return true;

                case OpId::v_cvt_f32_i32: out.op = OpKind::v_cvt_f32_i32; return true;
                case OpId::v_cvt_f32_u32: out.op = OpKind::v_cvt_f32_u32; return true;
                case OpId::v_cvt_i32_f32: out.op = OpKind::v_cvt_i32_f32; return true;
                case OpId::v_cvt_u32_f32: out.op = OpKind::v_cvt_u32_f32; return true;
                case OpId::v_cvt_flr_i32_f32: out.op = OpKind::v_cvt_flr_i32_f32; return true;
                case OpId::v_cvt_rpi_i32_f32: out.op = OpKind::v_cvt_rpi_i32_f32; return true;
                case OpId::v_cvt_pkrtz_f16_f32: out.op = OpKind::v_cvt_pkrtz_f16_f32; return true;
                case OpId::v_cvt_f16_f32: out.op = OpKind::v_cvt_f16_f32; return true;
                case OpId::v_cvt_f32_f16: out.op = OpKind::v_cvt_f32_f16; return true;
                case OpId::v_pack_b32_f16: out.op = OpKind::v_pack_b32_f16; return true;
                case OpId::v_cvt_f32_ubyte0: out.op = OpKind::v_cvt_f32_ubyte0; return true;
                case OpId::v_cvt_f32_ubyte1: out.op = OpKind::v_cvt_f32_ubyte1; return true;
                case OpId::v_cvt_f32_ubyte2: out.op = OpKind::v_cvt_f32_ubyte2; return true;
                case OpId::v_cvt_f32_ubyte3: out.op = OpKind::v_cvt_f32_ubyte3; return true;
                case OpId::v_add_f16: out.op = OpKind::v_add_f16; return true;
                case OpId::v_sub_f16: out.op = OpKind::v_sub_f16; return true;
                case OpId::v_subrev_f16: out.op = OpKind::v_subrev_f16; return true;
                case OpId::v_mul_f16: out.op = OpKind::v_mul_f16; return true;
                case OpId::v_min_f16: out.op = OpKind::v_min_f16; return true;
                case OpId::v_max_f16: out.op = OpKind::v_max_f16; return true;
                case OpId::v_fma_f16: out.op = OpKind::v_fma_f16; return true;
                case OpId::v_fmac_f16: out.op = OpKind::v_fmac_f16; return true;
                case OpId::v_rcp_f16: out.op = OpKind::v_rcp_f16; return true;
                case OpId::v_rsq_f16: out.op = OpKind::v_rsq_f16; return true;
                case OpId::v_sqrt_f16: out.op = OpKind::v_sqrt_f16; return true;
                case OpId::v_exp_f16: out.op = OpKind::v_exp_f16; return true;
                case OpId::v_log_f16: out.op = OpKind::v_log_f16; return true;
                case OpId::v_sin_f16: out.op = OpKind::v_sin_f16; return true;
                case OpId::v_cos_f16: out.op = OpKind::v_cos_f16; return true;
                case OpId::v_trunc_f16: out.op = OpKind::v_trunc_f16; return true;
                case OpId::v_floor_f16: out.op = OpKind::v_floor_f16; return true;
                case OpId::v_ceil_f16: out.op = OpKind::v_ceil_f16; return true;
                case OpId::v_rndne_f16: out.op = OpKind::v_rndne_f16; return true;
                case OpId::v_ldexp_f16: out.op = OpKind::v_ldexp_f16; return true;
                case OpId::v_min3_f16: out.op = OpKind::v_min3_f16; return true;
                case OpId::v_max3_f16: out.op = OpKind::v_max3_f16; return true;
                case OpId::v_med3_f16: out.op = OpKind::v_med3_f16; return true;

                // 16-bit integer VALU
                case OpId::v_lshlrev_b16: out.op = OpKind::v_lshlrev_b16; return true;
                case OpId::v_lshrrev_b16: out.op = OpKind::v_lshrrev_b16; return true;
                case OpId::v_ashrrev_i16: out.op = OpKind::v_ashrrev_i16; return true;
                case OpId::v_add_nc_u16: out.op = OpKind::v_add_nc_u16; return true;
                case OpId::v_sub_nc_u16: out.op = OpKind::v_sub_nc_u16; return true;
                case OpId::v_add_nc_i16: out.op = OpKind::v_add_nc_i16; return true;
                case OpId::v_sub_nc_i16: out.op = OpKind::v_sub_nc_i16; return true;
                case OpId::v_mul_lo_u16: out.op = OpKind::v_mul_lo_u16; return true;
                case OpId::v_max_u16: out.op = OpKind::v_max_u16; return true;
                case OpId::v_max_i16: out.op = OpKind::v_max_i16; return true;
                case OpId::v_min_u16: out.op = OpKind::v_min_u16; return true;
                case OpId::v_min_i16: out.op = OpKind::v_min_i16; return true;
                case OpId::v_mad_u16: out.op = OpKind::v_mad_u16; return true;
                case OpId::v_mad_i16: out.op = OpKind::v_mad_i16; return true;
                case OpId::v_min3_i16: out.op = OpKind::v_min3_i16; return true;
                case OpId::v_max3_i16: out.op = OpKind::v_max3_i16; return true;
                case OpId::v_med3_i16: out.op = OpKind::v_med3_i16; return true;
                case OpId::v_min3_u16: out.op = OpKind::v_min3_u16; return true;
                case OpId::v_max3_u16: out.op = OpKind::v_max3_u16; return true;
                case OpId::v_med3_u16: out.op = OpKind::v_med3_u16; return true;

                // M0-relative moves and swap (the VGPR operands are register numbers, not values)
                case OpId::v_movrels_b32: out.op = OpKind::v_movrels_b32; return true;
                case OpId::v_movreld_b32: out.op = OpKind::v_movreld_b32; return true;
                case OpId::v_movrelsd_b32: out.op = OpKind::v_movrelsd_b32; return true;
                case OpId::v_swap_b32: out.op = OpKind::v_swap_b32; return true;

                // VOP3P packed 16-bit ALU
                case OpId::v_pk_add_f16: out.op = OpKind::v_pk_add_f16; return true;
                case OpId::v_pk_mul_f16: out.op = OpKind::v_pk_mul_f16; return true;
                case OpId::v_pk_fma_f16: out.op = OpKind::v_pk_fma_f16; return true;
                case OpId::v_pk_fmac_f16:
                {
                    out.op = OpKind::v_pk_fmac_f16;
                    out.vop3p_opsel = 0u;
                    out.vop3p_opsel_hi = out.src[0].is_inline_flt ? 0b110u : 0b111u;
                    return true;
                }
                case OpId::v_pk_min_f16: out.op = OpKind::v_pk_min_f16; return true;
                case OpId::v_pk_max_f16: out.op = OpKind::v_pk_max_f16; return true;
                case OpId::v_pk_add_u16: out.op = OpKind::v_pk_add_u16; return true;
                case OpId::v_pk_add_i16: out.op = OpKind::v_pk_add_i16; return true;
                case OpId::v_pk_sub_u16: out.op = OpKind::v_pk_sub_u16; return true;
                case OpId::v_pk_sub_i16: out.op = OpKind::v_pk_sub_i16; return true;
                case OpId::v_pk_mul_lo_u16: out.op = OpKind::v_pk_mul_lo_u16; return true;
                case OpId::v_pk_min_u16: out.op = OpKind::v_pk_min_u16; return true;
                case OpId::v_pk_max_u16: out.op = OpKind::v_pk_max_u16; return true;
                case OpId::v_pk_min_i16: out.op = OpKind::v_pk_min_i16; return true;
                case OpId::v_pk_max_i16: out.op = OpKind::v_pk_max_i16; return true;
                case OpId::v_pk_lshlrev_b16: out.op = OpKind::v_pk_lshlrev_b16; return true;
                case OpId::v_pk_lshrrev_b16: out.op = OpKind::v_pk_lshrrev_b16; return true;
                case OpId::v_pk_ashrrev_i16: out.op = OpKind::v_pk_ashrrev_i16; return true;
                case OpId::v_pk_mad_i16: out.op = OpKind::v_pk_mad_i16; return true;
                case OpId::v_pk_mad_u16: out.op = OpKind::v_pk_mad_u16; return true;
                case OpId::v_dot2_i32_i16: out.op = OpKind::v_dot2_i32_i16; return true;
                case OpId::v_dot2_u32_u16: out.op = OpKind::v_dot2_u32_u16; return true;
                case OpId::v_dot4_i32_i8: out.op = OpKind::v_dot4_i32_i8; return true;
                case OpId::v_dot4_u32_u8: out.op = OpKind::v_dot4_u32_u8; return true;
                case OpId::v_dot8_i32_i4: out.op = OpKind::v_dot8_i32_i4; return true;
                case OpId::v_dot8_u32_u4: out.op = OpKind::v_dot8_u32_u4; return true;
                case OpId::v_dot4c_i32_i8: out.op = OpKind::v_dot4c_i32_i8; return true;

                // Lane / wave mask bit count & broadcast
                case OpId::v_mbcnt_lo_u32_b32: out.op = OpKind::v_mbcnt_lo_u32_b32; return true;
                case OpId::v_mbcnt_hi_u32_b32: out.op = OpKind::v_mbcnt_hi_u32_b32; return true;
                case OpId::v_readfirstlane_b32: out.op = OpKind::v_readfirstlane_b32; return true;
                case OpId::v_readlane_b32: out.op = OpKind::v_readlane_b32; out.src_count = 2; return true;
                case OpId::v_writelane_b32: out.op = OpKind::v_writelane_b32; out.src_count = 2; return true;
                case OpId::v_permlane16_b32: out.op = OpKind::v_permlane16_b32; return true;
                case OpId::v_permlanex16_b32: out.op = OpKind::v_permlanex16_b32; return true;
                case OpId::v_cmp_class_f32:
                case OpId::v_cmpx_class_f32:
                case OpId::v_cmp_class_f16:
                case OpId::v_cmpx_class_f16:
                case OpId::v_cmp_class_f64:
                case OpId::v_cmpx_class_f64:
                {
                    out.op = OpKind::v_cmp_class;
                    out.ctype = (g.id == OpId::v_cmp_class_f16 || g.id == OpId::v_cmpx_class_f16)   ? CmpType::f16
                                : (g.id == OpId::v_cmp_class_f64 || g.id == OpId::v_cmpx_class_f64) ? CmpType::f64
                                                                                                      : CmpType::f32;
                    out.updates_exec = g.info().has(gfx10::op_flag::cmpx);
                    if (out.updates_exec)
                    {
                        out.sdst = ValueRef::makeExec();
                    }
                    else if (g.sdst.type != gfx10::Operand::Kind::none)
                    {
                        out.sdst = ValueRef::fromGfx10(g.sdst);
                    }
                    else
                    {
                        out.sdst = ValueRef::makeVcc();
                    }
                    out.dst = {};
                    out.src_count = 2;
                    return true;
                }
                case OpId::v_cubeid_f32: out.op = OpKind::v_cubeid_f32; return true;
                case OpId::v_cubesc_f32: out.op = OpKind::v_cubesc_f32; return true;
                case OpId::v_cubetc_f32: out.op = OpKind::v_cubetc_f32; return true;
                case OpId::v_cubema_f32: out.op = OpKind::v_cubema_f32; return true;
                case OpId::v_lshlrev_b64: out.op = OpKind::v_lshlrev_b64; return true;
                case OpId::v_lshrrev_b64: out.op = OpKind::v_lshrrev_b64; return true;
                case OpId::v_ashrrev_i64: out.op = OpKind::v_ashrrev_i64; return true;
                case OpId::v_fma_mix_f32: out.op = OpKind::v_fma_mix_f32; return true;
                case OpId::v_fma_mixlo_f16: out.op = OpKind::v_fma_mixlo_f16; return true;
                case OpId::v_fma_mixhi_f16: out.op = OpKind::v_fma_mixhi_f16; return true;

                case OpId::v_add_nc_u32:
                case OpId::v_add_nc_i32: out.op = OpKind::v_add_u32; return true;
                case OpId::v_sub_nc_u32:
                case OpId::v_sub_nc_i32: out.op = OpKind::v_sub_u32; return true;
                case OpId::v_subrev_nc_u32: out.op = OpKind::v_subrev_u32; return true;
                case OpId::v_add_co_u32:
                {
                    out.op = OpKind::v_add_u32;
                    out.has_carry_out = true;
                    if (out.sdst.type == ValueRef::Kind::none) out.sdst = ValueRef::makeVcc();
                    return true;
                }
                case OpId::v_sub_co_u32:
                {
                    out.op = OpKind::v_sub_u32;
                    out.has_carry_out = true;
                    if (out.sdst.type == ValueRef::Kind::none) out.sdst = ValueRef::makeVcc();
                    return true;
                }
                case OpId::v_subrev_co_u32:
                {
                    out.op = OpKind::v_subrev_u32;
                    out.has_carry_out = true;
                    if (out.sdst.type == ValueRef::Kind::none) out.sdst = ValueRef::makeVcc();
                    return true;
                }
                case OpId::v_add_co_ci_u32:
                case OpId::v_sub_co_ci_u32:
                case OpId::v_subrev_co_ci_u32:
                {
                    if (g.id == OpId::v_add_co_ci_u32) out.op = OpKind::v_add_co_ci_u32;
                    else if (g.id == OpId::v_sub_co_ci_u32) out.op = OpKind::v_sub_co_ci_u32;
                    else out.op = OpKind::v_subrev_co_ci_u32;
                    out.has_carry_out = true;
                    if (out.sdst.type == ValueRef::Kind::none) out.sdst = ValueRef::makeVcc();
                    if (out.src_count < 3 || out.src[2].type == ValueRef::Kind::none)
                    {
                        out.src[2] = ValueRef::makeVcc();
                        out.src_count = 3;
                    }
                    return true;
                }

                case OpId::v_min_i32: out.op = OpKind::v_min_i32; return true;
                case OpId::v_max_i32: out.op = OpKind::v_max_i32; return true;
                case OpId::v_min_u32: out.op = OpKind::v_min_u32; return true;
                case OpId::v_max_u32: out.op = OpKind::v_max_u32; return true;
                case OpId::v_min3_i32: out.op = OpKind::v_min3_i32; return true;
                case OpId::v_max3_i32: out.op = OpKind::v_max3_i32; return true;
                case OpId::v_med3_i32: out.op = OpKind::v_med3_i32; return true;
                case OpId::v_min3_u32: out.op = OpKind::v_min3_u32; return true;
                case OpId::v_max3_u32: out.op = OpKind::v_max3_u32; return true;
                case OpId::v_med3_u32: out.op = OpKind::v_med3_u32; return true;
                case OpId::v_lshlrev_b32: out.op = OpKind::v_lshlrev_b32; return true;
                case OpId::v_lshrrev_b32: out.op = OpKind::v_lshrrev_b32; return true;
                case OpId::v_ashrrev_i32: out.op = OpKind::v_ashrrev_i32; return true;
                case OpId::v_and_b32: out.op = OpKind::v_and_b32; return true;
                case OpId::v_or_b32: out.op = OpKind::v_or_b32; return true;
                case OpId::v_xor_b32: out.op = OpKind::v_xor_b32; return true;
                case OpId::v_xnor_b32: out.op = OpKind::v_xnor_b32; return true;
                case OpId::v_not_b32: out.op = OpKind::v_not_b32; return true;
                case OpId::v_mul_lo_u32:
                case OpId::v_mul_lo_i32: out.op = OpKind::v_mul_lo_u32; return true;
                case OpId::v_mul_hi_u32: out.op = OpKind::v_mul_hi_u32; return true;
                case OpId::v_mul_hi_i32: out.op = OpKind::v_mul_hi_i32; return true;
                case OpId::v_mul_i32_i24: out.op = OpKind::v_mul_i32_i24; return true;
                case OpId::v_mul_u32_u24: out.op = OpKind::v_mul_u32_u24; return true;
                case OpId::v_mad_i32_i24: out.op = OpKind::v_mad_i32_i24; return true;
                case OpId::v_mad_u32_u24: out.op = OpKind::v_mad_u32_u24; return true;
                case OpId::v_mad_u64_u32:
                case OpId::v_mad_i64_i32:
                {
                    out.op = (g.id == OpId::v_mad_u64_u32) ? OpKind::v_mad_u64_u32 : OpKind::v_mad_i64_i32;
                    out.has_carry_out = true;
                    if (out.sdst.type == ValueRef::Kind::none) out.sdst = ValueRef::makeVcc();
                    return true;
                }
                case OpId::v_add_f64: out.op = OpKind::v_add_f64; return true;
                case OpId::v_mul_f64: out.op = OpKind::v_mul_f64; return true;
                case OpId::v_fma_f64: out.op = OpKind::v_fma_f64; return true;
                case OpId::v_min_f64: out.op = OpKind::v_min_f64; return true;
                case OpId::v_max_f64: out.op = OpKind::v_max_f64; return true;
                case OpId::v_ldexp_f64: out.op = OpKind::v_ldexp_f64; return true;
                case OpId::v_trunc_f64: out.op = OpKind::v_trunc_f64; return true;
                case OpId::v_ceil_f64: out.op = OpKind::v_ceil_f64; return true;
                case OpId::v_floor_f64: out.op = OpKind::v_floor_f64; return true;
                case OpId::v_rndne_f64: out.op = OpKind::v_rndne_f64; return true;
                case OpId::v_fract_f64: out.op = OpKind::v_fract_f64; return true;
                case OpId::v_frexp_mant_f64: out.op = OpKind::v_frexp_mant_f64; return true;
                case OpId::v_frexp_exp_i32_f64: out.op = OpKind::v_frexp_exp_i32_f64; return true;
                case OpId::v_rcp_f64: out.op = OpKind::v_rcp_f64; return true;
                case OpId::v_rsq_f64: out.op = OpKind::v_rsq_f64; return true;
                case OpId::v_sqrt_f64: out.op = OpKind::v_sqrt_f64; return true;
                case OpId::v_cvt_f32_f64: out.op = OpKind::v_cvt_f32_f64; return true;
                case OpId::v_cvt_f64_f32: out.op = OpKind::v_cvt_f64_f32; return true;
                case OpId::v_cvt_i32_f64: out.op = OpKind::v_cvt_i32_f64; return true;
                case OpId::v_cvt_u32_f64: out.op = OpKind::v_cvt_u32_f64; return true;
                case OpId::v_cvt_f64_i32: out.op = OpKind::v_cvt_f64_i32; return true;
                case OpId::v_cvt_f64_u32: out.op = OpKind::v_cvt_f64_u32; return true;
                case OpId::v_div_fmas_f64: out.op = OpKind::v_div_fmas_f64; return true;
                case OpId::v_div_fixup_f64: out.op = OpKind::v_div_fixup_f64; return true;
                case OpId::v_trig_preop_f64: out.op = OpKind::v_trig_preop_f64; return true;
                case OpId::v_div_scale_f64:
                {
                    out.op = OpKind::v_div_scale_f64;
                    out.has_carry_out = true;
                    if (out.sdst.type == ValueRef::Kind::none) out.sdst = ValueRef::makeVcc();
                    return true;
                }
                case OpId::v_bfe_u32: out.op = OpKind::v_bfe_u32; return true;
                case OpId::v_bfe_i32: out.op = OpKind::v_bfe_i32; return true;
                case OpId::v_bfi_b32: out.op = OpKind::v_bfi_b32; return true;
                case OpId::v_cvt_pk_u8_f32: out.op = OpKind::v_cvt_pk_u8_f32; return true;
                case OpId::v_bfm_b32: out.op = OpKind::v_bfm_b32; return true;
                case OpId::v_bfrev_b32: out.op = OpKind::v_bfrev_b32; return true;
                case OpId::v_ffbh_u32: out.op = OpKind::v_ffbh_u32; return true;
                case OpId::v_ffbh_i32: out.op = OpKind::v_ffbh_i32; return true;
                case OpId::v_ffbl_b32: out.op = OpKind::v_ffbl_b32; return true;
                case OpId::v_bcnt_u32_b32: out.op = OpKind::v_bcnt_u32_b32; return true;
                case OpId::v_alignbit_b32: out.op = OpKind::v_alignbit_b32; return true;
                case OpId::v_alignbyte_b32: out.op = OpKind::v_alignbyte_b32; return true;
                case OpId::v_perm_b32: out.op = OpKind::v_perm_b32; return true;
                case OpId::v_lshl_add_u32: out.op = OpKind::v_lshl_add_u32; return true;
                case OpId::v_add_lshl_u32: out.op = OpKind::v_add_lshl_u32; return true;
                case OpId::v_lshl_or_b32: out.op = OpKind::v_lshl_or_b32; return true;
                case OpId::v_and_or_b32: out.op = OpKind::v_and_or_b32; return true;
                case OpId::v_or3_b32: out.op = OpKind::v_or3_b32; return true;
                case OpId::v_add3_u32: out.op = OpKind::v_add3_u32; return true;
                case OpId::v_xor3_b32: out.op = OpKind::v_xor3_b32; return true;
                case OpId::v_xad_u32: out.op = OpKind::v_xad_u32; return true;
                default:
                    return fail(error, "Unsupported vector instruction: " + std::string(name));
                }
            }

            return fail(error, "Unsupported GFX10 instruction: " + std::string(name));
        }
    } // namespace

    bool mayWriteVgpr(const Instruction& ins, uint32_t reg) noexcept
    {
        if (ins.dst.type == ValueRef::Kind::vgpr && reg >= ins.dst.reg &&
            reg < ins.dst.reg + std::max<uint32_t>(1u, ins.dst.dwords))
        {
            return true;
        }
        switch (ins.op)
        {
        case OpKind::v_movreld_b32:
        case OpKind::v_movrelsd_b32:
        case OpKind::v_swap_b32:
        case OpKind::s_swappc_b64:
        case OpKind::s_setpc_b64:
            return true;
        default:
            break;
        }
        // Memory results land in vdata / vdst rather than dst (data_dwords includes gather4's four texels, D16
        // packing and TFE); the DS span covers the widest form.
        auto in = [&](uint32_t first, uint32_t count) { return reg >= first && reg < first + count; };
        const uint32_t dw = std::max<uint32_t>(1u, ins.data_dwords);
        if (isImageOp(ins.op) || isMubufOp(ins.op) || ins.op == OpKind::global_load ||
            ins.op == OpKind::global_load_sub)
        {
            return in(ins.vdata, dw);
        }
        if (isDsOp(ins.op) || ins.op == OpKind::ds_swizzle_b32 || ins.op == OpKind::ds_permute_b32 ||
            ins.op == OpKind::ds_bpermute_b32)
        {
            return in(ins.vdst, std::max<uint32_t>(dw, 4u)) || in(ins.vdata, std::max<uint32_t>(dw, 4u));
        }
        return false;
    }

    ValueRef ValueRef::fromGfx10(const gfx10::Operand& op) noexcept
    {
        ValueRef r{};
        r.reg = op.reg;
        r.imm = op.imm_u32;
        r.dwords = op.dwords;
        r.abs = op.abs;
        r.neg = op.neg;

        switch (op.type)
        {
        case gfx10::Operand::Kind::none: r.type = Kind::none; break;
        case gfx10::Operand::Kind::sgpr: r.type = Kind::sgpr; break;
        case gfx10::Operand::Kind::vcc_lo: r.type = Kind::vcc_lo; break;
        case gfx10::Operand::Kind::vcc_hi: r.type = Kind::vcc_hi; break;
        case gfx10::Operand::Kind::m0: r.type = Kind::m0; break;
        case gfx10::Operand::Kind::null_reg: r.type = Kind::null_reg; break;
        case gfx10::Operand::Kind::exec_lo: r.type = Kind::exec_lo; break;
        case gfx10::Operand::Kind::exec_hi: r.type = Kind::exec_hi; break;
        case gfx10::Operand::Kind::inline_flt:
            r.type = Kind::imm_u32;
            r.is_inline_flt = true;
            break;
        case gfx10::Operand::Kind::inline_int:
            r.type = Kind::imm_u32;
            break;
        case gfx10::Operand::Kind::literal:
            r.type = Kind::imm_u32;
            r.is_literal = true;
            break;
        case gfx10::Operand::Kind::scc: r.type = Kind::scc; break;
        case gfx10::Operand::Kind::vccz: r.type = Kind::vccz; break;
        case gfx10::Operand::Kind::execz: r.type = Kind::execz; break;
        case gfx10::Operand::Kind::vgpr: r.type = Kind::vgpr; break;
        }
        return r;
    }

    ValueRef ValueRef::makeImm(uint32_t v) noexcept
    {
        ValueRef r{};
        r.type = Kind::imm_u32;
        r.imm = v;
        return r;
    }

    ValueRef ValueRef::makeVcc() noexcept
    {
        ValueRef r{};
        r.type = Kind::vcc_lo;
        return r;
    }

    ValueRef ValueRef::makeExec() noexcept
    {
        ValueRef r{};
        r.type = Kind::exec_lo;
        return r;
    }

    ValueRef ValueRef::makeVgpr(uint16_t r, uint8_t dw) noexcept
    {
        ValueRef v{};
        v.type = Kind::vgpr;
        v.reg = r;
        v.dwords = dw;
        return v;
    }

    ValueRef ValueRef::makeSgpr(uint16_t r, uint8_t dw) noexcept
    {
        ValueRef v{};
        v.type = Kind::sgpr;
        v.reg = r;
        v.dwords = dw;
        return v;
    }

    namespace
    {
        struct ScalarLive
        {
            uint64_t lo{0};
            uint64_t hi{0};
            bool scc{false};

            void setSgpr(uint32_t r, uint32_t count = 1u) noexcept
            {
                for (uint32_t i = 0; i < count && r + i < 128u; ++i)
                {
                    const uint32_t idx = r + i;
                    if (idx < 64u) lo |= (1ull << idx);
                    else hi |= (1ull << (idx - 64u));
                }
            }

            bool hasSgpr(uint32_t r) const noexcept
            {
                if (r >= 128u) return false;
                return (r < 64u) ? ((lo & (1ull << r)) != 0u) : ((hi & (1ull << (r - 64u))) != 0u);
            }
        };

        bool opWritesScc(OpKind op) noexcept
        {
            switch (op)
            {
            case OpKind::s_cmp:
            case OpKind::s_bitcmp0_b32:
            case OpKind::s_bitcmp1_b32:
            case OpKind::s_add_u32:
            case OpKind::s_add_i32:
            case OpKind::s_sub_u32:
            case OpKind::s_sub_i32:
            case OpKind::s_addc_u32:
            case OpKind::s_subb_u32:
            case OpKind::s_min_i32:
            case OpKind::s_min_u32:
            case OpKind::s_max_i32:
            case OpKind::s_max_u32:
            case OpKind::s_not:
            case OpKind::s_abs_i32:
            case OpKind::s_and:
            case OpKind::s_or:
            case OpKind::s_xor:
            case OpKind::s_andn2:
            case OpKind::s_orn2:
            case OpKind::s_nand:
            case OpKind::s_nor:
            case OpKind::s_xnor:
            case OpKind::s_and_saveexec:
            case OpKind::s_or_saveexec:
            case OpKind::s_xor_saveexec:
            case OpKind::s_andn2_saveexec:
            case OpKind::s_orn2_saveexec:
            case OpKind::s_nand_saveexec:
            case OpKind::s_nor_saveexec:
            case OpKind::s_xnor_saveexec:
            case OpKind::s_andn1_saveexec:
            case OpKind::s_orn1_saveexec:
            case OpKind::s_andn2_wrexec:
            case OpKind::s_andn1_wrexec:
            case OpKind::s_lshl:
            case OpKind::s_lshr:
            case OpKind::s_ashr:
            case OpKind::s_lshl1_add_u32:
            case OpKind::s_lshl2_add_u32:
            case OpKind::s_lshl3_add_u32:
            case OpKind::s_lshl4_add_u32:
            case OpKind::s_bfe_u32:
            case OpKind::s_bfe_i32:
            case OpKind::s_lshl_b64:
            case OpKind::s_lshr_b64:
            case OpKind::s_bcnt1_i32_b32:
            case OpKind::s_bcnt1_i32_b64:
            case OpKind::s_wqm:
                return true;
            default:
                return false;
            }
        }

        // Far jumps in >128 KiB shaders use a 3-instruction address trampoline (s_getpc_b64 + s_add_u32 +
        // s_addc_u32 + s_setpc_b64). When the scratch SGPR pair and SCC are dead at the jump target, strip the dead
        // setup and thread empty jump blocks directly into their predecessors so the structurizer sees plain branches
        // instead of synthetic conditional trampoline blocks.
        void collapseFarJumpTrampolines(Program& prog, const std::set<size_t>& jump_only_getpc)
        {
            if (jump_only_getpc.empty() || !prog.has_branches || prog.blocks.empty()) return;

            const size_t nb = prog.blocks.size();
            std::vector<ScalarLive> use(nb);
            std::vector<ScalarLive> def(nb);

            for (size_t bi = 0; bi < nb; ++bi)
            {
                auto& u = use[bi];
                auto& d = def[bi];
                auto markUseSgpr = [&](uint32_t r, uint32_t count = 1u) {
                    for (uint32_t i = 0; i < count && r + i < 128u; ++i)
                    {
                        if (!d.hasSgpr(r + i)) u.setSgpr(r + i);
                    }
                };
                auto markUseScc = [&]() {
                    if (!d.scc) u.scc = true;
                };

                for (const auto& ins : prog.blocks[bi].insts)
                {
                    if (ins.op == OpKind::s_swappc_b64 || ins.op == OpKind::s_setpc_b64 ||
                        ins.op == OpKind::s_sendmsg)
                    {
                        u.lo |= ~d.lo;
                        u.hi |= ~d.hi;
                        if (!d.scc) u.scc = true;
                        continue;
                    }

                    const bool wide_mask_src =
                        ins.op == OpKind::s_mov_b64 || ins.op == OpKind::s_cmov || ins.op == OpKind::s_cselect ||
                        ins.op == OpKind::s_not || (ins.op >= OpKind::s_and && ins.op <= OpKind::s_orn1_saveexec) ||
                        ins.op == OpKind::s_wqm || ins.op == OpKind::s_bcnt1_i32_b64 ||
                        ins.op == OpKind::s_ff1_i32_b64 || ins.op == OpKind::s_andn2_wrexec ||
                        ins.op == OpKind::s_andn1_wrexec || ins.op == OpKind::s_lshl_b64 ||
                        ins.op == OpKind::s_lshr_b64 || ins.op == OpKind::v_cndmask ||
                        ins.op == OpKind::v_add_co_ci_u32 || ins.op == OpKind::v_sub_co_ci_u32 ||
                        ins.op == OpKind::v_subrev_co_ci_u32;
                    for (uint8_t k = 0; k < ins.src_count; ++k)
                    {
                        const auto& s = ins.src[k];
                        if (s.type == ValueRef::Kind::sgpr)
                        {
                            const uint32_t cnt = std::max<uint32_t>(wide_mask_src ? 2u : 1u, s.dwords);
                            markUseSgpr(s.reg, cnt);
                        }
                        else if (s.type == ValueRef::Kind::scc)
                        {
                            markUseScc();
                        }
                    }
                    if (ins.op == OpKind::s_cmov)
                    {
                        if (ins.dst.type == ValueRef::Kind::sgpr)
                        {
                            markUseSgpr(ins.dst.reg, std::max<uint32_t>(2u, ins.dst.dwords));
                        }
                        markUseScc();
                    }
                    else if (ins.op == OpKind::s_cselect || ins.op == OpKind::s_addc_u32 ||
                             ins.op == OpKind::s_subb_u32 || ins.op == OpKind::cbranch_scc0 ||
                             ins.op == OpKind::cbranch_scc1)
                    {
                        markUseScc();
                    }
                    else if (ins.op == OpKind::s_bitset0_b32 || ins.op == OpKind::s_bitset1_b32)
                    {
                        if (ins.dst.type == ValueRef::Kind::sgpr) markUseSgpr(ins.dst.reg, 1u);
                    }

                    if (ins.op == OpKind::s_load)
                    {
                        markUseSgpr(ins.sbase, 2u);
                        if (ins.saddr < 124u) markUseSgpr(ins.saddr, 1u);
                    }
                    else if (ins.op == OpKind::s_buffer_load)
                    {
                        markUseSgpr(ins.sbase, 4u);
                        if (ins.saddr < 124u) markUseSgpr(ins.saddr, 1u);
                    }
                    else if (ins.op >= OpKind::global_load && ins.op <= OpKind::global_atomic)
                    {
                        if (ins.saddr < 124u) markUseSgpr(ins.saddr, 2u);
                    }
                    else if (ins.op >= OpKind::buffer_load && ins.op <= OpKind::buffer_store_format)
                    {
                        markUseSgpr(ins.srsrc, 4u);
                        if (ins.saddr < 124u) markUseSgpr(ins.saddr, 1u);
                    }
                    else if (ins.op >= OpKind::image_load && ins.op <= OpKind::image_bvh_intersect_ray)
                    {
                        markUseSgpr(ins.srsrc, 8u);
                        if (ins.op == OpKind::image_sample || ins.op == OpKind::image_gather4 ||
                            ins.op == OpKind::image_get_lod)
                        {
                            markUseSgpr(ins.mimg_ssamp, 4u);
                        }
                    }

                    // Unconditional kills
                    if (ins.op == OpKind::s_load || ins.op == OpKind::s_buffer_load)
                    {
                        d.setSgpr(ins.sdata, std::max<uint32_t>(1u, ins.data_dwords));
                    }
                    if (ins.sdst.type == ValueRef::Kind::sgpr)
                    {
                        d.setSgpr(ins.sdst.reg, std::max<uint32_t>(1u, ins.sdst.dwords));
                    }
                    if (ins.dst.type == ValueRef::Kind::sgpr && ins.op != OpKind::s_cmov &&
                        ins.op != OpKind::s_bitset0_b32 && ins.op != OpKind::s_bitset1_b32)
                    {
                        const bool scalar_dst_op =
                            (ins.op >= OpKind::s_mov && ins.op <= OpKind::s_bfm_b64) ||
                            ins.op == OpKind::s_getpc_b64 || ins.op == OpKind::v_readfirstlane_b32 ||
                            ins.op == OpKind::v_readlane_b32;
                        if (scalar_dst_op)
                        {
                            const uint32_t cnt = (ins.op == OpKind::s_mov_b64 || ins.op == OpKind::s_getpc_b64)
                                                     ? 2u
                                                     : std::max<uint32_t>(1u, ins.dst.dwords);
                            d.setSgpr(ins.dst.reg, cnt);
                        }
                    }
                    if (opWritesScc(ins.op)) d.scc = true;
                }
            }

            std::vector<ScalarLive> live_in(nb);
            for (bool changed = true; changed;)
            {
                changed = false;
                for (size_t bi = nb; bi-- > 0;)
                {
                    ScalarLive out{};
                    const auto& bb = prog.blocks[bi];
                    for (const auto succ : {bb.fallthrough_block, bb.branch_target_block})
                    {
                        if (!succ || *succ >= nb) continue;
                        out.lo |= live_in[*succ].lo;
                        out.hi |= live_in[*succ].hi;
                        out.scc = out.scc || live_in[*succ].scc;
                    }
                    ScalarLive in{};
                    in.lo = use[bi].lo | (out.lo & ~def[bi].lo);
                    in.hi = use[bi].hi | (out.hi & ~def[bi].hi);
                    in.scc = use[bi].scc || (out.scc && !def[bi].scc);
                    if (in.lo != live_in[bi].lo || in.hi != live_in[bi].hi || in.scc != live_in[bi].scc)
                    {
                        live_in[bi] = in;
                        changed = true;
                    }
                }
            }

            // Strip dead s_getpc_b64 + s_add_u32 + s_addc_u32 setup sequences immediately before resolved far jumps.
            bool stripped_any = false;
            for (size_t bi = 0; bi < nb; ++bi)
            {
                auto& insts = prog.blocks[bi].insts;
                if (insts.size() < 3u || insts.back().op != OpKind::branch ||
                    !prog.blocks[bi].branch_target_block.has_value())
                {
                    continue;
                }
                const uint32_t target = *prog.blocks[bi].branch_target_block;
                if (target >= nb) continue;

                size_t getpc_idx = insts.size();
                const size_t min_scan = (insts.size() > 5u) ? (insts.size() - 5u) : 0u;
                for (size_t k = insts.size() - 1u; k-- > min_scan;)
                {
                    if (insts[k].op == OpKind::s_getpc_b64 &&
                        jump_only_getpc.count(insts[k].source_offset) != 0u)
                    {
                        getpc_idx = k;
                        break;
                    }
                }
                if (getpc_idx == insts.size()) continue;
                const auto& gp = insts[getpc_idx];
                if (gp.dst.type != ValueRef::Kind::sgpr || gp.dst.reg + 1u >= 128u) continue;
                const uint16_t reg = gp.dst.reg;
                if (live_in[target].hasSgpr(reg) || live_in[target].hasSgpr(reg + 1u) || live_in[target].scc)
                {
                    continue;
                }

                bool pure_setup = true;
                for (size_t k = getpc_idx + 1u; k + 1u < insts.size(); ++k)
                {
                    const auto& s = insts[k];
                    const bool lo_adj =
                        (s.op == OpKind::s_add_u32 || s.op == OpKind::s_sub_u32) &&
                        s.dst.type == ValueRef::Kind::sgpr && s.dst.reg == reg &&
                        s.src_count >= 2u && s.src[0].type == ValueRef::Kind::sgpr && s.src[0].reg == reg &&
                        s.src[1].type == ValueRef::Kind::imm_u32;
                    const bool hi_adj =
                        (s.op == OpKind::s_addc_u32 || s.op == OpKind::s_subb_u32) &&
                        s.dst.type == ValueRef::Kind::sgpr && s.dst.reg == reg + 1u &&
                        s.src_count >= 2u && s.src[0].type == ValueRef::Kind::sgpr && s.src[0].reg == reg + 1u &&
                        s.src[1].type == ValueRef::Kind::imm_u32;
                    if (!lo_adj && !hi_adj && s.op != OpKind::nop)
                    {
                        pure_setup = false;
                        break;
                    }
                }
                if (!pure_setup) continue;

                insts.erase(insts.begin() + static_cast<std::ptrdiff_t>(getpc_idx), insts.end() - 1);
                stripped_any = true;
            }
            if (!stripped_any) return;

            // Thread pure empty unconditional jump blocks (excluding block 0) into their predecessors.
            auto is_empty_jump = [&](uint32_t b) {
                if (b == 0u || b >= nb) return false;
                const auto& bb = prog.blocks[b];
                return bb.insts.size() == 1u && bb.insts[0].op == OpKind::branch &&
                       bb.branch_target_block.has_value() && *bb.branch_target_block != b;
            };
            auto resolve_target = [&](uint32_t b) {
                uint32_t cur = b;
                for (uint32_t hops = 0; hops < 64u && is_empty_jump(cur); ++hops)
                {
                    const uint32_t next = *prog.blocks[cur].branch_target_block;
                    if (next == cur || next == b) break;
                    cur = next;
                }
                return cur;
            };

            for (size_t bi = 0; bi < nb; ++bi)
            {
                auto& bb = prog.blocks[bi];
                if (bb.branch_target_block.has_value())
                {
                    const uint32_t t = resolve_target(*bb.branch_target_block);
                    bb.branch_target_block = t;
                    if (!bb.insts.empty()) bb.insts.back().target_block = t;
                }
                if (bb.fallthrough_block.has_value())
                {
                    bb.fallthrough_block = resolve_target(*bb.fallthrough_block);
                }
                if (bb.branch_target_block.has_value() && bb.fallthrough_block.has_value() &&
                    *bb.branch_target_block == *bb.fallthrough_block && !bb.insts.empty() &&
                    isBranchOp(bb.insts.back().op) && bb.insts.back().op != OpKind::branch)
                {
                    bb.insts.back().op = OpKind::branch;
                    bb.fallthrough_block.reset();
                }
            }

            // Compact away unreachable blocks so dispatch-loop fallbacks and reports only see live blocks.
            std::vector<uint8_t> vis(nb, 0u);
            std::vector<uint32_t> work{0u};
            vis[0] = 1u;
            while (!work.empty())
            {
                const uint32_t b = work.back();
                work.pop_back();
                for (const auto succ : {prog.blocks[b].fallthrough_block, prog.blocks[b].branch_target_block})
                {
                    if (succ && *succ < nb && !vis[*succ])
                    {
                        vis[*succ] = 1u;
                        work.push_back(*succ);
                    }
                }
            }

            std::vector<uint32_t> remap(nb, UINT32_MAX);
            std::vector<BasicBlock> live_blocks;
            live_blocks.reserve(nb);
            for (size_t bi = 0; bi < nb; ++bi)
            {
                if (!vis[bi]) continue;
                remap[bi] = static_cast<uint32_t>(live_blocks.size());
                live_blocks.push_back(std::move(prog.blocks[bi]));
            }
            for (size_t ni = 0; ni < live_blocks.size(); ++ni)
            {
                auto& bb = live_blocks[ni];
                bb.id = static_cast<uint32_t>(ni);
                if (bb.branch_target_block.has_value())
                {
                    bb.branch_target_block = remap[*bb.branch_target_block];
                    if (!bb.insts.empty() && isBranchOp(bb.insts.back().op))
                    {
                        bb.insts.back().target_block = *bb.branch_target_block;
                    }
                }
                if (bb.fallthrough_block.has_value())
                {
                    bb.fallthrough_block = remap[*bb.fallthrough_block];
                }
            }
            prog.blocks = std::move(live_blocks);
        }
    } // namespace

    std::optional<Program> liftProgram(std::span<const gfx10::Instruction> insts, std::string* error)
    {
        if (insts.empty())
        {
            fail(error, "Cannot lift empty GFX10 instruction stream");
            return std::nullopt;
        }

        Program prog{};
        std::vector<Instruction> lifted;
        lifted.reserve(insts.size());

        std::set<size_t> leaders;
        leaders.insert(insts[0].offset_bytes);

        // s_getpc_b64 that only feeds a far jump resolved by the decoder: it needs no program-code table.
        std::set<size_t> jump_only_getpc;
        for (size_t i = 0; i < insts.size(); ++i)
        {
            if (insts[i].id != gfx10::OpId::s_setpc_b64 || !insts[i].far_jump_target) continue;
            const uint16_t reg = insts[i].src[0].reg;
            for (size_t back = 1; back <= 4 && back <= i; ++back)
            {
                const auto& prev = insts[i - back];
                if (prev.id == gfx10::OpId::s_getpc_b64 && prev.dst.reg == reg)
                {
                    jump_only_getpc.insert(prev.offset_bytes);
                    break;
                }
            }
        }

        // Lowest table address any s_getpc_b64 forms. The compiler follows each one with s_add_u32 lo, lo, constant
        // (every shaders.rpf CS site); a bare s_getpc_b64 counts as its own PC. Index offsets added later are taken
        // as non-negative, so the emitter only embeds the code from here on.
        int64_t code_min_byte = INT64_MAX;
        for (size_t i = 0; i < insts.size(); ++i)
        {
            const auto& g = insts[i];
            if (g.id != gfx10::OpId::s_getpc_b64 || jump_only_getpc.count(g.offset_bytes) != 0u) continue;
            const size_t pc = g.offset_bytes + 4u * g.word_count;
            int64_t base = static_cast<int64_t>(pc);
            if (i + 1 < insts.size() && insts[i + 1].offset_bytes == pc)
            {
                const auto& n = insts[i + 1];
                const bool adjusts_lo = (n.id == gfx10::OpId::s_add_u32 || n.id == gfx10::OpId::s_sub_u32) &&
                                        n.dst.type == gfx10::Operand::Kind::sgpr && n.dst.reg == g.dst.reg &&
                                        n.src[0].type == gfx10::Operand::Kind::sgpr && n.src[0].reg == g.dst.reg &&
                                        (n.src[1].type == gfx10::Operand::Kind::literal ||
                                         n.src[1].type == gfx10::Operand::Kind::inline_int);
                if (adjusts_lo)
                {
                    const int64_t lit = static_cast<int32_t>(n.src[1].imm_u32);
                    base += (n.id == gfx10::OpId::s_add_u32) ? lit : -lit;
                }
            }
            code_min_byte = std::min(code_min_byte, std::max<int64_t>(base, 0));
        }
        if (code_min_byte != INT64_MAX)
        {
            prog.code_min_word = static_cast<uint32_t>(code_min_byte / 4);
        }

        for (size_t i = 0; i < insts.size(); ++i)
        {
            Instruction ins{};
            if (!liftSingle(insts[i], ins, error))
            {
                return std::nullopt;
            }
            const bool getpc_seen = prog.uses_getpc;
            trackInstRegs(ins, prog);
            if (ins.op == OpKind::s_getpc_b64 && jump_only_getpc.count(ins.source_offset) != 0u)
            {
                prog.uses_getpc = getpc_seen;
            }

            if (isBranchOp(ins.op))
            {
                prog.has_branches = true;
                leaders.insert(ins.target_offset);
                if (i + 1 < insts.size())
                {
                    leaders.insert(insts[i + 1].offset_bytes);
                }
            }
            else if (ins.op == OpKind::endpgm || ins.op == OpKind::s_setpc_b64)
            {
                if (i + 1 < insts.size())
                {
                    leaders.insert(insts[i + 1].offset_bytes);
                }
            }

            lifted.push_back(ins);
        }

        // Partition lifted instructions into basic blocks by leader offsets.
        std::map<size_t, uint32_t> offset_to_block;
        for (size_t i = 0; i < lifted.size(); ++i)
        {
            const size_t off = lifted[i].source_offset;
            if (prog.blocks.empty() || leaders.count(off) != 0)
            {
                BasicBlock bb{};
                bb.id = static_cast<uint32_t>(prog.blocks.size());
                bb.start_offset = off;
                offset_to_block.emplace(off, bb.id);
                prog.blocks.push_back(std::move(bb));
            }
            prog.blocks.back().insts.push_back(lifted[i]);
        }

        // Resolve branch targets and fallthrough edges.
        for (size_t bi = 0; bi < prog.blocks.size(); ++bi)
        {
            BasicBlock& bb = prog.blocks[bi];
            if (bb.insts.empty())
            {
                continue;
            }
            Instruction& last = bb.insts.back();
            if (last.op == OpKind::endpgm || last.op == OpKind::s_setpc_b64)
            {
                bb.ends_with_endpgm = true;
            }
            else if (isBranchOp(last.op))
            {
                const auto it = offset_to_block.find(last.target_offset);
                if (it == offset_to_block.end())
                {
                    fail(error, "Branch target offset " + std::to_string(last.target_offset) +
                                    " does not match any basic block");
                    return std::nullopt;
                }
                last.target_block = it->second;
                bb.branch_target_block = it->second;
                if (last.op != OpKind::branch && bi + 1 < prog.blocks.size())
                {
                    bb.fallthrough_block = static_cast<uint32_t>(bi + 1);
                }
            }
            else if (bi + 1 < prog.blocks.size())
            {
                bb.fallthrough_block = static_cast<uint32_t>(bi + 1);
            }
        }

        collapseFarJumpTrampolines(prog, jump_only_getpc);
        return prog;
    }
} // namespace ame::shader::ir
