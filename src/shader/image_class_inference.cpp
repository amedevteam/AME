// Integer-or-float classification of the texels of image bindings that may follow their descriptor's class.

#include "shader/image_class_inference.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <deque>
#include <map>
#include <set>
#include <vector>

namespace ame::shader
{
    namespace
    {
        using ir::Instruction;
        using ir::OpKind;
        using ir::ValueRef;

        enum class Use : uint8_t
        {
            none,      // the bits are the same either way (zero, a copy)
            uint,      // integer op, unsigned or sign-agnostic
            sint,      // integer op that treats the value as signed
            fp,        // float op
            unknown,   // anything this analysis does not follow
            propagate, // a move: the destination carries the value on
        };

        // How an ALU op treats its VGPR sources.
        Use aluUse(const Instruction& ins) noexcept
        {
            switch (ins.op)
            {
            case OpKind::v_mov:
            case OpKind::v_cndmask: return ins.has_sdwa || ins.has_dpp16 || ins.has_dpp8 ? Use::unknown : Use::propagate;

            case OpKind::v_add_u32:
            case OpKind::v_sub_u32:
            case OpKind::v_subrev_u32:
            case OpKind::v_add_co_ci_u32:
            case OpKind::v_sub_co_ci_u32:
            case OpKind::v_subrev_co_ci_u32:
            case OpKind::v_min_u32:
            case OpKind::v_max_u32:
            case OpKind::v_min3_u32:
            case OpKind::v_max3_u32:
            case OpKind::v_med3_u32:
            case OpKind::v_lshlrev_b32:
            case OpKind::v_lshrrev_b32:
            case OpKind::v_and_b32:
            case OpKind::v_or_b32:
            case OpKind::v_xor_b32:
            case OpKind::v_xnor_b32:
            case OpKind::v_not_b32:
            case OpKind::v_mul_lo_u32:
            case OpKind::v_mul_hi_u32:
            case OpKind::v_mul_u32_u24:
            case OpKind::v_mad_u32_u24:
            case OpKind::v_bfe_u32:
            case OpKind::v_bfi_b32:
            case OpKind::v_bfm_b32:
            case OpKind::v_bfrev_b32:
            case OpKind::v_ffbh_u32:
            case OpKind::v_ffbl_b32:
            case OpKind::v_bcnt_u32_b32:
            case OpKind::v_alignbit_b32:
            case OpKind::v_alignbyte_b32:
            case OpKind::v_perm_b32:
            case OpKind::v_lshl_add_u32:
            case OpKind::v_add_lshl_u32:
            case OpKind::v_lshl_or_b32:
            case OpKind::v_and_or_b32:
            case OpKind::v_or3_b32:
            case OpKind::v_add3_u32:
            case OpKind::v_xor3_b32:
            case OpKind::v_xad_u32:
            case OpKind::v_cvt_f32_u32:
            case OpKind::v_cvt_f32_ubyte0:
            case OpKind::v_cvt_f32_ubyte1:
            case OpKind::v_cvt_f32_ubyte2:
            case OpKind::v_cvt_f32_ubyte3:
            case OpKind::v_lshlrev_b16:
            case OpKind::v_lshrrev_b16:
            case OpKind::v_add_nc_u16:
            case OpKind::v_sub_nc_u16:
            case OpKind::v_mul_lo_u16:
            case OpKind::v_max_u16:
            case OpKind::v_min_u16:
            case OpKind::v_mad_u16:
            case OpKind::v_min3_u16:
            case OpKind::v_max3_u16:
            case OpKind::v_med3_u16:
            case OpKind::v_pk_add_u16:
            case OpKind::v_pk_sub_u16:
            case OpKind::v_pk_mul_lo_u16:
            case OpKind::v_pk_min_u16:
            case OpKind::v_pk_max_u16:
            case OpKind::v_pk_lshlrev_b16:
            case OpKind::v_pk_lshrrev_b16:
            case OpKind::v_pk_mad_u16:
            case OpKind::v_dot2_u32_u16:
            case OpKind::v_dot4_u32_u8:
            case OpKind::v_dot8_u32_u4: return Use::uint;

            case OpKind::v_ashrrev_i32:
            case OpKind::v_min_i32:
            case OpKind::v_max_i32:
            case OpKind::v_min3_i32:
            case OpKind::v_max3_i32:
            case OpKind::v_med3_i32:
            case OpKind::v_mul_hi_i32:
            case OpKind::v_mul_i32_i24:
            case OpKind::v_mad_i32_i24:
            case OpKind::v_bfe_i32:
            case OpKind::v_ffbh_i32:
            case OpKind::v_cvt_f32_i32:
            case OpKind::v_ashrrev_i16:
            case OpKind::v_add_nc_i16:
            case OpKind::v_sub_nc_i16:
            case OpKind::v_max_i16:
            case OpKind::v_min_i16:
            case OpKind::v_mad_i16:
            case OpKind::v_min3_i16:
            case OpKind::v_max3_i16:
            case OpKind::v_med3_i16:
            case OpKind::v_pk_add_i16:
            case OpKind::v_pk_sub_i16:
            case OpKind::v_pk_min_i16:
            case OpKind::v_pk_max_i16:
            case OpKind::v_pk_ashrrev_i16:
            case OpKind::v_pk_mad_i16:
            case OpKind::v_dot2_i32_i16:
            case OpKind::v_dot4_i32_i8:
            case OpKind::v_dot8_i32_i4:
            case OpKind::v_dot4c_i32_i8: return Use::sint;

            case OpKind::v_cmp:
                switch (ins.ctype)
                {
                case ir::CmpType::u32:
                case ir::CmpType::u16: return Use::uint;
                case ir::CmpType::i32:
                case ir::CmpType::i16: return Use::sint;
                case ir::CmpType::f32:
                case ir::CmpType::f16: return Use::fp;
                default: return Use::unknown;
                }

            case OpKind::v_add_f32:
            case OpKind::v_sub_f32:
            case OpKind::v_subrev_f32:
            case OpKind::v_mul_f32:
            case OpKind::v_mul_legacy_f32:
            case OpKind::v_fma_f32:
            case OpKind::v_mad_f32:
            case OpKind::v_mad_legacy_f32:
            case OpKind::v_fmac_f32:
            case OpKind::v_mac_f32:
            case OpKind::v_mac_legacy_f32:
            case OpKind::v_min_f32:
            case OpKind::v_max_f32:
            case OpKind::v_min3_f32:
            case OpKind::v_max3_f32:
            case OpKind::v_med3_f32:
            case OpKind::v_trunc_f32:
            case OpKind::v_ceil_f32:
            case OpKind::v_floor_f32:
            case OpKind::v_rndne_f32:
            case OpKind::v_fract_f32:
            case OpKind::v_sqrt_f32:
            case OpKind::v_rcp_f32:
            case OpKind::v_rsq_f32:
            case OpKind::v_exp_f32:
            case OpKind::v_log_f32:
            case OpKind::v_sin_f32:
            case OpKind::v_cos_f32:
            case OpKind::v_ldexp_f32:
            case OpKind::v_cvt_i32_f32:
            case OpKind::v_cvt_u32_f32:
            case OpKind::v_cvt_flr_i32_f32:
            case OpKind::v_cvt_rpi_i32_f32:
            case OpKind::v_cvt_pkrtz_f16_f32:
            case OpKind::v_cvt_f16_f32:
            case OpKind::v_cvt_f32_f16:
            case OpKind::v_pack_b32_f16:
            case OpKind::v_add_f16:
            case OpKind::v_sub_f16:
            case OpKind::v_subrev_f16:
            case OpKind::v_mul_f16:
            case OpKind::v_min_f16:
            case OpKind::v_max_f16:
            case OpKind::v_fma_f16:
            case OpKind::v_fmac_f16:
            case OpKind::v_rcp_f16:
            case OpKind::v_rsq_f16:
            case OpKind::v_sqrt_f16:
            case OpKind::v_exp_f16:
            case OpKind::v_log_f16:
            case OpKind::v_sin_f16:
            case OpKind::v_cos_f16:
            case OpKind::v_trunc_f16:
            case OpKind::v_floor_f16:
            case OpKind::v_ceil_f16:
            case OpKind::v_rndne_f16:
            case OpKind::v_ldexp_f16:
            case OpKind::v_min3_f16:
            case OpKind::v_max3_f16:
            case OpKind::v_med3_f16:
            case OpKind::v_pk_add_f16:
            case OpKind::v_pk_mul_f16:
            case OpKind::v_pk_fma_f16:
            case OpKind::v_pk_fmac_f16:
            case OpKind::v_pk_min_f16:
            case OpKind::v_pk_max_f16:
            case OpKind::v_cmp_class:
            case OpKind::v_cubeid_f32:
            case OpKind::v_cubesc_f32:
            case OpKind::v_cubetc_f32:
            case OpKind::v_cubema_f32:
            case OpKind::v_fma_mix_f32:
            case OpKind::v_fma_mixlo_f16:
            case OpKind::v_fma_mixhi_f16: return Use::fp;

            default: return Use::unknown;
            }
        }

        bool isImageAccess(OpKind op) noexcept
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
            case OpKind::image_bvh_intersect_ray: return true;
            default: return false;
            }
        }

        // Memory ops whose VGPR address (vaddr) is an integer: buffer, global and LDS accesses.
        bool hasIntegerVaddr(OpKind op) noexcept
        {
            switch (op)
            {
            case OpKind::buffer_load:
            case OpKind::buffer_store:
            case OpKind::buffer_load_sub:
            case OpKind::buffer_store_sub:
            case OpKind::buffer_load_format:
            case OpKind::buffer_store_format:
            case OpKind::global_load:
            case OpKind::global_store:
            case OpKind::global_load_sub:
            case OpKind::global_store_sub:
            case OpKind::ds_write_b32:
            case OpKind::ds_read_b32:
            case OpKind::ds_write2_b32:
            case OpKind::ds_read2_b32:
            case OpKind::ds_write_b64:
            case OpKind::ds_read_b64:
            case OpKind::ds_write_b128:
            case OpKind::ds_read_b128:
            case OpKind::ds_write_b16:
            case OpKind::ds_write_b8:
            case OpKind::ds_read_sub: return true;
            default: return false;
            }
        }

        // Buffer, global and LDS ops that read VGPR data (vdata, vdata1): stores, atomics, LDS cross-lane moves.
        bool writesMemoryData(OpKind op) noexcept
        {
            switch (op)
            {
            case OpKind::buffer_store:
            case OpKind::buffer_store_sub:
            case OpKind::buffer_store_format:
            case OpKind::global_store:
            case OpKind::global_store_sub:
            case OpKind::global_atomic: return true;
            case OpKind::ds_read_b32:
            case OpKind::ds_read2_b32:
            case OpKind::ds_read2st64_b32:
            case OpKind::ds_read_b64:
            case OpKind::ds_read_b128:
            case OpKind::ds_read_sub:
            case OpKind::ds_read2_b64:
            case OpKind::ds_read2st64_b64: return false;
            default:
                return (op >= OpKind::buffer_atomic_add && op <= OpKind::buffer_atomic) ||
                       (op >= OpKind::ds_write_b32 && op <= OpKind::ds_bpermute_b32);
            }
        }

        bool covers(const ValueRef& v, uint32_t reg) noexcept
        {
            return v.type == ValueRef::Kind::vgpr && reg >= v.reg && reg < v.reg + std::max<uint32_t>(1u, v.dwords);
        }

        // How `ins` reads VGPR `reg`, Use::none when it does not (as far as its operand fields say).
        Use useOf(const Instruction& ins, uint32_t reg) noexcept
        {
            bool in_src = false;
            bool modified = false;
            for (uint32_t i = 0; i < ins.src_count && i < ins.src.size(); ++i)
            {
                if (covers(ins.src[i], reg))
                {
                    in_src = true;
                    modified = modified || ins.src[i].abs || ins.src[i].neg;
                }
            }
            if (isImageAccess(ins.op))
            {
                const bool sampling = ins.op == OpKind::image_sample || ins.op == OpKind::image_gather4 ||
                                      ins.op == OpKind::image_get_lod;
                for (uint32_t i = 0; i < ins.mimg_addr_count && i < ins.mimg_addr_regs.size(); ++i)
                {
                    if (ins.mimg_addr_regs[i] == reg)
                    {
                        return sampling ? Use::fp : Use::uint;
                    }
                }
                const bool writes_data = ins.op == OpKind::image_store || ins.op == OpKind::image_store_mip ||
                                         ins.op == OpKind::image_atomic;
                const uint32_t dw = std::max<uint32_t>(1u, ins.data_dwords);
                if (writes_data && reg >= ins.vdata && reg < ins.vdata + dw)
                {
                    return Use::unknown;
                }
                return in_src ? Use::unknown : Use::none;
            }
            if (hasIntegerVaddr(ins.op))
            {
                const bool global = ins.op == OpKind::global_load || ins.op == OpKind::global_store ||
                                    ins.op == OpKind::global_load_sub || ins.op == OpKind::global_store_sub;
                const bool mubuf = ins.op == OpKind::buffer_load || ins.op == OpKind::buffer_store ||
                                   ins.op == OpKind::buffer_load_sub || ins.op == OpKind::buffer_store_sub ||
                                   ins.op == OpKind::buffer_load_format || ins.op == OpKind::buffer_store_format;
                // MUBUF: offset and index VGPRs, as the ops say; GLOBAL: a 64-bit address without an SGPR base.
                const uint32_t addr_dw = mubuf ? (ins.mubuf_offen ? 1u : 0u) + (ins.mubuf_idxen ? 1u : 0u)
                                         : global && ins.saddr >= 106u ? 2u
                                                                       : 1u;
                if (reg >= ins.vaddr && reg < ins.vaddr + addr_dw)
                {
                    return Use::uint;
                }
            }
            if (ins.op == OpKind::exp_export)
            {
                for (const uint8_t r : ins.exp_vsrc)
                {
                    if (r == reg)
                    {
                        return Use::unknown;
                    }
                }
            }
            // Store and atomic data (and atomic addresses): what memory does with it is not followed.
            const uint32_t dw = std::max<uint32_t>(4u, ins.data_dwords);
            if (writesMemoryData(ins.op) && ((reg >= ins.vdata && reg < ins.vdata + dw) ||
                                             (reg >= ins.vdata1 && reg < ins.vdata1 + dw) || reg == ins.vaddr))
            {
                return Use::unknown;
            }
            if (!in_src)
            {
                return Use::none;
            }
            const Use u = aluUse(ins);
            if (modified && u != Use::fp)
            {
                return u == Use::propagate ? Use::fp : Use::unknown; // abs/neg are float source modifiers
            }
            return u;
        }

        struct Evidence
        {
            std::set<size_t> uint_sites{};
            std::set<size_t> sint_sites{};
            bool fp{false};
            bool unknown{false};
            bool d16{false};

            void add(Use u, size_t site)
            {
                switch (u)
                {
                case Use::uint: uint_sites.insert(site); break;
                case Use::sint: sint_sites.insert(site); break;
                case Use::fp: fp = true; break;
                case Use::unknown: unknown = true; break;
                default: break;
                }
            }
        };

        // A constant operand stored as texel data.
        Use constantUse(const ValueRef& v) noexcept
        {
            if (v.is_inline_flt)
            {
                return Use::fp;
            }
            if (v.imm == 0u)
            {
                return Use::none;
            }
            if (v.is_literal)
            {
                return v.imm < 0x10000u ? Use::uint : Use::unknown;
            }
            return Use::uint; // inline integer constants: 1..64 and -1..-16
        }

        Use mergeProducer(Use a, Use b) noexcept
        {
            if (a == Use::none) return b;
            if (b == Use::none) return a;
            if (a == b) return a;
            if ((a == Use::uint || a == Use::sint) && (b == Use::uint || b == Use::sint)) return Use::uint;
            if (a == Use::fp || b == Use::fp) return Use::fp;
            return Use::unknown;
        }

        // How the value in VGPR `reg` just before insts[at] was produced, looking back within the block.
        Use producerOf(const std::vector<Instruction>& insts, size_t at, uint32_t reg, int depth)
        {
            for (size_t i = at; i-- > 0;)
            {
                const Instruction& def = insts[i];
                if (!ir::mayWriteVgpr(def, reg))
                {
                    continue;
                }
                if (def.dst.type != ValueRef::Kind::vgpr || def.dst.reg != reg || def.dst.dwords > 1u)
                {
                    return Use::unknown; // memory results, wide or relative writes
                }
                const Use u = aluUse(def);
                if (u != Use::propagate)
                {
                    return u == Use::none ? Use::unknown : u;
                }
                if (depth <= 0)
                {
                    return Use::unknown;
                }
                // A move or select: what it picks from.
                Use out = Use::none;
                const uint32_t n = def.op == OpKind::v_cndmask ? 2u : 1u;
                for (uint32_t s = 0; s < n && s < def.src_count; ++s)
                {
                    const ValueRef& v = def.src[s];
                    if (v.abs || v.neg)
                    {
                        out = mergeProducer(out, Use::fp);
                    }
                    else if (v.type == ValueRef::Kind::imm_u32)
                    {
                        out = mergeProducer(out, constantUse(v));
                    }
                    else if (v.type == ValueRef::Kind::vgpr && v.dwords <= 1u)
                    {
                        out = mergeProducer(out, producerOf(insts, i, v.reg, depth - 1));
                    }
                    else
                    {
                        out = Use::unknown;
                    }
                }
                return out;
            }
            return Use::unknown; // produced in another block
        }

        // VGPRs holding loaded texels: register -> bindings (bits) whose texels may be in it.
        using Taint = std::map<uint32_t, uint64_t>;

        bool merge(Taint& into, const Taint& from)
        {
            bool changed = false;
            for (const auto& [reg, bits] : from)
            {
                uint64_t& b = into[reg];
                if ((b | bits) != b)
                {
                    b |= bits;
                    changed = true;
                }
            }
            return changed;
        }
    } // namespace

    ImageClasses inferImageClasses(const ir::Program& program, const ResourcePlan& plan)
    {
        const uint64_t eligible = imageClassBindings(plan);
        if (eligible == 0u)
        {
            return {};
        }
        std::array<Evidence, 64> ev{};
        uint64_t accessed = 0;
        auto bindingOf = [&](const Instruction& ins) -> int {
            const auto it = plan.inst_map.find(ins.source_offset);
            if (it == plan.inst_map.end() || !it->second.resolved || it->second.binding >= 64u)
            {
                return -1;
            }
            const uint32_t b = it->second.binding;
            return ((eligible >> b) & 1u) != 0u ? static_cast<int>(b) : -1;
        };

        // Stores: the producers of the stored channels.
        for (const auto& bb : program.blocks)
        {
            for (size_t i = 0; i < bb.insts.size(); ++i)
            {
                const Instruction& ins = bb.insts[i];
                if (!isImageAccess(ins.op))
                {
                    continue;
                }
                const int b = bindingOf(ins);
                if (b < 0)
                {
                    continue;
                }
                accessed |= uint64_t{1} << b;
                if (ins.mimg_d16)
                {
                    ev[b].d16 = true;
                    continue;
                }
                if (ins.op != OpKind::image_store && ins.op != OpKind::image_store_mip)
                {
                    continue;
                }
                const uint32_t channels = std::max(1, std::popcount(static_cast<unsigned>(ins.mimg_dmask)));
                for (uint32_t c = 0; c < channels; ++c)
                {
                    ev[b].add(producerOf(bb.insts, i, ins.vdata + c, 4), ins.source_offset);
                }
            }
        }

        // Loads: every use the loaded channels reach, through the CFG.
        std::vector<Taint> in(program.blocks.size());
        std::vector<bool> queued(program.blocks.size(), true);
        std::deque<size_t> work;
        for (size_t i = 0; i < program.blocks.size(); ++i)
        {
            work.push_back(i);
        }
        while (!work.empty())
        {
            const size_t bi = work.front();
            work.pop_front();
            queued[bi] = false;
            const ir::BasicBlock& bb = program.blocks[bi];
            Taint t = in[bi];
            for (const Instruction& ins : bb.insts)
            {
                // Reads first.
                uint64_t propagated = 0;
                for (const auto& [reg, bits] : t)
                {
                    const Use u = useOf(ins, reg);
                    if (u == Use::none)
                    {
                        continue;
                    }
                    if (u == Use::propagate)
                    {
                        propagated |= bits;
                        continue;
                    }
                    for (uint64_t m = bits; m != 0u; m &= m - 1u)
                    {
                        ev[std::countr_zero(m)].add(u, ins.source_offset);
                    }
                }
                // Then writes.
                for (auto it = t.begin(); it != t.end();)
                {
                    it = ir::mayWriteVgpr(ins, it->first) ? t.erase(it) : std::next(it);
                }
                if (propagated != 0u && ins.dst.type == ValueRef::Kind::vgpr && ins.dst.dwords <= 1u)
                {
                    t[ins.dst.reg] |= propagated;
                }
                if (ins.op == OpKind::image_load || ins.op == OpKind::image_load_mip)
                {
                    const int b = bindingOf(ins);
                    if (b >= 0 && !ins.mimg_d16)
                    {
                        const uint32_t channels = std::max(1, std::popcount(static_cast<unsigned>(ins.mimg_dmask)));
                        for (uint32_t c = 0; c < channels; ++c)
                        {
                            t[ins.vdata + c] |= uint64_t{1} << b;
                        }
                    }
                }
            }
            if (t.empty())
            {
                continue;
            }
            for (const std::optional<uint32_t>& succ : {bb.fallthrough_block, bb.branch_target_block})
            {
                if (succ && *succ < program.blocks.size() && merge(in[*succ], t) && !queued[*succ])
                {
                    queued[*succ] = true;
                    work.push_back(*succ);
                }
            }
        }

        ImageClasses out{};
        for (uint64_t m = accessed; m != 0u; m &= m - 1u)
        {
            const uint32_t b = static_cast<uint32_t>(std::countr_zero(m));
            const Evidence& e = ev[b];
            if (e.fp || e.unknown || e.d16 || (e.uint_sites.empty() && e.sint_sites.empty()))
            {
                continue;
            }
            if (e.sint_sites.size() > e.uint_sites.size())
            {
                out.i32 |= uint64_t{1} << b;
            }
            else
            {
                out.u32 |= uint64_t{1} << b;
            }
        }
        return out;
    }

    ImageClasses overrideImageClasses(const ImageClasses& base, const ImageClasses& overrides) noexcept
    {
        const uint64_t named = overrides.u32 | overrides.i32 | overrides.f32;
        ImageClasses out{};
        out.u32 = (base.u32 & ~named) | overrides.u32;
        out.i32 = (base.i32 & ~named) | overrides.i32;
        out.f32 = (base.f32 & ~named) | overrides.f32;
        return out;
    }
} // namespace ame::shader
