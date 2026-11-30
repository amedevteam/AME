#include "shader/resource_tracker.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <utility>

namespace ame::shader
{
    namespace
    {
        constexpr size_t kMaxSgprs = 106;

        enum class SgprKind : uint8_t
        {
            unknown = 0,
            const_u32,
            oracle_in_lo,
            oracle_in_hi,
            oracle_out_lo,
            oracle_out_hi,
            root_table_ptr, // descriptor table / heap address from user data (user_dword)
            spill_ptr_lo,   // 64-bit compute parameter-spill table VA (s[0:1]) low / high dword (+ offset_bytes)
            spill_ptr_hi,
            buffer_desc,
            image_desc,
            desc_tail,
            dyn_index, // Runtime value equal to (index << shift); used for bindless descriptor offsets
            // Weak provenances: they never win a merge against a resolved value, so tracking them leaves the
            // resolution of other registers unchanged.
            root_va_lo, // root descriptor VA (user_dword, + offset_bytes) low / high dword
            root_va_hi,
            user_value,   // initial user data without a root-layout entry
            loaded_value, // result of a scalar memory load
        };

        constexpr bool isWeak(SgprKind k) noexcept
        {
            return k == SgprKind::root_va_lo || k == SgprKind::root_va_hi || k == SgprKind::user_value ||
                   k == SgprKind::loaded_value;
        }

        struct SgprValue
        {
            SgprKind kind{SgprKind::unknown};
            uint32_t binding{0};
            ResourceKind res_kind{ResourceKind::unknown};
            uint32_t stride_bytes{0};
            uint8_t user_dword{0}; // root_table_ptr / root_va_*: user-data dword it came from
            uint32_t offset_bytes{0};
            uint32_t const_val{0};
            uint8_t shift{0};         // dyn_index: log2 of the scale applied to the index
            bool indexed{false};      // descriptor head comes from a bindless array
            bool non_uniform{false};  // dyn_index / indexed descriptor varies per lane

            bool operator==(const SgprValue& o) const noexcept
            {
                return kind == o.kind && binding == o.binding && res_kind == o.res_kind &&
                       stride_bytes == o.stride_bytes && user_dword == o.user_dword &&
                       offset_bytes == o.offset_bytes && const_val == o.const_val && shift == o.shift &&
                       indexed == o.indexed && non_uniform == o.non_uniform;
            }
        };

        using SgprState = std::array<SgprValue, kMaxSgprs>;

        // The SGPR stands for a descriptor (or a bindless index) the translation binds instead of loading, so its
        // run-time value is not the guest's.
        constexpr bool isAluEncoding(gfx10::Encoding e) noexcept
        {
            using gfx10::Encoding;
            return e == Encoding::sop2 || e == Encoding::sopk || e == Encoding::sop1 || e == Encoding::sopc ||
                   e == Encoding::vop2 || e == Encoding::vop1 || e == Encoding::vopc || e == Encoding::vop3 ||
                   e == Encoding::vop3p;
        }

        constexpr bool holdsDescriptorValue(const SgprValue& v) noexcept
        {
            return v.kind == SgprKind::buffer_desc || v.kind == SgprKind::image_desc || v.kind == SgprKind::desc_tail ||
                   v.kind == SgprKind::dyn_index;
        }

        struct TableDescKey
        {
            uint8_t user_sgpr{0};
            uint32_t table_offset_bytes{0};
            uint8_t desc_dwords{4};
            uint32_t array_stride{0}; // 0 = single descriptor

            bool operator<(const TableDescKey& o) const noexcept
            {
                return std::tie(user_sgpr, table_offset_bytes, desc_dwords, array_stride) <
                       std::tie(o.user_sgpr, o.table_offset_bytes, o.desc_dwords, o.array_stride);
            }
        };

        ResourceKind kindFromUsedResource(const UsedResourceEntry& ur, uint8_t fallback_dwords) noexcept
        {
            const uint8_t dw = (ur.descriptor_dwords != 0u) ? ur.descriptor_dwords : fallback_dwords;
            if (dw >= 8u)
            {
                return (ur.resource_type == 3u) ? ResourceKind::storage_image : ResourceKind::sampled_image;
            }
            // Xbox FSSM resource_type: 2 = CBV, 3 = UAV, 0/1 = SRV/Sampler
            if (ur.resource_type == 3u)
            {
                return ResourceKind::ssbo_rw;
            }
            return ResourceKind::ssbo_ro;
        }

        const UsedResourceEntry* matchUsedResource(std::span<const UsedResourceEntry> used_resources,
                                                       uint8_t user_dword,
                                                       uint32_t table_offset_bytes) noexcept
        {
            const uint32_t table_offset_dw = table_offset_bytes / 4u;
            for (const auto& ur : used_resources)
            {
                if (ur.first_user_data_dword == user_dword && ur.table_offset_dwords == table_offset_dw)
                {
                    return &ur;
                }
            }
            for (const auto& ur : used_resources)
            {
                if (ur.table_offset_dwords == table_offset_dw)
                {
                    return &ur;
                }
            }
            return nullptr;
        }

        const UsedResourceEntry* matchRootDescriptor(std::span<const UsedResourceEntry> used_resources,
                                                         uint8_t user_dword) noexcept
        {
            for (const auto& ur : used_resources)
            {
                if (ur.root_type == root_entry::descriptor && ur.first_user_data_dword == user_dword)
                {
                    return &ur;
                }
            }
            return nullptr;
        }

        using SgprSet = std::bitset<kMaxSgprs>;

        // Scalar ops whose destination is also a source: read-modify-write, conditional moves, and SOPK forms that
        // only read it.
        bool readsDst(const gfx10::Instruction& inst) noexcept
        {
            using gfx10::OpId;
            switch (inst.id)
            {
            case OpId::s_cmovk_i32:
            case OpId::s_addk_i32:
            case OpId::s_mulk_i32:
            case OpId::s_cmov_b32:
            case OpId::s_cmov_b64:
            case OpId::s_bitset0_b32:
            case OpId::s_bitset0_b64:
            case OpId::s_bitset1_b32:
            case OpId::s_bitset1_b64:
                return true;
            default:
                return inst.enc == gfx10::Encoding::sopk && inst.info().has(gfx10::op_flag::sopk_src);
            }
        }

        // Conditional moves keep the old value when SCC is clear.
        bool conditionalWrite(const gfx10::Instruction& inst) noexcept
        {
            using gfx10::OpId;
            return inst.id == OpId::s_cmovk_i32 || inst.id == OpId::s_cmov_b32 || inst.id == OpId::s_cmov_b64;
        }

        // M0-relative scalar moves read an SGPR chosen at run time.
        bool relativeSgprRead(const gfx10::Instruction& inst) noexcept
        {
            using gfx10::OpId;
            return inst.id == OpId::s_movrels_b32 || inst.id == OpId::s_movrels_b64;
        }

        // Every SGPR an instruction reads (sources, memory bases, descriptors, offsets).
        template <class F>
        void forEachSgprRead(const gfx10::Instruction& inst, F&& f)
        {
            auto range = [&](uint32_t reg, uint32_t count) {
                for (uint32_t k = 0; k < count && reg + k < kMaxSgprs; ++k)
                {
                    f(reg + k);
                }
            };
            for (uint8_t i = 0; i < inst.src_count && i < inst.src.size(); ++i)
            {
                const auto& o = inst.src[i];
                if (o.type == gfx10::Operand::Kind::sgpr)
                {
                    range(o.reg, std::max<uint8_t>(1u, o.dwords));
                }
            }
            switch (inst.enc)
            {
            case gfx10::Encoding::smem:
                range(inst.sbase, inst.info().has(gfx10::op_flag::smem_buffer) ? 4u : 2u);
                if (inst.is_store || inst.is_atomic)
                {
                    range(inst.sdata, std::max<uint8_t>(1u, inst.data_dwords));
                }
                break;
            case gfx10::Encoding::mubuf:
            case gfx10::Encoding::mtbuf:
                range(inst.srsrc, 4u);
                range(inst.soffset, 1u);
                break;
            case gfx10::Encoding::mimg:
                range(inst.srsrc, inst.mimg_r128 ? 4u : 8u);
                if (inst.info().has(gfx10::op_flag::image_sampler))
                {
                    range(inst.mimg_ssamp, 4u);
                }
                break;
            case gfx10::Encoding::global:
                range(inst.saddr, 2u);
                break;
            case gfx10::Encoding::scratch:
                range(inst.saddr, 1u);
                break;
            default:
                break;
            }
            if (readsDst(inst) && inst.dst.type == gfx10::Operand::Kind::sgpr)
            {
                range(inst.dst.reg, std::max<uint8_t>(1u, inst.dst.dwords));
            }
        }

        void forEachSgprWrite(const gfx10::Instruction& inst, SgprSet& written)
        {
            auto range = [&](uint32_t reg, uint32_t count) {
                for (uint32_t k = 0; k < count && reg + k < kMaxSgprs; ++k)
                {
                    written.set(reg + k);
                }
            };
            if (inst.enc == gfx10::Encoding::smem)
            {
                if (inst.is_load || (inst.is_atomic && inst.glc))
                {
                    range(inst.sdata, std::max<uint8_t>(1u, inst.data_dwords));
                }
                return;
            }
            const bool sopk_src = inst.enc == gfx10::Encoding::sopk && inst.info().has(gfx10::op_flag::sopk_src);
            if (inst.dst.type == gfx10::Operand::Kind::sgpr && !sopk_src && !conditionalWrite(inst))
            {
                range(inst.dst.reg, std::max<uint8_t>(1u, inst.dst.dwords));
            }
            if (inst.sdst.type == gfx10::Operand::Kind::sgpr)
            {
                range(inst.sdst.reg, std::max<uint8_t>(1u, inst.sdst.dwords));
            }
        }

        bool isBranchInst(const gfx10::Instruction& inst) noexcept
        {
            return inst.id == gfx10::OpId::s_branch || inst.info().has(gfx10::op_flag::cond_branch);
        }

        bool isEndInst(const gfx10::Instruction& inst) noexcept
        {
            return inst.info().has(gfx10::op_flag::ends_program);
        }

        size_t computeBranchTarget(const gfx10::Instruction& g) noexcept
        {
            const int64_t next_off =
                static_cast<int64_t>(g.offset_bytes) + static_cast<int64_t>(g.word_count) * 4LL;
            const int16_t rel_dwords = static_cast<int16_t>(g.simm);
            const int64_t target = next_off + 4LL * static_cast<int64_t>(rel_dwords);
            return target >= 0 ? static_cast<size_t>(target) : 0u;
        }

        struct CfgBlock
        {
            size_t start_idx{0};
            size_t end_idx{0};
            std::vector<uint32_t> succs{};
        };

        std::vector<CfgBlock> buildCfg(std::span<const gfx10::Instruction> insts)
        {
            if (insts.empty())
            {
                return {};
            }

            std::set<size_t> leaders;
            leaders.insert(insts[0].offset_bytes);
            for (size_t i = 0; i < insts.size(); ++i)
            {
                if (isBranchInst(insts[i]))
                {
                    leaders.insert(computeBranchTarget(insts[i]));
                    if (i + 1 < insts.size())
                    {
                        leaders.insert(insts[i + 1].offset_bytes);
                    }
                }
                else if (isEndInst(insts[i]) && i + 1 < insts.size())
                {
                    leaders.insert(insts[i + 1].offset_bytes);
                }
            }

            std::vector<CfgBlock> blocks;
            std::map<size_t, uint32_t> offset_to_block;
            for (size_t i = 0; i < insts.size(); ++i)
            {
                if (blocks.empty() || leaders.count(insts[i].offset_bytes) != 0)
                {
                    CfgBlock bb{};
                    bb.start_idx = i;
                    bb.end_idx = i;
                    offset_to_block.emplace(insts[i].offset_bytes, static_cast<uint32_t>(blocks.size()));
                    blocks.push_back(std::move(bb));
                }
                blocks.back().end_idx = i + 1;
            }

            for (size_t bi = 0; bi < blocks.size(); ++bi)
            {
                auto& bb = blocks[bi];
                if (bb.start_idx >= bb.end_idx)
                {
                    continue;
                }
                const auto& last = insts[bb.end_idx - 1];
                if (isEndInst(last))
                {
                    continue;
                }
                if (isBranchInst(last))
                {
                    const auto it = offset_to_block.find(computeBranchTarget(last));
                    if (it != offset_to_block.end())
                    {
                        bb.succs.push_back(it->second);
                    }
                    if (last.id != gfx10::OpId::s_branch && bi + 1 < blocks.size())
                    {
                        bb.succs.push_back(static_cast<uint32_t>(bi + 1));
                    }
                }
                else if (bi + 1 < blocks.size())
                {
                    bb.succs.push_back(static_cast<uint32_t>(bi + 1));
                }
            }
            return blocks;
        }

        // GLOBAL loads with a 64-bit VGPR address whose high dword is, on every path, the s_getpc_b64 high dword
        // (moved, or added to with a carry: table offsets). They read the program's constant tables, which the emitter
        // serves without the address table. A must-analysis over the CFG: registers holding that dword.
        std::set<size_t> codeTableLoads(std::span<const gfx10::Instruction> insts, const std::vector<CfgBlock>& blocks)
        {
            using OpId = gfx10::OpId;
            using Kind = gfx10::Operand::Kind;
            struct Taint
            {
                SgprSet s{};
                std::bitset<256> v{};
                bool operator==(const Taint&) const = default;
            };
            std::set<size_t> out;
            if (std::none_of(insts.begin(), insts.end(), [](const auto& i) { return i.id == OpId::s_getpc_b64; }))
            {
                return out;
            }
            auto tainted = [](const Taint& t, const gfx10::Operand& o) {
                return (o.type == Kind::sgpr && o.reg < kMaxSgprs && t.s.test(o.reg)) ||
                       (o.type == Kind::vgpr && o.reg < 256u && t.v.test(o.reg));
            };
            auto transfer = [&](const gfx10::Instruction& inst, Taint& t, bool record) {
                if (record && inst.enc == gfx10::Encoding::global && inst.is_load && inst.saddr >= kMaxSgprs &&
                    inst.vaddr + 1u < 256u && t.v.test(inst.vaddr + 1u))
                {
                    out.insert(inst.offset_bytes);
                }
                const auto& s0 = inst.src[0];
                const auto& s1 = inst.src[1];
                bool keep = false;
                switch (inst.id)
                {
                case OpId::s_mov_b32:
                case OpId::v_mov_b32:
                case OpId::v_readfirstlane_b32: keep = tainted(t, s0); break;
                case OpId::s_add_u32:
                case OpId::s_addc_u32:
                case OpId::s_sub_u32:
                case OpId::s_subb_u32:
                case OpId::v_add_nc_u32:
                case OpId::v_add_co_ci_u32: keep = tainted(t, s0) || tainted(t, s1); break;
                case OpId::s_cselect_b32:
                case OpId::v_cndmask_b32: keep = tainted(t, s0) && tainted(t, s1); break;
                default: break;
                }
                SgprSet written{};
                forEachSgprWrite(inst, written);
                t.s &= ~written;
                const bool vgpr_dst = inst.dst.type == Kind::vgpr;
                if (vgpr_dst)
                {
                    for (uint32_t k = 0; k < std::max<uint8_t>(1u, inst.dst.dwords) && inst.dst.reg + k < 256u; ++k)
                    {
                        t.v.reset(inst.dst.reg + k);
                    }
                }
                else if (inst.enc == gfx10::Encoding::ds || inst.enc == gfx10::Encoding::mimg ||
                         inst.enc == gfx10::Encoding::mubuf || inst.enc == gfx10::Encoding::mtbuf ||
                         inst.id == OpId::v_swap_b32 || inst.id == OpId::v_movreld_b32 ||
                         inst.id == OpId::v_movrels_b32 || inst.id == OpId::v_movrelsd_b32)
                {
                    t.v.reset(); // VGPR writes not described by dst
                }
                if (inst.id == OpId::s_getpc_b64 && inst.dst.type == Kind::sgpr && inst.dst.reg + 1u < kMaxSgprs)
                {
                    t.s.set(inst.dst.reg + 1u);
                }
                else if (keep && inst.dst.type == Kind::sgpr && inst.dst.reg < kMaxSgprs)
                {
                    t.s.set(inst.dst.reg);
                }
                else if (keep && vgpr_dst && inst.dst.reg < 256u)
                {
                    t.v.set(inst.dst.reg);
                }
            };
            std::map<size_t, uint32_t> block_at;
            for (size_t bi = 0; bi < blocks.size(); ++bi)
            {
                block_at.emplace(insts[blocks[bi].start_idx].offset_bytes, static_cast<uint32_t>(bi));
            }
            std::vector<Taint> in(blocks.size());
            std::vector<bool> reached(blocks.size(), false);
            reached[0] = !blocks.empty();
            std::vector<uint32_t> work{0u};
            while (!blocks.empty() && !work.empty())
            {
                const uint32_t bi = work.back();
                work.pop_back();
                Taint cur = in[bi];
                std::vector<uint32_t> succs = blocks[bi].succs;
                for (size_t i = blocks[bi].start_idx; i < blocks[bi].end_idx; ++i)
                {
                    transfer(insts[i], cur, false);
                    if (insts[i].far_jump_target)
                    {
                        if (const auto it = block_at.find(*insts[i].far_jump_target); it != block_at.end())
                        {
                            succs.push_back(it->second);
                        }
                    }
                }
                for (const uint32_t succ : succs)
                {
                    Taint merged = cur;
                    if (reached[succ])
                    {
                        merged.s &= in[succ].s;
                        merged.v &= in[succ].v;
                    }
                    if (!reached[succ] || !(merged == in[succ]))
                    {
                        reached[succ] = true;
                        in[succ] = merged;
                        work.push_back(succ);
                    }
                }
            }
            for (size_t bi = 0; bi < blocks.size(); ++bi)
            {
                Taint cur = in[bi];
                for (size_t i = blocks[bi].start_idx; reached[bi] && i < blocks[bi].end_idx; ++i)
                {
                    transfer(insts[i], cur, true);
                }
            }
            return out;
        }

        // Descriptor fetches (elided; the binding replaces them) that the program turns into an address read
        // through the address table: an SMEM base, a BVH T#, a raw GLOBAL address. A may-analysis over the CFG
        // maps each register to the fetches its value derives from.
        std::vector<size_t> descriptorWordsUsedAsAddresses(std::span<const gfx10::Instruction> insts,
                                                               const std::vector<CfgBlock>& blocks,
                                                               const ResourcePlan& plan)
        {
            using Kind = gfx10::Operand::Kind;
            using OpId = gfx10::OpId;
            std::map<size_t, uint32_t> fetch_bit;
            for (const auto& [off, info] : plan.inst_map)
            {
                if (info.is_descriptor_fetch && !info.indexed)
                {
                    fetch_bit.emplace(off, static_cast<uint32_t>(std::min<size_t>(fetch_bit.size(), 63u)));
                }
            }
            if (fetch_bit.empty() || blocks.empty() ||
                std::none_of(plan.inst_map.begin(), plan.inst_map.end(), [](const auto& e) { return e.second.raw_address; }))
            {
                return {};
            }
            struct Taint
            {
                std::array<uint64_t, kMaxSgprs> s{};
                std::array<uint64_t, 256> v{};
                bool operator==(const Taint&) const = default;
            };
            uint64_t needed = 0;
            auto read = [](const Taint& t, const gfx10::Operand& o) -> uint64_t {
                uint64_t m = 0;
                for (uint32_t k = 0; k < std::max<uint8_t>(1u, o.dwords); ++k)
                {
                    if (o.type == Kind::sgpr && o.reg + k < kMaxSgprs) m |= t.s[o.reg + k];
                    if (o.type == Kind::vgpr && o.reg + k < 256u) m |= t.v[o.reg + k];
                }
                return m;
            };
            auto range = [](const auto& regs, uint32_t first, uint32_t count) -> uint64_t {
                uint64_t m = 0;
                for (uint32_t k = 0; k < count && first + k < regs.size(); ++k) m |= regs[first + k];
                return m;
            };
            auto transfer = [&](const gfx10::Instruction& inst, Taint& t, bool record) {
                if (record)
                {
                    const auto* info = plan.findInst(inst.offset_bytes);
                    if (info != nullptr && info->raw_address)
                    {
                        if (inst.enc == gfx10::Encoding::smem)
                        {
                            needed |= range(t.s, inst.sbase, inst.info().has(gfx10::op_flag::smem_buffer) ? 4u : 2u);
                        }
                        else if (inst.enc == gfx10::Encoding::mubuf || inst.enc == gfx10::Encoding::mtbuf)
                        {
                            needed |= range(t.s, inst.srsrc, 4u);
                        }
                        else if (inst.enc == gfx10::Encoding::mimg)
                        {
                            needed |= range(t.s, inst.srsrc, 4u);
                        }
                        else if (inst.enc == gfx10::Encoding::global)
                        {
                            needed |= inst.saddr < kMaxSgprs ? range(t.s, inst.saddr, 2u) : range(t.v, inst.vaddr, 2u);
                        }
                    }
                }
                uint64_t m = 0;
                const bool alu = isAluEncoding(inst.enc);
                if (alu)
                {
                    for (uint8_t i = 0; i < inst.src_count && i < inst.src.size(); ++i)
                    {
                        m |= read(t, inst.src[i]);
                    }
                }
                SgprSet written{};
                forEachSgprWrite(inst, written);
                for (size_t r = 0; r < kMaxSgprs; ++r)
                {
                    if (written.test(r)) t.s[r] = 0;
                }
                if (inst.dst.type == Kind::vgpr)
                {
                    for (uint32_t k = 0; k < std::max<uint8_t>(1u, inst.dst.dwords) && inst.dst.reg + k < 256u; ++k)
                    {
                        t.v[inst.dst.reg + k] = alu ? m : 0u;
                    }
                }
                else if (inst.enc == gfx10::Encoding::ds || inst.enc == gfx10::Encoding::mimg ||
                         inst.enc == gfx10::Encoding::mubuf || inst.enc == gfx10::Encoding::mtbuf ||
                         inst.enc == gfx10::Encoding::global || inst.enc == gfx10::Encoding::flat ||
                         inst.enc == gfx10::Encoding::scratch || inst.id == OpId::v_swap_b32 ||
                         inst.id == OpId::v_movreld_b32 || inst.id == OpId::v_movrels_b32 ||
                         inst.id == OpId::v_movrelsd_b32)
                {
                    t.v.fill(0u); // VGPR writes not described by dst
                }
                if (alu && inst.dst.type == Kind::sgpr)
                {
                    for (uint32_t k = 0; k < std::max<uint8_t>(1u, inst.dst.dwords) && inst.dst.reg + k < kMaxSgprs; ++k)
                    {
                        t.s[inst.dst.reg + k] = m;
                    }
                }
                if (inst.enc == gfx10::Encoding::smem && inst.is_load)
                {
                    if (const auto it = fetch_bit.find(inst.offset_bytes); it != fetch_bit.end())
                    {
                        for (uint32_t k = 0; k < std::max<uint8_t>(1u, inst.data_dwords) && inst.sdata + k < kMaxSgprs; ++k)
                        {
                            t.s[inst.sdata + k] = uint64_t{1} << it->second;
                        }
                    }
                }
            };
            std::map<size_t, uint32_t> block_at;
            for (size_t bi = 0; bi < blocks.size(); ++bi)
            {
                block_at.emplace(insts[blocks[bi].start_idx].offset_bytes, static_cast<uint32_t>(bi));
            }
            std::vector<Taint> in(blocks.size());
            std::vector<bool> reached(blocks.size(), false);
            reached[0] = true;
            std::vector<uint32_t> work{0u};
            while (!work.empty())
            {
                const uint32_t bi = work.back();
                work.pop_back();
                Taint cur = in[bi];
                std::vector<uint32_t> succs = blocks[bi].succs;
                for (size_t i = blocks[bi].start_idx; i < blocks[bi].end_idx; ++i)
                {
                    transfer(insts[i], cur, false);
                    if (insts[i].far_jump_target)
                    {
                        if (const auto it = block_at.find(*insts[i].far_jump_target); it != block_at.end())
                        {
                            succs.push_back(it->second);
                        }
                    }
                }
                for (const uint32_t succ : succs)
                {
                    Taint merged = cur;
                    if (reached[succ])
                    {
                        for (size_t r = 0; r < kMaxSgprs; ++r) merged.s[r] |= in[succ].s[r];
                        for (size_t r = 0; r < 256u; ++r) merged.v[r] |= in[succ].v[r];
                    }
                    if (!reached[succ] || !(merged == in[succ]))
                    {
                        reached[succ] = true;
                        in[succ] = merged;
                        work.push_back(succ);
                    }
                }
            }
            for (size_t bi = 0; bi < blocks.size(); ++bi)
            {
                Taint cur = in[bi];
                for (size_t i = blocks[bi].start_idx; reached[bi] && i < blocks[bi].end_idx; ++i)
                {
                    transfer(insts[i], cur, true);
                }
            }
            std::vector<size_t> out;
            for (const auto& [off, bit] : fetch_bit)
            {
                if ((needed >> bit) & 1u) out.push_back(off);
            }
            return out;
        }

        // Initial user-data SGPR dwords [0, inline_user_dwords) whose runtime value reaches any raw_address or
        // loads_descriptor_words instruction (such as the compute parameter-spill pointer in s[0:1], table pointers
        // whose descriptor words are loaded as data, or root descriptor VAs used in raw pointer arithmetic).
        uint32_t userDataUsedByRawAddresses(std::span<const gfx10::Instruction> insts,
                                            const std::vector<CfgBlock>& blocks, const ResourcePlan& plan,
                                            uint8_t user_sgpr_base, uint32_t inline_user_dwords)
        {
            using Kind = gfx10::Operand::Kind;
            using OpId = gfx10::OpId;
            if (blocks.empty() || inline_user_dwords == 0u ||
                std::none_of(plan.inst_map.begin(), plan.inst_map.end(), [](const auto& e) {
                    return e.second.raw_address || e.second.loads_descriptor_words;
                }))
            {
                return 0u;
            }

            struct Taint
            {
                std::array<uint32_t, kMaxSgprs> s{};
                std::array<uint32_t, 256> v{};
                bool operator==(const Taint&) const = default;
            };

            uint32_t needed = 0u;
            auto read = [](const Taint& t, const gfx10::Operand& o) -> uint32_t {
                uint32_t m = 0u;
                for (uint32_t k = 0; k < std::max<uint8_t>(1u, o.dwords); ++k)
                {
                    if (o.type == Kind::sgpr && o.reg + k < kMaxSgprs) m |= t.s[o.reg + k];
                    if (o.type == Kind::vgpr && o.reg + k < 256u) m |= t.v[o.reg + k];
                }
                return m;
            };
            auto range = [](const auto& regs, uint32_t first, uint32_t count) -> uint32_t {
                uint32_t m = 0u;
                for (uint32_t k = 0; k < count && first + k < regs.size(); ++k) m |= regs[first + k];
                return m;
            };

            auto transfer = [&](const gfx10::Instruction& inst, Taint& t, bool record) {
                if (record)
                {
                    const auto* info = plan.findInst(inst.offset_bytes);
                    if (info != nullptr && (info->raw_address || info->loads_descriptor_words))
                    {
                        if (inst.enc == gfx10::Encoding::smem)
                        {
                            const uint32_t base_dw = inst.info().has(gfx10::op_flag::smem_buffer) ? 4u : 2u;
                            needed |= range(t.s, inst.sbase, base_dw);
                            if (inst.src_count >= 2u && inst.src[1].type == Kind::sgpr && inst.src[1].reg < kMaxSgprs)
                            {
                                needed |= t.s[inst.src[1].reg];
                            }
                        }
                        else if (inst.enc == gfx10::Encoding::mubuf || inst.enc == gfx10::Encoding::mtbuf)
                        {
                            needed |= range(t.s, inst.srsrc, 4u);
                            if (inst.src_count >= 3u && inst.src[2].type == Kind::sgpr && inst.src[2].reg < kMaxSgprs)
                            {
                                needed |= t.s[inst.src[2].reg];
                            }
                        }
                        else if (inst.enc == gfx10::Encoding::mimg)
                        {
                            needed |= range(t.s, inst.srsrc, 4u);
                        }
                        else if (inst.enc == gfx10::Encoding::global)
                        {
                            if (inst.saddr < kMaxSgprs)
                            {
                                needed |= range(t.s, inst.saddr, 2u) | range(t.v, inst.vaddr, 1u);
                            }
                            else
                            {
                                needed |= range(t.v, inst.vaddr, 2u);
                            }
                        }
                    }
                }

                uint32_t m = 0u;
                const bool alu = isAluEncoding(inst.enc);
                if (alu)
                {
                    for (uint8_t i = 0; i < inst.src_count && i < inst.src.size(); ++i)
                    {
                        m |= read(t, inst.src[i]);
                    }
                }
                SgprSet written{};
                forEachSgprWrite(inst, written);
                for (size_t r = 0; r < kMaxSgprs; ++r)
                {
                    if (written.test(r)) t.s[r] = 0u;
                }
                if (inst.dst.type == Kind::vgpr)
                {
                    for (uint32_t k = 0; k < std::max<uint8_t>(1u, inst.dst.dwords) && inst.dst.reg + k < 256u; ++k)
                    {
                        t.v[inst.dst.reg + k] = alu ? m : 0u;
                    }
                }
                else if (inst.id == OpId::v_swap_b32 || inst.id == OpId::v_movreld_b32 ||
                         inst.id == OpId::v_movrels_b32 || inst.id == OpId::v_movrelsd_b32)
                {
                    t.v.fill(0u);
                }
                if (alu && inst.dst.type == Kind::sgpr)
                {
                    for (uint32_t k = 0; k < std::max<uint8_t>(1u, inst.dst.dwords) && inst.dst.reg + k < kMaxSgprs; ++k)
                    {
                        t.s[inst.dst.reg + k] = m;
                    }
                }
            };

            std::map<size_t, uint32_t> block_at;
            for (size_t bi = 0; bi < blocks.size(); ++bi)
            {
                block_at.emplace(insts[blocks[bi].start_idx].offset_bytes, static_cast<uint32_t>(bi));
            }
            std::vector<Taint> in(blocks.size());
            std::vector<bool> reached(blocks.size(), false);
            const uint32_t limit = std::min<uint32_t>(inline_user_dwords, 32u);
            for (uint32_t d = 0; d < limit && user_sgpr_base + d < kMaxSgprs; ++d)
            {
                in[0].s[user_sgpr_base + d] = uint32_t{1} << d;
            }
            reached[0] = true;
            std::vector<uint32_t> work{0u};
            while (!work.empty())
            {
                const uint32_t bi = work.back();
                work.pop_back();
                Taint cur = in[bi];
                std::vector<uint32_t> succs = blocks[bi].succs;
                for (size_t i = blocks[bi].start_idx; i < blocks[bi].end_idx; ++i)
                {
                    transfer(insts[i], cur, false);
                    if (insts[i].far_jump_target)
                    {
                        if (const auto it = block_at.find(*insts[i].far_jump_target); it != block_at.end())
                        {
                            succs.push_back(it->second);
                        }
                    }
                }
                for (const uint32_t succ : succs)
                {
                    Taint merged = cur;
                    if (reached[succ])
                    {
                        for (size_t r = 0; r < kMaxSgprs; ++r) merged.s[r] |= in[succ].s[r];
                        for (size_t r = 0; r < 256u; ++r) merged.v[r] |= in[succ].v[r];
                    }
                    if (!reached[succ] || !(merged == in[succ]))
                    {
                        reached[succ] = true;
                        in[succ] = merged;
                        work.push_back(succ);
                    }
                }
            }
            for (size_t bi = 0; bi < blocks.size(); ++bi)
            {
                Taint cur = in[bi];
                for (size_t i = blocks[bi].start_idx; reached[bi] && i < blocks[bi].end_idx; ++i)
                {
                    transfer(insts[i], cur, true);
                }
            }
            return needed;
        }

        SgprValue mergeValue(const SgprValue& a, const SgprValue& b) noexcept
        {
            if (a == b) return a;
            if (a.kind == SgprKind::unknown) return b;
            if (b.kind == SgprKind::unknown) return a;
            if (isWeak(a.kind) && !isWeak(b.kind)) return b;
            if (isWeak(b.kind) && !isWeak(a.kind)) return a;
            return {};
        }

        bool mergeState(SgprState& dst, const SgprState& incoming, bool dst_initialized) noexcept
        {
            if (!dst_initialized)
            {
                dst = incoming;
                return true;
            }
            bool changed = false;
            for (size_t i = 0; i < kMaxSgprs; ++i)
            {
                const SgprValue merged = mergeValue(dst[i], incoming[i]);
                if (!(merged == dst[i]))
                {
                    dst[i] = merged;
                    changed = true;
                }
            }
            return changed;
        }

        std::optional<uint32_t> evalConstOperand(const gfx10::Operand& op, const SgprState& st) noexcept
        {
            if (op.type == gfx10::Operand::Kind::inline_int || op.type == gfx10::Operand::Kind::literal)
            {
                return op.imm_u32;
            }
            if (op.type == gfx10::Operand::Kind::null_reg)
            {
                return 0u;
            }
            if (op.type == gfx10::Operand::Kind::sgpr && op.reg < kMaxSgprs &&
                st[op.reg].kind == SgprKind::const_u32)
            {
                return st[op.reg].const_val;
            }
            return std::nullopt;
        }

        void writeSgpr(SgprState& st, uint32_t reg, const SgprValue& val) noexcept
        {
            if (reg < kMaxSgprs)
            {
                st[reg] = val;
            }
        }

        void clearSgprRange(SgprState& st, uint32_t reg, uint32_t count) noexcept
        {
            for (uint32_t i = 0; i < count && (reg + i) < kMaxSgprs; ++i)
            {
                st[reg + i] = {};
            }
        }

        bool isSgprOperand(const gfx10::Operand& op) noexcept
        {
            return op.type == gfx10::Operand::Kind::sgpr && op.reg < kMaxSgprs;
        }

        bool operandsAre(const gfx10::Operand& a, const gfx10::Operand& b, uint16_t sgpr, uint16_t vgpr) noexcept
        {
            const bool a_s = a.type == gfx10::Operand::Kind::sgpr && a.reg == sgpr;
            const bool a_v = a.type == gfx10::Operand::Kind::vgpr && a.reg == vgpr;
            const bool b_s = b.type == gfx10::Operand::Kind::sgpr && b.reg == sgpr;
            const bool b_v = b.type == gfx10::Operand::Kind::vgpr && b.reg == vgpr;
            return (a_s && b_v) || (a_v && b_s);
        }

        bool sameMaskReg(const gfx10::Operand& a, const gfx10::Operand& b) noexcept
        {
            return a.type == b.type && (a.type != gfx10::Operand::Kind::sgpr || a.reg == b.reg);
        }

        // Recognizes the head of a descriptor waterfall loop:
        //   loop: v_readfirstlane_b32 sN, vM
        //         v_cmp_eq_u32 mask, sN, vM          (possibly combined with further compares via s_and)
        //         s_and_saveexec_b{32,64} sX, mask
        //         ...
        //         s_cbranch_execnz loop              (backward)
        bool isWaterfallHead(std::span<const gfx10::Instruction> insts, size_t i,
                               const std::vector<CfgBlock>& blocks) noexcept
        {
            const auto& rfl = insts[i];
            if (rfl.dst.type != gfx10::Operand::Kind::sgpr || rfl.src[0].type != gfx10::Operand::Kind::vgpr)
            {
                return false;
            }
            const uint16_t s = rfl.dst.reg;
            const uint16_t v = rfl.src[0].reg;
            constexpr size_t kWindow = 12;
            std::optional<gfx10::Operand> mask;
            size_t j = i + 1;
            for (; j < insts.size() && j <= i + kWindow; ++j)
            {
                const auto& c = insts[j];
                if (c.id == gfx10::OpId::v_cmp_eq_u32 || c.id == gfx10::OpId::v_cmp_eq_i32 ||
                    c.id == gfx10::OpId::v_cmpx_eq_u32 || c.id == gfx10::OpId::v_cmpx_eq_i32)
                {
                    if (operandsAre(c.src[0], c.src[1], s, v))
                    {
                        mask = c.sdst;
                        break;
                    }
                }
                if (isBranchInst(c) || isEndInst(c))
                {
                    return false;
                }
            }
            if (!mask.has_value())
            {
                return false;
            }
            // v_cmpx_eq_u32 exec, sN, vM narrows EXEC itself (the loop then ends with s_andn2_wrexec).
            bool saveexec = insts[j].info().has(gfx10::op_flag::cmpx);
            for (++j; !saveexec && j < insts.size() && j <= i + kWindow * 2; ++j)
            {
                const auto& c = insts[j];
                if (c.id == gfx10::OpId::s_and_saveexec_b32 || c.id == gfx10::OpId::s_and_saveexec_b64)
                {
                    saveexec = true;
                    break;
                }
                if (isBranchInst(c) || isEndInst(c))
                {
                    return false;
                }
                // A mask combined with another compare: follow s_and_b{32,64} dst, mask, ...
                if ((c.id == gfx10::OpId::s_and_b32 || c.id == gfx10::OpId::s_and_b64) &&
                    (sameMaskReg(c.src[0], *mask) || sameMaskReg(c.src[1], *mask)))
                {
                    mask = c.dst;
                }
            }
            if (!saveexec)
            {
                return false;
            }
            // The loop must branch back (execnz) to a block at or before the readfirstlane.
            const size_t head_off = rfl.offset_bytes;
            for (size_t k = j + 1; k < insts.size(); ++k)
            {
                const auto& b = insts[k];
                if (b.id == gfx10::OpId::s_cbranch_execnz)
                {
                    const size_t target = computeBranchTarget(b);
                    if (target <= head_off)
                    {
                        for (const auto& bb : blocks)
                        {
                            if (insts[bb.start_idx].offset_bytes == target)
                            {
                                return true;
                            }
                        }
                    }
                    return false;
                }
                if (isEndInst(b))
                {
                    return false;
                }
            }
            return false;
        }

        bool isIdentityCompare(const gfx10::Instruction& c, uint16_t s, uint16_t v) noexcept
        {
            return (c.id == gfx10::OpId::v_cmp_eq_u32 || c.id == gfx10::OpId::v_cmp_eq_i32 ||
                    c.id == gfx10::OpId::v_cmpx_eq_u32 || c.id == gfx10::OpId::v_cmpx_eq_i32) &&
                   operandsAre(c.src[0], c.src[1], s, v);
        }

        bool isExecOperand(const gfx10::Operand& op) noexcept
        {
            return op.type == gfx10::Operand::Kind::exec_lo;
        }

        // SGPRs an instruction may write, as [first, first + count), with `exec` set when it may write EXEC or VCC
        // beyond them. Returns false for an instruction whose writes are not modelled (it ends the analysis).
        struct ScalarWrites
        {
            uint32_t first{0};
            uint32_t count{0};
            bool exec_or_vcc{false};
        };

        bool scalarWritesOf(const gfx10::Instruction& c, ScalarWrites& w) noexcept
        {
            using gfx10::Encoding;
            const auto& info = c.info();
            const auto dst_range = [&](const gfx10::Operand& d, uint32_t dwords) {
                if (d.type == gfx10::Operand::Kind::sgpr)
                {
                    w.first = d.reg;
                    w.count = dwords;
                }
                else if (d.type != gfx10::Operand::Kind::none && d.type != gfx10::Operand::Kind::null_reg &&
                         d.type != gfx10::Operand::Kind::m0)
                {
                    w.exec_or_vcc = true;
                }
            };
            switch (c.enc)
            {
            case Encoding::sopp:
                return !isBranchInst(c) && !isEndInst(c);
            case Encoding::sopc:
                return true;
            case Encoding::sop2:
            case Encoding::sopk:
                if (info.has(gfx10::op_flag::sopk_src)) return true;
                dst_range(c.dst, info.dst_dwords);
                return true;
            case Encoding::sop1:
                // Only moves: other SOP1 opcodes include the *_saveexec / *_wrexec forms that write EXEC implicitly.
                if (c.id != gfx10::OpId::s_mov_b32 && c.id != gfx10::OpId::s_mov_b64) return false;
                dst_range(c.dst, info.dst_dwords);
                return true;
            case Encoding::smem:
                if (!info.has(gfx10::op_flag::load)) return false;
                dst_range(c.dst, c.data_dwords);
                return true;
            case Encoding::vop1:
            case Encoding::vop2:
            case Encoding::vop3:
            case Encoding::vop3p:
                if (info.table == Encoding::vopc || info.has(gfx10::op_flag::vop3b) ||
                    (c.enc == Encoding::vop2 && info.has(gfx10::op_flag::carry_out)))
                {
                    return false;
                }
                if (c.dst.type != gfx10::Operand::Kind::vgpr) dst_range(c.dst, 1u);
                return true;
            case Encoding::vopc:
                return false;
            case Encoding::ds:
            case Encoding::mubuf:
            case Encoding::mtbuf:
            case Encoding::mimg:
            case Encoding::flat:
            case Encoding::global:
            case Encoding::scratch:
                return true;
            default:
                return false;
            }
        }

        bool overlaps(const ScalarWrites& w, std::optional<uint16_t> reg, uint32_t dwords) noexcept
        {
            return reg.has_value() && w.count != 0u && w.first < *reg + dwords && *reg < w.first + w.count;
        }

        // A one-block waterfall loop whose back edge is never taken. With the head lowered as identity, the
        // compare passes for every active lane, so the body runs once and leaves EXEC empty. Returns the index
        // of its s_cbranch_execnz.
        std::optional<size_t> singleTripLatch(std::span<const gfx10::Instruction> insts, size_t head,
                                                const std::vector<CfgBlock>& blocks) noexcept
        {
            const CfgBlock* bb = nullptr;
            for (const auto& b : blocks)
            {
                if (b.start_idx <= head && head < b.end_idx) bb = &b; // end_idx is one past the last
            }
            if (bb == nullptr || bb->start_idx == 0u) return std::nullopt;
            const size_t latch = bb->end_idx - 1u;
            const size_t head_off = insts[bb->start_idx].offset_bytes;
            if (insts[latch].id != gfx10::OpId::s_cbranch_execnz || computeBranchTarget(insts[latch]) != head_off)
            {
                return std::nullopt;
            }
            const auto& before = insts[bb->start_idx - 1u];
            if (before.id == gfx10::OpId::s_branch || isEndInst(before)) return std::nullopt;
            for (size_t k = 0; k < insts.size(); ++k)
            {
                if (k != latch && isBranchInst(insts[k]) && computeBranchTarget(insts[k]) == head_off)
                {
                    return std::nullopt;
                }
            }
            constexpr uint32_t mask_dwords = 2u; // the compare's mask: a pair, also for wave32 (conservative)
            size_t pre_start = 0u;
            for (const auto& b : blocks)
            {
                if (b.start_idx < bb->start_idx && bb->start_idx <= b.end_idx) pre_start = b.start_idx;
            }

            // sR = EXEC on entry, from the last write before the loop within the preheader block.
            const auto entry_copy_of_exec = [&](uint16_t reg, uint32_t dwords) {
                for (size_t k = bb->start_idx; k-- > pre_start;)
                {
                    const auto& c = insts[k];
                    if ((c.id == gfx10::OpId::s_mov_b32 || c.id == gfx10::OpId::s_mov_b64) &&
                        c.dst.type == gfx10::Operand::Kind::sgpr && c.dst.reg == reg && isExecOperand(c.src[0]))
                    {
                        return true;
                    }
                    ScalarWrites w{};
                    if (isBranchInst(c) || !scalarWritesOf(c, w) || w.exec_or_vcc || overlaps(w, reg, dwords))
                    {
                        return false;
                    }
                }
                return false;
            };

            const auto wrexec_dwords = [](const gfx10::Instruction& c) {
                return c.id == gfx10::OpId::s_andn2_wrexec_b64 ? 2u : 1u;
            };
            const uint16_t s = insts[head].dst.reg;
            const uint16_t v = insts[head].src[0].reg;
            enum class ExecState : uint8_t { entry, empty };
            ExecState exec = ExecState::entry;
            std::optional<uint16_t> mask_sgpr, saved_sgpr;
            uint32_t saved_dwords = 1u;
            bool mask_vcc = false, compared = false;
            std::vector<ScalarWrites> loop_writes;
            const auto written_in_loop = [&](uint16_t reg, uint32_t dwords) {
                for (const auto& w : loop_writes)
                {
                    if (overlaps(w, reg, dwords)) return true;
                }
                return false;
            };
            for (size_t k = bb->start_idx; k < latch; ++k)
            {
                const auto& c = insts[k];
                if (exec == ExecState::empty) return std::nullopt; // nothing may follow the EXEC update
                if (k > head && !compared && isIdentityCompare(c, s, v))
                {
                    compared = true;
                    if (c.info().has(gfx10::op_flag::cmpx)) continue; // EXEC &= true
                    if (c.sdst.type == gfx10::Operand::Kind::sgpr) mask_sgpr = c.sdst.reg;
                    else if (c.sdst.type == gfx10::Operand::Kind::vcc_lo || c.enc == gfx10::Encoding::vopc) mask_vcc = true;
                    else return std::nullopt;
                    continue;
                }
                if ((c.id == gfx10::OpId::s_and_saveexec_b32 || c.id == gfx10::OpId::s_and_saveexec_b64) &&
                    !saved_sgpr && c.dst.type == gfx10::Operand::Kind::sgpr &&
                    ((mask_sgpr && c.src[0].type == gfx10::Operand::Kind::sgpr && c.src[0].reg == *mask_sgpr) ||
                     (mask_vcc && c.src[0].type == gfx10::Operand::Kind::vcc_lo)))
                {
                    saved_sgpr = c.dst.reg; // sX = EXEC, EXEC &= mask (all active lanes)
                    saved_dwords = (c.id == gfx10::OpId::s_and_saveexec_b64) ? 2u : 1u;
                    continue;
                }
                if ((c.id == gfx10::OpId::s_andn2_wrexec_b32 || c.id == gfx10::OpId::s_andn2_wrexec_b64) &&
                    compared && !saved_sgpr && c.dst.type == gfx10::Operand::Kind::sgpr &&
                    c.src[0].type == gfx10::Operand::Kind::sgpr && c.src[0].reg == c.dst.reg &&
                    !written_in_loop(c.dst.reg, wrexec_dwords(c)) && entry_copy_of_exec(c.dst.reg, wrexec_dwords(c)))
                {
                    exec = ExecState::empty; // sR & ~EXEC with sR == EXEC
                    continue;
                }
                if ((c.id == gfx10::OpId::s_xor_b32 || c.id == gfx10::OpId::s_xor_b64) && saved_sgpr &&
                    isExecOperand(c.dst) &&
                    ((isExecOperand(c.src[0]) && c.src[1].type == gfx10::Operand::Kind::sgpr && c.src[1].reg == *saved_sgpr) ||
                     (isExecOperand(c.src[1]) && c.src[0].type == gfx10::Operand::Kind::sgpr && c.src[0].reg == *saved_sgpr)))
                {
                    exec = ExecState::empty; // EXEC ^ sX with sX == EXEC
                    continue;
                }
                ScalarWrites w{};
                if (!scalarWritesOf(c, w) || w.exec_or_vcc || overlaps(w, saved_sgpr, saved_dwords) ||
                    overlaps(w, mask_sgpr, mask_dwords) || (k > head && !compared && overlaps(w, s, 1u)) ||
                    (k > head && !compared && c.dst.type == gfx10::Operand::Kind::vgpr && c.dst.reg == v))
                {
                    return std::nullopt;
                }
                loop_writes.push_back(w);
            }
            if (exec != ExecState::empty) return std::nullopt;
            return latch;
        }

        struct BindingUsage
        {
            bool img_store{false};
            bool img_atomic{false};
            bool img_sampled_op{false}; // sample / gather / get_lod / load_mip
            bool img_load{false};
            bool texel_store{false};
            bool as_sampler{false};
        };

        constexpr uint32_t bitReverse(uint32_t v) noexcept
        {
            uint32_t r = 0;
            for (int i = 0; i < 32; ++i)
            {
                r |= ((v >> i) & 1u) << (31 - i);
            }
            return r;
        }

        uint8_t log2Floor(uint32_t v) noexcept
        {
            return static_cast<uint8_t>(31 - std::countl_zero(std::max<uint32_t>(v, 1u)));
        }
    } // namespace

    const InstResourceInfo* ResourcePlan::findInst(size_t offset_bytes) const noexcept
    {
        const auto it = inst_map.find(offset_bytes);
        return (it != inst_map.end()) ? &it->second : nullptr;
    }

    const ResourceBinding* ResourcePlan::findBinding(uint32_t binding) const noexcept
    {
        for (const auto& b : bindings)
        {
            if (b.binding == binding)
            {
                return &b;
            }
        }
        return nullptr;
    }

    const ResourceBinding* ResourcePlan::addressTable() const noexcept
    {
        for (const auto& b : bindings)
        {
            if (b.is_address_table)
            {
                return &b;
            }
        }
        return nullptr;
    }

    const ResourceBinding* ResourcePlan::typedBufferTable() const noexcept
    {
        for (const auto& b : bindings)
        {
            if (b.is_typed_buffer_table)
            {
                return &b;
            }
        }
        return nullptr;
    }

    const ResourceBinding* ResourcePlan::bindlessResourceIndir() const noexcept
    {
        for (const auto& b : bindings)
        {
            if (b.is_bindless_resource_indir)
            {
                return &b;
            }
        }
        return nullptr;
    }

    const ResourceBinding* ResourcePlan::bindlessSamplerIndir() const noexcept
    {
        for (const auto& b : bindings)
        {
            if (b.is_bindless_sampler_indir)
            {
                return &b;
            }
        }
        return nullptr;
    }

    bool ResourcePlan::hasBindlessResources() const noexcept
    {
        return std::any_of(bindings.begin(), bindings.end(),
                           [](const ResourceBinding& b) { return b.is_array && b.kind != ResourceKind::sampler; });
    }

    bool ResourcePlan::hasBindlessSamplers() const noexcept
    {
        return std::any_of(bindings.begin(), bindings.end(),
                           [](const ResourceBinding& b) { return b.is_array && b.kind == ResourceKind::sampler; });
    }

    bool ResourcePlan::usesHeapTypedTable() const noexcept
    {
        return std::any_of(bindings.begin(), bindings.end(),
                           [](const ResourceBinding& b) { return b.uses_heap_typed_table; });
    }

    uint32_t ResourcePlan::typedTableEntries() const noexcept
    {
        uint32_t n = 0;
        for (const auto& b : bindings)
        {
            if (b.typed_table_slot != UINT32_MAX && !b.is_array)
            {
                n = std::max(n, b.typed_table_slot + 1u);
            }
        }
        return n;
    }

    void lowerTypedBuffersToStorage(ResourcePlan& plan)
    {
        // Runtime-stride bindings (analyzeResources) may already have slots and the table.
        uint32_t slots = plan.typedTableEntries();
        uint32_t next_binding = 0;
        std::unordered_map<uint32_t, ResourceKind> lowered;
        bool need_local_table = false;
        for (auto& b : plan.bindings)
        {
            next_binding = std::max(next_binding, b.binding + 1u);
            if (!isTexelBufferKind(b.kind))
            {
                continue;
            }
            b.kind = b.kind == ResourceKind::storage_texel_buffer ? ResourceKind::ssbo_rw : ResourceKind::ssbo_ro;
            if (b.is_array)
            {
                b.uses_heap_typed_table = true;
            }
            else
            {
                b.typed_table_slot = slots++;
                need_local_table = true;
            }
            lowered.emplace(b.binding, b.kind);
        }
        if (lowered.empty())
        {
            return;
        }
        for (auto& [off, info] : plan.inst_map)
        {
            if (const auto it = lowered.find(info.binding); it != lowered.end() && info.resolved)
            {
                info.kind = it->second;
            }
        }
        if (!need_local_table || plan.typedBufferTable() != nullptr)
        {
            return;
        }
        ResourceBinding table{};
        table.binding = next_binding;
        table.kind = ResourceKind::ssbo_ro;
        table.is_typed_buffer_table = true;
        table.debug_name = "typed_buffer_table";
        plan.bindings.push_back(std::move(table));
    }

    bool ResourcePlan::isWaterfallReadfirstlane(size_t offset_bytes) const noexcept
    {
        return std::find(waterfall_readfirstlanes.begin(), waterfall_readfirstlanes.end(), offset_bytes) !=
               waterfall_readfirstlanes.end();
    }

    ResourcePlan analyzeResources(std::span<const gfx10::Instruction> insts,
                                    std::span<const RootLayoutEntry> root_layout,
                                    std::span<const UsedResourceEntry> used_resources,
                                    uint32_t compute_pgm_rsrc2, uint8_t user_sgpr_base)
    {
        ResourcePlan plan{};
        plan.oracle_abi = root_layout.empty() && used_resources.empty();
        plan.tgid_y_en = ((compute_pgm_rsrc2 >> 8) & 1u) != 0u;
        plan.tgid_z_en = ((compute_pgm_rsrc2 >> 9) & 1u) != 0u;

        uint32_t next_binding = 0u;
        std::map<uint32_t, BindingUsage> usage;
        auto add_binding = [&](ResourceBinding rb) -> uint32_t {
            rb.binding = next_binding++;
            plan.bindings.push_back(std::move(rb));
            return plan.bindings.back().binding;
        };
        auto binding_ref = [&](uint32_t idx) -> ResourceBinding& { return plan.bindings[idx]; };

        auto ensure_binding_writable = [&](uint32_t binding_idx) {
            auto& b = binding_ref(binding_idx);
            if (b.kind == ResourceKind::ssbo_ro && !b.is_oracle_builtin)
            {
                b.kind = ResourceKind::ssbo_rw;
            }
        };

        SgprState entry_state{};
        // entry_state plus the weak provenances (root VAs, other user data) of the second run, see below.
        SgprState entry_weak{};
        bool has_root_descriptors = false;
        SgprSet root_constant_sgprs{};
        // Compute has 16 inline user-data registers (COMPUTE_USER_DATA_0..15); dwords >= 16 live in the parameter
        // spill table pointed to by s[0:1] (CommitParameterSpill). Graphics stages have 32 inline user-data dwords.
        const uint32_t inline_user_dwords = compute_pgm_rsrc2 != 0u ? 16u : 32u;
        const uint32_t user_dwords = compute_pgm_rsrc2 != 0u ? ((compute_pgm_rsrc2 >> 1) & 0x1Fu) : 32u;
        bool has_spill = false;
        std::map<uint32_t, SgprValue> spilled_user_data;

        if (plan.oracle_abi)
        {
            ResourceBinding in_b{};
            in_b.kind = ResourceKind::ssbo_ro;
            in_b.descriptor_dwords = 4;
            in_b.is_oracle_builtin = true;
            in_b.debug_name = "in_buf";
            const uint32_t in_idx = add_binding(std::move(in_b));

            ResourceBinding out_b{};
            out_b.kind = ResourceKind::ssbo_rw;
            out_b.descriptor_dwords = 4;
            out_b.is_oracle_builtin = true;
            out_b.debug_name = "out_buf";
            const uint32_t out_idx = add_binding(std::move(out_b));

            entry_state[0] = {SgprKind::oracle_in_lo, in_idx, ResourceKind::ssbo_ro, 0u, 0u, 0u, 0u};
            entry_state[1] = {SgprKind::oracle_in_hi, in_idx, ResourceKind::ssbo_ro, 0u, 0u, 0u, 0u};
            entry_state[2] = {SgprKind::oracle_out_lo, out_idx, ResourceKind::ssbo_rw, 0u, 2u, 0u, 0u};
            entry_state[3] = {SgprKind::oracle_out_hi, out_idx, ResourceKind::ssbo_rw, 0u, 2u, 0u, 0u};
        }
        else
        {
            auto seed = [&](uint32_t dword, SgprKind kind) {
                if (dword >= inline_user_dwords)
                {
                    return;
                }
                const uint32_t sgpr = user_sgpr_base + dword;
                SgprState& st = isWeak(kind) ? entry_weak : entry_state;
                if (sgpr < kMaxSgprs && entry_state[sgpr].kind == SgprKind::unknown &&
                    entry_weak[sgpr].kind == SgprKind::unknown)
                {
                    SgprValue v{};
                    v.kind = kind;
                    v.user_dword = static_cast<uint8_t>(dword);
                    st[sgpr] = v;
                }
            };
            auto seed_spilled = [&](uint32_t dword, SgprKind kind, uint8_t root_dword) {
                if (dword < inline_user_dwords)
                {
                    return;
                }
                SgprValue v{};
                v.kind = kind;
                v.user_dword = root_dword;
                spilled_user_data.try_emplace(dword, v);
            };

            for (const auto& rl : root_layout)
            {
                if (rl.user_sgprs != 0u &&
                    static_cast<uint32_t>(rl.first_user_data_dword) + rl.user_sgprs > inline_user_dwords)
                {
                    has_spill = true;
                }
            }
            if (has_spill)
            {
                seed(0u, SgprKind::spill_ptr_lo);
                seed(1u, SgprKind::spill_ptr_hi);
            }

            for (const auto& rl : root_layout)
            {
                switch (rl.root_type)
                {
                case root_entry::table:
                case root_entry::resource_heap:
                case root_entry::sampler_heap:
                    if (rl.first_user_data_dword < inline_user_dwords)
                    {
                        seed(rl.first_user_data_dword, SgprKind::root_table_ptr);
                    }
                    else
                    {
                        seed_spilled(rl.first_user_data_dword, SgprKind::root_table_ptr, rl.first_user_data_dword);
                    }
                    break;
                case root_entry::descriptor:
                    if (static_cast<uint32_t>(rl.first_user_data_dword) + 1u < inline_user_dwords)
                    {
                        seed(rl.first_user_data_dword, SgprKind::root_va_lo);
                        seed(rl.first_user_data_dword + 1u, SgprKind::root_va_hi);
                    }
                    else
                    {
                        seed_spilled(rl.first_user_data_dword, SgprKind::root_va_lo, rl.first_user_data_dword);
                        seed_spilled(static_cast<uint32_t>(rl.first_user_data_dword) + 1u, SgprKind::root_va_hi,
                                     rl.first_user_data_dword);
                    }
                    has_root_descriptors = true;
                    break;
                case root_entry::constants:
                    for (uint32_t k = 0; k < rl.user_sgprs; ++k)
                    {
                        const uint32_t ud = static_cast<uint32_t>(rl.first_user_data_dword) + k;
                        if (ud >= inline_user_dwords)
                        {
                            break;
                        }
                        const uint32_t sgpr = user_sgpr_base + ud;
                        if (sgpr < kMaxSgprs)
                        {
                            root_constant_sgprs.set(sgpr);
                        }
                    }
                    break;
                default:
                    break;
                }
            }
            for (const auto& ur : used_resources)
            {
                if (ur.root_type == root_entry::table)
                {
                    if (ur.first_user_data_dword < inline_user_dwords)
                    {
                        seed(ur.first_user_data_dword, SgprKind::root_table_ptr);
                    }
                    else
                    {
                        seed_spilled(ur.first_user_data_dword, SgprKind::root_table_ptr, ur.first_user_data_dword);
                    }
                }
            }
            // The rest of the user data (driver-internal tables, constants): classified for fallback reporting only.
            const uint32_t inline_dwords = std::min(user_dwords, inline_user_dwords);
            for (uint32_t d = 0; d < inline_dwords && user_sgpr_base + d < kMaxSgprs; ++d)
            {
                if (!root_constant_sgprs.test(user_sgpr_base + d))
                {
                    seed(d, SgprKind::user_value);
                }
            }
        }

        for (size_t r = 0; r < kMaxSgprs; ++r)
        {
            if (entry_weak[r].kind == SgprKind::unknown)
            {
                entry_weak[r] = entry_state[r];
            }
        }

        if (insts.empty())
        {
            return plan;
        }

        const auto blocks = buildCfg(insts);
        for (size_t i = 0; i < insts.size(); ++i)
        {
            if (insts[i].id == gfx10::OpId::v_readfirstlane_b32 && isWaterfallHead(insts, i, blocks))
            {
                plan.waterfall_readfirstlanes.push_back(insts[i].offset_bytes);
                if (const auto latch = singleTripLatch(insts, i, blocks))
                {
                    plan.single_trip_branches.push_back(insts[*latch].offset_bytes);
                }
            }
        }

        bool weak_run = false;
        std::map<TableDescKey, uint32_t> table_bindings;
        std::map<std::tuple<uint8_t, uint8_t, uint8_t>, uint32_t> fallback_bindings;
        std::map<std::array<uint32_t, 4>, uint32_t> inline_sampler_bindings;
        std::map<uint32_t, uint32_t> texel_twins;
        // MIMG instructions that need a sampled view (sample / gather / get_lod / load_mip).
        std::set<size_t> sampled_view_insts;

        auto make_debug_name = [&](ResourceKind k) {
            const char* prefix = "buf_b";
            if (isImageKind(k)) prefix = "img_b";
            else if (k == ResourceKind::sampler) prefix = "smp_b";
            else if (isTexelBufferKind(k)) prefix = "tbuf_b";
            return prefix + std::to_string(next_binding);
        };

        auto get_or_create_table_binding = [&](uint8_t table_dword, uint32_t byte_off, uint8_t desc_dw,
                                               uint32_t array_stride) -> uint32_t {
            const TableDescKey key{table_dword, byte_off, desc_dw, array_stride};
            if (const auto it = table_bindings.find(key); it != table_bindings.end())
            {
                return it->second;
            }

            ResourceBinding rb{};
            rb.user_data_dword = table_dword;
            rb.table_offset_bytes = byte_off;
            rb.descriptor_dwords = desc_dw;
            rb.is_array = (array_stride != 0u);
            rb.array_stride_bytes = array_stride;
            const auto* ur = rb.is_array ? nullptr : matchUsedResource(used_resources, table_dword, byte_off);
            if (ur != nullptr)
            {
                rb.kind = kindFromUsedResource(*ur, desc_dw);
                rb.stride_bytes = ur->stride;
            }
            else
            {
                rb.kind = (desc_dw >= 8u) ? ResourceKind::sampled_image : ResourceKind::ssbo_rw;
            }
            rb.debug_name = make_debug_name(rb.kind);
            const uint32_t b = add_binding(std::move(rb));
            table_bindings.emplace(key, b);
            return b;
        };

        auto get_or_create_fallback_binding = [&](const SgprState& st, uint8_t srsrc_reg, ResourceKind kind,
                                                  uint8_t desc_dw) -> uint32_t {
            FallbackSource source = FallbackSource::unknown;
            switch (srsrc_reg < kMaxSgprs ? st[srsrc_reg].kind : SgprKind::unknown)
            {
            case SgprKind::loaded_value: source = FallbackSource::loaded; break;
            case SgprKind::user_value: source = FallbackSource::driver_user_data; break;
            case SgprKind::root_va_lo:
            case SgprKind::root_va_hi:
            case SgprKind::root_table_ptr: source = FallbackSource::root_pointer; break;
            default: break;
            }
            const auto key = std::make_tuple(srsrc_reg, static_cast<uint8_t>(kind), desc_dw);
            if (const auto it = fallback_bindings.find(key); it != fallback_bindings.end())
            {
                if (weak_run)
                {
                    binding_ref(it->second).fallback = source;
                }
                return it->second;
            }
            ResourceBinding rb{};
            rb.kind = kind;
            rb.descriptor_dwords = desc_dw;
            rb.is_fallback = true;
            rb.fallback = source;
            rb.debug_name = make_debug_name(kind);
            const uint32_t b = add_binding(std::move(rb));
            fallback_bindings.emplace(key, b);
            return b;
        };

        // A buffer at a root descriptor VA (plus a constant byte offset), keyed like table entries.
        std::map<std::pair<uint8_t, uint32_t>, uint32_t> root_bindings;
        auto get_or_create_root_binding = [&](const SgprValue& va) -> uint32_t {
            const auto key = std::make_pair(va.user_dword, va.offset_bytes);
            if (const auto it = root_bindings.find(key); it != root_bindings.end())
            {
                return it->second;
            }
            ResourceBinding rb{};
            rb.is_root_descriptor = true;
            rb.user_data_dword = va.user_dword;
            rb.table_offset_bytes = va.offset_bytes;
            rb.kind = ResourceKind::ssbo_ro;
            if (const auto* ur = matchRootDescriptor(used_resources, va.user_dword))
            {
                rb.kind = kindFromUsedResource(*ur, 4u);
                rb.stride_bytes = ur->stride;
            }
            rb.debug_name = "root_b" + std::to_string(next_binding);
            const uint32_t b = add_binding(std::move(rb));
            root_bindings.emplace(key, b);
            return b;
        };

        auto const_words = [&](const SgprState& st, uint8_t base, uint8_t count) -> std::optional<std::array<uint32_t, 4>> {
            std::array<uint32_t, 4> w{};
            for (uint8_t k = 0; k < count && k < 4u; ++k)
            {
                const uint32_t r = static_cast<uint32_t>(base) + k;
                if (r >= kMaxSgprs || st[r].kind != SgprKind::const_u32)
                {
                    return std::nullopt;
                }
                w[k] = st[r].const_val;
            }
            return w;
        };

        auto transfer = [&](const gfx10::Instruction& inst, SgprState& st, bool record) {
            using gfx10::OpId;
            const gfx10::OpcodeInfo& op_info = inst.info();


            if (inst.enc == gfx10::Encoding::smem)
            {
                if (inst.is_load)
                {
                    const bool is_buf_load = op_info.has(gfx10::op_flag::smem_buffer);
                    const uint8_t base = inst.sbase;
                    const uint8_t sdata = inst.sdata;
                    const uint8_t dw = std::max<uint8_t>(1u, inst.data_dwords);

                    if (!is_buf_load && base < kMaxSgprs && st[base].kind == SgprKind::root_table_ptr &&
                        (dw == 4u || dw == 8u || dw == 16u))
                    {
                        uint32_t byte_off = st[base].offset_bytes;
                        if (inst.simm >= 0)
                        {
                            byte_off += static_cast<uint32_t>(inst.simm);
                        }
                        bool dynamic = st[base].indexed;
                        bool non_uniform = st[base].non_uniform;
                        uint8_t shift = st[base].shift;
                        if (inst.src_count >= 2 && inst.src[1].type != gfx10::Operand::Kind::null_reg)
                        {
                            if (const auto so = evalConstOperand(inst.src[1], st))
                            {
                                byte_off += *so;
                            }
                            else if (isSgprOperand(inst.src[1]))
                            {
                                const auto& ov = st[inst.src[1].reg];
                                dynamic = true;
                                non_uniform = non_uniform || ov.non_uniform;
                                if (ov.kind == SgprKind::dyn_index)
                                {
                                    shift = ov.shift;
                                }
                            }
                        }
                        if (dw == 16u && !dynamic)
                        {
                            // Coalesced fetch of adjacent descriptors from a static table offset: two 8-dword
                            // CBV/SRV/UAV slots (32 bytes each), or four 4-dword sampler slots (16 bytes each).
                            const uint8_t table_dword = st[base].user_dword;
                            const auto* mid_ur = matchUsedResource(used_resources, table_dword, byte_off + 16u);
                            const uint8_t slot_dw = (mid_ur != nullptr && mid_ur->descriptor_dwords == 4u) ? 4u : 8u;
                            uint32_t first_b_idx = 0u;
                            for (uint8_t slot_off_dw = 0u; slot_off_dw < 16u; slot_off_dw = static_cast<uint8_t>(slot_off_dw + slot_dw))
                            {
                                const uint32_t slot_byte_off = byte_off + static_cast<uint32_t>(slot_off_dw) * 4u;
                                const auto* slot_ur = matchUsedResource(used_resources, table_dword, slot_byte_off);
                                const uint8_t desc_dw =
                                    (slot_ur != nullptr && slot_ur->descriptor_dwords == 4u) ? 4u : slot_dw;
                                const uint32_t b_idx = get_or_create_table_binding(table_dword, slot_byte_off, desc_dw, 0u);
                                if (slot_off_dw == 0u)
                                {
                                    first_b_idx = b_idx;
                                }
                                const ResourceKind rk = binding_ref(b_idx).kind;
                                const uint32_t stride = binding_ref(b_idx).stride_bytes;

                                SgprValue head{};
                                head.kind = (desc_dw >= 8u || isImageKind(rk)) ? SgprKind::image_desc : SgprKind::buffer_desc;
                                head.binding = b_idx;
                                head.res_kind = rk;
                                head.stride_bytes = stride;
                                writeSgpr(st, static_cast<uint32_t>(sdata) + slot_off_dw, head);
                                for (uint8_t k = 1u; k < slot_dw; ++k)
                                {
                                    SgprValue tail{};
                                    tail.kind = SgprKind::desc_tail;
                                    tail.binding = b_idx;
                                    tail.res_kind = rk;
                                    writeSgpr(st, static_cast<uint32_t>(sdata) + slot_off_dw + k, tail);
                                }
                            }
                            if (record)
                            {
                                InstResourceInfo info{};
                                info.binding = first_b_idx;
                                info.kind = binding_ref(first_b_idx).kind;
                                info.stride_bytes = binding_ref(first_b_idx).stride_bytes;
                                info.is_descriptor_fetch = true;
                                info.resolved = true;
                                plan.inst_map[inst.offset_bytes] = info;
                            }
                            return;
                        }
                        if (dw == 4u || dw == 8u)
                        {
                            if (dynamic && st[base].user_dword >= inline_user_dwords)
                            {
                                // A bindless array table pointer from the spill table has no inline push-constant
                                // dword; let the raw-address path below load the descriptor from guest memory.
                                goto smem_data_load;
                            }
                            uint32_t array_stride = 0u;
                            if (dynamic)
                            {
                                // Without a traced scale, assume a tightly packed descriptor array.
                                if (shift == 0u)
                                {
                                    shift = log2Floor(dw * 4u);
                                }
                                array_stride = 1u << shift;
                            }

                            const uint32_t b_idx =
                                get_or_create_table_binding(st[base].user_dword, byte_off, dw, array_stride);
                            const ResourceKind rk = binding_ref(b_idx).kind;
                            const uint32_t stride = binding_ref(b_idx).stride_bytes;

                            SgprValue head{};
                            head.kind = (dw >= 8u || isImageKind(rk)) ? SgprKind::image_desc : SgprKind::buffer_desc;
                            head.binding = b_idx;
                            head.res_kind = rk;
                            head.stride_bytes = stride;
                            head.indexed = dynamic;
                            head.non_uniform = non_uniform;
                            writeSgpr(st, sdata, head);
                            for (uint8_t k = 1; k < dw; ++k)
                            {
                                SgprValue tail{};
                                tail.kind = SgprKind::desc_tail;
                                tail.binding = b_idx;
                                tail.res_kind = rk;
                                writeSgpr(st, static_cast<uint32_t>(sdata) + k, tail);
                            }

                            if (record)
                            {
                                InstResourceInfo info{};
                                info.binding = b_idx;
                                info.kind = rk;
                                info.stride_bytes = stride;
                                info.is_descriptor_fetch = true;
                                info.resolved = true;
                                info.indexed = dynamic;
                                info.index_shift = shift;
                                info.index_non_uniform = non_uniform;
                                plan.inst_map[inst.offset_bytes] = info;
                            }
                            return;
                        }
                    }

                    // Scalar data load (s_load_* from data pointer OR s_buffer_load_* from V#).
                    smem_data_load:
                    if (!is_buf_load && base < kMaxSgprs && st[base].kind == SgprKind::spill_ptr_lo &&
                        !spilled_user_data.empty())
                    {
                        uint32_t byte_off = st[base].offset_bytes;
                        bool dynamic = false;
                        if (inst.simm >= 0)
                        {
                            byte_off += static_cast<uint32_t>(inst.simm);
                        }
                        else
                        {
                            dynamic = true;
                        }
                        if (inst.src_count >= 2 && inst.src[1].type != gfx10::Operand::Kind::null_reg)
                        {
                            if (const auto so = evalConstOperand(inst.src[1], st))
                            {
                                byte_off += *so;
                            }
                            else
                            {
                                dynamic = true;
                            }
                        }

                        // Always load the spill table bytes at runtime via the address table (for root constants and
                        // any raw VA arithmetic), while also seeding known spilled root entries into destination SGPRs.
                        for (uint8_t k = 0; k < dw; ++k)
                        {
                            SgprValue loaded{};
                            loaded.kind = weak_run ? SgprKind::loaded_value : SgprKind::unknown;
                            if (!dynamic && (byte_off & 3u) == 0u)
                            {
                                const uint32_t ud = inline_user_dwords + (byte_off / 4u) + k;
                                if (const auto it = spilled_user_data.find(ud);
                                    it != spilled_user_data.end() && (!isWeak(it->second.kind) || weak_run))
                                {
                                    loaded = it->second;
                                }
                            }
                            writeSgpr(st, static_cast<uint32_t>(sdata) + k, loaded);
                        }
                        if (record)
                        {
                            InstResourceInfo info{};
                            info.resolved = false;
                            info.raw_address = true;
                            plan.inst_map[inst.offset_bytes] = info;
                        }
                        return;
                    }

                    uint32_t resolved_binding = 0u;
                    ResourceKind resolved_kind = ResourceKind::ssbo_ro;
                    uint32_t resolved_stride = 0u;
                    bool found = false;
                    bool resolved_indexed = false;
                    bool resolved_non_uniform = false;

                    if (base < kMaxSgprs)
                    {
                        const auto& bv = st[base];
                        const bool indexed_buf = is_buf_load && (bv.res_kind == ResourceKind::ssbo_ro ||
                                                                 bv.res_kind == ResourceKind::ssbo_rw);
                        if ((bv.kind == SgprKind::oracle_in_lo || bv.kind == SgprKind::oracle_out_lo ||
                             bv.kind == SgprKind::buffer_desc) &&
                            (!bv.indexed || indexed_buf))
                        {
                            resolved_binding = bv.binding;
                            resolved_kind = bv.res_kind;
                            resolved_stride = bv.stride_bytes;
                            resolved_indexed = bv.indexed;
                            resolved_non_uniform = bv.non_uniform;
                            found = true;
                        }
                        else if (bv.kind == SgprKind::root_va_lo)
                        {
                            // s_load from the root VA, or s_buffer_load through a V# built around it.
                            resolved_binding = get_or_create_root_binding(bv);
                            resolved_kind = binding_ref(resolved_binding).kind;
                            resolved_stride = binding_ref(resolved_binding).stride_bytes;
                            found = true;
                        }
                    }

                    // A base the dataflow cannot trace to a binding (computed, loaded, user data without a root entry, a
                    // table address plus a dynamic offset) is a guest address or V# held at run time, so the load goes
                    // through the address table. SGPRs of an elided descriptor fetch keep a fallback.
                    const bool via_table = !found && !plan.oracle_abi && base + (is_buf_load ? 3u : 1u) < kMaxSgprs &&
                                           !holdsDescriptorValue(st[base]);
                    if (!found && !via_table)
                    {
                        if (plan.oracle_abi)
                        {
                            resolved_binding = (base == 2u) ? 1u : 0u;
                            resolved_kind = (resolved_binding == 1u) ? ResourceKind::ssbo_rw : ResourceKind::ssbo_ro;
                        }
                        else
                        {
                            resolved_binding = get_or_create_fallback_binding(st, base, ResourceKind::ssbo_ro, 4u);
                            resolved_kind = ResourceKind::ssbo_ro;
                        }
                    }

                    for (uint8_t k = 0; k < dw; ++k)
                    {
                        SgprValue loaded{};
                        loaded.kind = weak_run ? SgprKind::loaded_value : SgprKind::unknown;
                        writeSgpr(st, static_cast<uint32_t>(sdata) + k, loaded);
                    }
                    if (record)
                    {
                        InstResourceInfo info{};
                        info.binding = resolved_binding;
                        info.kind = resolved_kind;
                        info.stride_bytes = resolved_stride;
                        info.resolved = !via_table;
                        info.indexed = resolved_indexed;
                        info.index_non_uniform = resolved_non_uniform;
                        info.raw_address = via_table;
                        plan.inst_map[inst.offset_bytes] = info;
                    }
                    return;
                }
                return;
            }

            if (inst.enc == gfx10::Encoding::mubuf || inst.enc == gfx10::Encoding::mtbuf)
            {
                if (op_info.has(gfx10::op_flag::cache_inv))
                {
                    return;
                }
                const uint8_t sr = inst.srsrc;
                uint32_t binding_idx = 0u;
                ResourceKind rk = (inst.is_store || inst.is_atomic) ? ResourceKind::ssbo_rw : ResourceKind::ssbo_ro;
                uint32_t stride = 0u;
                bool found = false;
                bool indexed = false;
                bool non_uniform = false;

                if (sr < kMaxSgprs)
                {
                    const auto& sv = st[sr];
                    if (sv.kind == SgprKind::buffer_desc || sv.kind == SgprKind::oracle_in_lo ||
                        sv.kind == SgprKind::oracle_out_lo)
                    {
                        binding_idx = sv.binding;
                        rk = sv.res_kind;
                        stride = sv.stride_bytes;
                        indexed = sv.indexed;
                        non_uniform = sv.non_uniform;
                        found = true;
                    }
                    else if (sv.kind == SgprKind::root_va_lo)
                    {
                        binding_idx = get_or_create_root_binding(sv);
                        rk = binding_ref(binding_idx).kind;
                        stride = binding_ref(binding_idx).stride_bytes;
                        found = true;
                    }
                    // Extract inline V# WORD1 stride if encoded via s_or_b32 on sr+1.
                    if (stride == 0u && (sr + 1u) < kMaxSgprs && st[sr + 1u].stride_bytes != 0u)
                    {
                        stride = st[sr + 1u].stride_bytes;
                    }
                }

                // MUBUF typed access takes its format from V# word3; without a compile-time V# the view format
                // is runtime state, so bind a texel buffer and let Vulkan do the conversion.
                const bool mubuf_typed =
                    inst.enc == gfx10::Encoding::mubuf && op_info.has(gfx10::op_flag::buffer_format);
                const bool mubuf_via_table = !found && !plan.oracle_abi && inst.enc == gfx10::Encoding::mubuf &&
                                             !mubuf_typed && sr + 3u < kMaxSgprs && !holdsDescriptorValue(st[sr]);
                if (mubuf_via_table)
                {
                    // Untyped MUBUF through a runtime-constructed V# (e.g. BVH geometry/node buffers loaded from
                    // memory or root VAs with dynamic offsets): translate the V# base + offset via the address table.
                    if (record)
                    {
                        InstResourceInfo info{};
                        info.kind = rk;
                        info.stride_bytes = stride;
                        info.resolved = false;
                        info.raw_address = true;
                        plan.inst_map[inst.offset_bytes] = info;
                    }
                    return;
                }

                if (!found)
                {
                    if (plan.oracle_abi)
                    {
                        binding_idx = (inst.is_store || inst.is_atomic) ? 1u : 0u;
                        rk = (binding_idx == 1u) ? ResourceKind::ssbo_rw : ResourceKind::ssbo_ro;
                    }
                    else
                    {
                        binding_idx = get_or_create_fallback_binding(st, sr, rk, 4u);
                    }
                }

                std::optional<uint32_t> word3{};
                if (mubuf_typed && sr + 3u < kMaxSgprs && st[sr + 3u].kind == SgprKind::const_u32)
                {
                    word3 = st[sr + 3u].const_val;
                }
                if (mubuf_typed && !word3.has_value() && !binding_ref(binding_idx).is_oracle_builtin)
                {
                    // The same V# may also be accessed raw; Vulkan needs a separate texel-buffer view binding
                    // aliasing the same descriptor slot.
                    if (const auto it = texel_twins.find(binding_idx); it != texel_twins.end())
                    {
                        binding_idx = it->second;
                    }
                    else
                    {
                        ResourceBinding twin = binding_ref(binding_idx);
                        twin.kind = ResourceKind::uniform_texel_buffer;
                        twin.debug_name = "tbuf_b" + std::to_string(next_binding);
                        const uint32_t original = binding_idx;
                        binding_idx = add_binding(std::move(twin));
                        texel_twins.emplace(original, binding_idx);
                    }
                    if (inst.is_store)
                    {
                        usage[binding_idx].texel_store = true;
                    }
                }
                else if (inst.is_store || inst.is_atomic)
                {
                    ensure_binding_writable(binding_idx);
                }
                rk = binding_ref(binding_idx).kind;

                if (record)
                {
                    InstResourceInfo info{};
                    info.binding = binding_idx;
                    info.kind = rk;
                    info.stride_bytes = stride;
                    info.is_descriptor_fetch = false;
                    info.resolved = true;
                    info.indexed = indexed;
                    info.index_non_uniform = non_uniform;
                    info.buf_word3_known = word3.has_value();
                    info.buf_word3 = word3.value_or(0u);
                    plan.inst_map[inst.offset_bytes] = info;
                }
                return;
            }

            if (inst.id == OpId::image_bvh_intersect_ray || inst.id == OpId::image_bvh64_intersect_ray)
            {
                // The T# is read from its SGPRs at run time and the nodes are fetched by address.
                if (record)
                {
                    InstResourceInfo info{};
                    info.raw_address = true;
                    plan.inst_map[inst.offset_bytes] = info;
                }
                return;
            }

            if (inst.enc == gfx10::Encoding::mimg)
            {
                const uint8_t sr = inst.srsrc;
                uint32_t binding_idx = 0u;
                bool indexed = false;
                bool non_uniform = false;

                if (sr < kMaxSgprs && st[sr].kind == SgprKind::image_desc)
                {
                    binding_idx = st[sr].binding;
                    indexed = st[sr].indexed;
                    non_uniform = st[sr].non_uniform;
                }
                else
                {
                    binding_idx =
                        get_or_create_fallback_binding(st, sr, ResourceKind::sampled_image, inst.mimg_r128 ? 4u : 8u);
                }
                auto& b = binding_ref(binding_idx);
                if (!isImageKind(b.kind))
                {
                    b.kind = ResourceKind::sampled_image;
                }
                b.dim = static_cast<ImageDim>(inst.mimg_dim & 7u);
                auto& u = usage[binding_idx];
                const bool sampled_op = op_info.has(gfx10::op_flag::image_sampler);
                if (inst.is_store) u.img_store = true;
                else if (inst.is_atomic) u.img_atomic = true;
                else if (sampled_op || inst.id == OpId::image_load_mip) u.img_sampled_op = true;
                else if (inst.id == OpId::image_load) u.img_load = true;

                InstResourceInfo info{};
                info.binding = binding_idx;
                info.kind = b.kind;
                info.resolved = true;
                info.indexed = indexed;
                info.index_non_uniform = non_uniform;

                if (sampled_op)
                {
                    const uint8_t ss = inst.mimg_ssamp;
                    uint32_t smp = 0u;
                    if (ss < kMaxSgprs && st[ss].kind == SgprKind::buffer_desc)
                    {
                        smp = st[ss].binding;
                        info.sampler_indexed = st[ss].indexed;
                        info.index_non_uniform = info.index_non_uniform || st[ss].non_uniform;
                    }
                    else if (const auto words = const_words(st, ss, 4u))
                    {
                        if (const auto it = inline_sampler_bindings.find(*words); it != inline_sampler_bindings.end())
                        {
                            smp = it->second;
                        }
                        else
                        {
                            ResourceBinding rb{};
                            rb.kind = ResourceKind::sampler;
                            rb.descriptor_dwords = 4u;
                            rb.has_inline_desc = true;
                            std::copy(words->begin(), words->end(), rb.inline_desc.begin());
                            rb.debug_name = "static_smp_b" + std::to_string(next_binding);
                            smp = add_binding(std::move(rb));
                            inline_sampler_bindings.emplace(*words, smp);
                        }
                    }
                    else
                    {
                        smp = get_or_create_fallback_binding(st, ss, ResourceKind::sampler, 4u);
                    }
                    auto& sb = binding_ref(smp);
                    if (!sb.is_oracle_builtin)
                    {
                        sb.kind = ResourceKind::sampler;
                        sb.debug_name = (sb.has_inline_desc ? "static_smp_b" : "smp_b") + std::to_string(sb.binding);
                    }
                    usage[smp].as_sampler = true;
                    info.has_sampler = true;
                    info.sampler_binding = smp;
                }

                if (record)
                {
                    plan.inst_map[inst.offset_bytes] = info;
                    if (sampled_op || inst.id == OpId::image_load_mip)
                    {
                        sampled_view_insts.insert(inst.offset_bytes);
                    }
                }
                return;
            }

            if (inst.enc == gfx10::Encoding::global)
            {
                const bool writes = inst.is_store || inst.is_atomic;
                uint32_t binding_idx = writes ? 1u : 0u;
                ResourceKind rk = writes ? ResourceKind::ssbo_rw : ResourceKind::ssbo_ro;
                bool resolved = plan.oracle_abi;
                if (inst.saddr < kMaxSgprs)
                {
                    const auto& sv = st[inst.saddr];
                    if (sv.kind == SgprKind::oracle_in_lo || sv.kind == SgprKind::oracle_out_lo ||
                        sv.kind == SgprKind::buffer_desc)
                    {
                        binding_idx = sv.binding;
                        rk = sv.res_kind;
                        resolved = true;
                    }
                    else if (sv.kind == SgprKind::root_va_lo)
                    {
                        binding_idx = get_or_create_root_binding(sv);
                        if (writes)
                        {
                            ensure_binding_writable(binding_idx);
                        }
                        rk = binding_ref(binding_idx).kind;
                        resolved = true;
                    }
                    else if (plan.oracle_abi && inst.saddr == 2u)
                    {
                        binding_idx = 1u;
                        rk = ResourceKind::ssbo_rw;
                    }
                }
                else
                {
                    // Raw 64-bit VGPR address (saddr = off): no descriptor to bind.
                    resolved = false;
                }
                if (record)
                {
                    InstResourceInfo info{};
                    info.binding = binding_idx;
                    info.kind = rk;
                    info.resolved = resolved;
                    info.raw_address = !resolved;
                    plan.inst_map[inst.offset_bytes] = info;
                }
                return;
            }

            if (inst.id == OpId::v_readfirstlane_b32 && plan.isWaterfallReadfirstlane(inst.offset_bytes) &&
                isSgprOperand(inst.dst))
            {
                SgprValue v{};
                v.kind = SgprKind::dyn_index;
                v.shift = 0u;
                v.non_uniform = true;
                writeSgpr(st, inst.dst.reg, v);
                return;
            }

            // Track scalar register transfers and inline V# construction.
            if (inst.dst.type == gfx10::Operand::Kind::sgpr && inst.dst.reg < kMaxSgprs)
            {
                const uint32_t d = inst.dst.reg;
                if (inst.id == OpId::s_mov_b32 || inst.id == OpId::s_movk_i32)
                {
                    if (inst.id == OpId::s_movk_i32)
                    {
                        SgprValue cv{};
                        cv.kind = SgprKind::const_u32;
                        cv.const_val = static_cast<uint32_t>(inst.simm);
                        writeSgpr(st, d, cv);
                    }
                    else if (inst.src_count >= 1)
                    {
                        const auto& s0 = inst.src[0];
                        if (s0.type == gfx10::Operand::Kind::sgpr && s0.reg < kMaxSgprs)
                        {
                            writeSgpr(st, d, st[s0.reg]);
                        }
                        else if (const auto cv_opt = evalConstOperand(s0, st))
                        {
                            SgprValue cv{};
                            cv.kind = SgprKind::const_u32;
                            cv.const_val = *cv_opt;
                            writeSgpr(st, d, cv);
                        }
                        else
                        {
                            writeSgpr(st, d, {});
                        }
                    }
                }
                else if (inst.id == OpId::s_mov_b64)
                {
                    if (inst.src_count >= 1 && inst.src[0].type == gfx10::Operand::Kind::sgpr &&
                        inst.src[0].reg + 1u < kMaxSgprs)
                    {
                        writeSgpr(st, d, st[inst.src[0].reg]);
                        writeSgpr(st, d + 1u, st[inst.src[0].reg + 1u]);
                    }
                    else if (inst.src_count >= 1 &&
                             (inst.src[0].type == gfx10::Operand::Kind::inline_int ||
                              inst.src[0].type == gfx10::Operand::Kind::literal ||
                              inst.src[0].type == gfx10::Operand::Kind::null_reg))
                    {
                        const uint32_t lo_val =
                            (inst.src[0].type == gfx10::Operand::Kind::null_reg) ? 0u : inst.src[0].imm_u32;
                        const uint32_t hi_val =
                            (inst.src[0].type == gfx10::Operand::Kind::inline_int &&
                             static_cast<int32_t>(lo_val) < 0 && static_cast<int32_t>(lo_val) >= -16)
                                ? 0xFFFFFFFFu
                                : 0u;
                        SgprValue lo{};
                        lo.kind = SgprKind::const_u32;
                        lo.const_val = lo_val;
                        SgprValue hi{};
                        hi.kind = SgprKind::const_u32;
                        hi.const_val = hi_val;
                        writeSgpr(st, d, lo);
                        writeSgpr(st, d + 1u, hi);
                    }
                    else
                    {
                        clearSgprRange(st, d, 2u);
                    }
                }
                else if ((inst.id == OpId::s_lshl_b32 || inst.id == OpId::s_mul_i32) && inst.src_count >= 2)
                {
                    // Scaled bindless index: (index << k) or (index * 2^k).
                    const auto& s0 = inst.src[0];
                    const auto& s1 = inst.src[1];
                    const auto c0 = evalConstOperand(s0, st);
                    const auto c1 = evalConstOperand(s1, st);
                    const bool is_shl = (inst.id == OpId::s_lshl_b32);
                    if (c0 && c1)
                    {
                        SgprValue cv{};
                        cv.kind = SgprKind::const_u32;
                        cv.const_val = is_shl ? (*c0 << (*c1 & 31u)) : (*c0 * *c1);
                        writeSgpr(st, d, cv);
                    }
                    else if (isSgprOperand(s0) && st[s0.reg].kind == SgprKind::dyn_index && c1 &&
                             (is_shl || std::has_single_bit(*c1)))
                    {
                        SgprValue v = st[s0.reg];
                        v.shift = static_cast<uint8_t>(v.shift + (is_shl ? (*c1 & 31u) : log2Floor(*c1)));
                        writeSgpr(st, d, v);
                    }
                    else if (!is_shl && isSgprOperand(s1) && st[s1.reg].kind == SgprKind::dyn_index && c0 &&
                             std::has_single_bit(*c0))
                    {
                        SgprValue v = st[s1.reg];
                        v.shift = static_cast<uint8_t>(v.shift + log2Floor(*c0));
                        writeSgpr(st, d, v);
                    }
                    else
                    {
                        writeSgpr(st, d, {});
                    }
                }
                else if ((inst.id == OpId::s_and_b32 || inst.id == OpId::s_or_b32) && inst.src_count >= 2)
                {
                    // Preserve BASE_HI provenance when masking (s_and_b32 s13, s1, 0xFFFF) or ORing stride.
                    const auto& s0 = inst.src[0];
                    const auto& s1 = inst.src[1];
                    const bool s0_sgpr = (s0.type == gfx10::Operand::Kind::sgpr && s0.reg < kMaxSgprs);
                    const bool s1_sgpr = (s1.type == gfx10::Operand::Kind::sgpr && s1.reg < kMaxSgprs);
                    const auto c0 = evalConstOperand(s0, st);
                    const auto c1 = evalConstOperand(s1, st);
                    if (c0 && c1)
                    {
                        SgprValue cv{};
                        cv.kind = SgprKind::const_u32;
                        cv.const_val = (inst.id == OpId::s_and_b32) ? (*c0 & *c1) : (*c0 | *c1);
                        writeSgpr(st, d, cv);
                    }
                    else if (s0_sgpr && c1 &&
                             (st[s0.reg].kind == SgprKind::oracle_in_hi ||
                              st[s0.reg].kind == SgprKind::oracle_out_hi ||
                              st[s0.reg].kind == SgprKind::root_va_hi ||
                              (inst.id == OpId::s_and_b32 && st[s0.reg].kind == SgprKind::spill_ptr_hi)))
                    {
                        SgprValue v = st[s0.reg];
                        if (inst.id == OpId::s_or_b32)
                        {
                            const uint32_t st_field = (*c1 >> 16) & 0x3FFFu;
                            if (st_field != 0u) v.stride_bytes = st_field;
                        }
                        writeSgpr(st, d, v);
                    }
                    else if (s1_sgpr && c0 &&
                             (st[s1.reg].kind == SgprKind::oracle_in_hi ||
                              st[s1.reg].kind == SgprKind::oracle_out_hi ||
                              st[s1.reg].kind == SgprKind::root_va_hi ||
                              (inst.id == OpId::s_and_b32 && st[s1.reg].kind == SgprKind::spill_ptr_hi)))
                    {
                        SgprValue v = st[s1.reg];
                        if (inst.id == OpId::s_or_b32)
                        {
                            const uint32_t st_field = (*c0 >> 16) & 0x3FFFu;
                            if (st_field != 0u) v.stride_bytes = st_field;
                        }
                        writeSgpr(st, d, v);
                    }
                    else
                    {
                        writeSgpr(st, d, {});
                    }
                }
                else if (inst.id == OpId::s_add_u32 && inst.src_count >= 2)
                {
                    const auto& s0 = inst.src[0];
                    const auto& s1 = inst.src[1];
                    const bool s0_sgpr = (s0.type == gfx10::Operand::Kind::sgpr && s0.reg < kMaxSgprs);
                    const bool s1_sgpr = (s1.type == gfx10::Operand::Kind::sgpr && s1.reg < kMaxSgprs);
                    const auto c0 = evalConstOperand(s0, st);
                    const auto c1 = evalConstOperand(s1, st);
                    auto table_plus = [&](const SgprValue& table, const gfx10::Operand& other,
                                          const std::optional<uint32_t>& other_c) {
                        SgprValue v = table;
                        if (other_c)
                        {
                            v.offset_bytes += *other_c;
                        }
                        else
                        {
                            // Dynamic offset into the descriptor table (bindless).
                            v.indexed = true;
                            if (isSgprOperand(other))
                            {
                                const auto& ov = st[other.reg];
                                v.non_uniform = v.non_uniform || ov.non_uniform;
                                if (ov.kind == SgprKind::dyn_index)
                                {
                                    v.shift = ov.shift;
                                }
                            }
                        }
                        writeSgpr(st, d, v);
                    };
                    if (s0_sgpr && st[s0.reg].kind == SgprKind::root_table_ptr && !st[s0.reg].indexed)
                    {
                        table_plus(st[s0.reg], s1, c1);
                    }
                    else if (s1_sgpr && st[s1.reg].kind == SgprKind::root_table_ptr && !st[s1.reg].indexed)
                    {
                        table_plus(st[s1.reg], s0, c0);
                    }
                    else if ((s0_sgpr && (st[s0.reg].kind == SgprKind::root_va_lo ||
                                          st[s0.reg].kind == SgprKind::spill_ptr_lo) &&
                              c1) ||
                             (s1_sgpr && (st[s1.reg].kind == SgprKind::root_va_lo ||
                                          st[s1.reg].kind == SgprKind::spill_ptr_lo) &&
                              c0))
                    {
                        // Constant offset from a root VA or spill table pointer (carry goes via s_addc_u32).
                        const bool va_first = s0_sgpr &&
                                              (st[s0.reg].kind == SgprKind::root_va_lo ||
                                               st[s0.reg].kind == SgprKind::spill_ptr_lo) &&
                                              c1;
                        SgprValue v = va_first ? st[s0.reg] : st[s1.reg];
                        v.offset_bytes += va_first ? *c1 : *c0;
                        writeSgpr(st, d, v);
                    }
                    else if (c0 && c1)
                    {
                        SgprValue cv{};
                        cv.kind = SgprKind::const_u32;
                        cv.const_val = *c0 + *c1;
                        writeSgpr(st, d, cv);
                    }
                    else
                    {
                        writeSgpr(st, d, {});
                    }
                }
                else if (inst.id == OpId::s_addc_u32 && inst.src_count >= 2 && isSgprOperand(inst.src[0]) &&
                         (st[inst.src[0].reg].kind == SgprKind::root_va_hi ||
                          st[inst.src[0].reg].kind == SgprKind::spill_ptr_hi) &&
                         evalConstOperand(inst.src[1], st) == 0u)
                {
                    writeSgpr(st, d, st[inst.src[0].reg]);
                }
                else if ((inst.id == OpId::s_brev_b32 || inst.id == OpId::s_not_b32) && inst.src_count >= 1 &&
                         evalConstOperand(inst.src[0], st))
                {
                    // Static samplers are built from constants, e.g. S# word2 = s_brev_b32 40.
                    const uint32_t c = *evalConstOperand(inst.src[0], st);
                    SgprValue cv{};
                    cv.kind = SgprKind::const_u32;
                    cv.const_val = inst.id == OpId::s_not_b32 ? ~c : bitReverse(c);
                    writeSgpr(st, d, cv);
                }
                else if (inst.id == OpId::s_bfm_b32 && inst.src_count >= 2)
                {
                    // Static samplers also build S# word1 (MAX_LOD mask) via s_bfm_b32 width, offset.
                    const auto c0 = evalConstOperand(inst.src[0], st);
                    const auto c1 = evalConstOperand(inst.src[1], st);
                    if (c0 && c1)
                    {
                        SgprValue cv{};
                        cv.kind = SgprKind::const_u32;
                        cv.const_val = ((1u << (*c0 & 31u)) - 1u) << (*c1 & 31u);
                        writeSgpr(st, d, cv);
                    }
                    else
                    {
                        writeSgpr(st, d, {});
                    }
                }
                else if (inst.id == OpId::s_bitset1_b32 && st[d].kind == SgprKind::root_va_hi)
                {
                    // V# word1 built in place: bits 16..29 are the stride.
                    if (const auto bit = evalConstOperand(inst.src[0], st); bit && (*bit & 31u) >= 16u && (*bit & 31u) < 30u)
                    {
                        st[d].stride_bytes |= 1u << ((*bit & 31u) - 16u);
                    }
                }
                else
                {
                    clearSgprRange(st, d, std::max<uint8_t>(1u, inst.dst.dwords));
                }
            }
        };

        // Forward dataflow to a fixpoint, then a recording pass over all blocks.
        auto run = [&](const SgprState& entry) {
            std::vector<SgprState> in_states(blocks.size());
            std::vector<bool> initialized(blocks.size(), false);
            std::vector<uint32_t> worklist;
            in_states[0] = entry;
            initialized[0] = true;
            worklist.push_back(0u);

            size_t iter = 0;
            const size_t max_iters = std::max<size_t>(blocks.size() * 8u, 32u);
            while (!worklist.empty() && iter < max_iters)
            {
                ++iter;
                const uint32_t bi = worklist.back();
                worklist.pop_back();

                SgprState cur = in_states[bi];
                for (size_t i = blocks[bi].start_idx; i < blocks[bi].end_idx; ++i)
                {
                    transfer(insts[i], cur, false);
                }
                for (uint32_t succ : blocks[bi].succs)
                {
                    if (mergeState(in_states[succ], cur, initialized[succ]))
                    {
                        initialized[succ] = true;
                        worklist.push_back(succ);
                    }
                }
            }

            plan.inst_map.clear();
            for (size_t bi = 0; bi < blocks.size(); ++bi)
            {
                SgprState cur = initialized[bi] ? in_states[bi] : entry;
                for (size_t i = blocks[bi].start_idx; i < blocks[bi].end_idx; ++i)
                {
                    transfer(insts[i], cur, true);
                }
            }
        };

        // The first run tracks only resolving provenances. The weak ones (root VAs, loaded values, other user data)
        // change the order in which the fixpoint visits blocks and therefore binding numbers, so they get a second
        // run: its plan replaces the first only when the program has root descriptors; otherwise it only classifies
        // the fallback bindings.
        run(entry_state);
        const bool any_fallback = std::any_of(plan.bindings.begin(), plan.bindings.end(),
                                              [](const ResourceBinding& b) { return b.is_fallback; });
        if (has_root_descriptors)
        {
            std::set<uint32_t> first_refs;
            for (const auto& [off, info] : plan.inst_map)
            {
                if (!info.resolved) continue;
                first_refs.insert(info.binding);
                if (info.has_sampler) first_refs.insert(info.sampler_binding);
            }
            const uint32_t first_count = static_cast<uint32_t>(plan.bindings.size());
            weak_run = true;
            run(entry_weak);
            // Drop what the first run bound in place of the root descriptors, and anything only intermediate
            // states of the second run reached.
            std::set<uint32_t> refs;
            for (const auto& [off, info] : plan.inst_map)
            {
                if (!info.resolved) continue;
                refs.insert(info.binding);
                if (info.has_sampler) refs.insert(info.sampler_binding);
            }
            std::vector<uint32_t> remap(plan.bindings.size(), UINT32_MAX);
            std::vector<ResourceBinding> kept;
            std::map<uint32_t, BindingUsage> kept_usage;
            for (uint32_t b = 0; b < plan.bindings.size(); ++b)
            {
                const bool stale = !refs.count(b) && (first_refs.count(b) || b >= first_count) &&
                                   !plan.bindings[b].is_oracle_builtin;
                if (stale)
                {
                    continue;
                }
                remap[b] = static_cast<uint32_t>(kept.size());
                kept.push_back(std::move(plan.bindings[b]));
                kept.back().binding = remap[b];
                if (const auto it = usage.find(b); it != usage.end())
                {
                    kept_usage.emplace(remap[b], it->second);
                }
            }
            plan.bindings = std::move(kept);
            usage = std::move(kept_usage);
            next_binding = static_cast<uint32_t>(plan.bindings.size());
            for (auto& [off, info] : plan.inst_map)
            {
                if (!info.resolved) continue;
                info.binding = remap[info.binding];
                if (info.has_sampler) info.sampler_binding = remap[info.sampler_binding];
            }
        }
        else if (any_fallback)
        {
            const auto bindings = plan.bindings;
            const auto inst_map = plan.inst_map;
            const auto first_usage = usage;
            weak_run = true;
            run(entry_weak);
            for (size_t b = 0; b < bindings.size(); ++b)
            {
                const FallbackSource source = plan.bindings[b].fallback;
                plan.bindings[b] = bindings[b];
                plan.bindings[b].fallback = source;
            }
            plan.bindings.resize(bindings.size());
            plan.inst_map = inst_map;
            usage = first_usage;
        }

        // Root constants read before being overwritten on some path: forward may-analysis of "still holds its
        // initial value" over the same CFG.
        if (root_constant_sgprs.any())
        {
            std::map<size_t, uint32_t> block_at;
            for (size_t bi = 0; bi < blocks.size(); ++bi)
            {
                block_at.emplace(insts[blocks[bi].start_idx].offset_bytes, static_cast<uint32_t>(bi));
            }
            std::vector<SgprSet> initial_in(blocks.size());
            std::vector<bool> reached(blocks.size(), false);
            initial_in[0] = root_constant_sgprs;
            reached[0] = true;
            std::vector<uint32_t> work{0u};
            SgprSet read{};
            while (!work.empty())
            {
                const uint32_t bi = work.back();
                work.pop_back();
                SgprSet cur = initial_in[bi];
                std::vector<uint32_t> succs = blocks[bi].succs;
                for (size_t i = blocks[bi].start_idx; i < blocks[bi].end_idx; ++i)
                {
                    const auto& inst = insts[i];
                    if (relativeSgprRead(inst))
                    {
                        read |= cur;
                    }
                    forEachSgprRead(inst, [&](uint32_t r) {
                        if (cur.test(r))
                        {
                            read.set(r);
                        }
                    });
                    SgprSet written{};
                    forEachSgprWrite(inst, written);
                    cur &= ~written;
                    // A far jump resolved by the decoder continues at its target.
                    if (inst.far_jump_target)
                    {
                        if (const auto it = block_at.find(*inst.far_jump_target); it != block_at.end())
                        {
                            succs.push_back(it->second);
                        }
                    }
                }
                for (const uint32_t succ : succs)
                {
                    const SgprSet merged = initial_in[succ] | cur;
                    if (!reached[succ] || merged != initial_in[succ])
                    {
                        reached[succ] = true;
                        initial_in[succ] = merged;
                        work.push_back(succ);
                    }
                }
            }
            for (size_t r = user_sgpr_base; r < kMaxSgprs; ++r)
            {
                if (read.test(r))
                {
                    plan.user_data.push_back({static_cast<uint8_t>(r), static_cast<uint8_t>(r - user_sgpr_base)});
                }
            }
        }

        // Resolve each descriptor's Vulkan class from how the program uses it.
        for (auto& [idx, u] : usage)
        {
            auto& b = binding_ref(idx);
            if (b.is_oracle_builtin)
            {
                continue;
            }
            if (isImageKind(b.kind))
            {
                if (u.img_store || u.img_atomic)
                {
                    b.kind = ResourceKind::storage_image;
                }
                else if (!u.img_sampled_op && b.kind != ResourceKind::storage_image)
                {
                    b.kind = ResourceKind::sampled_image;
                }
                if (u.img_atomic)
                {
                    // Atomic images are always declared R32ui; signed min/max use the signed atomic opcodes on the
                    // same bits, so an R32_SINT resource only needs an R32_UINT view.
                    b.atomic_image = true;
                    b.stype = SampledType::u32;
                }
            }
            else if (isTexelBufferKind(b.kind) && u.texel_store)
            {
                b.kind = ResourceKind::storage_texel_buffer;
            }
        }
        // A descriptor that is both stored to and sampled (a heap or table slot holding a texture the program also
        // writes) needs two Vulkan bindings: the storage one, and a sampled twin aliasing the same descriptor slot
        // that the sampling instructions use instead. A UAV (by the FSSM metadata) that is only read becomes sampled
        // outright: image_load lowers to OpImageFetch there.
        std::map<uint32_t, uint32_t> sampled_twins;
        for (const size_t off : sampled_view_insts)
        {
            auto& info = plan.inst_map[off];
            if (!info.resolved || binding_ref(info.binding).kind != ResourceKind::storage_image)
            {
                continue;
            }
            const auto& u = usage[info.binding];
            if (!u.img_store && !u.img_atomic)
            {
                binding_ref(info.binding).kind = ResourceKind::sampled_image;
                continue;
            }
            if (const auto it = sampled_twins.find(info.binding); it != sampled_twins.end())
            {
                info.binding = it->second;
                continue;
            }
            ResourceBinding twin = binding_ref(info.binding);
            twin.kind = ResourceKind::sampled_image;
            twin.atomic_image = false;
            twin.debug_name = "tex_b" + std::to_string(next_binding);
            const uint32_t original = info.binding;
            info.binding = add_binding(std::move(twin));
            sampled_twins.emplace(original, info.binding);
        }
        for (auto& [off, info] : plan.inst_map)
        {
            // Unresolved entries (raw VGPR global addresses) carry a placeholder binding index, not a binding.
            if (info.resolved)
            {
                info.kind = binding_ref(info.binding).kind;
            }
        }
        for (const size_t off : descriptorWordsUsedAsAddresses(insts, blocks, plan))
        {
            plan.inst_map[off].loads_descriptor_words = true;
        }
        for (const size_t off : codeTableLoads(insts, blocks))
        {
            if (const auto it = plan.inst_map.find(off); it != plan.inst_map.end() && it->second.raw_address)
            {
                it->second.raw_address = false;
                it->second.code_address = true;
            }
        }
        if (!plan.oracle_abi)
        {
            const uint32_t raw_user_mask = userDataUsedByRawAddresses(
                insts, blocks, plan, user_sgpr_base, std::min(user_dwords, inline_user_dwords));
            if (raw_user_mask != 0u)
            {
                for (uint32_t d = 0; d < inline_user_dwords && user_sgpr_base + d < kMaxSgprs; ++d)
                {
                    if (((raw_user_mask >> d) & 1u) == 0u)
                    {
                        continue;
                    }
                    const uint8_t sgpr = static_cast<uint8_t>(user_sgpr_base + d);
                    const bool exists = std::any_of(plan.user_data.begin(), plan.user_data.end(),
                                                    [sgpr](const UserDataRead& u) { return u.sgpr == sgpr; });
                    if (!exists)
                    {
                        plan.user_data.push_back({sgpr, static_cast<uint8_t>(d)});
                    }
                }
                std::sort(plan.user_data.begin(), plan.user_data.end(),
                          [](const UserDataRead& a, const UserDataRead& b) { return a.sgpr < b.sgpr; });
            }
        }
        // An idxen access scales the index by the V# stride. For a V# read from a table or heap the stride is the
        // view's (a typed SRV over float4 is a 16-byte stride compiled to buffer_load_dwordx4), so unless the FSSM
        // metadata gives a structure stride it is only known at run time: such bindings get a typed buffer table
        // slot, whose V# word 1 the emitter takes the stride from.
        bool runtime_stride = false;
        for (const auto& inst : insts)
        {
            if ((inst.enc != gfx10::Encoding::mubuf && inst.enc != gfx10::Encoding::mtbuf) || !inst.mubuf_idxen)
            {
                continue;
            }
            const auto it = plan.inst_map.find(inst.offset_bytes);
            if (it == plan.inst_map.end() || !it->second.resolved || it->second.is_descriptor_fetch ||
                it->second.stride_bytes != 0u)
            {
                continue;
            }
            ResourceBinding& b = binding_ref(it->second.binding);
            if (b.is_oracle_builtin || b.is_fallback || b.is_root_descriptor || b.has_inline_desc ||
                (b.kind != ResourceKind::ssbo_ro && b.kind != ResourceKind::ssbo_rw) || b.runtime_stride)
            {
                continue;
            }
            b.runtime_stride = true;
            runtime_stride = true;
        }
        if (runtime_stride)
        {
            uint32_t slots = 0;
            for (auto& b : plan.bindings)
            {
                if (b.runtime_stride)
                {
                    if (b.is_array)
                    {
                        b.uses_heap_typed_table = true;
                    }
                    else
                    {
                        b.typed_table_slot = slots++;
                    }
                }
            }
            if (slots > 0)
            {
                ResourceBinding table{};
                table.kind = ResourceKind::ssbo_ro;
                table.is_typed_buffer_table = true;
                table.debug_name = "typed_buffer_table";
                add_binding(std::move(table));
            }
        }
        if (plan.hasBindlessResources())
        {
            ResourceBinding indir{};
            indir.kind = ResourceKind::ssbo_ro;
            indir.is_bindless_resource_indir = true;
            indir.debug_name = "bindless_res_indir";
            add_binding(std::move(indir));
        }
        if (plan.hasBindlessSamplers())
        {
            ResourceBinding indir{};
            indir.kind = ResourceKind::ssbo_ro;
            indir.is_bindless_sampler_indir = true;
            indir.debug_name = "bindless_smp_indir";
            add_binding(std::move(indir));
        }
        if (std::any_of(plan.inst_map.begin(), plan.inst_map.end(), [](const auto& e) {
                return e.second.raw_address || e.second.loads_descriptor_words;
            }))
        {
            ResourceBinding table{};
            table.kind = ResourceKind::ssbo_ro;
            table.is_address_table = true;
            table.debug_name = "address_table";
            add_binding(std::move(table));
        }

        return plan;
    }
} // namespace ame::shader
