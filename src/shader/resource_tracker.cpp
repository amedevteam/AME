#include "shader/resource_tracker.hpp"
#include "shader/ir.hpp"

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
            // Different values on different paths. Unlike unknown it never merges back into a value, so the
            // dataflow's states only grow and the fixpoint is reached.
            conflict,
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

        // Forward dataflow over the CFG to a fixpoint from `entry` at block 0; a far jump the decoder resolved also
        // continues at its target. `step(inst, state)` is the transfer function, `join(in, out)` folds a
        // predecessor's out-state into a successor's in-state and returns whether that changed it. Returns each
        // block's in-state, nullopt where no path reaches the block.
        template <class State, class Step, class Join>
        std::vector<std::optional<State>> forwardDataflow(std::span<const gfx10::Instruction> insts,
                                                          const std::vector<CfgBlock>& blocks, State entry,
                                                          Step&& step, Join&& join)
        {
            std::vector<std::optional<State>> in(blocks.size());
            if (blocks.empty())
            {
                return in;
            }
            std::map<size_t, uint32_t> block_at;
            for (size_t bi = 0; bi < blocks.size(); ++bi)
            {
                block_at.emplace(insts[blocks[bi].start_idx].offset_bytes, static_cast<uint32_t>(bi));
            }
            std::vector<std::vector<uint32_t>> succs(blocks.size());
            for (size_t bi = 0; bi < blocks.size(); ++bi)
            {
                succs[bi] = blocks[bi].succs;
                for (size_t i = blocks[bi].start_idx; i < blocks[bi].end_idx; ++i)
                {
                    if (!insts[i].far_jump_target) continue;
                    if (const auto it = block_at.find(*insts[i].far_jump_target); it != block_at.end())
                    {
                        succs[bi].push_back(it->second);
                    }
                }
            }
            in[0] = std::move(entry);
            std::vector<uint32_t> work{0u};
            while (!work.empty())
            {
                const uint32_t bi = work.back();
                work.pop_back();
                State cur = *in[bi];
                for (size_t i = blocks[bi].start_idx; i < blocks[bi].end_idx; ++i)
                {
                    step(insts[i], cur);
                }
                for (const uint32_t succ : succs[bi])
                {
                    if (!in[succ])
                    {
                        in[succ] = cur;
                        work.push_back(succ);
                    }
                    else if (join(*in[succ], cur))
                    {
                        work.push_back(succ);
                    }
                }
            }
            return in;
        }

        // Values a program parks in single lanes of a VGPR and reloads from there: the compiler spills SGPRs (V#s
        // among them) with v_writelane_b32 and a constant lane, and restores them with v_readlane_b32. Kept per
        // VGPR and lane (kAllLanes: a value broadcast to the whole VGPR), sorted by key.
        template <class V>
        struct LaneSpills
        {
            static constexpr uint32_t kAllLanes = 64u;
            struct Slot
            {
                uint16_t key{0};
                V value{};
                bool operator==(const Slot&) const = default;
            };
            std::vector<Slot> slots{};

            static constexpr uint32_t keyOf(uint32_t vgpr, uint32_t lane) noexcept { return (vgpr << 7) | lane; }
            static constexpr uint32_t vgprOf(uint32_t key) noexcept { return key >> 7; }

            const V* find(uint32_t vgpr, uint32_t lane) const noexcept
            {
                const auto it = lowerBound(keyOf(vgpr, lane));
                return it != slots.end() && it->key == keyOf(vgpr, lane) ? &it->value : nullptr;
            }
            void set(uint32_t vgpr, uint32_t lane, const V& value)
            {
                const uint32_t k = keyOf(vgpr, lane);
                const auto it = lowerBound(k);
                if (it != slots.end() && it->key == k)
                {
                    it->value = value;
                }
                else
                {
                    slots.insert(it, Slot{static_cast<uint16_t>(k), value});
                }
            }
            void erase(uint32_t vgpr, uint32_t lane)
            {
                const auto it = lowerBound(keyOf(vgpr, lane));
                if (it != slots.end() && it->key == keyOf(vgpr, lane)) slots.erase(it);
            }
            // Whether a single lane of `vgpr` has a slot.
            bool anyLane(uint32_t vgpr) const noexcept
            {
                const auto it = lowerBound(keyOf(vgpr, 0u));
                return it != slots.end() && it->key < keyOf(vgpr, kAllLanes);
            }
            // Forgets every lane of VGPRs [first, first + count).
            void forget(uint32_t first, uint32_t count)
            {
                if (slots.empty()) return;
                slots.erase(lowerBound(keyOf(first, 0u)), lowerBound(keyOf(first + count, 0u)));
            }
            bool operator==(const LaneSpills&) const = default;

        private:
            auto lowerBound(uint32_t key) const { return lowerBound(slots, key); }
            auto lowerBound(uint32_t key) { return lowerBound(slots, key); }
            template <class Slots>
            static auto lowerBound(Slots& s, uint32_t key)
            {
                return std::lower_bound(s.begin(), s.end(), key, [](const Slot& a, uint32_t k) { return a.key < k; });
            }
        };

        // Joins two lane maps lane by lane: `join(key, a, b)` gets nullptr for a lane one side lacks and returns
        // nullopt to leave the lane out.
        template <class V, class Join>
        LaneSpills<V> joinLaneSpills(const LaneSpills<V>& a, const LaneSpills<V>& b, Join&& join)
        {
            LaneSpills<V> out;
            out.slots.reserve(std::max(a.slots.size(), b.slots.size()));
            auto ia = a.slots.begin();
            auto ib = b.slots.begin();
            while (ia != a.slots.end() || ib != b.slots.end())
            {
                const bool take_a = ib == b.slots.end() || (ia != a.slots.end() && ia->key <= ib->key);
                const bool take_b = ia == a.slots.end() || (ib != b.slots.end() && ib->key <= ia->key);
                const uint16_t key = take_a ? ia->key : ib->key;
                if (const auto v = join(key, take_a ? &ia->value : nullptr, take_b ? &ib->value : nullptr))
                {
                    out.slots.push_back({key, *v});
                }
                if (take_a) ++ia;
                if (take_b) ++ib;
            }
            return out;
        }

        // The lane a v_writelane_b32 / v_readlane_b32 names when it is a constant (wave64 numbering).
        std::optional<uint32_t> constLane(const gfx10::Instruction& inst) noexcept
        {
            const auto& o = inst.src[1];
            if (inst.src_count < 2u || (o.type != gfx10::Operand::Kind::inline_int && o.type != gfx10::Operand::Kind::literal))
            {
                return std::nullopt;
            }
            return o.imm_u32 & 63u;
        }

        // M0-relative VALU moves write or read a VGPR chosen at run time.
        bool relativeVgprWrite(const gfx10::Instruction& inst) noexcept
        {
            using gfx10::OpId;
            return inst.id == OpId::v_movreld_b32 || inst.id == OpId::v_movrelsd_b32;
        }

        bool relativeVgprRead(const gfx10::Instruction& inst) noexcept
        {
            using gfx10::OpId;
            return inst.id == OpId::v_movrels_b32 || inst.id == OpId::v_movrelsd_b32;
        }

        // 64-bit scalar ops whose every result bit depends only on the same bit (s_wqm: the same quad) of the sources.
        bool bitwiseSalu64(const gfx10::Instruction& inst) noexcept
        {
            using gfx10::OpId;
            switch (inst.id)
            {
            case OpId::s_mov_b64:
            case OpId::s_cmov_b64:
            case OpId::s_not_b64:
            case OpId::s_wqm_b64:
            case OpId::s_cselect_b64:
            case OpId::s_and_b64:
            case OpId::s_or_b64:
            case OpId::s_xor_b64:
            case OpId::s_andn2_b64:
            case OpId::s_orn2_b64:
            case OpId::s_nand_b64:
            case OpId::s_nor_b64:
            case OpId::s_xnor_b64:
                return true;
            default:
                return false;
            }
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
            auto transfer = [&](const gfx10::Instruction& inst, Taint& t) {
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
                         inst.id == OpId::v_swap_b32 || relativeVgprRead(inst) || relativeVgprWrite(inst))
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
            const auto in = forwardDataflow(insts, blocks, Taint{}, transfer, [](Taint& dst, const Taint& src) {
                const Taint before = dst;
                dst.s &= src.s;
                dst.v &= src.v;
                return !(dst == before);
            });
            for (size_t bi = 0; bi < blocks.size(); ++bi)
            {
                if (!in[bi]) continue;
                Taint cur = *in[bi];
                for (size_t i = blocks[bi].start_idx; i < blocks[bi].end_idx; ++i)
                {
                    const auto& inst = insts[i];
                    if (inst.enc == gfx10::Encoding::global && inst.is_load && inst.saddr >= kMaxSgprs &&
                        inst.vaddr + 1u < 256u && cur.v.test(inst.vaddr + 1u))
                    {
                        out.insert(inst.offset_bytes);
                    }
                    transfer(inst, cur);
                }
            }
            return out;
        }

        // Which seeds (bits: descriptor fetches, user-data dwords) each register's value derives from: the state
        // of a may-analysis over the CFG. A VGPR's mask covers all its lanes; a lane written by v_writelane_b32
        // with a constant lane also keeps its own, so an SGPR spilled there and reloaded carries only its seeds.
        template <class Mask>
        struct RegTaint
        {
            std::array<Mask, kMaxSgprs> s{};
            std::array<Mask, 256> v{};
            LaneSpills<Mask> lanes{}; // each a subset of its VGPR's mask
            bool operator==(const RegTaint&) const = default;
        };

        template <class Mask>
        Mask taintOf(const RegTaint<Mask>& t, const gfx10::Operand& o) noexcept
        {
            Mask m = 0;
            for (uint32_t k = 0; k < std::max<uint8_t>(1u, o.dwords); ++k)
            {
                if (o.type == gfx10::Operand::Kind::sgpr && o.reg + k < kMaxSgprs) m |= t.s[o.reg + k];
                if (o.type == gfx10::Operand::Kind::vgpr && o.reg + k < 256u) m |= t.v[o.reg + k];
            }
            return m;
        }

        template <class Regs>
        auto taintOfRange(const Regs& regs, uint32_t first, uint32_t count) noexcept
        {
            typename Regs::value_type m = 0;
            for (uint32_t k = 0; k < count && first + k < regs.size(); ++k) m |= regs[first + k];
            return m;
        }

        template <class Mask>
        void stepTaint(const gfx10::Instruction& inst, RegTaint<Mask>& t)
        {
            using Kind = gfx10::Operand::Kind;
            using OpId = gfx10::OpId;
            const bool alu = isAluEncoding(inst.enc);
            Mask m = 0;
            // A bitwise 64-bit SALU op keeps the dwords apart: wave32 masks pass through them with whatever their
            // high dword register held.
            std::array<Mask, 2> dword_m{};
            const bool dword_wise = alu && inst.dst.type == Kind::sgpr && inst.dst.dwords == 2u && bitwiseSalu64(inst);
            if (alu)
            {
                for (uint8_t i = 0; i < inst.src_count && i < inst.src.size(); ++i)
                {
                    m |= taintOf(t, inst.src[i]);
                }
                if (readsDst(inst))
                {
                    m |= taintOf(t, inst.dst);
                }
                if (relativeVgprRead(inst))
                {
                    m |= taintOfRange(t.v, 0u, 256u);
                }
                auto dword_of = [&](const gfx10::Operand& o, uint32_t k) -> Mask {
                    return o.type == Kind::sgpr && o.dwords == 2u && o.reg + k < kMaxSgprs ? t.s[o.reg + k] : taintOf(t, o);
                };
                for (uint32_t k = 0; dword_wise && k < 2u; ++k)
                {
                    for (uint8_t i = 0; i < inst.src_count && i < inst.src.size(); ++i)
                    {
                        dword_m[k] |= dword_of(inst.src[i], k);
                    }
                    if (readsDst(inst))
                    {
                        dword_m[k] |= dword_of(inst.dst, k);
                    }
                }
            }
            if (inst.id == OpId::v_readlane_b32 && inst.src[0].type == Kind::vgpr && inst.src[0].reg < 256u)
            {
                if (const auto lane = constLane(inst))
                {
                    const Mask* spilled = t.lanes.find(inst.src[0].reg, *lane);
                    m = spilled != nullptr ? *spilled : t.v[inst.src[0].reg];
                }
            }
            SgprSet written{};
            forEachSgprWrite(inst, written);
            for (size_t r = 0; r < kMaxSgprs; ++r)
            {
                if (written.test(r)) t.s[r] = 0;
            }
            const uint32_t vd = inst.dst.reg;
            if (inst.id == OpId::v_writelane_b32 && inst.dst.type == Kind::vgpr && vd < 256u)
            {
                // One lane changes: the VGPR keeps what its other lanes held.
                const Mask value = taintOf(t, inst.src[0]);
                t.v[vd] |= value;
                if (const auto lane = constLane(inst))
                {
                    t.lanes.set(vd, *lane, value);
                }
                else
                {
                    t.lanes.forget(vd, 1u);
                }
            }
            else if (inst.id == OpId::v_swap_b32 && inst.dst.type == Kind::vgpr && inst.src[0].type == Kind::vgpr &&
                     vd < 256u && inst.src[0].reg < 256u)
            {
                std::swap(t.v[vd], t.v[inst.src[0].reg]);
                t.lanes.forget(vd, 1u);
                t.lanes.forget(inst.src[0].reg, 1u);
            }
            else if (relativeVgprWrite(inst))
            {
                for (auto& v : t.v) v |= m;
                t.lanes.slots.clear();
            }
            else if (inst.dst.type == Kind::vgpr)
            {
                const uint32_t n = std::max<uint8_t>(1u, inst.dst.dwords);
                for (uint32_t k = 0; k < n && vd + k < 256u; ++k)
                {
                    t.v[vd + k] = alu ? m : 0u;
                }
                t.lanes.forget(vd, n);
            }
            if (alu && inst.dst.type == Kind::sgpr)
            {
                for (uint32_t k = 0; k < std::max<uint8_t>(1u, inst.dst.dwords) && vd + k < kMaxSgprs; ++k)
                {
                    t.s[vd + k] = dword_wise ? dword_m[k] : m;
                }
            }
        }

        template <class Mask>
        bool joinTaint(RegTaint<Mask>& dst, const RegTaint<Mask>& src)
        {
            bool changed = false;
            if (!(dst.lanes == src.lanes))
            {
                // A lane one side does not track holds, on that side, anything its VGPR may hold.
                auto lanes = joinLaneSpills(dst.lanes, src.lanes, [&](uint32_t key, const Mask* a, const Mask* b) {
                    const uint32_t v = LaneSpills<Mask>::vgprOf(key);
                    return std::optional<Mask>((a != nullptr ? *a : dst.v[v]) | (b != nullptr ? *b : src.v[v]));
                });
                changed = !(lanes == dst.lanes);
                dst.lanes = std::move(lanes);
            }
            for (size_t r = 0; r < kMaxSgprs; ++r)
            {
                changed |= (src.s[r] & ~dst.s[r]) != 0u;
                dst.s[r] |= src.s[r];
            }
            for (size_t r = 0; r < 256u; ++r)
            {
                changed |= (src.v[r] & ~dst.v[r]) != 0u;
                dst.v[r] |= src.v[r];
            }
            return changed;
        }

        // Runs the taint analysis from `entry`; `seed(inst, state)` follows each transfer, and `sink(inst, state)`
        // sees the state before each instruction of the final pass.
        template <class Mask, class Seed, class Sink>
        void runTaint(std::span<const gfx10::Instruction> insts, const std::vector<CfgBlock>& blocks,
                      RegTaint<Mask> entry, Seed&& seed, Sink&& sink)
        {
            auto step = [&](const gfx10::Instruction& inst, RegTaint<Mask>& t) {
                stepTaint(inst, t);
                seed(inst, t);
            };
            const auto in = forwardDataflow(insts, blocks, std::move(entry), step, joinTaint<Mask>);
            for (size_t bi = 0; bi < blocks.size(); ++bi)
            {
                if (!in[bi]) continue;
                RegTaint<Mask> cur = *in[bi];
                for (size_t i = blocks[bi].start_idx; i < blocks[bi].end_idx; ++i)
                {
                    sink(insts[i], cur);
                    step(insts[i], cur);
                }
            }
        }

        // Descriptor fetches (elided; the binding replaces them) that the program turns into an address read
        // through the address table: an SMEM base, a BVH T#, a raw GLOBAL address.
        std::vector<size_t> descriptorWordsUsedAsAddresses(std::span<const gfx10::Instruction> insts,
                                                               const std::vector<CfgBlock>& blocks,
                                                               const ResourcePlan& plan)
        {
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
            uint64_t needed = 0;
            auto seed = [&](const gfx10::Instruction& inst, RegTaint<uint64_t>& t) {
                if (inst.enc != gfx10::Encoding::smem || !inst.is_load) return;
                if (const auto it = fetch_bit.find(inst.offset_bytes); it != fetch_bit.end())
                {
                    for (uint32_t k = 0; k < std::max<uint8_t>(1u, inst.data_dwords) && inst.sdata + k < kMaxSgprs; ++k)
                    {
                        t.s[inst.sdata + k] = uint64_t{1} << it->second;
                    }
                }
            };
            auto sink = [&](const gfx10::Instruction& inst, const RegTaint<uint64_t>& t) {
                const auto* info = plan.findInst(inst.offset_bytes);
                if (info == nullptr || !info->raw_address) return;
                if (inst.enc == gfx10::Encoding::smem)
                {
                    needed |= taintOfRange(t.s, inst.sbase, inst.info().has(gfx10::op_flag::smem_buffer) ? 4u : 2u);
                }
                else if (inst.enc == gfx10::Encoding::mubuf || inst.enc == gfx10::Encoding::mtbuf ||
                         inst.enc == gfx10::Encoding::mimg)
                {
                    needed |= taintOfRange(t.s, inst.srsrc, 4u);
                }
                else if (inst.enc == gfx10::Encoding::global)
                {
                    needed |= inst.saddr < kMaxSgprs ? taintOfRange(t.s, inst.saddr, 2u) : taintOfRange(t.v, inst.vaddr, 2u);
                }
            };
            runTaint(insts, blocks, RegTaint<uint64_t>{}, seed, sink);
            std::vector<size_t> out;
            for (const auto& [off, bit] : fetch_bit)
            {
                if ((needed >> bit) & 1u) out.push_back(off);
            }
            return out;
        }

        // Descriptor fetches (elided as well) whose words the program computes with, e.g. decoding a T#'s width and
        // height to bound its threads: those registers must hold the guest's words, so the fetch reads the table.
        std::vector<size_t> descriptorWordsUsedAsData(std::span<const gfx10::Instruction> insts,
                                                          const std::vector<CfgBlock>& blocks, const ResourcePlan& plan)
        {
            using OpId = gfx10::OpId;
            // A field of a T# or V# (a size, a mip count) is read by shifting it out of the SGPR its fetch wrote.
            auto extractsField = [](const gfx10::Instruction& inst) {
                switch (inst.id)
                {
                case OpId::s_lshr_b32: case OpId::s_lshl_b32: case OpId::s_bfe_u32: case OpId::s_bfe_i32:
                case OpId::v_lshrrev_b32: case OpId::v_lshlrev_b32: case OpId::v_bfe_u32: return true;
                default: return false;
                }
            };
            std::vector<size_t> fetches;
            for (const auto& [off, info] : plan.inst_map)
            {
                if (info.is_descriptor_fetch && !info.indexed)
                {
                    fetches.push_back(off);
                }
            }
            if (fetches.empty() || blocks.empty() ||
                std::none_of(insts.begin(), insts.end(), [&](const gfx10::Instruction& i) { return extractsField(i); }))
            {
                return {};
            }
            // The fetch must reach the read on every path (a must-taint, meeting predecessors by intersection):
            // registers that hold a descriptor on one path and an index on another are common, and reading guest
            // words for those costs much and fixes nothing. One bit per fetch, so up to 64 fetches per pass.
            auto meet = [](RegTaint<uint64_t>& dst, const RegTaint<uint64_t>& src) {
                bool changed = false;
                for (size_t r = 0; r < kMaxSgprs; ++r)
                {
                    changed |= (dst.s[r] & ~src.s[r]) != 0u;
                    dst.s[r] &= src.s[r];
                }
                for (size_t r = 0; r < 256u; ++r)
                {
                    changed |= (dst.v[r] & ~src.v[r]) != 0u;
                    dst.v[r] &= src.v[r];
                }
                if (!(dst.lanes == src.lanes) && !dst.lanes.slots.empty())
                {
                    dst.lanes.slots.clear();
                    changed = true;
                }
                return changed;
            };
            std::vector<size_t> out;
            for (size_t first = 0; first < fetches.size(); first += 64u)
            {
                std::map<size_t, uint32_t> fetch_bit;
                for (size_t k = first; k < std::min(fetches.size(), first + 64u); ++k)
                {
                    fetch_bit.emplace(fetches[k], static_cast<uint32_t>(k - first));
                }
                auto step = [&](const gfx10::Instruction& inst, RegTaint<uint64_t>& t) {
                    stepTaint(inst, t);
                    if (inst.enc != gfx10::Encoding::smem || !inst.is_load) return;
                    if (const auto it = fetch_bit.find(inst.offset_bytes); it != fetch_bit.end())
                    {
                        for (uint32_t k = 0; k < std::max<uint8_t>(1u, inst.data_dwords) && inst.sdata + k < kMaxSgprs;
                             ++k)
                        {
                            t.s[inst.sdata + k] = uint64_t{1} << it->second;
                        }
                    }
                };
                const auto in = forwardDataflow(insts, blocks, RegTaint<uint64_t>{}, step, meet);
                uint64_t needed = 0;
                for (size_t bi = 0; bi < blocks.size(); ++bi)
                {
                    if (!in[bi]) continue;
                    RegTaint<uint64_t> cur = *in[bi];
                    for (size_t i = blocks[bi].start_idx; i < blocks[bi].end_idx; ++i)
                    {
                        const gfx10::Instruction& inst = insts[i];
                        for (uint8_t k = 0; extractsField(inst) && k < inst.src_count && k < inst.src.size(); ++k)
                        {
                            if (inst.src[k].type == gfx10::Operand::Kind::sgpr && inst.src[k].dwords <= 1u)
                            {
                                needed |= taintOf(cur, inst.src[k]);
                            }
                        }
                        step(inst, cur);
                    }
                }
                for (const auto& [off, bit] : fetch_bit)
                {
                    if ((needed >> bit) & 1u) out.push_back(off);
                }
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
            if (blocks.empty() || inline_user_dwords == 0u ||
                std::none_of(plan.inst_map.begin(), plan.inst_map.end(), [](const auto& e) {
                    return e.second.raw_address || e.second.loads_descriptor_words;
                }))
            {
                return 0u;
            }
            RegTaint<uint32_t> entry{};
            const uint32_t limit = std::min<uint32_t>(inline_user_dwords, 32u);
            for (uint32_t d = 0; d < limit && user_sgpr_base + d < kMaxSgprs; ++d)
            {
                entry.s[user_sgpr_base + d] = uint32_t{1} << d;
            }
            uint32_t needed = 0u;
            auto sink = [&](const gfx10::Instruction& inst, const RegTaint<uint32_t>& t) {
                const auto* info = plan.findInst(inst.offset_bytes);
                if (info == nullptr || (!info->raw_address && !info->loads_descriptor_words)) return;
                if (inst.enc == gfx10::Encoding::smem)
                {
                    needed |= taintOfRange(t.s, inst.sbase, inst.info().has(gfx10::op_flag::smem_buffer) ? 4u : 2u);
                    if (inst.src_count >= 2u && inst.src[1].type == Kind::sgpr && inst.src[1].reg < kMaxSgprs)
                    {
                        needed |= t.s[inst.src[1].reg];
                    }
                }
                else if (inst.enc == gfx10::Encoding::mubuf || inst.enc == gfx10::Encoding::mtbuf)
                {
                    needed |= taintOfRange(t.s, inst.srsrc, 4u);
                    if (inst.src_count >= 3u && inst.src[2].type == Kind::sgpr && inst.src[2].reg < kMaxSgprs)
                    {
                        needed |= t.s[inst.src[2].reg];
                    }
                }
                else if (inst.enc == gfx10::Encoding::mimg)
                {
                    needed |= taintOfRange(t.s, inst.srsrc, 4u);
                }
                else if (inst.enc == gfx10::Encoding::global)
                {
                    needed |= inst.saddr < kMaxSgprs ? taintOfRange(t.s, inst.saddr, 2u) | taintOfRange(t.v, inst.vaddr, 1u)
                                                     : taintOfRange(t.v, inst.vaddr, 2u);
                }
            };
            runTaint(insts, blocks, std::move(entry), [](const auto&, auto&) {}, sink);
            return needed;
        }

        // `b` is the incoming value.
        SgprValue mergeValue(const SgprValue& a, const SgprValue& b) noexcept
        {
            if (a == b) return a;
            // A descriptor's res_kind is its binding's, which the analysis refines as it meets the uses (a table
            // slot sampled with becomes a sampler): the same descriptor seen again is not a conflict.
            if (holdsDescriptorValue(a) && a.kind == b.kind && a.binding == b.binding)
            {
                SgprValue later = a;
                later.res_kind = b.res_kind;
                if (later == b) return b;
            }
            if (a.kind == SgprKind::unknown) return b;
            if (b.kind == SgprKind::unknown) return a;
            if (isWeak(a.kind) && !isWeak(b.kind)) return b;
            if (isWeak(b.kind) && !isWeak(a.kind)) return a;
            SgprValue conflict{};
            conflict.kind = SgprKind::conflict;
            return conflict;
        }

        // SGPR provenances, and those of SGPRs spilled to VGPR lanes (a lane absent is unknown).
        struct ScalarState
        {
            SgprState sgpr{};
            LaneSpills<SgprValue> lanes{};
        };

        bool mergeState(ScalarState& dst, const ScalarState& incoming, bool dst_initialized)
        {
            if (!dst_initialized)
            {
                dst = incoming;
                return true;
            }
            bool changed = false;
            for (size_t i = 0; i < kMaxSgprs; ++i)
            {
                const SgprValue merged = mergeValue(dst.sgpr[i], incoming.sgpr[i]);
                if (!(merged == dst.sgpr[i]))
                {
                    dst.sgpr[i] = merged;
                    changed = true;
                }
            }
            if (!(dst.lanes == incoming.lanes))
            {
                auto lanes = joinLaneSpills(dst.lanes, incoming.lanes,
                                            [](uint32_t, const SgprValue* a, const SgprValue* b) -> std::optional<SgprValue> {
                                                return mergeValue(a != nullptr ? *a : SgprValue{}, b != nullptr ? *b : SgprValue{});
                                            });
                if (!(lanes == dst.lanes))
                {
                    dst.lanes = std::move(lanes);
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

        // v_writelane_b32 with a constant lane parks an SGPR's provenance in that lane (the compiler's SGPR spill)
        // and v_mov_b32 from an SGPR in every lane; any other write of the VGPR forgets its lanes.
        void trackLaneSpills(const gfx10::Instruction& inst, ScalarState& state)
        {
            using gfx10::OpId;
            using Kind = gfx10::Operand::Kind;
            using Lanes = LaneSpills<SgprValue>;
            auto& lanes = state.lanes;
            const uint32_t vd = inst.dst.reg;
            const bool vgpr_dst = inst.dst.type == Kind::vgpr && vd < 256u;
            auto value_of = [&](const gfx10::Operand& o) {
                SgprValue v{};
                if (isSgprOperand(o))
                {
                    v = state.sgpr[o.reg];
                }
                else if (const auto c = evalConstOperand(o, state.sgpr))
                {
                    v.kind = SgprKind::const_u32;
                    v.const_val = *c;
                }
                return v;
            };
            if (inst.id == OpId::v_writelane_b32 && vgpr_dst)
            {
                const auto lane = inst.src_count >= 2u ? evalConstOperand(inst.src[1], state.sgpr) : std::nullopt;
                const SgprValue v = value_of(inst.src[0]);
                if (!lane)
                {
                    lanes.forget(vd, 1u);
                }
                else if (v.kind == SgprKind::unknown)
                {
                    // A broadcast value no longer covers every lane.
                    if (lanes.find(vd, Lanes::kAllLanes) != nullptr) lanes.forget(vd, 1u);
                    lanes.erase(vd, *lane & 63u);
                }
                else
                {
                    lanes.set(vd, *lane & 63u, v);
                }
                return;
            }
            // A descriptor copied to a VGPR for a waterfall loop the compiler could not prove uniform. Only lanes
            // active at the move get it; the loop reads lanes active there.
            if (inst.id == OpId::v_mov_b32 && vgpr_dst && inst.enc == gfx10::Encoding::vop1 && !inst.has_sdwa &&
                !inst.has_dpp16 && !inst.has_dpp8)
            {
                const SgprValue v = value_of(inst.src[0]);
                lanes.forget(vd, 1u);
                if (holdsDescriptorValue(v))
                {
                    lanes.set(vd, Lanes::kAllLanes, v);
                }
                return;
            }
            if (lanes.slots.empty())
            {
                return;
            }
            if (inst.id == OpId::v_swap_b32 || relativeVgprWrite(inst))
            {
                lanes.slots.clear();
            }
            else if (inst.dst.type == Kind::vgpr)
            {
                lanes.forget(vd, std::max<uint8_t>(1u, inst.dst.dwords));
            }
        }

        // The provenance v_readlane_b32 (constant lane) or v_readfirstlane_b32 reads back from a VGPR, if known.
        const SgprValue* laneValue(const gfx10::Instruction& inst, const ScalarState& state)
        {
            using Lanes = LaneSpills<SgprValue>;
            const auto& src = inst.src[0];
            if (src.type != gfx10::Operand::Kind::vgpr)
            {
                return nullptr;
            }
            if (inst.id == gfx10::OpId::v_readfirstlane_b32)
            {
                // Which lane comes first is run-time state: only a value every lane holds.
                return state.lanes.anyLane(src.reg) ? nullptr : state.lanes.find(src.reg, Lanes::kAllLanes);
            }
            const auto lane = inst.src_count >= 2u ? evalConstOperand(inst.src[1], state.sgpr) : std::nullopt;
            if (!lane)
            {
                return nullptr;
            }
            const auto* v = state.lanes.find(src.reg, *lane & 63u);
            return v != nullptr ? v : state.lanes.find(src.reg, Lanes::kAllLanes);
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
            bool img_atomic{false};     // 32-bit image atomics
            bool img_atomic64{false};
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

    const ResourceBinding* ResourcePlan::asTable() const noexcept
    {
        for (const auto& b : bindings)
        {
            if (b.is_as_table)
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

    uint32_t descriptorWordEntries(const ResourceBinding& b) noexcept
    {
        using typed_buffer_table_layout::kEntryWords;
        return (b.descriptor_dwords + kEntryWords - 1u) / kEntryWords;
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
            if (b.words_table_slot != UINT32_MAX)
            {
                n = std::max(n, b.words_table_slot + descriptorWordEntries(b));
            }
        }
        return n;
    }

    const ResourceBinding* ResourcePlan::descriptorWordsBinding(const InstResourceInfo& info,
                                                                uint32_t dwords) const noexcept
    {
        if (!info.is_descriptor_fetch || !info.loads_descriptor_words || info.indexed)
        {
            return nullptr;
        }
        const ResourceBinding* b = findBinding(info.binding);
        return b != nullptr && b->words_table_slot != UINT32_MAX && dwords == b->descriptor_dwords &&
                       typedBufferTable() != nullptr
                   ? b
                   : nullptr;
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

    void assignOffsetEntries(ResourcePlan& plan)
    {
        uint32_t slots = plan.typedTableEntries();
        uint32_t next_binding = 0;
        bool need_local_table = false;
        for (auto& b : plan.bindings)
        {
            next_binding = std::max(next_binding, b.binding + 1u);
            // The oracle's buffers and the runtime's own tables are bound at their start; a fallback binds nothing.
            if ((b.kind != ResourceKind::ssbo_ro && b.kind != ResourceKind::ssbo_rw) || b.is_oracle_builtin ||
                b.is_fallback || b.is_address_table || b.is_as_table || b.is_typed_buffer_table ||
                b.is_bindless_resource_indir || b.is_bindless_sampler_indir)
            {
                continue;
            }
            b.offset_entry = true;
            if (b.is_array)
            {
                b.uses_heap_typed_table = true;
                continue;
            }
            if (b.typed_table_slot == UINT32_MAX)
            {
                b.typed_table_slot = slots++;
            }
            need_local_table = true;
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

    uint32_t addAsTableBinding(ResourcePlan& plan)
    {
        if (const auto* table = plan.asTable())
        {
            return table->binding;
        }
        uint32_t next_binding = 0;
        for (const auto& b : plan.bindings)
        {
            next_binding = std::max(next_binding, b.binding + 1u);
        }
        ResourceBinding table{};
        table.binding = next_binding;
        table.kind = ResourceKind::ssbo_ro;
        table.is_as_table = true;
        table.debug_name = "as_table";
        plan.bindings.push_back(std::move(table));
        return next_binding;
    }

    uint64_t imageClassBindings(const ResourcePlan& plan)
    {
        uint64_t mask = 0;
        for (const auto& b : plan.bindings)
        {
            if (isImageKind(b.kind) && b.binding < 64u && !b.atomic_image && !b.depth_compare && !b.is_array &&
                !b.has_inline_desc && !b.is_oracle_builtin)
            {
                mask |= uint64_t{1} << b.binding;
            }
        }
        for (const auto& [off, info] : plan.inst_map)
        {
            if (info.resolved && info.has_sampler && info.binding < 64u)
            {
                mask &= ~(uint64_t{1} << info.binding);
            }
        }
        return mask;
    }

    void applyImageClasses(ResourcePlan& plan, const ImageClasses& classes)
    {
        if (classes.empty())
        {
            return;
        }
        const uint64_t allowed = imageClassBindings(plan);
        for (auto& b : plan.bindings)
        {
            if (b.binding >= 64u || ((allowed >> b.binding) & 1u) == 0u)
            {
                continue;
            }
            if ((classes.u32 >> b.binding) & 1u)
            {
                b.stype = SampledType::u32;
            }
            else if ((classes.i32 >> b.binding) & 1u)
            {
                b.stype = SampledType::i32;
            }
            else if ((classes.f32 >> b.binding) & 1u)
            {
                b.stype = SampledType::f32;
            }
        }
    }

    bool ResourcePlan::isWaterfallReadfirstlane(size_t offset_bytes) const noexcept
    {
        return std::find(waterfall_readfirstlanes.begin(), waterfall_readfirstlanes.end(), offset_bytes) !=
               waterfall_readfirstlanes.end();
    }

    namespace
    {
        std::optional<std::array<uint32_t, 4>> constWords(const SgprState& st, uint8_t base, uint8_t count)
        {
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
        }

        // analyzeResources' working state: the plan under construction, the binding lookups the dataflow fills, and
        // the entry states of its two runs.
        class ResourceAnalysis
        {
        public:
            ResourceAnalysis(std::span<const gfx10::Instruction> insts, std::span<const RootLayoutEntry> root_layout,
                             std::span<const UsedResourceEntry> used_resources, uint32_t compute_pgm_rsrc2,
                             uint8_t user_sgpr_base);

            ResourcePlan run();

        private:
            // An SMEM load's operands.
            struct SmemLoad
            {
                bool is_buf_load;
                uint8_t base;
                uint8_t sdata;
                uint8_t dw;
            };

            // Bindings, each created on first use.
            uint32_t addBinding(ResourceBinding rb);
            ResourceBinding& bindingRef(uint32_t idx) { return plan_.bindings[idx]; }
            void ensureBindingWritable(uint32_t binding_idx);
            std::string makeDebugName(ResourceKind k) const;
            uint32_t tableBinding(uint8_t table_dword, uint32_t byte_off, uint8_t desc_dw, uint32_t array_stride);
            uint32_t fallbackBinding(const SgprState& st, uint8_t srsrc_reg, ResourceKind kind, uint8_t desc_dw);
            // A buffer at a root descriptor VA (plus a constant byte offset), keyed like table entries.
            uint32_t rootBinding(const SgprValue& va);

            // The SGPR provenances at entry, from the root layout and the FSSM metadata.
            void seedEntryState();
            void seedOracleEntry();
            void seedRootLayout();
            void seedUserDword(uint32_t dword, SgprKind kind);
            void seedSpilledDword(uint32_t dword, SgprKind kind, uint8_t root_dword);
            void findWaterfallLoops();

            // The transfer function of the dataflow, by encoding; `record` fills plan_.inst_map.
            void transfer(const gfx10::Instruction& inst, ScalarState& state, bool record);
            void transferSmem(const gfx10::Instruction& inst, SgprState& st, bool record);
            bool transferDescriptorFetch(const gfx10::Instruction& inst, SgprState& st, bool record,
                                         const SmemLoad& load);
            bool transferSpillTableLoad(const gfx10::Instruction& inst, SgprState& st, bool record,
                                        const SmemLoad& load);
            void transferScalarLoad(const gfx10::Instruction& inst, SgprState& st, bool record, const SmemLoad& load);
            void transferMubuf(const gfx10::Instruction& inst, SgprState& st, bool record);
            void transferMimg(const gfx10::Instruction& inst, SgprState& st, bool record);
            void bindSampler(const gfx10::Instruction& inst, const SgprState& st, InstResourceInfo& info);
            void transferGlobal(const gfx10::Instruction& inst, SgprState& st, bool record);
            void transferScalarWrite(const gfx10::Instruction& inst, SgprState& st);
            void transferScalarMov64(const gfx10::Instruction& inst, SgprState& st, uint32_t d);
            void transferScalarScale(const gfx10::Instruction& inst, SgprState& st, uint32_t d);
            void transferScalarMask(const gfx10::Instruction& inst, SgprState& st, uint32_t d);
            void transferScalarAdd(const gfx10::Instruction& inst, SgprState& st, uint32_t d);

            // Forward dataflow to a fixpoint, then a recording pass over all blocks.
            void runDataflow(const SgprState& entry_sgprs);
            void traceDescriptors();
            void rerunWithRootDescriptors();
            void rerunClassifyingFallbacks();

            // Passes over the recorded plan.
            void findRootConstantReads();
            // Resolve each descriptor's Vulkan class from how the program uses it.
            void resolveDescriptorClasses();
            // A descriptor that is both stored to and sampled (a heap or table slot holding a texture the program
            // also writes) needs two Vulkan bindings: the storage one, and a sampled twin aliasing the same
            // descriptor slot that the sampling instructions use instead. A UAV (by the FSSM metadata) that is only
            // read becomes sampled outright: image_load lowers to OpImageFetch there.
            void addSampledTwins();
            // 64-bit image atomics need an R64ui declaration (and an R64_UINT view of the 64-bit texel image). A
            // descriptor the program also uses otherwise gets an atomic64 twin aliasing the same slot, as above.
            void addAtomic64Twins();
            void markAddressUses();
            void assignRuntimeStrides();
            void assignDescriptorWordSlots();
            void addSupportBindings();

            std::span<const gfx10::Instruction> insts_;
            std::span<const RootLayoutEntry> root_layout_;
            std::span<const UsedResourceEntry> used_resources_;
            uint8_t user_sgpr_base_;
            // Compute has 16 inline user-data registers (COMPUTE_USER_DATA_0..15); dwords >= 16 live in the parameter
            // spill table pointed to by s[0:1] (CommitParameterSpill). Graphics stages have 32 inline user-data dwords.
            uint32_t inline_user_dwords_;
            uint32_t user_dwords_;

            ResourcePlan plan_{};
            uint32_t next_binding_{0u};
            std::map<uint32_t, BindingUsage> usage_;
            SgprState entry_state_{};
            // entry_state_ plus the weak provenances (root VAs, other user data) of the second run, see
            // traceDescriptors.
            SgprState entry_weak_{};
            bool has_root_descriptors_{false};
            SgprSet root_constant_sgprs_{};
            std::map<uint32_t, SgprValue> spilled_user_data_;
            std::vector<CfgBlock> blocks_;

            bool weak_run_{false};
            std::map<TableDescKey, uint32_t> table_bindings_;
            std::map<std::tuple<uint8_t, uint8_t, uint8_t>, uint32_t> fallback_bindings_;
            std::map<std::pair<uint8_t, uint32_t>, uint32_t> root_bindings_;
            std::map<std::array<uint32_t, 4>, uint32_t> inline_sampler_bindings_;
            // Descriptor fetches whose words come from the typed buffer table (assignDescriptorWordSlots).
            std::set<size_t> table_word_fetches_;
            std::map<uint32_t, uint32_t> texel_twins_;
            // MIMG instructions that need a sampled view (sample / gather / get_lod / load_mip).
            std::set<size_t> sampled_view_insts_;
            // 64-bit image atomics (gfx10::imageAtomicBits).
            std::set<size_t> atomic64_insts_;
        };

        ResourceAnalysis::ResourceAnalysis(std::span<const gfx10::Instruction> insts,
                                           std::span<const RootLayoutEntry> root_layout,
                                           std::span<const UsedResourceEntry> used_resources,
                                           uint32_t compute_pgm_rsrc2, uint8_t user_sgpr_base)
            : insts_(insts), root_layout_(root_layout), used_resources_(used_resources),
              user_sgpr_base_(user_sgpr_base),
              inline_user_dwords_(compute_pgm_rsrc2 != 0u ? 16u : 32u),
              user_dwords_(compute_pgm_rsrc2 != 0u ? ((compute_pgm_rsrc2 >> 1) & 0x1Fu) : 32u)
        {
            plan_.oracle_abi = root_layout_.empty() && used_resources_.empty();
            plan_.tgid_y_en = ((compute_pgm_rsrc2 >> 8) & 1u) != 0u;
            plan_.tgid_z_en = ((compute_pgm_rsrc2 >> 9) & 1u) != 0u;
        }

        ResourcePlan ResourceAnalysis::run()
        {
            seedEntryState();
            if (insts_.empty())
            {
                return std::move(plan_);
            }
            blocks_ = buildCfg(insts_);
            findWaterfallLoops();
            traceDescriptors();

            // Root constants read before being overwritten on some path: forward may-analysis of "still holds its
            // initial value" over the same CFG.
            if (root_constant_sgprs_.any())
            {
                findRootConstantReads();
            }
            resolveDescriptorClasses();
            addSampledTwins();
            addAtomic64Twins();
            for (auto& [off, info] : plan_.inst_map)
            {
                // Unresolved entries (raw VGPR global addresses) carry a placeholder binding index, not a binding.
                if (info.resolved)
                {
                    info.kind = bindingRef(info.binding).kind;
                }
            }
            markAddressUses();
            assignRuntimeStrides();
            assignDescriptorWordSlots();
            addSupportBindings();
            return std::move(plan_);
        }

        uint32_t ResourceAnalysis::addBinding(ResourceBinding rb)
        {
            rb.binding = next_binding_++;
            plan_.bindings.push_back(std::move(rb));
            return plan_.bindings.back().binding;
        }

        void ResourceAnalysis::ensureBindingWritable(uint32_t binding_idx)
        {
            auto& b = bindingRef(binding_idx);
            if (b.kind == ResourceKind::ssbo_ro && !b.is_oracle_builtin)
            {
                b.kind = ResourceKind::ssbo_rw;
            }
        }

        std::string ResourceAnalysis::makeDebugName(ResourceKind k) const
        {
            const char* prefix = "buf_b";
            if (isImageKind(k)) prefix = "img_b";
            else if (k == ResourceKind::sampler) prefix = "smp_b";
            else if (isTexelBufferKind(k)) prefix = "tbuf_b";
            return prefix + std::to_string(next_binding_);
        }

        uint32_t ResourceAnalysis::tableBinding(uint8_t table_dword, uint32_t byte_off, uint8_t desc_dw,
                                                 uint32_t array_stride)
        {
            const TableDescKey key{table_dword, byte_off, desc_dw, array_stride};
            if (const auto it = table_bindings_.find(key); it != table_bindings_.end())
            {
                return it->second;
            }

            ResourceBinding rb{};
            rb.user_data_dword = table_dword;
            rb.table_offset_bytes = byte_off;
            rb.descriptor_dwords = desc_dw;
            rb.is_array = (array_stride != 0u);
            rb.array_stride_bytes = array_stride;
            const auto* ur = rb.is_array ? nullptr : matchUsedResource(used_resources_, table_dword, byte_off);
            if (ur != nullptr)
            {
                rb.kind = kindFromUsedResource(*ur, desc_dw);
                rb.stride_bytes = ur->stride;
            }
            else
            {
                rb.kind = (desc_dw >= 8u) ? ResourceKind::sampled_image : ResourceKind::ssbo_rw;
            }
            rb.debug_name = makeDebugName(rb.kind);
            const uint32_t b = addBinding(std::move(rb));
            table_bindings_.emplace(key, b);
            return b;
        }

        uint32_t ResourceAnalysis::fallbackBinding(const SgprState& st, uint8_t srsrc_reg, ResourceKind kind,
                                                    uint8_t desc_dw)
        {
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
            if (const auto it = fallback_bindings_.find(key); it != fallback_bindings_.end())
            {
                if (weak_run_)
                {
                    bindingRef(it->second).fallback = source;
                }
                return it->second;
            }
            ResourceBinding rb{};
            rb.kind = kind;
            rb.descriptor_dwords = desc_dw;
            rb.is_fallback = true;
            rb.fallback = source;
            rb.debug_name = makeDebugName(kind);
            const uint32_t b = addBinding(std::move(rb));
            fallback_bindings_.emplace(key, b);
            return b;
        }

        uint32_t ResourceAnalysis::rootBinding(const SgprValue& va)
        {
            const auto key = std::make_pair(va.user_dword, va.offset_bytes);
            if (const auto it = root_bindings_.find(key); it != root_bindings_.end())
            {
                return it->second;
            }
            ResourceBinding rb{};
            rb.is_root_descriptor = true;
            rb.user_data_dword = va.user_dword;
            rb.table_offset_bytes = va.offset_bytes;
            rb.kind = ResourceKind::ssbo_ro;
            if (const auto* ur = matchRootDescriptor(used_resources_, va.user_dword))
            {
                rb.kind = kindFromUsedResource(*ur, 4u);
                rb.stride_bytes = ur->stride;
            }
            rb.debug_name = "root_b" + std::to_string(next_binding_);
            const uint32_t b = addBinding(std::move(rb));
            root_bindings_.emplace(key, b);
            return b;
        }

        void ResourceAnalysis::seedEntryState()
        {
            if (plan_.oracle_abi)
            {
                seedOracleEntry();
            }
            else
            {
                seedRootLayout();
            }

            for (size_t r = 0; r < kMaxSgprs; ++r)
            {
                if (entry_weak_[r].kind == SgprKind::unknown)
                {
                    entry_weak_[r] = entry_state_[r];
                }
            }
        }

        void ResourceAnalysis::seedOracleEntry()
        {
            ResourceBinding in_b{};
            in_b.kind = ResourceKind::ssbo_ro;
            in_b.descriptor_dwords = 4;
            in_b.is_oracle_builtin = true;
            in_b.debug_name = "in_buf";
            const uint32_t in_idx = addBinding(std::move(in_b));

            ResourceBinding out_b{};
            out_b.kind = ResourceKind::ssbo_rw;
            out_b.descriptor_dwords = 4;
            out_b.is_oracle_builtin = true;
            out_b.debug_name = "out_buf";
            const uint32_t out_idx = addBinding(std::move(out_b));

            entry_state_[0] = {SgprKind::oracle_in_lo, in_idx, ResourceKind::ssbo_ro, 0u, 0u, 0u, 0u};
            entry_state_[1] = {SgprKind::oracle_in_hi, in_idx, ResourceKind::ssbo_ro, 0u, 0u, 0u, 0u};
            entry_state_[2] = {SgprKind::oracle_out_lo, out_idx, ResourceKind::ssbo_rw, 0u, 2u, 0u, 0u};
            entry_state_[3] = {SgprKind::oracle_out_hi, out_idx, ResourceKind::ssbo_rw, 0u, 2u, 0u, 0u};
        }

        void ResourceAnalysis::seedUserDword(uint32_t dword, SgprKind kind)
        {
            if (dword >= inline_user_dwords_)
            {
                return;
            }
            const uint32_t sgpr = user_sgpr_base_ + dword;
            SgprState& st = isWeak(kind) ? entry_weak_ : entry_state_;
            if (sgpr < kMaxSgprs && entry_state_[sgpr].kind == SgprKind::unknown &&
                entry_weak_[sgpr].kind == SgprKind::unknown)
            {
                SgprValue v{};
                v.kind = kind;
                v.user_dword = static_cast<uint8_t>(dword);
                st[sgpr] = v;
            }
        }

        void ResourceAnalysis::seedSpilledDword(uint32_t dword, SgprKind kind, uint8_t root_dword)
        {
            if (dword < inline_user_dwords_)
            {
                return;
            }
            SgprValue v{};
            v.kind = kind;
            v.user_dword = root_dword;
            spilled_user_data_.try_emplace(dword, v);
        }

        void ResourceAnalysis::seedRootLayout()
        {
            bool has_spill = false;
            for (const auto& rl : root_layout_)
            {
                if (rl.user_sgprs != 0u &&
                    static_cast<uint32_t>(rl.first_user_data_dword) + rl.user_sgprs > inline_user_dwords_)
                {
                    has_spill = true;
                }
            }
            if (has_spill)
            {
                seedUserDword(0u, SgprKind::spill_ptr_lo);
                seedUserDword(1u, SgprKind::spill_ptr_hi);
            }

            for (const auto& rl : root_layout_)
            {
                switch (rl.root_type)
                {
                case root_entry::table:
                case root_entry::resource_heap:
                case root_entry::sampler_heap:
                    if (rl.first_user_data_dword < inline_user_dwords_)
                    {
                        seedUserDword(rl.first_user_data_dword, SgprKind::root_table_ptr);
                    }
                    else
                    {
                        seedSpilledDword(rl.first_user_data_dword, SgprKind::root_table_ptr, rl.first_user_data_dword);
                    }
                    break;
                case root_entry::descriptor:
                    if (static_cast<uint32_t>(rl.first_user_data_dword) + 1u < inline_user_dwords_)
                    {
                        seedUserDword(rl.first_user_data_dword, SgprKind::root_va_lo);
                        seedUserDword(rl.first_user_data_dword + 1u, SgprKind::root_va_hi);
                    }
                    else
                    {
                        seedSpilledDword(rl.first_user_data_dword, SgprKind::root_va_lo, rl.first_user_data_dword);
                        seedSpilledDword(static_cast<uint32_t>(rl.first_user_data_dword) + 1u, SgprKind::root_va_hi,
                                     rl.first_user_data_dword);
                    }
                    has_root_descriptors_ = true;
                    break;
                case root_entry::constants:
                    for (uint32_t k = 0; k < rl.user_sgprs; ++k)
                    {
                        const uint32_t ud = static_cast<uint32_t>(rl.first_user_data_dword) + k;
                        if (ud >= inline_user_dwords_)
                        {
                            break;
                        }
                        const uint32_t sgpr = user_sgpr_base_ + ud;
                        if (sgpr < kMaxSgprs)
                        {
                            root_constant_sgprs_.set(sgpr);
                        }
                    }
                    break;
                default:
                    break;
                }
            }
            for (const auto& ur : used_resources_)
            {
                if (ur.root_type == root_entry::table)
                {
                    if (ur.first_user_data_dword < inline_user_dwords_)
                    {
                        seedUserDword(ur.first_user_data_dword, SgprKind::root_table_ptr);
                    }
                    else
                    {
                        seedSpilledDword(ur.first_user_data_dword, SgprKind::root_table_ptr, ur.first_user_data_dword);
                    }
                }
            }
            // The rest of the user data (driver-internal tables, constants): classified for fallback reporting only.
            const uint32_t inline_dwords = std::min(user_dwords_, inline_user_dwords_);
            for (uint32_t d = 0; d < inline_dwords && user_sgpr_base_ + d < kMaxSgprs; ++d)
            {
                if (!root_constant_sgprs_.test(user_sgpr_base_ + d))
                {
                    seedUserDword(d, SgprKind::user_value);
                }
            }
        }

        void ResourceAnalysis::findWaterfallLoops()
        {
            for (size_t i = 0; i < insts_.size(); ++i)
            {
                if (insts_[i].id == gfx10::OpId::v_readfirstlane_b32 && isWaterfallHead(insts_, i, blocks_))
                {
                    plan_.waterfall_readfirstlanes.push_back(insts_[i].offset_bytes);
                    if (const auto latch = singleTripLatch(insts_, i, blocks_))
                    {
                        plan_.single_trip_branches.push_back(insts_[*latch].offset_bytes);
                    }
                }
            }
        }

        void ResourceAnalysis::transfer(const gfx10::Instruction& inst, ScalarState& state, bool record)
        {
            using gfx10::OpId;
            SgprState& st = state.sgpr;
            trackLaneSpills(inst, state);
            if (inst.enc == gfx10::Encoding::smem)
            {
                transferSmem(inst, st, record);
                return;
            }
            if (inst.enc == gfx10::Encoding::mubuf || inst.enc == gfx10::Encoding::mtbuf)
            {
                transferMubuf(inst, st, record);
                return;
            }

            if (inst.id == OpId::image_bvh_intersect_ray || inst.id == OpId::image_bvh64_intersect_ray)
            {
                // The T# is read from its SGPRs at run time and the nodes are fetched by address.
                if (record)
                {
                    InstResourceInfo info{};
                    info.raw_address = true;
                    plan_.inst_map[inst.offset_bytes] = info;
                }
                return;
            }

            if (inst.enc == gfx10::Encoding::mimg)
            {
                transferMimg(inst, st, record);
                return;
            }
            if (inst.enc == gfx10::Encoding::global)
            {
                transferGlobal(inst, st, record);
                return;
            }

            if (inst.id == OpId::v_readfirstlane_b32 && plan_.isWaterfallReadfirstlane(inst.offset_bytes) &&
                isSgprOperand(inst.dst))
            {
                SgprValue v{};
                v.kind = SgprKind::dyn_index;
                v.shift = 0u;
                v.non_uniform = true;
                writeSgpr(st, inst.dst.reg, v);
                return;
            }

            if ((inst.id == OpId::v_readlane_b32 || inst.id == OpId::v_readfirstlane_b32) && isSgprOperand(inst.dst))
            {
                // A reloaded SGPR spill keeps the provenance its lane holds (each V# its own fetch).
                const SgprValue* v = laneValue(inst, state);
                writeSgpr(st, inst.dst.reg, v != nullptr ? *v : SgprValue{});
                return;
            }

            // Track scalar register transfers and inline V# construction.
            if (inst.dst.type == gfx10::Operand::Kind::sgpr && inst.dst.reg < kMaxSgprs)
            {
                transferScalarWrite(inst, st);
            }
        }

        void ResourceAnalysis::transferSmem(const gfx10::Instruction& inst, SgprState& st, bool record)
        {
            if (!inst.is_load)
            {
                return;
            }
            const SmemLoad load{inst.info().has(gfx10::op_flag::smem_buffer), inst.sbase, inst.sdata,
                                std::max<uint8_t>(1u, inst.data_dwords)};
            if (transferDescriptorFetch(inst, st, record, load))
            {
                return;
            }

            // Scalar data load (s_load_* from data pointer OR s_buffer_load_* from V#).
            if (transferSpillTableLoad(inst, st, record, load))
            {
                return;
            }
            transferScalarLoad(inst, st, record, load);
        }

        bool ResourceAnalysis::transferDescriptorFetch(const gfx10::Instruction& inst, SgprState& st, bool record,
                                                       const SmemLoad& load)
        {
            const auto [is_buf_load, base, sdata, dw] = load;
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
                    const auto* mid_ur = matchUsedResource(used_resources_, table_dword, byte_off + 16u);
                    const uint8_t slot_dw = (mid_ur != nullptr && mid_ur->descriptor_dwords == 4u) ? 4u : 8u;
                    uint32_t first_b_idx = 0u;
                    for (uint8_t slot_off_dw = 0u; slot_off_dw < 16u; slot_off_dw = static_cast<uint8_t>(slot_off_dw + slot_dw))
                    {
                        const uint32_t slot_byte_off = byte_off + static_cast<uint32_t>(slot_off_dw) * 4u;
                        const auto* slot_ur = matchUsedResource(used_resources_, table_dword, slot_byte_off);
                        const uint8_t desc_dw =
                            (slot_ur != nullptr && slot_ur->descriptor_dwords == 4u) ? 4u : slot_dw;
                        const uint32_t b_idx = tableBinding(table_dword, slot_byte_off, desc_dw, 0u);
                        if (slot_off_dw == 0u)
                        {
                            first_b_idx = b_idx;
                        }
                        const ResourceKind rk = bindingRef(b_idx).kind;
                        const uint32_t stride = bindingRef(b_idx).stride_bytes;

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
                        info.kind = bindingRef(first_b_idx).kind;
                        info.stride_bytes = bindingRef(first_b_idx).stride_bytes;
                        info.is_descriptor_fetch = true;
                        info.resolved = true;
                        plan_.inst_map[inst.offset_bytes] = info;
                    }
                    return true;
                }
                if (dw == 4u || dw == 8u)
                {
                    if (dynamic && st[base].user_dword >= inline_user_dwords_)
                    {
                        // A bindless array table pointer from the spill table has no inline push-constant
                        // dword; let the raw-address path below load the descriptor from guest memory.
                        return false;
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
                        tableBinding(st[base].user_dword, byte_off, dw, array_stride);
                    const ResourceKind rk = bindingRef(b_idx).kind;
                    const uint32_t stride = bindingRef(b_idx).stride_bytes;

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
                        plan_.inst_map[inst.offset_bytes] = info;
                    }
                    return true;
                }
            }
            return false;
        }

        bool ResourceAnalysis::transferSpillTableLoad(const gfx10::Instruction& inst, SgprState& st, bool record,
                                                      const SmemLoad& load)
        {
            const auto [is_buf_load, base, sdata, dw] = load;
            if (!is_buf_load && base < kMaxSgprs && st[base].kind == SgprKind::spill_ptr_lo &&
                !spilled_user_data_.empty())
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
                    loaded.kind = weak_run_ ? SgprKind::loaded_value : SgprKind::unknown;
                    if (!dynamic && (byte_off & 3u) == 0u)
                    {
                        const uint32_t ud = inline_user_dwords_ + (byte_off / 4u) + k;
                        if (const auto it = spilled_user_data_.find(ud);
                            it != spilled_user_data_.end() && (!isWeak(it->second.kind) || weak_run_))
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
                    plan_.inst_map[inst.offset_bytes] = info;
                }
                return true;
            }
            return false;
        }

        void ResourceAnalysis::transferScalarLoad(const gfx10::Instruction& inst, SgprState& st, bool record,
                                                  const SmemLoad& load)
        {
            const auto [is_buf_load, base, sdata, dw] = load;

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
                    resolved_binding = rootBinding(bv);
                    resolved_kind = bindingRef(resolved_binding).kind;
                    resolved_stride = bindingRef(resolved_binding).stride_bytes;
                    found = true;
                }
            }

            // A base the dataflow cannot trace to a binding (computed, loaded, user data without a root entry, a
            // table address plus a dynamic offset) is a guest address or V# held at run time, so the load goes
            // through the address table. SGPRs of an elided descriptor fetch keep a fallback.
            const bool via_table = !found && !plan_.oracle_abi && base + (is_buf_load ? 3u : 1u) < kMaxSgprs &&
                                   !holdsDescriptorValue(st[base]);
            if (!found && !via_table)
            {
                if (plan_.oracle_abi)
                {
                    resolved_binding = (base == 2u) ? 1u : 0u;
                    resolved_kind = (resolved_binding == 1u) ? ResourceKind::ssbo_rw : ResourceKind::ssbo_ro;
                }
                else
                {
                    resolved_binding = fallbackBinding(st, base, ResourceKind::ssbo_ro, 4u);
                    resolved_kind = ResourceKind::ssbo_ro;
                }
            }

            for (uint8_t k = 0; k < dw; ++k)
            {
                SgprValue loaded{};
                loaded.kind = weak_run_ ? SgprKind::loaded_value : SgprKind::unknown;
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
                plan_.inst_map[inst.offset_bytes] = info;
            }
        }

        void ResourceAnalysis::transferMubuf(const gfx10::Instruction& inst, SgprState& st, bool record)
        {
            const gfx10::OpcodeInfo& op_info = inst.info();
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
                    binding_idx = rootBinding(sv);
                    rk = bindingRef(binding_idx).kind;
                    stride = bindingRef(binding_idx).stride_bytes;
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
            const bool mubuf_via_table = !found && !plan_.oracle_abi && inst.enc == gfx10::Encoding::mubuf &&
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
                    plan_.inst_map[inst.offset_bytes] = info;
                }
                return;
            }

            if (!found)
            {
                if (plan_.oracle_abi)
                {
                    binding_idx = (inst.is_store || inst.is_atomic) ? 1u : 0u;
                    rk = (binding_idx == 1u) ? ResourceKind::ssbo_rw : ResourceKind::ssbo_ro;
                }
                else
                {
                    binding_idx = fallbackBinding(st, sr, rk, 4u);
                }
            }

            std::optional<uint32_t> word3{};
            if (mubuf_typed && sr + 3u < kMaxSgprs && st[sr + 3u].kind == SgprKind::const_u32)
            {
                word3 = st[sr + 3u].const_val;
            }
            if (mubuf_typed && !word3.has_value() && !bindingRef(binding_idx).is_oracle_builtin)
            {
                // The same V# may also be accessed raw; Vulkan needs a separate texel-buffer view binding
                // aliasing the same descriptor slot.
                if (const auto it = texel_twins_.find(binding_idx); it != texel_twins_.end())
                {
                    binding_idx = it->second;
                }
                else
                {
                    ResourceBinding twin = bindingRef(binding_idx);
                    twin.kind = ResourceKind::uniform_texel_buffer;
                    twin.debug_name = "tbuf_b" + std::to_string(next_binding_);
                    const uint32_t original = binding_idx;
                    binding_idx = addBinding(std::move(twin));
                    texel_twins_.emplace(original, binding_idx);
                }
                if (inst.is_store)
                {
                    usage_[binding_idx].texel_store = true;
                }
            }
            else if (inst.is_store || inst.is_atomic)
            {
                ensureBindingWritable(binding_idx);
            }
            rk = bindingRef(binding_idx).kind;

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
                plan_.inst_map[inst.offset_bytes] = info;
            }
        }

        void ResourceAnalysis::transferMimg(const gfx10::Instruction& inst, SgprState& st, bool record)
        {
            using gfx10::OpId;
            const gfx10::OpcodeInfo& op_info = inst.info();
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
                    fallbackBinding(st, sr, ResourceKind::sampled_image, inst.mimg_r128 ? 4u : 8u);
            }
            auto& b = bindingRef(binding_idx);
            if (!isImageKind(b.kind))
            {
                b.kind = ResourceKind::sampled_image;
            }
            b.dim = static_cast<ImageDim>(inst.mimg_dim & 7u);
            if ((ir::mimgFlagsOf(inst.id) & ir::mimg_flag::compare) != 0u)
            {
                b.depth_compare = true;
            }
            auto& u = usage_[binding_idx];
            const bool sampled_op = op_info.has(gfx10::op_flag::image_sampler);
            const bool atomic64 = inst.is_atomic && gfx10::imageAtomicBits(inst.info(), inst.mimg_dmask) == 64u;
            if (inst.is_store) u.img_store = true;
            else if (atomic64) u.img_atomic64 = true;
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
                bindSampler(inst, st, info);
            }

            if (record)
            {
                plan_.inst_map[inst.offset_bytes] = info;
                if (sampled_op || inst.id == OpId::image_load_mip)
                {
                    sampled_view_insts_.insert(inst.offset_bytes);
                }
                if (atomic64)
                {
                    atomic64_insts_.insert(inst.offset_bytes);
                }
            }
        }

        void ResourceAnalysis::bindSampler(const gfx10::Instruction& inst, const SgprState& st, InstResourceInfo& info)
        {
            const uint8_t ss = inst.mimg_ssamp;
            uint32_t smp = 0u;
            if (ss < kMaxSgprs && st[ss].kind == SgprKind::buffer_desc)
            {
                smp = st[ss].binding;
                info.sampler_indexed = st[ss].indexed;
                info.index_non_uniform = info.index_non_uniform || st[ss].non_uniform;
            }
            else if (const auto words = constWords(st, ss, 4u))
            {
                if (const auto it = inline_sampler_bindings_.find(*words); it != inline_sampler_bindings_.end())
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
                    rb.debug_name = "static_smp_b" + std::to_string(next_binding_);
                    smp = addBinding(std::move(rb));
                    inline_sampler_bindings_.emplace(*words, smp);
                }
            }
            else
            {
                smp = fallbackBinding(st, ss, ResourceKind::sampler, 4u);
            }
            auto& sb = bindingRef(smp);
            if (!sb.is_oracle_builtin)
            {
                sb.kind = ResourceKind::sampler;
                sb.debug_name = (sb.has_inline_desc ? "static_smp_b" : "smp_b") + std::to_string(sb.binding);
            }
            usage_[smp].as_sampler = true;
            info.has_sampler = true;
            info.sampler_binding = smp;
        }

        void ResourceAnalysis::transferGlobal(const gfx10::Instruction& inst, SgprState& st, bool record)
        {
            const bool writes = inst.is_store || inst.is_atomic;
            uint32_t binding_idx = writes ? 1u : 0u;
            ResourceKind rk = writes ? ResourceKind::ssbo_rw : ResourceKind::ssbo_ro;
            bool resolved = plan_.oracle_abi;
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
                    binding_idx = rootBinding(sv);
                    if (writes)
                    {
                        ensureBindingWritable(binding_idx);
                    }
                    rk = bindingRef(binding_idx).kind;
                    resolved = true;
                }
                else if (plan_.oracle_abi && inst.saddr == 2u)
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
                plan_.inst_map[inst.offset_bytes] = info;
            }
        }

        void ResourceAnalysis::transferScalarWrite(const gfx10::Instruction& inst, SgprState& st)
        {
            using gfx10::OpId;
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
                transferScalarMov64(inst, st, d);
            }
            else if ((inst.id == OpId::s_lshl_b32 || inst.id == OpId::s_mul_i32) && inst.src_count >= 2)
            {
                transferScalarScale(inst, st, d);
            }
            else if ((inst.id == OpId::s_and_b32 || inst.id == OpId::s_or_b32) && inst.src_count >= 2)
            {
                transferScalarMask(inst, st, d);
            }
            else if (inst.id == OpId::s_add_u32 && inst.src_count >= 2)
            {
                transferScalarAdd(inst, st, d);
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

        void ResourceAnalysis::transferScalarMov64(const gfx10::Instruction& inst, SgprState& st, uint32_t d)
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

        void ResourceAnalysis::transferScalarScale(const gfx10::Instruction& inst, SgprState& st, uint32_t d)
        {
            using gfx10::OpId;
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

        void ResourceAnalysis::transferScalarMask(const gfx10::Instruction& inst, SgprState& st, uint32_t d)
        {
            using gfx10::OpId;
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

        void ResourceAnalysis::transferScalarAdd(const gfx10::Instruction& inst, SgprState& st, uint32_t d)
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

        void ResourceAnalysis::runDataflow(const SgprState& entry_sgprs)
        {
            const ScalarState entry{entry_sgprs, {}};
            std::vector<ScalarState> in_states(blocks_.size());
            std::vector<bool> initialized(blocks_.size(), false);
            std::vector<uint32_t> worklist;
            in_states[0] = entry;
            initialized[0] = true;
            worklist.push_back(0u);

            // Merges only move states up (unknown, a value, conflict), so this ends; the bound is a backstop. At
            // most one corpus program takes more than 8 visits per block.
            size_t iter = 0;
            const size_t max_iters = std::max<size_t>(blocks_.size() * 64u, 32u);
            while (!worklist.empty() && iter < max_iters)
            {
                ++iter;
                const uint32_t bi = worklist.back();
                worklist.pop_back();

                ScalarState cur = in_states[bi];
                for (size_t i = blocks_[bi].start_idx; i < blocks_[bi].end_idx; ++i)
                {
                    transfer(insts_[i], cur, false);
                }
                for (uint32_t succ : blocks_[bi].succs)
                {
                    if (mergeState(in_states[succ], cur, initialized[succ]))
                    {
                        initialized[succ] = true;
                        worklist.push_back(succ);
                    }
                }
            }

            plan_.inst_map.clear();
            for (size_t bi = 0; bi < blocks_.size(); ++bi)
            {
                ScalarState cur = initialized[bi] ? in_states[bi] : entry;
                for (size_t i = blocks_[bi].start_idx; i < blocks_[bi].end_idx; ++i)
                {
                    transfer(insts_[i], cur, true);
                }
            }
        }

        void ResourceAnalysis::traceDescriptors()
        {
            // The first run tracks only resolving provenances. The weak ones (root VAs, loaded values, other user data)
            // change the order in which the fixpoint visits blocks and therefore binding numbers, so they get a second
            // run: its plan replaces the first only when the program has root descriptors; otherwise it only classifies
            // the fallback bindings.
            runDataflow(entry_state_);
            const bool any_fallback = std::any_of(plan_.bindings.begin(), plan_.bindings.end(),
                                                  [](const ResourceBinding& b) { return b.is_fallback; });
            if (has_root_descriptors_)
            {
                rerunWithRootDescriptors();
            }
            else if (any_fallback)
            {
                rerunClassifyingFallbacks();
            }
        }

        void ResourceAnalysis::rerunWithRootDescriptors()
        {
            std::set<uint32_t> first_refs;
            for (const auto& [off, info] : plan_.inst_map)
            {
                if (!info.resolved) continue;
                first_refs.insert(info.binding);
                if (info.has_sampler) first_refs.insert(info.sampler_binding);
            }
            const uint32_t first_count = static_cast<uint32_t>(plan_.bindings.size());
            weak_run_ = true;
            runDataflow(entry_weak_);
            // Drop what the first run bound in place of the root descriptors, and anything only intermediate
            // states of the second run reached.
            std::set<uint32_t> refs;
            for (const auto& [off, info] : plan_.inst_map)
            {
                if (!info.resolved) continue;
                refs.insert(info.binding);
                if (info.has_sampler) refs.insert(info.sampler_binding);
            }
            std::vector<uint32_t> remap(plan_.bindings.size(), UINT32_MAX);
            std::vector<ResourceBinding> kept;
            std::map<uint32_t, BindingUsage> kept_usage;
            for (uint32_t b = 0; b < plan_.bindings.size(); ++b)
            {
                const bool stale = !refs.count(b) && (first_refs.count(b) || b >= first_count) &&
                                   !plan_.bindings[b].is_oracle_builtin;
                if (stale)
                {
                    continue;
                }
                remap[b] = static_cast<uint32_t>(kept.size());
                kept.push_back(std::move(plan_.bindings[b]));
                kept.back().binding = remap[b];
                if (const auto it = usage_.find(b); it != usage_.end())
                {
                    kept_usage.emplace(remap[b], it->second);
                }
            }
            plan_.bindings = std::move(kept);
            usage_ = std::move(kept_usage);
            next_binding_ = static_cast<uint32_t>(plan_.bindings.size());
            for (auto& [off, info] : plan_.inst_map)
            {
                if (!info.resolved) continue;
                info.binding = remap[info.binding];
                if (info.has_sampler) info.sampler_binding = remap[info.sampler_binding];
            }
        }

        void ResourceAnalysis::rerunClassifyingFallbacks()
        {
            const auto bindings = plan_.bindings;
            const auto inst_map = plan_.inst_map;
            const auto first_usage = usage_;
            weak_run_ = true;
            runDataflow(entry_weak_);
            for (size_t b = 0; b < bindings.size(); ++b)
            {
                const FallbackSource source = plan_.bindings[b].fallback;
                plan_.bindings[b] = bindings[b];
                plan_.bindings[b].fallback = source;
            }
            plan_.bindings.resize(bindings.size());
            next_binding_ = static_cast<uint32_t>(plan_.bindings.size());
            plan_.inst_map = inst_map;
            usage_ = first_usage;
        }

        void ResourceAnalysis::findRootConstantReads()
        {
            SgprSet read{};
            // States only grow, so reads seen on the way to the fixpoint are also read at it.
            forwardDataflow(
                insts_, blocks_, root_constant_sgprs_,
                [&](const gfx10::Instruction& inst, SgprSet& cur) {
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
                },
                [](SgprSet& dst, const SgprSet& src) {
                    const SgprSet merged = dst | src;
                    const bool changed = merged != dst;
                    dst = merged;
                    return changed;
                });
            for (size_t r = user_sgpr_base_; r < kMaxSgprs; ++r)
            {
                if (read.test(r))
                {
                    plan_.user_data.push_back({static_cast<uint8_t>(r), static_cast<uint8_t>(r - user_sgpr_base_)});
                }
            }
        }

        void ResourceAnalysis::resolveDescriptorClasses()
        {
            for (auto& [idx, u] : usage_)
            {
                auto& b = bindingRef(idx);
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
        }

        void ResourceAnalysis::addSampledTwins()
        {
            std::map<uint32_t, uint32_t> sampled_twins;
            for (const size_t off : sampled_view_insts_)
            {
                auto& info = plan_.inst_map[off];
                if (!info.resolved || bindingRef(info.binding).kind != ResourceKind::storage_image)
                {
                    continue;
                }
                const auto& u = usage_[info.binding];
                if (!u.img_store && !u.img_atomic)
                {
                    bindingRef(info.binding).kind = ResourceKind::sampled_image;
                    continue;
                }
                if (const auto it = sampled_twins.find(info.binding); it != sampled_twins.end())
                {
                    info.binding = it->second;
                    continue;
                }
                ResourceBinding twin = bindingRef(info.binding);
                twin.kind = ResourceKind::sampled_image;
                twin.atomic_image = false;
                twin.debug_name = "tex_b" + std::to_string(next_binding_);
                const uint32_t original = info.binding;
                info.binding = addBinding(std::move(twin));
                sampled_twins.emplace(original, info.binding);
            }
        }

        void ResourceAnalysis::addAtomic64Twins()
        {
            if (atomic64_insts_.empty())
            {
                return;
            }
            std::set<uint32_t> other_uses;
            for (const auto& [off, info] : plan_.inst_map)
            {
                if (info.resolved && !info.is_descriptor_fetch && !atomic64_insts_.contains(off))
                {
                    other_uses.insert(info.binding);
                }
            }
            std::map<uint32_t, uint32_t> twins;
            for (const size_t off : atomic64_insts_)
            {
                auto& info = plan_.inst_map[off];
                if (!info.resolved)
                {
                    continue;
                }
                if (const auto it = twins.find(info.binding); it != twins.end())
                {
                    info.binding = it->second;
                    continue;
                }
                auto& b = bindingRef(info.binding);
                if (b.is_oracle_builtin || !isImageKind(b.kind))
                {
                    continue;
                }
                if (!other_uses.contains(info.binding))
                {
                    b.kind = ResourceKind::storage_image;
                    b.atomic_image = true;
                    b.atomic64 = true;
                    b.stype = SampledType::u32;
                    continue;
                }
                ResourceBinding twin = b;
                twin.kind = ResourceKind::storage_image;
                twin.atomic_image = true;
                twin.atomic64 = true;
                twin.stype = SampledType::u32;
                twin.depth_compare = false;
                twin.debug_name = "img64_b" + std::to_string(next_binding_);
                const uint32_t original = info.binding;
                info.binding = addBinding(std::move(twin));
                twins.emplace(original, info.binding);
            }
        }

        void ResourceAnalysis::markAddressUses()
        {
            for (const size_t off : descriptorWordsUsedAsAddresses(insts_, blocks_, plan_))
            {
                plan_.inst_map[off].loads_descriptor_words = true;
            }
            for (const size_t off : descriptorWordsUsedAsData(insts_, blocks_, plan_))
            {
                plan_.inst_map[off].loads_descriptor_words = true;
            }
            for (const size_t off : codeTableLoads(insts_, blocks_))
            {
                if (const auto it = plan_.inst_map.find(off); it != plan_.inst_map.end() && it->second.raw_address)
                {
                    it->second.raw_address = false;
                    it->second.code_address = true;
                }
            }
            if (!plan_.oracle_abi)
            {
                const uint32_t raw_user_mask = userDataUsedByRawAddresses(
                    insts_, blocks_, plan_, user_sgpr_base_, std::min(user_dwords_, inline_user_dwords_));
                if (raw_user_mask != 0u)
                {
                    for (uint32_t d = 0; d < inline_user_dwords_ && user_sgpr_base_ + d < kMaxSgprs; ++d)
                    {
                        if (((raw_user_mask >> d) & 1u) == 0u)
                        {
                            continue;
                        }
                        const uint8_t sgpr = static_cast<uint8_t>(user_sgpr_base_ + d);
                        const bool exists = std::any_of(plan_.user_data.begin(), plan_.user_data.end(),
                                                        [sgpr](const UserDataRead& u) { return u.sgpr == sgpr; });
                        if (!exists)
                        {
                            plan_.user_data.push_back({sgpr, static_cast<uint8_t>(d)});
                        }
                    }
                    std::sort(plan_.user_data.begin(), plan_.user_data.end(),
                              [](const UserDataRead& a, const UserDataRead& b) { return a.sgpr < b.sgpr; });
                }
            }
        }

        void ResourceAnalysis::assignRuntimeStrides()
        {
            // An idxen access scales the index by the V# stride. For a V# read from a table or heap the stride is the
            // view's (a typed SRV over float4 is a 16-byte stride compiled to buffer_load_dwordx4), so unless the FSSM
            // metadata gives a structure stride it is only known at run time: such bindings get a typed buffer table
            // slot, whose V# word 1 the emitter takes the stride from.
            bool runtime_stride = false;
            for (const auto& inst : insts_)
            {
                if ((inst.enc != gfx10::Encoding::mubuf && inst.enc != gfx10::Encoding::mtbuf) || !inst.mubuf_idxen)
                {
                    continue;
                }
                const auto it = plan_.inst_map.find(inst.offset_bytes);
                if (it == plan_.inst_map.end() || !it->second.resolved || it->second.is_descriptor_fetch ||
                    it->second.stride_bytes != 0u)
                {
                    continue;
                }
                ResourceBinding& b = bindingRef(it->second.binding);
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
                for (auto& b : plan_.bindings)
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
                    addBinding(std::move(table));
                }
            }
        }

        // Read through the address table, a table descriptor's words cost every invocation a lookup and loads from
        // the descriptor heap, which is imported host memory (a full-screen PS such as PS_SSSResolve pays that per
        // pixel). The runtime reads the same words when it binds the descriptor, so it passes them in the typed
        // buffer table: device memory, and the same snapshot as the binding.
        void ResourceAnalysis::assignDescriptorWordSlots()
        {
            if (plan_.oracle_abi)
            {
                return;
            }
            uint32_t slots = plan_.typedTableEntries();
            bool any = false;
            for (const auto& inst : insts_)
            {
                if (inst.enc != gfx10::Encoding::smem || !inst.is_load)
                {
                    continue;
                }
                const auto it = plan_.inst_map.find(inst.offset_bytes);
                if (it == plan_.inst_map.end() || !it->second.is_descriptor_fetch ||
                    !it->second.loads_descriptor_words || it->second.indexed)
                {
                    continue;
                }
                ResourceBinding& b = bindingRef(it->second.binding);
                if (b.is_array || b.is_fallback || b.is_root_descriptor || b.is_oracle_builtin ||
                    std::max<uint8_t>(1u, inst.data_dwords) != b.descriptor_dwords)
                {
                    continue;
                }
                if (b.words_table_slot == UINT32_MAX)
                {
                    b.words_table_slot = slots;
                    slots += descriptorWordEntries(b);
                }
                table_word_fetches_.insert(inst.offset_bytes);
                any = true;
            }
            if (any && plan_.typedBufferTable() == nullptr)
            {
                ResourceBinding table{};
                table.kind = ResourceKind::ssbo_ro;
                table.is_typed_buffer_table = true;
                table.debug_name = "typed_buffer_table";
                addBinding(std::move(table));
            }
        }

        void ResourceAnalysis::addSupportBindings()
        {
            if (plan_.hasBindlessResources())
            {
                ResourceBinding indir{};
                indir.kind = ResourceKind::ssbo_ro;
                indir.is_bindless_resource_indir = true;
                indir.debug_name = "bindless_res_indir";
                addBinding(std::move(indir));
            }
            if (plan_.hasBindlessSamplers())
            {
                ResourceBinding indir{};
                indir.kind = ResourceKind::ssbo_ro;
                indir.is_bindless_sampler_indir = true;
                indir.debug_name = "bindless_smp_indir";
                addBinding(std::move(indir));
            }
            if (std::any_of(plan_.inst_map.begin(), plan_.inst_map.end(), [&](const auto& e) {
                    return e.second.raw_address ||
                           (e.second.loads_descriptor_words && !table_word_fetches_.contains(e.first));
                }))
            {
                ResourceBinding table{};
                table.kind = ResourceKind::ssbo_ro;
                table.is_address_table = true;
                table.debug_name = "address_table";
                addBinding(std::move(table));
            }
        }
    } // namespace

    ResourcePlan analyzeResources(std::span<const gfx10::Instruction> insts,
                                    std::span<const RootLayoutEntry> root_layout,
                                    std::span<const UsedResourceEntry> used_resources,
                                    uint32_t compute_pgm_rsrc2, uint8_t user_sgpr_base)
    {
        return ResourceAnalysis(insts, root_layout, used_resources, compute_pgm_rsrc2, user_sgpr_base).run();
    }
} // namespace ame::shader
