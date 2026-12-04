#include "shader/lane_analysis.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <optional>
#include <unordered_map>
#include <vector>

namespace ame::shader
{
    // SGPRs only differ between the banks where a waterfall made them per lane (and SCC where it was computed
    // from those). Scalar ALU and SMEM instructions that touch neither those nor lane masks are emitted for bank
    // 0 only and their results copied to bank 1.
    bool isScalarOp(ir::OpKind o) noexcept
    {
        return (o >= ir::OpKind::s_mov && o <= ir::OpKind::s_bfm_b64) || o == ir::OpKind::s_getpc_b64 ||
               o == ir::OpKind::s_load || o == ir::OpKind::s_buffer_load;
    }

    bool keepsScc(ir::OpKind o) noexcept
    {
        using Op = ir::OpKind;
        switch (o)
        {
        case Op::s_mov: case Op::s_mov_b64: case Op::s_cmov: case Op::s_cselect: case Op::s_brev:
        case Op::s_mul_i32: case Op::s_mul_hi_u32: case Op::s_mul_hi_i32: case Op::s_bfm_b32: case Op::s_bfm_b64:
        case Op::s_sext_i32_i8: case Op::s_sext_i32_i16: case Op::s_ff1_i32_b32: case Op::s_flbit_i32_b32:
        case Op::s_ff1_i32_b64: case Op::s_bitset0_b32: case Op::s_bitset1_b32: case Op::s_getpc_b64:
        case Op::s_load: case Op::s_buffer_load:
            return true;
        default:
            return false;
        }
    }

    ScalarEffects scalarEffects(const ir::Instruction& ins, bool wave32)
    {
        using K = ir::ValueRef::Kind;
        using Op = ir::OpKind;
        ScalarEffects e{};
        auto regs = [](ScalarRegs& set, uint32_t first, uint32_t count) {
            for (uint32_t i = 0; i < count && first + i < kScalarM0; ++i) set.set(first + i);
        };
        // A mask is two registers in wave64 (VCC and the SGPR pair of a 64-bit operand).
        const uint32_t mask_regs = wave32 ? 1u : 2u;
        auto ref = [&](ScalarRegs& set, const ir::ValueRef& r, uint32_t min_regs) {
            switch (r.type)
            {
            case K::sgpr: regs(set, r.reg, std::max<uint32_t>({1u, r.dwords, min_regs})); break;
            case K::vcc_lo: regs(set, kScalarVcc, std::max<uint32_t>({1u, r.dwords, min_regs})); break;
            case K::vcc_hi: set.set(kScalarVcc + 1u); break;
            case K::vccz: regs(set, kScalarVcc, mask_regs); break;
            case K::m0: set.set(kScalarM0); break;
            case K::scc: set.set(kScalarScc); break;
            default: break;
            }
        };
        if (ins.op == Op::s_swappc_b64 || ins.op == Op::s_setpc_b64 || ins.op == Op::s_sendmsg)
        {
            e.use.set();
            return e;
        }

        const bool saveexec = (ins.op >= Op::s_and_saveexec && ins.op <= Op::s_orn1_saveexec) ||
                              ins.op == Op::s_andn2_wrexec || ins.op == Op::s_andn1_wrexec;
        bool copies = false; // the result is its sources combined bit by bit, or one of them
        switch (ins.op)
        {
        case Op::s_mov: case Op::s_mov_b64: case Op::s_cmov: case Op::s_cselect: case Op::s_not: case Op::s_and:
        case Op::s_or: case Op::s_xor: case Op::s_andn2: case Op::s_orn2: case Op::s_nand: case Op::s_nor:
        case Op::s_xnor:
            copies = true;
            break;
        default:
            break;
        }
        // 64-bit scalar operands the decoder gives one dword.
        const bool wide = ins.op == Op::s_mov_b64 || ins.op == Op::s_bcnt1_i32_b64 || ins.op == Op::s_ff1_i32_b64 ||
                          ins.op == Op::s_lshl_b64 || ins.op == Op::s_lshr_b64;
        const bool mask_ops = copies || saveexec || ins.op == Op::s_wqm;
        const bool cmp = ins.op == Op::v_cmp || ins.op == Op::v_cmp_class;

        // Writes.
        if (ins.dst.type != K::exec_lo && ins.dst.type != K::exec_hi)
        {
            const uint32_t n = (ins.op == Op::s_mov_b64 || ins.op == Op::s_getpc_b64 || ins.op == Op::s_bfm_b64)
                                   ? 2u
                                   : ((mask_ops || cmp) ? mask_regs : 1u);
            ref(e.def, ins.dst, n);
        }
        if (ins.sdst.type != K::exec_lo && ins.sdst.type != K::exec_hi) ref(e.def, ins.sdst, mask_regs);
        if (ins.op == Op::s_load || ins.op == Op::s_buffer_load)
        {
            regs(e.def, ins.sdata, std::max<uint32_t>(1u, ins.data_dwords));
        }
        if (isScalarOp(ins.op) && !keepsScc(ins.op)) e.def.set(kScalarScc);

        // Reads.
        const bool select = ins.op == Op::v_cndmask || ins.op == Op::v_add_co_ci_u32 ||
                            ins.op == Op::v_sub_co_ci_u32 || ins.op == Op::v_subrev_co_ci_u32;
        for (uint8_t k = 0; k < ins.src_count; ++k)
        {
            const ir::ValueRef& s = ins.src[k];
            if (select && k == 2u) continue; // each lane's own bit
            // Lane mask logic: SCC is "any lane" of the result, each lane's bit of which is its own.
            if (saveexec || ins.op == Op::s_wqm) continue;
            ref(copies ? e.pass : e.use, s, (wide || copies) ? mask_regs : 1u);
        }
        switch (ins.op)
        {
        case Op::s_cmov:
            ref(e.use, ins.dst, 1u);
            e.use.set(kScalarScc);
            break;
        case Op::s_cselect: case Op::s_addc_u32: case Op::s_subb_u32: case Op::cbranch_scc0: case Op::cbranch_scc1:
            e.use.set(kScalarScc);
            break;
        case Op::cbranch_vccz: case Op::cbranch_vccnz:
            regs(e.use, kScalarVcc, mask_regs);
            break;
        case Op::s_bitset0_b32: case Op::s_bitset1_b32:
            ref(e.use, ins.dst, 1u);
            break;
        case Op::s_load:
            regs(e.use, ins.sbase, 2u);
            if (ins.saddr < kScalarVcc) regs(e.use, ins.saddr, 1u);
            break;
        case Op::s_buffer_load:
            regs(e.use, ins.sbase, 4u);
            if (ins.saddr < kScalarVcc) regs(e.use, ins.saddr, 1u);
            break;
        default:
            if (ins.op >= Op::global_load && ins.op <= Op::global_atomic)
            {
                if (ins.saddr < kScalarVcc) regs(e.use, ins.saddr, 2u);
            }
            else if (ins.op >= Op::buffer_load && ins.op <= Op::buffer_store_format)
            {
                regs(e.use, ins.srsrc, 4u);
                if (ins.saddr < kScalarVcc) regs(e.use, ins.saddr, 1u);
            }
            else if (ins.op >= Op::image_load && ins.op <= Op::image_bvh_intersect_ray)
            {
                regs(e.use, ins.srsrc, 8u);
                if (ins.op == Op::image_sample || ins.op == Op::image_gather4 || ins.op == Op::image_get_lod)
                {
                    regs(e.use, ins.mimg_ssamp, 4u);
                }
            }
            break;
        }
        return e;
    }

    bool writesExec(const ir::Instruction& ins) noexcept
    {
        using Op = ir::OpKind;
        return ins.dst.isExec() || ins.sdst.isExec() || (ins.op >= Op::s_and_saveexec && ins.op <= Op::s_orn1_saveexec) ||
               ins.op == Op::s_andn2_wrexec || ins.op == Op::s_andn1_wrexec || ins.op == Op::s_wqm ||
               ((ins.op == Op::v_cmp || ins.op == Op::v_cmp_class) && ins.updates_exec);
    }

    // Steps of a wave reduction as the compiler lowers WaveActiveSum / BitOr / Min / ...: a register combined
    // with a lane permutation of itself (`v_or_b32 v1, v1, v1 dpp`), and `v_permlanex16_b32 v2, v1` feeding
    // the same combine in the next instruction. The lanes they pull in hold the reduction's identity when
    // they are not running, so for a lane alone in its wave each step leaves the register as it is.
    InstructionSet findLoopInstructions(const ir::Program& prog)
    {
        // Tarjan's strongly connected components over the block graph, iteratively.
        const size_t n = prog.blocks.size();
        std::unordered_map<uint32_t, size_t> index_of;
        for (size_t b = 0; b < n; ++b) index_of.emplace(prog.blocks[b].id, b);
        auto succs = [&](size_t b) {
            std::array<size_t, 2> out{SIZE_MAX, SIZE_MAX};
            size_t k = 0;
            for (const auto& succ : {prog.blocks[b].fallthrough_block, prog.blocks[b].branch_target_block})
            {
                if (!succ) continue;
                if (const auto it = index_of.find(*succ); it != index_of.end()) out[k++] = it->second;
            }
            return out;
        };
        constexpr uint32_t kUnvisited = UINT32_MAX;
        std::vector<uint32_t> order(n, kUnvisited);
        std::vector<uint32_t> low(n, 0u);
        std::vector<bool> on_stack(n, false);
        std::vector<bool> cyclic(n, false);
        std::vector<size_t> stack;
        struct Frame
        {
            size_t block;
            uint32_t next;
        };
        std::vector<Frame> frames;
        uint32_t counter = 0;
        for (size_t root = 0; root < n; ++root)
        {
            if (order[root] != kUnvisited) continue;
            frames.push_back({root, 0u});
            order[root] = low[root] = counter++;
            stack.push_back(root);
            on_stack[root] = true;
            while (!frames.empty())
            {
                Frame& f = frames.back();
                const auto s = succs(f.block);
                if (f.next < 2u && s[f.next] != SIZE_MAX)
                {
                    const size_t to = s[f.next++];
                    if (to == f.block) cyclic[to] = true;
                    if (order[to] == kUnvisited)
                    {
                        order[to] = low[to] = counter++;
                        stack.push_back(to);
                        on_stack[to] = true;
                        frames.push_back({to, 0u});
                    }
                    else if (on_stack[to])
                    {
                        low[f.block] = std::min(low[f.block], order[to]);
                    }
                    continue;
                }
                if (f.next < 2u)
                {
                    ++f.next;
                    continue;
                }
                const size_t b = f.block;
                frames.pop_back();
                if (!frames.empty()) low[frames.back().block] = std::min(low[frames.back().block], low[b]);
                if (low[b] == order[b])
                {
                    size_t members = 0;
                    for (size_t k = stack.size(); k-- > 0;)
                    {
                        ++members;
                        if (stack[k] == b) break;
                    }
                    for (;;)
                    {
                        const size_t m = stack.back();
                        stack.pop_back();
                        on_stack[m] = false;
                        if (members > 1u) cyclic[m] = true;
                        if (m == b) break;
                    }
                }
            }
        }
        InstructionSet out;
        for (size_t b = 0; b < n; ++b)
        {
            if (!cyclic[b]) continue;
            for (const auto& ins : prog.blocks[b].insts) out.insert(&ins);
        }
        return out;
    }

    InstructionSet findWaveReductions(const ir::Program& prog)
    {
        using Op = ir::OpKind;
        using K = ir::ValueRef::Kind;
        InstructionSet steps;
        for (const auto& bb : prog.blocks)
        {
            for (size_t i = 0; i < bb.insts.size(); ++i)
            {
                const auto& ins = bb.insts[i];
                // A reduction folds with lane swaps (DPP8 selects, row_mirror, row_half_mirror). The same fold with
                // row shifts is a prefix scan (WavePrefixSum): each lane then holds the sum of the lanes before it,
                // which lanes cannot produce alone.
                const bool swap = ins.has_dpp8 || (ins.has_dpp16 && (ins.dpp_ctrl == 0x140u || ins.dpp_ctrl == 0x141u));
                if (swap && ins.src_count == 2u && ins.dst.type == K::vgpr &&
                    ins.src[0].type == K::vgpr && ins.src[1].type == K::vgpr && ins.src[0].reg == ins.dst.reg &&
                    ins.src[1].reg == ins.dst.reg && !ins.has_sdwa)
                {
                    steps.insert(&ins);
                    continue;
                }
                if ((ins.op != Op::v_permlanex16_b32 && ins.op != Op::v_permlane16_b32) || i + 1u >= bb.insts.size() ||
                    ins.dst.type != K::vgpr || ins.src[0].type != K::vgpr)
                {
                    continue;
                }
                const auto& next = bb.insts[i + 1u];
                const uint32_t acc = ins.src[0].reg;
                const uint32_t tmp = ins.dst.reg;
                if (next.src_count == 2u && next.dst.type == K::vgpr && next.dst.reg == acc && tmp != acc &&
                    !next.has_dpp16 && !next.has_dpp8 && !next.has_sdwa && next.src[0].type == K::vgpr &&
                    next.src[1].type == K::vgpr &&
                    ((next.src[0].reg == tmp && next.src[1].reg == acc) ||
                     (next.src[0].reg == acc && next.src[1].reg == tmp)))
                {
                    steps.insert(&ins);
                    steps.insert(&next);
                }
            }
        }
        return steps;
    }

    namespace
    {
        // Whether some LDS read can run after an LDS write with no s_barrier on the way (a forward may-analysis
        // over the blocks). Lanes of one wave see each other's LDS writes in program order; separate invocations
        // do not, and that holds for atomics too: a lane's atomic is coherent, but another invocation may read
        // before it runs.
        bool readsUnsyncedLds(const ir::Program& prog)
        {
            using Op = ir::OpKind;
            const auto reads = [](Op o) {
                switch (o)
                {
                case Op::ds_read_b32: case Op::ds_read2_b32: case Op::ds_read2st64_b32: case Op::ds_read_b64:
                case Op::ds_read_b128: case Op::ds_read_sub: case Op::ds_read2_b64: case Op::ds_read2st64_b64:
                case Op::ds_add_rtn_u32: case Op::ds_atomic_rtn: case Op::ds_cmpst_rtn_b32:
                    return true;
                default:
                    return false;
                }
            };
            const auto writes = [](Op o) {
                switch (o)
                {
                case Op::ds_write_b32: case Op::ds_write2_b32: case Op::ds_write2st64_b32: case Op::ds_write_b64:
                case Op::ds_write_b128: case Op::ds_write_b16: case Op::ds_write_b8: case Op::ds_write2_b64:
                case Op::ds_write2st64_b64: case Op::ds_add_u32: case Op::ds_add_rtn_u32: case Op::ds_atomic:
                case Op::ds_atomic_rtn: case Op::ds_cmpst_rtn_b32:
                    return true;
                default:
                    return false;
                }
            };
            const size_t n = prog.blocks.size();
            std::unordered_map<uint32_t, size_t> index_of;
            for (size_t b = 0; b < n; ++b) index_of.emplace(prog.blocks[b].id, b);
            std::vector<bool> dirty_in(n, false);
            std::vector<bool> queued(n, true);
            std::vector<size_t> work;
            for (size_t b = n; b-- > 0;) work.push_back(b);
            while (!work.empty())
            {
                const size_t b = work.back();
                work.pop_back();
                queued[b] = false;
                bool dirty = dirty_in[b];
                for (const auto& ins : prog.blocks[b].insts)
                {
                    if (ins.op == Op::barrier) dirty = false;
                    if (dirty && reads(ins.op)) return true;
                    if (writes(ins.op)) dirty = true;
                }
                if (!dirty) continue;
                for (const auto& succ : {prog.blocks[b].fallthrough_block, prog.blocks[b].branch_target_block})
                {
                    if (!succ) continue;
                    const auto it = index_of.find(*succ);
                    if (it == index_of.end() || dirty_in[it->second]) continue;
                    dirty_in[it->second] = true;
                    if (!queued[it->second])
                    {
                        queued[it->second] = true;
                        work.push_back(it->second);
                    }
                }
            }
            return false;
        }
    } // namespace

    // Why a program's lanes may observe each other or the wave width (0: they cannot). With `per_thread` the
    // question is whether a lane runs the same alone in its wave, which also rules out every lane shuffle,
    // quads and wave-wide readfirstlane; without it, whether a wave64 program runs the same on its low half.
    uint32_t laneBlockers(const ir::Program& prog, const ResourcePlan& plan, bool wave32, bool per_thread,
                          const InstructionSet& reduction_steps, BlockerSites* sites)
    {
        using K = ir::ValueRef::Kind;
        using Op = ir::OpKind;
        constexpr uint32_t kScc = 127u; // the state's SCC bit; SGPRs and the specials sit below
        constexpr uint32_t kVcc = 126u; // VCC's bit in `lane`
        const uint32_t mask_dwords = (per_thread && wave32) ? 1u : 2u;
        // `mask`: may hold a lane mask (bit kScc: SCC may be "any lane" of one). `varied`: may hold
        // something other than 0 or ~0 per dword (a uniform all-or-none mask is also a number).
        // per_thread only: `lane`: a mask that may differ between the lanes it was made for. The compiler
        // turns a uniform bool into EXEC & <condition>, which does not. `loose`: a mask that may have bits
        // outside the current EXEC; "any lane" of one that is neither only says whether EXEC is empty.
        // `vvar`: VGPRs that may differ between the active lanes.
        struct State
        {
            std::bitset<128> mask{};
            std::bitset<128> varied{};
            std::bitset<128> lane{};
            std::bitset<128> loose{};
            std::bitset<256> vvar{};
            bool exec_written{false};
            bool operator==(const State&) const = default;
        };

        auto is_salu = [](Op o) { return o >= Op::s_mov && o <= Op::s_bfm_b64; };
        auto is_mask_logic = [](Op o) {
            switch (o)
            {
            case Op::s_mov: case Op::s_mov_b64: case Op::s_cmov: case Op::s_cselect: case Op::s_not:
            case Op::s_and: case Op::s_or: case Op::s_xor: case Op::s_andn2: case Op::s_orn2: case Op::s_nand:
            case Op::s_nor: case Op::s_xnor:
                return true;
            default:
                return false;
            }
        };
        auto is_saveexec = [](Op o) {
            return (o >= Op::s_and_saveexec && o <= Op::s_orn1_saveexec) || o == Op::s_andn2_wrexec ||
                   o == Op::s_andn1_wrexec;
        };
        // SALU logic that sets SCC to "any lane" when it combines masks.
        auto is_logic_scc = [&](Op o) {
            return is_saveexec(o) ||
                   (is_mask_logic(o) && o != Op::s_mov && o != Op::s_mov_b64 && o != Op::s_cmov && o != Op::s_cselect);
        };
        auto sets_scc_numeric = [](Op o) {
            switch (o)
            {
            case Op::s_add_u32: case Op::s_sub_u32: case Op::s_add_i32: case Op::s_sub_i32:
            case Op::s_addc_u32: case Op::s_subb_u32: case Op::s_min_i32: case Op::s_min_u32:
            case Op::s_max_i32: case Op::s_max_u32: case Op::s_lshl: case Op::s_lshr: case Op::s_ashr:
            case Op::s_lshl1_add_u32: case Op::s_lshl2_add_u32: case Op::s_lshl3_add_u32:
            case Op::s_lshl4_add_u32: case Op::s_bfe_u32: case Op::s_bfe_i32: case Op::s_cmp:
            case Op::s_bitcmp0_b32: case Op::s_bitcmp1_b32: case Op::s_abs_i32: case Op::s_bcnt1_i32_b32:
                return true;
            default:
                return false;
            }
        };
        auto reads_scc = [](const ir::Instruction& ins) {
            if (ins.op == Op::cbranch_scc0 || ins.op == Op::cbranch_scc1 || ins.op == Op::s_cselect ||
                ins.op == Op::s_cmov || ins.op == Op::s_addc_u32 || ins.op == Op::s_subb_u32)
            {
                return true;
            }
            for (uint8_t i = 0; i < ins.src_count; ++i)
            {
                if (ins.src[i].type == K::scc) return true;
            }
            return false;
        };
        auto regs_of = [](const ir::ValueRef& r, auto&& fn) {
            if (r.type != K::sgpr) return;
            for (uint32_t d = 0; d < std::max<uint32_t>(1u, r.dwords); ++d)
            {
                if (r.reg + d < kScc) fn(r.reg + d);
            }
        };
        auto sgpr_mask = [&](const State& st, const ir::ValueRef& r) {
            bool any = false;
            regs_of(r, [&](uint32_t g) { any = any || st.mask[g]; });
            return any;
        };
        auto is_mask_value = [&](const State& st, const ir::ValueRef& r) {
            return r.isMaskSpecial() || r.type == K::vccz || r.type == K::execz || sgpr_mask(st, r);
        };
        auto is_uniform_bool = [&](const State& st, const ir::ValueRef& r) {
            if (r.type == K::imm_u32) return r.imm == 0u || r.imm == 0xFFFFFFFFu;
            if (r.type != K::sgpr || sgpr_mask(st, r)) return false;
            bool varied = false;
            regs_of(r, [&](uint32_t g) { varied = varied || st.varied[g]; });
            return !varied;
        };
        auto set_regs = [&](State& st, const ir::ValueRef& r, bool m, bool varied) {
            regs_of(r, [&](uint32_t g) {
                st.mask[g] = m;
                st.varied[g] = varied;
            });
        };
        auto lane_src = [&](const State& st, const ir::ValueRef& r) {
            if (r.isExec() || r.type == K::execz) return false;
            if (r.isVcc() || r.type == K::vccz) return bool(st.lane[kVcc]);
            bool any = false;
            regs_of(r, [&](uint32_t g) { any = any || (st.mask[g] && st.lane[g]); });
            return any;
        };
        auto loose_src = [&](const State& st, const ir::ValueRef& r) {
            if (r.isExec()) return false;
            if (r.type == K::imm_u32) return r.imm != 0u;
            if (r.isVcc()) return bool(st.loose[kVcc]);
            bool any = r.type != K::sgpr;
            regs_of(r, [&](uint32_t g) { any = any || !st.mask[g] || st.loose[g]; });
            return any;
        };
        // per_thread: the value is the same in every active lane.
        auto uniform_src = [&](const State& st, const ir::ValueRef& r) {
            switch (r.type)
            {
            case K::vgpr:
                for (uint32_t d = 0; d < std::max<uint32_t>(1u, r.dwords); ++d)
                {
                    if (r.reg + d >= st.vvar.size() || st.vvar[r.reg + d]) return false;
                }
                return true;
            case K::scc:
                return !(st.mask[kScc] && st.lane[kScc]);
            default:
                return !lane_src(st, r);
            }
        };
        // VALU whose result depends on its sources alone.
        auto is_pure_valu = [](const ir::Instruction& ins) {
            const Op o = ins.op;
            if (ins.has_sdwa || ins.has_dpp16 || ins.has_dpp8 || ins.dst.dwords > 1u) return false;
            if (o == Op::v_fmac_f32 || o == Op::v_mac_f32 || o == Op::v_mac_legacy_f32) return false;
            return o == Op::v_mov || o == Op::v_cndmask ||
                   (o >= Op::v_add_f32 && o <= Op::v_ldexp_f32) ||
                   (o >= Op::v_cvt_f32_i32 && o <= Op::v_cvt_rpi_i32_f32) ||
                   (o >= Op::v_cvt_f32_ubyte0 && o <= Op::v_cvt_f32_ubyte3) ||
                   (o >= Op::v_add_u32 && o <= Op::v_subrev_u32) ||
                   (o >= Op::v_min_i32 && o <= Op::v_mad_u32_u24) ||
                   (o >= Op::v_bfe_u32 && o <= Op::v_alignbit_b32);
        };
        // Applies `ins` to `st`; returns what in it makes the program lane-dependent. `back_edge`: `ins` is
        // a branch to itself or an earlier block.
        auto step = [&](State& st, const ir::Instruction& ins, bool back_edge) {
            uint32_t why = 0u;
            switch (ins.op)
            {
            case Op::v_readlane_b32: case Op::v_writelane_b32: case Op::v_mbcnt_lo_u32_b32:
            case Op::v_mbcnt_hi_u32_b32:
                why |= lane_blocker::cross_lane;
                break;
            case Op::cbranch_vccz: case Op::cbranch_vccnz:
                if (!per_thread || st.lane[kVcc] || st.loose[kVcc]) why |= lane_blocker::vcc_branch;
                break;
            case Op::v_readfirstlane_b32:
                if (!plan.isWaterfallReadfirstlane(ins.source_offset) &&
                    !(per_thread && uniform_src(st, ins.src[0])))
                {
                    why |= lane_blocker::read_first_lane;
                }
                break;
            case Op::v_permlane16_b32: case Op::v_permlanex16_b32: case Op::ds_swizzle_b32:
            case Op::ds_permute_b32: case Op::ds_bpermute_b32:
                if (per_thread)
                {
                    const uint32_t offset = (static_cast<uint32_t>(ins.ds_offset1) << 8) | ins.ds_offset0;
                    const bool quad = ins.op == Op::ds_swizzle_b32 && (offset & 0x8000u) != 0u && offset < 0xC000u;
                    why |= reduction_steps.contains(&ins) ? lane_blocker::wave_reduction
                           : quad                         ? lane_blocker::quad_permute
                                                          : lane_blocker::lane_shuffle;
                }
                break;
            case Op::s_wqm:
                // Whole quads are there from the start; later, a lane alone cannot tell whether its quad
                // needs it as a helper.
                if (per_thread) why |= st.exec_written ? lane_blocker::late_wqm : lane_blocker::derivatives;
                break;
            case Op::image_sample: case Op::image_get_lod: case Op::image_gather4:
            {
                const uint16_t fl = ins.mimg_flags;
                const bool implicit_lod =
                    (ins.op == Op::image_sample &&
                     (fl & (ir::mimg_flag::lz | ir::mimg_flag::lod | ir::mimg_flag::deriv)) == 0u) ||
                    ins.op == Op::image_get_lod ||
                    (ins.op == Op::image_gather4 && (fl & ir::mimg_flag::bias) != 0u);
                if (per_thread && implicit_lod) why |= lane_blocker::derivatives;
                break;
            }
            default:
                break;
            }
            if (per_thread && (ins.has_dpp16 || ins.has_dpp8))
            {
                const bool quad = ins.has_dpp16 && ins.dpp_ctrl <= 0xFFu && ins.dpp_row_mask == 0xFu &&
                                  ins.dpp_bank_mask == 0xFu;
                why |= reduction_steps.contains(&ins) ? lane_blocker::wave_reduction
                       : quad                         ? lane_blocker::quad_permute
                                                      : lane_blocker::dpp;
            }
            else if (ins.has_dpp16 && ins.dpp_row_mask != 0xFu)
            {
                why |= lane_blocker::dpp; // half waves: rows 2-3 are the other half
            }
            if (ins.dst.type == K::exec_hi || ins.dst.type == K::vcc_hi) why |= lane_blocker::partial_mask;
            if (reads_scc(ins) && st.mask[kScc])
            {
                // per_thread: "any lane" of EXEC & <uniform> is that condition wherever a lane is active, and
                // a loop that runs while any lane is live runs each lane until it is done.
                const bool loop = back_edge && (ins.op == Op::cbranch_scc0 || ins.op == Op::cbranch_scc1);
                if (!per_thread || (st.lane[kScc] && !loop)) why |= lane_blocker::scc_of_mask;
            }

            const bool salu = is_salu(ins.op);
            const bool logic = is_mask_logic(ins.op) || is_saveexec(ins.op);
            if (salu && ins.dst.isMaskSpecial() && (!logic || ins.dst.dwords < mask_dwords))
            {
                why |= lane_blocker::partial_mask; // EXEC / VCC computed arithmetically, or one half of it
            }
            bool any_mask_src = false;
            bool all_uniform_bool = ins.src_count > 0u;
            for (uint8_t i = 0; i < ins.src_count; ++i)
            {
                any_mask_src = any_mask_src || is_mask_value(st, ins.src[i]);
                all_uniform_bool = all_uniform_bool && is_uniform_bool(st, ins.src[i]);
            }
            const bool mask_dst = ins.dst.isMaskSpecial() || (logic && any_mask_src);
            for (uint8_t i = 0; i < ins.src_count; ++i)
            {
                const ir::ValueRef& s = ins.src[i];
                if (s.type == K::exec_hi || s.type == K::vcc_hi) why |= lane_blocker::partial_mask;
                if (salu && s.isMaskSpecial() && s.dwords < mask_dwords) why |= lane_blocker::partial_mask;
                const bool carry_in = (ins.op == Op::v_cndmask || ins.op == Op::v_add_co_ci_u32 ||
                                       ins.op == Op::v_sub_co_ci_u32 || ins.op == Op::v_subrev_co_ci_u32) &&
                                      i == 2u;
                const bool mask_pos = (logic && mask_dst) || carry_in;
                const bool m = is_mask_value(st, s);
                if (m && !mask_pos)
                {
                    why |= lane_blocker::mask_as_number;
                }
                if (mask_pos && !m && s.type != K::scc && !is_uniform_bool(st, s))
                {
                    why |= lane_blocker::number_as_mask;
                }
            }

            // Register effects.
            const bool cmp = ins.op == Op::v_cmp || ins.op == Op::v_cmp_class;
            const bool writes_exec = ins.dst.isExec() || ins.sdst.isExec() || is_saveexec(ins.op) ||
                                     (cmp && ins.updates_exec);
            // Lanes only leave EXEC.
            const bool shrinks_exec =
                ins.op == Op::s_and_saveexec || ins.op == Op::s_andn1_saveexec || (cmp && ins.updates_exec) ||
                (ins.dst.isExec() && ((ins.op == Op::s_and && (ins.src[0].isExec() || ins.src[1].isExec())) ||
                                      (ins.op == Op::s_andn2 && ins.src[0].isExec())));
            bool lane_result = true;
            bool loose_result = true;
            if (per_thread)
            {
                const bool l0 = ins.src_count > 0u && lane_src(st, ins.src[0]);
                const bool l1 = ins.src_count > 1u && lane_src(st, ins.src[1]);
                const bool o0 = ins.src_count > 0u && loose_src(st, ins.src[0]);
                const bool o1 = ins.src_count > 1u && loose_src(st, ins.src[1]);
                switch (ins.op)
                {
                case Op::s_mov: case Op::s_mov_b64:
                    lane_result = l0;
                    loose_result = o0;
                    break;
                case Op::s_cselect:
                    lane_result = l0 || l1 || (st.mask[kScc] && st.lane[kScc]);
                    loose_result = o0 || o1;
                    break;
                case Op::s_and:
                    lane_result = l0 || l1;
                    loose_result = o0 && o1;
                    break;
                case Op::s_andn2:
                    lane_result = l0 || l1;
                    loose_result = o0;
                    break;
                case Op::s_or: case Op::s_xor:
                    // Masks made under different EXECs do not combine into a uniform one.
                    lane_result = l0 || l1 || o0 || o1;
                    loose_result = o0 || o1;
                    break;
                case Op::s_not: case Op::s_nand: case Op::s_nor: case Op::s_xnor: case Op::s_orn2:
                    lane_result = l0 || l1;
                    break;
                default:
                    break;
                }
                if (is_saveexec(ins.op))
                {
                    lane_result = false; // the old EXEC: set for every lane it was made for
                }
                if (cmp)
                {
                    // A compare of uniform values is EXEC & <condition>.
                    lane_result = ins.has_dpp16 || ins.has_dpp8 || ins.has_sdwa;
                    for (uint8_t i = 0; i < ins.src_count; ++i)
                    {
                        lane_result = lane_result || !uniform_src(st, ins.src[i]);
                    }
                    loose_result = lane_result;
                }
                if (ins.dst.type == K::vgpr)
                {
                    bool uniform = is_pure_valu(ins);
                    for (uint8_t i = 0; uniform && i < ins.src_count; ++i)
                    {
                        uniform = uniform_src(st, ins.src[i]);
                    }
                    for (uint32_t d = 0; d < std::max<uint32_t>(1u, ins.dst.dwords); ++d)
                    {
                        if (ins.dst.reg + d < st.vvar.size()) st.vvar[ins.dst.reg + d] = !uniform;
                    }
                }
                // VALU ops with a scalar destination (readlane, readfirstlane, v_cmp to an SGPR) write no VGPR:
                // their dst.reg is an SGPR number and vdata/vdst are unused zeros.
                const bool scalar_dst = ins.dst.type == K::sgpr || ins.dst.type == K::vcc_lo ||
                                        ins.dst.type == K::vcc_hi || ins.dst.type == K::exec_lo ||
                                        ins.dst.type == K::exec_hi || ins.dst.type == K::m0;
                if (ins.op >= Op::s_mov && !isScalarOp(ins.op) && !is_pure_valu(ins) && !scalar_dst)
                {
                    // Memory, image and multi-register results.
                    for (const uint32_t base : {uint32_t{ins.vdata}, uint32_t{ins.vdst}, uint32_t{ins.dst.reg}})
                    {
                        for (uint32_t d = 0; d < 4u && base + d < st.vvar.size(); ++d) st.vvar[base + d] = true;
                    }
                }
            }
            auto set_form = [&](const ir::ValueRef& r, bool lane, bool loose) {
                regs_of(r, [&](uint32_t g) {
                    st.lane[g] = lane;
                    st.loose[g] = loose;
                });
                if (r.isVcc())
                {
                    st.lane[kVcc] = lane;
                    st.loose[kVcc] = loose;
                }
            };
            if (cmp)
            {
                set_regs(st, ins.dst, true, true);
                set_regs(st, ins.sdst, true, true);
                set_form(ins.dst, lane_result, loose_result);
                set_form(ins.sdst, lane_result, loose_result);
            }
            else
            {
                const bool m = is_saveexec(ins.op) || (logic && any_mask_src);
                set_regs(st, ins.dst, m, !(logic && !m && all_uniform_bool));
                set_regs(st, ins.sdst, ins.has_carry_out, true);
                set_form(ins.dst, lane_result, loose_result);
                set_form(ins.sdst, true, true);
            }
            if (is_logic_scc(ins.op))
            {
                st.mask[kScc] = is_saveexec(ins.op) || ins.dst.isMaskSpecial() || any_mask_src;
                // "Any lane" of the new EXEC is no more than an EXEC-skip test.
                st.lane[kScc] = (lane_result || loose_result) && !is_saveexec(ins.op) && !ins.dst.isExec();
            }
            else if (sets_scc_numeric(ins.op))
            {
                st.mask[kScc] = false;
            }
            if (writes_exec)
            {
                st.exec_written = st.exec_written || ins.op != Op::s_wqm;
                st.loose.set();
                if (!shrinks_exec) st.vvar.set(); // lanes whose registers were never written join
            }
            return why;
        };

        uint32_t blockers = 0u;
        std::unordered_map<uint32_t, size_t> index_of;
        for (size_t b = 0; b < prog.blocks.size(); ++b) index_of.emplace(prog.blocks[b].id, b);
        std::vector<State> in(prog.blocks.size());
        if (!in.empty())
        {
            in[0].varied.set(); // user data and system SGPRs are numbers
            in[0].lane.set();
            in[0].loose.set();
            in[0].vvar.set();
        }
        std::vector<bool> queued(prog.blocks.size(), true);
        std::vector<size_t> work;
        for (size_t b = prog.blocks.size(); b-- > 0;) work.push_back(b);
        while (!work.empty())
        {
            const size_t b = work.back();
            work.pop_back();
            queued[b] = false;
            State st = in[b];
            bool back_edge = false;
            if (const auto& target = prog.blocks[b].branch_target_block)
            {
                const auto it = index_of.find(*target);
                back_edge = it != index_of.end() && it->second <= b;
            }
            const auto& insts = prog.blocks[b].insts;
            for (size_t i = 0; i < insts.size(); ++i)
            {
                const uint32_t why = step(st, insts[i], back_edge && i + 1u == insts.size());
                blockers |= why;
                if (why != 0u && sites != nullptr) (*sites)[&insts[i]] |= why;
                if (blockers != 0u && !per_thread) return blockers;
            }
            for (const auto& succ : {prog.blocks[b].fallthrough_block, prog.blocks[b].branch_target_block})
            {
                if (!succ) continue;
                const auto it = index_of.find(*succ);
                if (it == index_of.end()) continue;
                const State merged{in[it->second].mask | st.mask, in[it->second].varied | st.varied,
                                   in[it->second].lane | st.lane, in[it->second].loose | st.loose,
                                   in[it->second].vvar | st.vvar,
                                   in[it->second].exec_written || st.exec_written};
                if (merged != in[it->second])
                {
                    in[it->second] = merged;
                    if (!queued[it->second])
                    {
                        queued[it->second] = true;
                        work.push_back(it->second);
                    }
                }
            }
        }
        // Half waves split a wave64 across two subgroups that do not run in step either: each half of an 8x8
        // CS_AlphaTransmissionBlurGaussianY group reads rows of the blur window that the other half stages.
        if (readsUnsyncedLds(prog)) blockers |= lane_blocker::lds_lockstep;
        return blockers;
    }

    // Per-thread programs branch on the thread's own EXEC bit, so past an EXEC-skip branch the bit is set until
    // EXEC is next written. Collects the instructions that always run with it set (exec_true_): their
    // results need no EXEC select and their memory accesses no guard. A forward must-analysis.
    InstructionSet findExecTrue(const ir::Program& prog, bool entry_exec_set)
    {
        using Op = ir::OpKind;
        struct State
        {
            bool exec{true};     // the thread's EXEC bit is set
            bool scc_exec{true}; // SCC is "EXEC != 0"
            bool reached{false};
        };
        InstructionSet exec_true;
        const size_t n = prog.blocks.size();
        if (n == 0u) return exec_true;
        std::unordered_map<uint32_t, size_t> index_of;
        for (size_t b = 0; b < n; ++b) index_of.emplace(prog.blocks[b].id, b);
        auto step = [](State& st, const ir::Instruction& ins) {
            const bool saveexec = (ins.op >= Op::s_and_saveexec && ins.op <= Op::s_orn1_saveexec) ||
                                  ins.op == Op::s_andn2_wrexec || ins.op == Op::s_andn1_wrexec;
            const bool salu = ins.op >= Op::s_mov && ins.op <= Op::s_bfm_b64;
            if (writesExec(ins))
            {
                st.exec = false;
                // SALU logic sets SCC to "result != 0"; s_mov and v_cmpx leave it.
                st.scc_exec = saveexec || (ins.dst.isExec() && ins.op >= Op::s_and && ins.op <= Op::s_xnor);
            }
            else if ((salu && !keepsScc(ins.op)) || ins.dst.type == ir::ValueRef::Kind::scc ||
                     ins.sdst.type == ir::ValueRef::Kind::scc)
            {
                st.scc_exec = false;
            }
        };
        std::vector<State> in(n);
        in[0] = State{entry_exec_set, false, true};
        std::vector<size_t> work{0u};
        auto flow = [&](const std::optional<uint32_t>& succ, State st) {
            if (!succ) return;
            const auto it = index_of.find(*succ);
            if (it == index_of.end()) return;
            State& dst = in[it->second];
            const State merged = dst.reached ? State{dst.exec && st.exec, dst.scc_exec && st.scc_exec, true}
                                             : State{st.exec, st.scc_exec, true};
            if (merged.exec != dst.exec || merged.scc_exec != dst.scc_exec || !dst.reached)
            {
                dst = merged;
                work.push_back(it->second);
            }
        };
        while (!work.empty())
        {
            const size_t b = work.back();
            work.pop_back();
            State st = in[b];
            const auto& bb = prog.blocks[b];
            for (const auto& ins : bb.insts) step(st, ins);
            State taken = st;
            State fall = st;
            if (!bb.insts.empty())
            {
                switch (bb.insts.back().op)
                {
                case Op::cbranch_execz:
                    taken.exec = false;
                    fall.exec = true;
                    break;
                case Op::cbranch_execnz:
                    taken.exec = true;
                    fall.exec = false;
                    break;
                case Op::cbranch_scc1:
                    if (st.scc_exec)
                    {
                        taken.exec = true;
                        fall.exec = false;
                    }
                    break;
                case Op::cbranch_scc0:
                    if (st.scc_exec)
                    {
                        taken.exec = false;
                        fall.exec = true;
                    }
                    break;
                default:
                    break;
                }
            }
            flow(bb.branch_target_block, taken);
            flow(bb.fallthrough_block, fall);
        }
        for (size_t b = 0; b < n; ++b)
        {
            if (!in[b].reached) continue;
            State st = in[b];
            for (const auto& ins : prog.blocks[b].insts)
            {
                if (st.exec) exec_true.insert(&ins);
                step(st, ins);
            }
        }
        return exec_true;
    }
    bool isLdsMemoryOp(ir::OpKind op) noexcept
    {
        using K = ir::OpKind;
        switch (op)
        {
        case K::ds_write_b32: case K::ds_read_b32: case K::ds_write2_b32: case K::ds_read2_b32:
        case K::ds_write2st64_b32: case K::ds_read2st64_b32: case K::ds_write_b64: case K::ds_read_b64:
        case K::ds_write_b128: case K::ds_read_b128: case K::ds_add_u32: case K::ds_add_rtn_u32:
        case K::ds_atomic: case K::ds_atomic_rtn: case K::ds_write_b16: case K::ds_write_b8:
        case K::ds_read_sub: case K::ds_write2_b64: case K::ds_write2st64_b64: case K::ds_read2_b64:
        case K::ds_read2st64_b64: case K::ds_cmpst_rtn_b32:
            return true;
        default:
            return false;
        }
    }

    bool isGlobalMemOp(ir::OpKind op) noexcept
    {
        using K = ir::OpKind;
        switch (op)
        {
        case K::global_load: case K::global_store: case K::global_load_sub: case K::global_store_sub:
        case K::global_atomic:
            return true;
        default:
            return false;
        }
    }

    bool isBufferMemOp(ir::OpKind op) noexcept
    {
        using K = ir::OpKind;
        switch (op)
        {
        case K::buffer_load: case K::buffer_store: case K::buffer_atomic_add: case K::buffer_atomic_sub:
        case K::buffer_atomic_and: case K::buffer_atomic_or: case K::buffer_atomic_xor:
        case K::buffer_atomic_umin: case K::buffer_atomic_umax: case K::buffer_atomic_smin:
        case K::buffer_atomic_smax: case K::buffer_atomic_swap: case K::buffer_atomic_cmpswap:
        case K::buffer_atomic_inc: case K::buffer_atomic_dec: case K::buffer_atomic:
        case K::buffer_load_sub: case K::buffer_store_sub: case K::buffer_load_format:
        case K::buffer_store_format:
            return true;
        default:
            return false;
        }
    }

    bool isImageMemOp(ir::OpKind op) noexcept
    {
        using K = ir::OpKind;
        switch (op)
        {
        case K::image_load: case K::image_store: case K::image_load_mip: case K::image_store_mip:
        case K::image_sample: case K::image_gather4: case K::image_get_lod: case K::image_get_resinfo:
        case K::image_atomic: case K::image_bvh_intersect_ray:
            return true;
        default:
            return false;
        }
    }


    std::optional<LaneSpills> findLaneSpills(const ir::Program& prog, ShaderStage stage, const GraphicsEmitConfig* gfx_cfg,
                                             bool wave32, uint32_t num_vgprs)
    {
        using Op = ir::OpKind;
        using K = ir::ValueRef::Kind;
        bool any_lane_op = false;
        for (const auto& bb : prog.blocks)
        {
            for (const auto& ins : bb.insts)
            {
                if (ins.op == Op::v_writelane_b32 || ins.op == Op::v_readlane_b32)
                {
                    any_lane_op = true;
                    break;
                }
            }
            if (any_lane_op)
            {
                break;
            }
        }
        if (!any_lane_op)
        {
            return std::nullopt;
        }

        const uint32_t lane_mask = wave32 ? 31u : 63u;
        LaneSpills spills{};
        std::vector<uint8_t>& non_pure = spills.non_pure;
        std::vector<uint64_t>& writelane_lanes = spills.write_lanes;
        std::vector<uint64_t>& readlane_lanes = spills.read_lanes;
        non_pure.assign(num_vgprs, 0u);
        writelane_lanes.assign(num_vgprs, 0ull);
        readlane_lanes.assign(num_vgprs, 0ull);
        auto mark_non_pure = [&](uint32_t first, uint32_t count) {
            for (uint32_t k = 0; k < count && first + k < num_vgprs; ++k)
            {
                non_pure[first + k] = 1u;
            }
        };
        auto mark_ref = [&](const ir::ValueRef& ref) {
            if (ref.type == K::vgpr)
            {
                mark_non_pure(ref.reg, std::max<uint32_t>(1u, ref.dwords));
            }
        };

        // Stage-prologue VGPRs hold hardware inputs, so they are never pure SGPR spill registers.
        switch (stage)
        {
        case ShaderStage::compute:
            mark_non_pure(0u, 3u);
            break;
        case ShaderStage::vertex:
        {
            const auto& g = *gfx_cfg;
            mark_non_pure(g.legacy_es ? 5u : 0u, 1u);
            mark_non_pure(g.legacy_es ? 8u : 3u, 1u);
            for (const auto& a : g.vertex_attributes)
            {
                mark_non_pure(a.vgpr, std::min<uint32_t>(a.channels, 4u));
            }
            break;
        }
        case ShaderStage::pixel:
        {
            static constexpr uint8_t kVgprs[16] = {2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1};
            uint32_t reg = 0u;
            const uint32_t addr = (*gfx_cfg).spi_ps_input_addr;
            for (uint32_t bit = 0; bit < 16u; ++bit)
            {
                if (((addr >> bit) & 1u) != 0u)
                {
                    reg += kVgprs[bit];
                }
            }
            mark_non_pure(0u, reg);
            break;
        }
        case ShaderStage::geometry:
            mark_non_pure(0u, 5u);
            break;
        case ShaderStage::mesh:
            mark_non_pure(5u, 1u);
            break;
        }

        for (const auto& bb : prog.blocks)
        {
            for (const auto& ins : bb.insts)
            {
                if (ins.op == Op::v_movrels_b32 || ins.op == Op::v_movreld_b32 ||
                    ins.op == Op::v_movrelsd_b32)
                {
                    std::fill(non_pure.begin(), non_pure.end(), 1u);
                    continue;
                }
                if (ins.op == Op::v_writelane_b32)
                {
                    const bool clean = ins.dst.type == K::vgpr && ins.dst.reg < num_vgprs &&
                                       ins.src_count >= 2u && ins.src[0].type != K::vgpr &&
                                       ins.src[1].type == K::imm_u32 && !ins.has_dpp16 && !ins.has_dpp8 &&
                                       !ins.has_sdwa;
                    if (clean)
                    {
                        const uint32_t lane = ins.src[1].imm & lane_mask;
                        writelane_lanes[ins.dst.reg] |= (uint64_t{1} << lane);
                    }
                    else
                    {
                        mark_ref(ins.dst);
                        for (uint8_t i = 0; i < ins.src_count; ++i)
                        {
                            mark_ref(ins.src[i]);
                        }
                    }
                    continue;
                }
                if (ins.op == Op::v_readlane_b32)
                {
                    const bool clean = ins.src_count >= 2u && ins.src[0].type == K::vgpr &&
                                       ins.src[0].reg < num_vgprs && ins.src[1].type == K::imm_u32 &&
                                       ins.dst.type != K::vgpr && !ins.has_dpp16 && !ins.has_dpp8 &&
                                       !ins.has_sdwa;
                    if (clean)
                    {
                        const uint32_t lane = ins.src[1].imm & lane_mask;
                        readlane_lanes[ins.src[0].reg] |= (uint64_t{1} << lane);
                    }
                    else
                    {
                        mark_ref(ins.dst);
                        for (uint8_t i = 0; i < ins.src_count; ++i)
                        {
                            mark_ref(ins.src[i]);
                        }
                    }
                    continue;
                }
                if (ins.op == Op::s_swappc_b64 || ins.op == Op::s_setpc_b64)
                {
                    // Vertex fetch attributes are already marked above; s_setpc_b64 writes no VGPRs.
                    continue;
                }

                mark_ref(ins.dst);
                mark_ref(ins.sdst);
                for (uint8_t i = 0; i < ins.src_count; ++i)
                {
                    mark_ref(ins.src[i]);
                }
                if (ins.op == Op::exp_export)
                {
                    for (uint32_t i = 0; i < 4u; ++i)
                    {
                        if (((ins.exp_en >> i) & 1u) != 0u)
                        {
                            const uint32_t slot = ins.exp_compr ? i / 2u : i;
                            mark_non_pure(ins.exp_vsrc[slot], 1u);
                        }
                    }
                }
                if (isGlobalMemOp(ins.op))
                {
                    const uint32_t dw = std::max<uint32_t>(1u, ins.data_dwords);
                    mark_non_pure(ins.vaddr, ins.saddr >= 106u ? 2u : 1u);
                    mark_non_pure(ins.vdata, dw);
                    if (ins.op == Op::global_atomic)
                    {
                        mark_non_pure(ins.vdst, std::max<uint32_t>(2u, static_cast<uint32_t>(ins.data_dwords)));
                    }
                }
                if (isBufferMemOp(ins.op))
                {
                    const uint32_t dw = std::max<uint32_t>({1u, static_cast<uint32_t>(ins.data_dwords),
                                                            static_cast<uint32_t>(ins.fmt_channels)});
                    if (ins.mubuf_offen || ins.mubuf_idxen)
                    {
                        mark_non_pure(ins.vaddr, (ins.mubuf_offen && ins.mubuf_idxen) ? 2u : 1u);
                    }
                    mark_non_pure(ins.vdata, dw);
                }
                if (isImageMemOp(ins.op))
                {
                    const uint32_t dw = std::max<uint32_t>(1u, ins.data_dwords);
                    mark_non_pure(ins.vdata, dw);
                    for (uint32_t c = 0; c < ins.mimg_addr_count && c < ins.mimg_addr_regs.size(); ++c)
                    {
                        mark_non_pure(ins.mimg_addr_regs[c], 1u);
                    }
                    if (ins.mimg_addr_count == 0u)
                    {
                        mark_non_pure(ins.vaddr, 4u);
                    }
                }
                if (isLdsMemoryOp(ins.op) || ins.op == Op::ds_swizzle_b32 || ins.op == Op::ds_permute_b32 ||
                    ins.op == Op::ds_bpermute_b32)
                {
                    const uint32_t dw = std::max<uint32_t>(4u, static_cast<uint32_t>(ins.data_dwords));
                    mark_non_pure(ins.vaddr, 1u);
                    mark_non_pure(ins.vdata, dw);
                    mark_non_pure(ins.vdata1, dw);
                    mark_non_pure(ins.vdst, dw);
                }
            }
        }
        return spills;
    }
} // namespace ame::shader
