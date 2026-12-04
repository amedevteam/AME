#pragma once

#include "shader/compiler.hpp"
#include "shader/ir.hpp"
#include "shader/resource_tracker.hpp"

#include <bitset>
#include <cstdint>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// Passes over the lifted program that decide how its lanes map onto host invocations. A program compiled from
// per-thread HLSL only uses the wave to run its threads: when no lane can observe another one or the wave, each
// invocation can be one lane alone in its wave, with lane masks as that thread's bools and EXEC as its control flow.
namespace ame::shader
{
    // What ties a program's lanes to their wave (laneBlockers).
    namespace lane_blocker
    {
        constexpr uint32_t cross_lane = 1u << 0;      // readlane / writelane / mbcnt
        constexpr uint32_t dpp = 1u << 1;             // outside a wave reduction
        constexpr uint32_t derivatives = 1u << 2;     // entry s_wqm, implicit-LOD sampling
        constexpr uint32_t read_first_lane = 1u << 3; // outside a descriptor waterfall
        constexpr uint32_t vcc_branch = 1u << 4;
        constexpr uint32_t scc_of_mask = 1u << 5;     // "any lane" read as a scalar condition
        constexpr uint32_t mask_as_number = 1u << 6;
        constexpr uint32_t number_as_mask = 1u << 7;
        constexpr uint32_t partial_mask = 1u << 8;    // one half of EXEC / VCC, or either computed arithmetically
        constexpr uint32_t lane_shuffle = 1u << 9;    // permlane / ds permutes outside a wave reduction
        constexpr uint32_t wave_reduction = 1u << 10; // WaveActiveSum / BitOr / ... (DPP folds of a register)
        constexpr uint32_t late_wqm = 1u << 11;       // s_wqm after EXEC changed
        // Reads of a quad neighbour (ds_swizzle quad mode, DPP quad_perm): the compiler's derivatives. A fragment
        // rebuilds the neighbour's value from its own and the fine derivatives; other stages need the wave.
        constexpr uint32_t quad_permute = 1u << 12;
        // An LDS read that may follow an LDS write with no s_barrier between them: wave-synchronous code (a
        // tree reduction in LDS) that counts on the lanes of a wave running in lockstep. Also keeps a wave64 from
        // running as half waves.
        constexpr uint32_t lds_lockstep = 1u << 13;
        // What a lane alone in its wave cannot reproduce. The other blockers are wave operations that have a
        // value for such a lane (TargetFeatures::per_thread_wave_ops).
        constexpr uint32_t shuffles = dpp | lane_shuffle | late_wqm | lds_lockstep;
    } // namespace lane_blocker

    using InstructionSet = std::unordered_set<const ir::Instruction*>;

    // Scalar ALU and SMEM instructions: one result per wave.
    bool isScalarOp(ir::OpKind o) noexcept;
    // Scalar instructions that leave SCC as it was.
    bool keepsScc(ir::OpKind o) noexcept;
    bool writesExec(const ir::Instruction& ins) noexcept;

    InstructionSet findWaveReductions(const ir::Program& prog);

    // Instructions that tie lanes to their wave, with the lane_blocker bits each one raises.
    using BlockerSites = std::unordered_map<const ir::Instruction*, uint32_t>;

    uint32_t laneBlockers(const ir::Program& prog, const ResourcePlan& plan, bool wave32, bool per_thread,
                          const InstructionSet& reduction_steps, BlockerSites* sites = nullptr);

    // Instructions in blocks that lie on a control-flow cycle.
    InstructionSet findLoopInstructions(const ir::Program& prog);

    // `entry_exec_set`: every launched thread starts with its EXEC bit set.
    InstructionSet findExecTrue(const ir::Program& prog, bool entry_exec_set);

    // Scalar state as one bit per register: SGPRs at their number, VCC at 106 / 107, M0 and SCC.
    inline constexpr uint32_t kScalarVcc = 106u;
    inline constexpr uint32_t kScalarM0 = 124u;
    inline constexpr uint32_t kScalarScc = 127u;
    using ScalarRegs = std::bitset<128>;

    // The scalar state an instruction writes (`def`, EXEC aside) and what it reads as a number rather than as a
    // lane mask whose bit of each lane is that lane's own (an EXEC / VCC operand, a v_cndmask selector): `use`
    // always, `pass` only where a register of `def` is itself read as a number later (lane mask logic and copies,
    // whose result is a number exactly where it is read as one).
    struct ScalarEffects
    {
        ScalarRegs def{};
        ScalarRegs use{};
        ScalarRegs pass{};
    };
    ScalarEffects scalarEffects(const ir::Instruction& ins, bool wave32);

    bool isLdsMemoryOp(ir::OpKind op) noexcept;
    bool isGlobalMemOp(ir::OpKind op) noexcept;
    bool isBufferMemOp(ir::OpKind op) noexcept;
    bool isImageMemOp(ir::OpKind op) noexcept;

    // VGPR lanes that v_writelane_b32 / v_readlane_b32 with constant lanes use to spill SGPRs. A VGPR no other
    // instruction (and no stage input) touches is a pure spill register: each lane a separate scalar slot.
    struct LaneSpills
    {
        std::vector<uint8_t> non_pure{};     // per VGPR: also used as an ordinary VGPR
        std::vector<uint64_t> write_lanes{}; // per VGPR: lanes clean v_writelane_b32 write
        std::vector<uint64_t> read_lanes{};  // per VGPR: lanes clean v_readlane_b32 read
    };
    // nullopt when the program has no v_writelane_b32 / v_readlane_b32. `g` is read for VS / PS only.
    std::optional<LaneSpills> findLaneSpills(const ir::Program& prog, ShaderStage stage, const GraphicsEmitConfig* gfx_cfg,
                                             bool wave32, uint32_t num_vgprs);
} // namespace ame::shader
