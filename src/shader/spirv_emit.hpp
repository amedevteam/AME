#pragma once

#include "shader/compiler.hpp"
#include "shader/ir.hpp"
#include "shader/resource_tracker.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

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
    } // namespace lane_blocker

    struct EmitInfo
    {
        uint32_t dispatch_blocks{0}; // as CompiledSpirv::dispatchBlocks
        CfgForm form{CfgForm::linear};
        std::string cfg_fallback{};
        uint32_t subgroup_size{32};             // as CompiledSpirv::subgroupSize
        std::array<uint32_t, 3> local_size{1, 1, 1}; // LocalSize of workgroup stages
        bool dual_bank{false};                  // wave64 as two lanes per invocation
        bool half_wave{false};                  // wave64 compute as half waves (lanes 32-63 absent)
        uint32_t thread_blockers{0};            // lane_blocker bits
        bool per_thread{false};                 // compute program run one lane per wave, without subgroups
    };

    std::optional<std::vector<uint32_t>> emitSpirv(const ir::Program& prog,
                                                    const CompileOptions& opts = {},
                                                    std::string* error = nullptr,
                                                    const ResourcePlan* resources = nullptr,
                                                    EmitInfo* info = nullptr);
} // namespace ame::shader
