#pragma once

#include "shader/compiler.hpp"
#include "shader/ir.hpp"
#include "shader/lane_analysis.hpp"
#include "shader/resource_tracker.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ame::shader
{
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
        bool simt{false};                       // lanes as invocations, wave operations as subgroup operations
        RtCoverage rt{};                        // XboxRayQuery traversals the TIR path found
        // The module traces native ray queries and reads the acceleration structure table the caller must append to
        // its plan with addAsTableBinding (TIR rt_native lift, or the rt_cut_measure cut).
        bool as_table{false};
    };

    std::optional<std::vector<uint32_t>> emitSpirv(const ir::Program& prog,
                                                    const CompileOptions& opts = {},
                                                    std::string* error = nullptr,
                                                    const ResourcePlan* resources = nullptr,
                                                    EmitInfo* info = nullptr);
} // namespace ame::shader
