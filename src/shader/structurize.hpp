#pragma once

#include "shader/ir.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ame::shader::cfg
{
    // What a structured conditional branch tests.
    enum class CondKind : uint8_t
    {
        block_branch, // the s_cbranch ending IR block `a` (true = taken)
        selector_is,  // the dispatch selector equals `a`
        pending_is,   // the pending multi-level break target equals `a`
    };

    // One step of a structured function body, played back in order by the SPIR-V emitter. Labels are dense ids in
    // [0, StructuredProgram::labels). Playback starts inside the open entry block.
    struct Step
    {
        enum class Op : uint8_t
        {
            label,           // a: label
            code,            // a: IR block; its instructions up to (not including) the terminator
            eval_cond,       // the current condition becomes (ck, a)
            set_selector,    // dispatch selector = a (guard: 0 always, 1 where the condition holds, 2 where not)
            set_pending,     // pending target = a (same guards)
            branch,          // a
            branch_cond,     // condition ? a : b
            selection_merge, // a: merge label (precedes branch_cond, switch_default, or switch_pending)
            loop_merge,      // a: merge label, b: continue label (precedes branch)
            switch_default,  // switch on 0 whose only target is the default `a`
            switch_pending,  // switch on pending: value `a` -> label `b`, default -> label `c`
            exit,            // stage epilogue + return
            unreachable,
        };
        Op kind{Op::unreachable};
        CondKind ck{CondKind::block_branch};
        uint8_t guard{0};
        uint32_t a{0};
        uint32_t b{0};
        uint32_t c{0};
    };

    struct StructuredProgram
    {
        std::vector<Step> steps{};
        uint32_t labels{0};
        bool uses_selector{false};
        bool uses_pending{false};

        // Shape, for reports.
        uint32_t loops{0};
        uint32_t exit_dispatches{0};  // loops whose exits funnel through a selector
        uint32_t entry_dispatches{0}; // multi-entry cycles given a single dispatching header
        uint32_t switch_blocks{0};   // merge points that needed a breakable construct
        uint32_t cascades{0};        // breaks that pass through more than one construct
        uint32_t max_depth{0};       // deepest construct nesting
    };

    // Turns the CFG into structured control flow (loops with one merge and one continue target, selections and
    // breakable blocks), or returns nullopt with the reason in `why`. Callers then fall back to a dispatch loop.
    // Requires wave-uniform branches, which the lowering guarantees.
    std::optional<StructuredProgram> structurize(const ir::Program& prog, std::string* why = nullptr);

    // AME_SHADER_CFG=dispatch: every program with branches keeps the dispatch loop (read once).
    bool dispatchLoopForced();

    // Whether the loop whose merge block is `merge` continues the program (a loop only left by returning has an
    // unreachable one).
    bool loopMergeReachable(const StructuredProgram& sp, uint32_t merge) noexcept;
} // namespace ame::shader::cfg
