#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ame::shader
{
    struct SsaPromoteStats
    {
        uint32_t promoted{0};  // Function variables replaced by SSA values
        uint32_t kept{0};      // Function variables left in memory (used other than by whole loads and stores)
        uint32_t kept_wide{0}; // of those, kept because a phi of theirs would join too many predecessors
        uint32_t phis{0};      // OpPhi instructions emitted
        uint32_t shared{0};    // instructions replaced by an equal value that dominates them
        uint32_t removed{0};   // unused instructions without side effects removed
    };

    // Promotes Function-scope variables accessed only by whole OpLoad/OpStore to SSA, with an OpPhi where
    // values meet. Variables with a phi over 16 operands stay in memory and are retried in a second pass.
    // Loads in unreachable blocks read OpUndef. Pure equal values are shared along the dominator tree;
    // subgroup operations only within a block.
    std::optional<std::vector<uint32_t>> promoteFunctionVariables(std::span<const uint32_t> words,
                                                                    std::string* error = nullptr,
                                                                    SsaPromoteStats* stats = nullptr);

    // AME_SHADER_SSA=0 keeps registers as Function variables (for comparisons); read once.
    bool ssaPromotionEnabled();
} // namespace ame::shader
