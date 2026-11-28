#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ame::shader
{
    struct SpirvOptimizeOptions
    {
        bool enabled{true};
        // spirv-opt pass flags ("--ssa-rewrite", ...). Empty selects defaultSpirvPasses().
        std::vector<std::string> passes{};
    };

    // The pass list AME_SPIRV_OPT=1 selects.
    std::span<const std::string_view> defaultSpirvPasses() noexcept;

    // Parses an AME_SPIRV_OPT value: empty or "1" = default passes, "0" = off, otherwise spirv-opt flags
    // separated by commas or spaces (the leading "--" is optional). Returns nullopt for an unknown flag.
    std::optional<SpirvOptimizeOptions> parseSpirvOptimizeOptions(std::string_view spec,
                                                                       std::string* error = nullptr);

    // The options compile_* apply, read once from AME_SPIRV_OPT; unset means off (an invalid value logs and also
    // disables the pass).
    const SpirvOptimizeOptions& driverSpirvOptimizeOptions();

    // Runs the passes on a module. Float folding is disabled for the whole module, so results stay bit-exact
    // (see the .cpp). Returns nullopt, with the optimizer's diagnostics in `error`, if a pass fails.
    std::optional<std::vector<uint32_t>> optimizeSpirv(std::span<const uint32_t> words,
                                                        const SpirvOptimizeOptions& options,
                                                        std::string* error = nullptr);

    // Hook for the compile_* entry points: optimizes `words` in place with driverSpirvOptimizeOptions() and
    // keeps the unoptimized module (logging a warning) if the optimizer fails.
    void optimizeForDriver(std::vector<uint32_t>& words);
} // namespace ame::shader
