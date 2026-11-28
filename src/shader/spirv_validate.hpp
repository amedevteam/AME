#pragma once

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ame::shader
{
    // In-process SPIR-V validation (SPIRV-Tools) with spirv-val's default options. `target_env` takes spirv-val
    // names such as "vulkan1.2". Returns nullopt for a valid module, otherwise the diagnostics, one
    // "error: <message>" entry per issue.
    std::optional<std::string> validateSpirv(std::span<const uint32_t> words, std::string_view target_env);

    // SPIR-V text assembly / disassembly for tests and diagnostics.
    std::optional<std::vector<uint32_t>> assembleSpirv(std::string_view text, std::string_view target_env,
                                                        std::string* error = nullptr);
    std::string disassembleSpirv(std::span<const uint32_t> words);
} // namespace ame::shader
