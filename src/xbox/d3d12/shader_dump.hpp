#pragma once

// Runtime shader dumps for offline replay (AME_SHADER_DUMP, AME_SHADER_DUMP_PATH).

#include "shader/xbox_container.hpp"

#include <cstdint>
#include <span>
#include <string_view>

namespace ame::xbox::d3d12
{
    // True when AME_SHADER_DUMP asks for anything (the PSO paths then keep the bytecode for late failures).
    bool shaderDumpEnabled();

    // Records one translated program; `spirv` is empty when translation failed and `error` empty on success. Safe to
    // call from any thread; repeated calls for a hash only update its .txt once a failure is reported.
    void shaderDumpRecord(const shader::NativeProgram& program, std::span<const uint8_t> bytecode,
                            std::span<const uint32_t> spirv, std::string_view error);
} // namespace ame::xbox::d3d12
