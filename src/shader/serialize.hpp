#pragma once

#include "shader/compiler.hpp"
#include "shader/graphics.hpp"
#include "shader/resource_tracker.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace ame::shader
{
    // Binary encodings of translation results, for d3d12_xs's persistent translation cache. They hold everything
    // except the disassembly (debug text nothing at run time reads). Decoding fails on truncated or trailing data.
    // The format is only read back by the same translator build (the cache entries carry its build id).
    void serialize(const CompiledGraphicsStage& stage, std::vector<uint8_t>& out);
    bool deserialize(std::span<const uint8_t> data, CompiledGraphicsStage& out);

    void serialize(const CompiledCompute& compute, std::vector<uint8_t>& out);
    bool deserialize(std::span<const uint8_t> data, CompiledCompute& out);
} // namespace ame::shader
