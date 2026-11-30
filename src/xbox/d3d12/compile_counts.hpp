#pragma once

// PSO creation counters behind the compile overlay, without its Vulkan dependencies.

#include <cstdint>

namespace ame::xbox::d3d12
{
    // Pipeline state objects being created (CreateComputePipelineState, CreatePipelineState, ...), counted around the
    // whole creation: shader translation plus the driver compiles of its shader objects. That is the call the title
    // blocks on; shader objects shared between PSOs make some creations instant, which still counts as progress.
    // Thread-safe.
    struct CompileCounts
    {
        uint64_t requested{0};
        uint64_t finished{0};
        uint64_t failed{0}; // finished, but its draws or dispatches will be skipped
    };

    // Cumulative shader-compilation breakdown across PSO bursts (for startup/streaming diagnostics).
    struct ShaderBuildStats
    {
        uint64_t unique_translations{0};
        uint64_t unique_shaders{0};
        uint64_t xlat_hits{0};
        uint64_t xlat_misses{0};
        uint64_t bin_hits{0};
        uint64_t bin_misses{0};
    };

    void psoCompileBegin() noexcept;
    void psoCompileEnd(bool failed) noexcept;
    CompileCounts psoCompileCounts() noexcept;

    void noteUniqueTranslation() noexcept;
    void noteUniqueShaderObject() noexcept;
    void noteTranslationCacheResult(bool hit) noexcept;
    void noteShaderBinaryCacheResult(bool hit) noexcept;
    ShaderBuildStats shaderBuildStats() noexcept;
} // namespace ame::xbox::d3d12
