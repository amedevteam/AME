#pragma once

// PSO creation counters behind the compile overlay, without its Vulkan dependencies.

#include <chrono>
#include <cstddef>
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
    // Logs a shader object's driver compile (admission wait included) that took 5 s or more, with the game
    // program's code hash, so the modules behind a slow or memory-hungry startup can be named.
    void logSlowCompile(uint64_t code_hash, size_t spirv_words, std::chrono::steady_clock::time_point started) noexcept;

    void noteUniqueTranslation() noexcept;
    void noteUniqueShaderObject() noexcept;
    void noteTranslationCacheResult(bool hit) noexcept;
    void noteShaderBinaryCacheResult(bool hit) noexcept;
    ShaderBuildStats shaderBuildStats() noexcept;
} // namespace ame::xbox::d3d12
