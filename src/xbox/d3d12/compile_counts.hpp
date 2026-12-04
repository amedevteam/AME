#pragma once

// PSO creation counters behind the compile overlay, without its Vulkan dependencies.

#include "common/config.hpp"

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

    // AME_COMPILE_HOLD: when PresentX holds the title while PSO compiles are pending. `loading` (default) holds only
    // frames that do not render the game world (loading screens, menus: fewer than kWorldFrameDraws draws), so the
    // world's first frames have their PSOs and in-game frames never wait at present; `always` (1) holds every
    // frame, `scene` only world frames, `off` (0) none. Unless off, guest time is paused while the title is held and
    // while a draw or dispatch waits for its shader's compile.
    // A frame with at least this many draws renders the game world. GTA 6's loading and setup screens draw 1-30 a
    // frame, its world frames thousands.
    constexpr uint64_t kWorldFrameDraws = 1000;
    using ame::CompileHoldMode;
    CompileHoldMode compileHoldMode() noexcept; // config().compile.hold
    // Whether PresentX holds the title for pending compiles after a frame of `last_frame_draws` draws.
    bool holdsAtPresent(CompileHoldMode mode, uint64_t last_frame_draws) noexcept;

    void psoCompileBegin() noexcept;
    void psoCompileEnd(bool failed) noexcept;
    CompileCounts psoCompileCounts() noexcept;
    // Shader variants for bound integer images (computeShaderVariant, graphicsShaderVariant): translation plus driver
    // compile, which recorded work waits for. Counted in psoCompileCounts as well, so the title is held for them at
    // PresentX like for PSO creations; `failed` stays 0.
    void variantCompileBegin() noexcept;
    void variantCompileEnd(bool failed) noexcept;
    CompileCounts variantCompileCounts() noexcept;
    // Logs a shader object's driver compile (admission wait included) that took 5 s or more, with the game
    // program's code hash, so the modules behind a slow or memory-hungry startup can be named.
    void logSlowCompile(uint64_t code_hash, size_t spirv_words, std::chrono::steady_clock::time_point started) noexcept;

    void noteUniqueTranslation() noexcept;
    void noteUniqueShaderObject() noexcept;
    void noteTranslationCacheResult(bool hit) noexcept;
    void noteShaderBinaryCacheResult(bool hit) noexcept;
    ShaderBuildStats shaderBuildStats() noexcept;
} // namespace ame::xbox::d3d12
