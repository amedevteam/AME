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

    void psoCompileBegin() noexcept;
    void psoCompileEnd(bool failed) noexcept;
    CompileCounts psoCompileCounts() noexcept;
} // namespace ame::xbox::d3d12
