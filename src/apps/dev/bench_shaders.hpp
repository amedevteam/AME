#pragma once

namespace ame::dev
{
    void printBenchShadersUsage(const char* argv0);

    // `ame-dev bench-shaders [archive...] [options]`: per-program SPIR-V size before and after the optimizer,
    // optimizer CPU time and, with --driver, the driver's compile CPU time and peak RSS for both modules.
    int cmdBenchShaders(int argc, char** argv);
} // namespace ame::dev
