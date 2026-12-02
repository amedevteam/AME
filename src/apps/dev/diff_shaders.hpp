#pragma once

namespace ame::dev
{
    void printDiffShadersUsage(const char* argv0);

    // `ame-dev diff-shaders <archive> [options]`: runs every compute program both wave-emulated and per thread on
    // one synthetic set of resources and compares what the two wrote, bit for bit.
    int cmdDiffShaders(int argc, char** argv);
} // namespace ame::dev
