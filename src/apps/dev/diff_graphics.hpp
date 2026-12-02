#pragma once

namespace ame::dev
{
    void printDiffGraphicsUsage(const char* argv0);

    // `ame-dev diff-graphics <archive> [options]`: translates every pixel (or vertex) shader through the SPIR-V
    // emitter (the reference) and the typed IR (the candidate), draws both over the same synthetic inputs and
    // resources and compares the render targets, depth / stencil (the vertex shaders' outputs, through transform
    // feedback) and writable resources bit for bit.
    int cmdDiffGraphics(int argc, char** argv);
} // namespace ame::dev
