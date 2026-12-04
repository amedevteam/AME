#pragma once

namespace ame::dev
{
    void printDiffRtUsage(const char* argv0);

    // `ame-dev diff-rt <archive> --name <program> [options]`: runs a ray tracing compute program against synthetic
    // scenes, emulated (the reference: a CPU-written XDXR structure walked by the image_bvh emulation) and as a
    // candidate (emulated again, cut, or lifted to native ray queries), and compares every output bit for bit.
    int cmdDiffRt(int argc, char** argv);
} // namespace ame::dev
