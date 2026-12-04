#pragma once

namespace ame::dev
{
    void printReplayBinkUsage(const char* argv0);

    // `ame-dev replay-bink --ps <ps.spv> [options]`: draws the Bink intro's YUV->RGB pass (PS_BinkNoAlpha, as
    // translated SPIR-V) the way the runtime does on the render device: the runtime's Vulkan device, unlinked
    // shader objects, descriptor buffers and the draw's dynamic state, over a full-screen strip, with the
    // constants the title binds. The chroma planes hold their row (Cr) and column (Cb) so the output shows which
    // texels the PS read. Reports whether the chroma follows the rows or sticks to one row.
    int cmdReplayBink(int argc, char** argv);
} // namespace ame::dev
