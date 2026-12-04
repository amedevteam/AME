#pragma once

namespace ame::dev
{
    void printTimeShadersUsage(const char* argv0);

    // `ame-dev time-shaders <archive> --name SUBSTR [options]`: GPU time of compute programs translated as the
    // runtime translates them, dispatched on synthetic resources in host or device-local memory.
    int cmdTimeShaders(int argc, char** argv);
} // namespace ame::dev
