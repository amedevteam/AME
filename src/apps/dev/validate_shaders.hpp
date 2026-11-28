#pragma once

namespace ame::dev
{
    // Exit code returned when --skip-if-missing is given and no archive is available (matches ctest SKIP_RETURN_CODE).
    inline constexpr int kValidateSkipExitCode = 77;

    void printValidateShadersUsage(const char* argv0);

    // `ame-dev validate-shaders [archive...] [options]`: batch-compiles every matching native program to SPIR-V,
    // validates each module with spirv-val, and prints a deterministic failure census (optionally as JSON).
    int cmdValidateShaders(int argc, char** argv);
} // namespace ame::dev
