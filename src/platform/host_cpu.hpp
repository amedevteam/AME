#pragma once

#include <cstdint>
#include <string>

namespace ame::platform
{
    struct HostCpuFeatures
    {
        bool cx8{false};
        bool mmx{false};
        bool sse{false};
        bool sse2{false};
        bool sse3{false};
        bool ssse3{false};
        bool sse41{false};
        bool sse42{false};
        bool cx16{false};
        bool rdtsc{false};
        bool rdtscp{false};
        bool nx{false};
        bool osxsave{false};
        bool avx{false};
        bool avx2{false};
        bool avx512f{false};
        bool fma{false};
        bool bmi1{false};
        bool bmi2{false};
        bool f16c{false};
        bool popcnt{false};
        bool lzcnt{false};
        bool movbe{false};
        bool rdrand{false};
        bool rdseed{false};

        // Xbox Series X|S (AMD Zen 2) / x86-64-v3 minimum ISA baseline required to execute native title code.
        bool meetsXboxSeriesBaseline() const noexcept
        {
            return sse42 && cx16 && rdtscp && osxsave && avx && avx2 && fma && bmi1 && bmi2 && f16c && popcnt &&
                   lzcnt && movbe;
        }

        std::string missingBaselineFeatures() const;
    };

    const HostCpuFeatures& queryHostCpuFeatures() noexcept;
} // namespace ame::platform
