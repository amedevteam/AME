#include "platform/host_cpu.hpp"

#include <array>

#if defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace ame::platform
{
    namespace
    {
        std::array<uint32_t, 4> cpuidLeaf(uint32_t leaf, uint32_t subleaf = 0) noexcept
        {
            std::array<uint32_t, 4> regs{};
#if defined(_MSC_VER)
            int out[4]{};
            __cpuidex(out, static_cast<int>(leaf), static_cast<int>(subleaf));
            for (size_t i = 0; i < 4; ++i)
            {
                regs[i] = static_cast<uint32_t>(out[i]);
            }
#else
            __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
            return regs;
        }

        uint64_t readXcr0() noexcept
        {
#if defined(_MSC_VER)
            return _xgetbv(0);
#else
            uint32_t lo = 0;
            uint32_t hi = 0;
            __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0u));
            return (static_cast<uint64_t>(hi) << 32) | lo;
#endif
        }

        HostCpuFeatures detectFeatures() noexcept
        {
            HostCpuFeatures f{};
            const auto leaf0 = cpuidLeaf(0);
            const uint32_t max_basic = leaf0[0];

            if (max_basic >= 1)
            {
                const auto l1 = cpuidLeaf(1);
                const uint32_t ecx = l1[2];
                const uint32_t edx = l1[3];

                f.rdtsc = (edx & (1u << 4)) != 0;
                f.cx8 = (edx & (1u << 8)) != 0;
                f.mmx = (edx & (1u << 23)) != 0;
                f.sse = (edx & (1u << 25)) != 0;
                f.sse2 = (edx & (1u << 26)) != 0;

                f.sse3 = (ecx & (1u << 0)) != 0;
                f.ssse3 = (ecx & (1u << 9)) != 0;
                f.fma = (ecx & (1u << 12)) != 0;
                f.cx16 = (ecx & (1u << 13)) != 0;
                f.sse41 = (ecx & (1u << 19)) != 0;
                f.sse42 = (ecx & (1u << 20)) != 0;
                f.movbe = (ecx & (1u << 22)) != 0;
                f.popcnt = (ecx & (1u << 23)) != 0;
                f.osxsave = (ecx & (1u << 27)) != 0;
                f.f16c = (ecx & (1u << 29)) != 0;
                f.rdrand = (ecx & (1u << 30)) != 0;

                const bool cpu_avx = (ecx & (1u << 28)) != 0;
                uint64_t xcr0 = 0;
                if (f.osxsave)
                {
                    xcr0 = readXcr0();
                }
                const bool os_avx = (xcr0 & 0x6ULL) == 0x6ULL;
                const bool os_avx512 = (xcr0 & 0xE6ULL) == 0xE6ULL;

                f.avx = cpu_avx && os_avx;
                if (!os_avx)
                {
                    f.fma = false;
                    f.f16c = false;
                }

                if (max_basic >= 7)
                {
                    const auto l7 = cpuidLeaf(7, 0);
                    const uint32_t ebx = l7[1];
                    f.bmi1 = (ebx & (1u << 3)) != 0;
                    f.avx2 = ((ebx & (1u << 5)) != 0) && os_avx;
                    f.bmi2 = (ebx & (1u << 8)) != 0;
                    f.avx512f = ((ebx & (1u << 16)) != 0) && os_avx512;
                    f.rdseed = (ebx & (1u << 18)) != 0;
                }
            }

            const auto ext0 = cpuidLeaf(0x80000000u);
            if (ext0[0] >= 0x80000001u)
            {
                const auto ext1 = cpuidLeaf(0x80000001u);
                f.lzcnt = (ext1[2] & (1u << 5)) != 0;
                f.nx = (ext1[3] & (1u << 20)) != 0;
                f.rdtscp = (ext1[3] & (1u << 27)) != 0;
            }

            return f;
        }
    } // namespace

    std::string HostCpuFeatures::missingBaselineFeatures() const
    {
        std::string out;
        auto check = [&](bool present, const char* name) {
            if (!present)
            {
                if (!out.empty())
                {
                    out += ", ";
                }
                out += name;
            }
        };
        check(sse42, "SSE4.2");
        check(cx16, "CMPXCHG16B");
        check(rdtscp, "RDTSCP");
        check(osxsave, "OSXSAVE");
        check(avx, "AVX");
        check(avx2, "AVX2");
        check(fma, "FMA");
        check(bmi1, "BMI1");
        check(bmi2, "BMI2");
        check(f16c, "F16C");
        check(popcnt, "POPCNT");
        check(lzcnt, "LZCNT");
        check(movbe, "MOVBE");
        return out;
    }

    const HostCpuFeatures& queryHostCpuFeatures() noexcept
    {
        static const HostCpuFeatures s_features = detectFeatures();
        return s_features;
    }
} // namespace ame::platform
