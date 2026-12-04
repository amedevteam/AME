#pragma once

// HLE of the title-shipped XboxBvhBuilder.dll (docs/native_raytracing.md, "Interception").
//
// AME_RT_NATIVE=1: the builder exports build Vulkan acceleration structures (native_rt.cpp) and lifted traversals
// trace them; the device must support ray queries, otherwise every call goes to the DLL the title shipped.
// AME_BVH_LOG=1 (or a number: detailed lines per export, default 32): logs the builder calls and a periodic
// summary (BLAS builds, updates, rehydrates, compactions, TLAS instances whose BLAS no call built). Without
// AME_RT_NATIVE the calls go on to the shipped DLL, so the emulated path runs unchanged.
// With neither set the DLL is not intercepted at all.

#include <cstdint>

namespace ame::xbox::d3d12::bvh_builder
{
    struct Settings
    {
        bool native{false};       // AME_RT_NATIVE=1
        uint32_t log_details{0};  // AME_BVH_LOG: detailed lines per export (0: off)
        bool log{false};          // AME_BVH_LOG set at all (summaries)

        bool intercept() const noexcept { return native || log; }
    };

    // From config() (AME_RT_NATIVE, AME_BVH_LOG).
    Settings settings() noexcept;

    inline constexpr const char* kDllName = "XboxBvhBuilder.dll";
    // The package copy, kept loadable for call-through (HleRegistry::keepPackageOriginal).
    inline constexpr const char* kOriginalAlias = "XboxBvhBuilder.ame-original.dll";
} // namespace ame::xbox::d3d12::bvh_builder
