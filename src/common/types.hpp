#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// Guest code always uses the Microsoft x64 calling convention. Select the ABI spelling
// from the compiler rather than the host OS so platform-specific conditionals stay out of
// shared headers.
#if defined(_MSC_VER)
#define AME_WINABI __stdcall
#else
#define AME_WINABI __attribute__((ms_abi))
#endif

namespace ame
{
    constexpr uint64_t kPageSize = 0x1000;
    constexpr uint64_t kAllocGranularity = 0x10000;

    constexpr uint64_t alignDown(uint64_t value, uint64_t alignment) noexcept
    {
        return value & ~(alignment - 1);
    }

    constexpr uint64_t alignUp(uint64_t value, uint64_t alignment) noexcept
    {
        return (value + alignment - 1) & ~(alignment - 1);
    }
} // namespace ame
