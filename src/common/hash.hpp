#pragma once

// 64-bit FNV-1a, used for cache keys and program hashes; the seed and byte order are stable.

#include <cstddef>
#include <cstdint>
#include <span>

namespace ame
{
    inline constexpr uint64_t kFnv1aSeed = 0xCBF29CE484222325ull;

    inline uint64_t fnv1a(const void* data, size_t size, uint64_t h = kFnv1aSeed) noexcept
    {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < size; ++i)
        {
            h = (h ^ p[i]) * 0x100000001B3ull;
        }
        return h;
    }

    // Hashes each word's bytes least significant first, i.e. the little-endian encoding on any host.
    inline uint64_t fnv1a(std::span<const uint32_t> words, uint64_t h = kFnv1aSeed) noexcept
    {
        for (const uint32_t w : words)
        {
            for (int b = 0; b < 4; ++b)
            {
                h = (h ^ ((w >> (8 * b)) & 0xFFu)) * 0x100000001B3ull;
            }
        }
        return h;
    }
} // namespace ame
