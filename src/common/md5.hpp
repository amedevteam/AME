#pragma once

// Incremental MD5 (RFC 1321), used for persistent cache keys only.

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>
#include <type_traits>

namespace ame
{
    using Md5Digest = std::array<uint8_t, 16>;

    class Md5
    {
      public:
        Md5& update(const void* data, size_t size) noexcept
        {
            const auto* p = static_cast<const uint8_t*>(data);
            const size_t used = static_cast<size_t>(length_ % 64);
            length_ += size;
            if (used != 0)
            {
                const size_t take = std::min(size, 64 - used);
                std::memcpy(buffer_.data() + used, p, take);
                p += take;
                size -= take;
                if (used + take < 64)
                {
                    return *this;
                }
                block(buffer_.data());
            }
            for (; size >= 64; p += 64, size -= 64)
            {
                block(p);
            }
            std::memcpy(buffer_.data(), p, size);
            return *this;
        }

        Md5& update(std::span<const uint8_t> bytes) noexcept
        {
            return update(bytes.data(), bytes.size());
        }

        Md5& update(std::string_view s) noexcept
        {
            return update(s.data(), s.size());
        }

        // Little-endian bytes of a trivially copyable value (all ame hosts are little-endian).
        template <class T>
        Md5& updateValue(const T& value) noexcept
        {
            static_assert(std::is_trivially_copyable_v<T>);
            return update(&value, sizeof(T));
        }

        Md5Digest finish() noexcept
        {
            const uint64_t bits = length_ * 8;
            static constexpr uint8_t kPad[64] = {0x80};
            const size_t used = static_cast<size_t>(length_ % 64);
            update(kPad, used < 56 ? 56 - used : 120 - used);
            uint8_t tail[8];
            for (int i = 0; i < 8; ++i)
            {
                tail[i] = static_cast<uint8_t>(bits >> (8 * i));
            }
            update(tail, sizeof(tail));
            Md5Digest out{};
            for (size_t i = 0; i < 4; ++i)
            {
                for (size_t b = 0; b < 4; ++b)
                {
                    out[i * 4 + b] = static_cast<uint8_t>(state_[i] >> (8 * b));
                }
            }
            return out;
        }

        static Md5Digest of(const void* data, size_t size) noexcept
        {
            return Md5{}.update(data, size).finish();
        }

      private:
        static constexpr std::array<uint32_t, 64> kSine = {
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
            0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
            0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
            0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
            0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
            0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
            0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
            0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
        };
        static constexpr std::array<int, 16> kShift = {7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21};

        void block(const uint8_t* m) noexcept
        {
            uint32_t x[16];
            for (size_t i = 0; i < 16; ++i)
            {
                x[i] = uint32_t{m[i * 4]} | uint32_t{m[i * 4 + 1]} << 8 | uint32_t{m[i * 4 + 2]} << 16 |
                       uint32_t{m[i * 4 + 3]} << 24;
            }
            uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
            for (size_t i = 0; i < 64; ++i)
            {
                uint32_t f;
                size_t k;
                switch (i / 16)
                {
                case 0: f = (b & c) | (~b & d); k = i; break;
                case 1: f = (b & d) | (c & ~d); k = (5 * i + 1) % 16; break;
                case 2: f = b ^ c ^ d; k = (3 * i + 5) % 16; break;
                default: f = c ^ (b | ~d); k = (7 * i) % 16; break;
                }
                const uint32_t rotated = std::rotl(a + f + x[k] + kSine[i], kShift[(i / 16) * 4 + i % 4]);
                a = d;
                d = c;
                c = b;
                b += rotated;
            }
            state_[0] += a;
            state_[1] += b;
            state_[2] += c;
            state_[3] += d;
        }

        std::array<uint32_t, 4> state_{0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
        std::array<uint8_t, 64> buffer_{};
        uint64_t length_{0};
    };
} // namespace ame
