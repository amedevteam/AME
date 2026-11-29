// Multi-threaded CPU block-slab detiler for Xbox Series / GFX10 tiled textures.

#include "xbox/d3d12/cpu_detile.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace ame::xbox::d3d12
{
    namespace
    {
        constexpr size_t kInlineMaxTasks = 4;
        constexpr uint64_t kInlineMaxBytes = 256ull << 10;
        constexpr uint64_t kSplitMinTaskBytes = 256ull << 10;
        constexpr uint64_t kSplitLargeBatchMinBytes = 1ull << 20;
        constexpr uint64_t kTargetSliceBytes = 256ull << 10;
        constexpr uint32_t kMaxSlicesPerTask = 64;
        constexpr size_t kPatternCacheSize = 16;

        constexpr uint64_t alignUp4(uint64_t v) noexcept
        {
            return (v + 3u) & ~uint64_t{3};
        }

        bool isValidTask(const CpuDetileTask& task) noexcept
        {
            if (!task.src || !task.dst || !task.pattern)
            {
                return false;
            }
            if (!std::has_single_bit(task.bpe) || task.bpe > 16u)
            {
                return false;
            }
            if (task.width == 0 || task.height == 0 || task.depth == 0 || task.layers == 0)
            {
                return false;
            }
            const SwizzlePattern& sp = *task.pattern;
            if (sp.s_bits != 0 || sp.block_bits == 0 || sp.block_bits > SwizzlePattern::kAxisBits)
            {
                return false;
            }
            if (sp.x_bits > SwizzlePattern::kAxisBits || sp.y_bits > SwizzlePattern::kAxisBits ||
                sp.z_bits > SwizzlePattern::kAxisBits)
            {
                return false;
            }
            const uint64_t min_row_bytes = uint64_t{task.width} * task.bpe;
            if (task.dst_row_bytes != 0 && uint64_t{task.dst_row_bytes} < min_row_bytes)
            {
                return false;
            }
            return true;
        }

        bool patternEqual(const SwizzlePattern& a, const SwizzlePattern& b) noexcept
        {
            return a.block_bits == b.block_bits && a.x_bits == b.x_bits && a.y_bits == b.y_bits &&
                   a.z_bits == b.z_bits && a.s_bits == b.s_bits && a.x_offset == b.x_offset &&
                   a.y_offset == b.y_offset && a.z_offset == b.z_offset && a.s_offset == b.s_offset;
        }

        void buildXorLut8(std::array<uint16_t, 256>& lut, const uint16_t* offsets) noexcept
        {
            lut[0] = 0;
            for (uint32_t b = 0; b < 8u; ++b)
            {
                const uint16_t off = offsets[b];
                const uint32_t half = 1u << b;
                for (uint32_t i = 0; i < half; ++i)
                {
                    lut[half + i] = static_cast<uint16_t>(lut[i] ^ off);
                }
            }
        }

        // Precomputed XOR LUTs and static properties for one (SwizzlePattern, bpe) pair.
        struct PreparedPattern
        {
            SwizzlePattern pattern{};
            uint32_t bpe{4};
            uint32_t run_bits{0};
            uint32_t run_elems{1};
            uint32_t run_bytes{4};
            bool has_outer_x{false};
            bool has_outer_y{false};
            bool has_outer_z{false};
            bool offsets_within_block{false};
            bool bijective_full_block{false};
            std::array<uint16_t, 256> x_lo{};
            std::array<uint16_t, 256> x_hi{};
            std::array<uint16_t, 256> y_lo{};
            std::array<uint16_t, 256> y_hi{};
            std::array<uint16_t, 256> z_lo{};
            std::array<uint16_t, 256> z_hi{};

            uint32_t evalOuterX(uint32_t bx) const noexcept
            {
                const uint32_t s = (bx << pattern.x_bits) & 0xFFFFu;
                return uint32_t{x_lo[s & 0xFFu]} ^ uint32_t{x_hi[s >> 8]};
            }

            uint32_t evalOuterY(uint32_t by) const noexcept
            {
                const uint32_t s = (by << pattern.y_bits) & 0xFFFFu;
                return uint32_t{y_lo[s & 0xFFu]} ^ uint32_t{y_hi[s >> 8]};
            }

            uint32_t evalOuterZ(uint32_t bz) const noexcept
            {
                const uint32_t s = (bz << pattern.z_bits) & 0xFFFFu;
                return uint32_t{z_lo[s & 0xFFu]} ^ uint32_t{z_hi[s >> 8]};
            }
        };

        bool checkInnerBijective(const SwizzlePattern& sp, uint32_t bpe, uint32_t all_or) noexcept
        {
            const uint32_t block_size = 1u << sp.block_bits;
            const uint32_t dim_bits = sp.x_bits + sp.y_bits + sp.z_bits;
            if (dim_bits > SwizzlePattern::kAxisBits)
            {
                return false;
            }
            if ((uint64_t{bpe} << dim_bits) != uint64_t{block_size})
            {
                return false;
            }
            // All offsets (including outer-block XOR bits) must stay element-aligned inside the block so that
            // XORing with any constant block_xor remains a bijection over {0, bpe, ..., block_size - bpe}.
            if ((all_or & (bpe - 1u)) != 0 || all_or >= block_size)
            {
                return false;
            }

            std::array<uint16_t, 16> basis{};
            auto insert_vec = [&](uint16_t v) -> bool {
                for (uint32_t bit = 0; bit < 16u; ++bit)
                {
                    if ((v >> bit) & 1u)
                    {
                        if (basis[bit] == 0)
                        {
                            basis[bit] = v;
                            return true;
                        }
                        v = static_cast<uint16_t>(v ^ basis[bit]);
                    }
                }
                return false;
            };

            for (uint32_t b = 0; b < sp.x_bits; ++b)
            {
                if (!insert_vec(sp.x_offset[b]))
                {
                    return false;
                }
            }
            for (uint32_t b = 0; b < sp.y_bits; ++b)
            {
                if (!insert_vec(sp.y_offset[b]))
                {
                    return false;
                }
            }
            for (uint32_t b = 0; b < sp.z_bits; ++b)
            {
                if (!insert_vec(sp.z_offset[b]))
                {
                    return false;
                }
            }
            return true;
        }

        void preparePattern(PreparedPattern& out, const SwizzlePattern& sp, uint32_t bpe) noexcept
        {
            out.pattern = sp;
            out.bpe = bpe;

            buildXorLut8(out.x_lo, sp.x_offset.data());
            buildXorLut8(out.x_hi, sp.x_offset.data() + 8);
            buildXorLut8(out.y_lo, sp.y_offset.data());
            buildXorLut8(out.y_hi, sp.y_offset.data() + 8);
            buildXorLut8(out.z_lo, sp.z_offset.data());
            buildXorLut8(out.z_hi, sp.z_offset.data() + 8);

            uint32_t outer_x_or = 0;
            uint32_t outer_y_or = 0;
            uint32_t outer_z_or = 0;
            for (uint32_t b = sp.x_bits; b < SwizzlePattern::kAxisBits; ++b)
            {
                outer_x_or |= sp.x_offset[b];
            }
            for (uint32_t b = sp.y_bits; b < SwizzlePattern::kAxisBits; ++b)
            {
                outer_y_or |= sp.y_offset[b];
            }
            for (uint32_t b = sp.z_bits; b < SwizzlePattern::kAxisBits; ++b)
            {
                outer_z_or |= sp.z_offset[b];
            }
            out.has_outer_x = outer_x_or != 0;
            out.has_outer_y = outer_y_or != 0;
            out.has_outer_z = outer_z_or != 0;

            uint32_t yz_or = 0;
            for (uint32_t b = 0; b < SwizzlePattern::kAxisBits; ++b)
            {
                yz_or |= uint32_t{sp.y_offset[b]} | uint32_t{sp.z_offset[b]};
            }
            std::array<uint32_t, SwizzlePattern::kAxisBits + 1> x_suffix_or{};
            for (uint32_t b = SwizzlePattern::kAxisBits; b > 0; --b)
            {
                x_suffix_or[b - 1] = x_suffix_or[b] | sp.x_offset[b - 1];
            }

            const uint32_t all_or = yz_or | x_suffix_or[0];
            const uint32_t block_size = 1u << sp.block_bits;
            out.offsets_within_block = (all_or < block_size) && (all_or + bpe <= block_size);
            out.bijective_full_block = checkInnerBijective(sp, bpe, all_or);

            // Longest contiguous horizontal run along x:
            //   1. sp.x_offset[b] == (bpe << b) for all b in [0, r)
            //   2. No other axis bit or higher x bit toggles any byte-offset bit in [bpe_log2, bpe_log2 + r),
            //      ensuring (base ^ (k * bpe)) == (base + k * bpe) for all k in [0, 2^r).
            const uint32_t bpe_log2 = static_cast<uint32_t>(std::countr_zero(bpe));
            uint32_t run_bits = 0;
            while (run_bits < sp.x_bits)
            {
                const uint32_t expected = bpe << run_bits;
                if (sp.x_offset[run_bits] != expected)
                {
                    break;
                }
                const uint32_t next_r = run_bits + 1u;
                const uint32_t run_byte_mask = ((1u << next_r) - 1u) << bpe_log2;
                const uint32_t other_or = yz_or | x_suffix_or[next_r];
                if ((other_or & run_byte_mask) != 0)
                {
                    break;
                }
                run_bits = next_r;
            }
            out.run_bits = run_bits;
            out.run_elems = 1u << run_bits;
            out.run_bytes = bpe << run_bits;
        }

        // Lock-free per-thread 2-way set-associative cache keyed by exact (SwizzlePattern value, bpe).
        const PreparedPattern& getPreparedPattern(const SwizzlePattern& sp, uint32_t bpe) noexcept
        {
            struct Slot
            {
                bool valid{false};
                PreparedPattern prep{};
            };
            struct ThreadCache
            {
                std::array<Slot, kPatternCacheSize> slots{};
                uint32_t evict_toggle{0};
            };

            thread_local ThreadCache cache{};

            uint64_t h = (uint64_t{bpe} * 0x9E3779B97F4A7C15ull) ^ (uint64_t{sp.block_bits} << 8) ^
                         (uint64_t{sp.x_bits} << 16) ^ (uint64_t{sp.y_bits} << 24) ^ (uint64_t{sp.z_bits} << 32) ^
                         (uint64_t{sp.x_offset[0]} << 40) ^ (uint64_t{sp.y_offset[0]} << 48) ^
                         (uint64_t{sp.x_offset[sp.x_bits < 16 ? sp.x_bits : 15]} << 12);
            h ^= h >> 33;
            h *= 0xFF51AFD7ED558CCDull;
            const size_t set_base = static_cast<size_t>((h >> 32) & (kPatternCacheSize - 2u));

            for (size_t way = 0; way < 2u; ++way)
            {
                Slot& slot = cache.slots[set_base + way];
                if (slot.valid && slot.prep.bpe == bpe && patternEqual(slot.prep.pattern, sp))
                {
                    return slot.prep;
                }
            }

            size_t victim = set_base;
            if (cache.slots[set_base].valid)
            {
                if (!cache.slots[set_base + 1u].valid)
                {
                    victim = set_base + 1u;
                }
                else
                {
                    victim = set_base + (cache.evict_toggle++ & 1u);
                }
            }
            Slot& dst = cache.slots[victim];
            preparePattern(dst.prep, sp, bpe);
            dst.valid = true;
            return dst.prep;
        }

        // Fast early-exit all-zero test over contiguous bytes (AVX2 128-byte unrolled OR reduction).
        bool isRangeAllZero(const uint8_t* data, size_t size) noexcept
        {
            size_t i = 0;
#if defined(__AVX2__)
            while (i + 128u <= size)
            {
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 32));
                const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 64));
                const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i + 96));
                const __m256i acc = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
                if (!_mm256_testz_si256(acc, acc))
                {
                    return false;
                }
                i += 128u;
            }
            while (i + 32u <= size)
            {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i));
                if (!_mm256_testz_si256(v, v))
                {
                    return false;
                }
                i += 32u;
            }
#endif
            while (i + 32u <= size)
            {
                uint64_t a, b, c, d;
                std::memcpy(&a, data + i, 8);
                std::memcpy(&b, data + i + 8, 8);
                std::memcpy(&c, data + i + 16, 8);
                std::memcpy(&d, data + i + 24, 8);
                if ((a | b | c | d) != 0)
                {
                    return false;
                }
                i += 32u;
            }
            while (i + 8u <= size)
            {
                uint64_t a;
                std::memcpy(&a, data + i, 8);
                if (a != 0)
                {
                    return false;
                }
                i += 8u;
            }
            uint8_t tail = 0;
            for (; i < size; ++i)
            {
                tail |= data[i];
            }
            return tail == 0;
        }

        template <uint32_t kBytes>
        uint64_t copyFixedAndOr(uint8_t* dst, const uint8_t* src) noexcept
        {
            if constexpr (kBytes == 1)
            {
                const uint8_t v = *src;
                *dst = v;
                return v;
            }
            else if constexpr (kBytes == 2)
            {
                uint16_t v;
                std::memcpy(&v, src, 2);
                std::memcpy(dst, &v, 2);
                return v;
            }
            else if constexpr (kBytes == 4)
            {
                uint32_t v;
                std::memcpy(&v, src, 4);
                std::memcpy(dst, &v, 4);
                return v;
            }
            else if constexpr (kBytes == 8)
            {
                uint64_t v;
                std::memcpy(&v, src, 8);
                std::memcpy(dst, &v, 8);
                return v;
            }
            else if constexpr (kBytes == 16)
            {
                uint64_t v0, v1;
                std::memcpy(&v0, src, 8);
                std::memcpy(&v1, src + 8, 8);
                std::memcpy(dst, &v0, 8);
                std::memcpy(dst + 8, &v1, 8);
                return v0 | v1;
            }
            else if constexpr (kBytes == 32)
            {
#if defined(__AVX2__)
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), v);
                return _mm256_testz_si256(v, v) ? 0u : 1u;
#else
                uint64_t v0, v1, v2, v3;
                std::memcpy(&v0, src, 8);
                std::memcpy(&v1, src + 8, 8);
                std::memcpy(&v2, src + 16, 8);
                std::memcpy(&v3, src + 24, 8);
                std::memcpy(dst, &v0, 8);
                std::memcpy(dst + 8, &v1, 8);
                std::memcpy(dst + 16, &v2, 8);
                std::memcpy(dst + 24, &v3, 8);
                return v0 | v1 | v2 | v3;
#endif
            }
            else if constexpr (kBytes == 64)
            {
#if defined(__AVX2__)
                const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
                const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), v0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32), v1);
                const __m256i acc = _mm256_or_si256(v0, v1);
                return _mm256_testz_si256(acc, acc) ? 0u : 1u;
#else
                uint64_t acc = 0;
                for (size_t off = 0; off < 64u; off += 8u)
                {
                    uint64_t v;
                    std::memcpy(&v, src + off, 8);
                    std::memcpy(dst + off, &v, 8);
                    acc |= v;
                }
                return acc;
#endif
            }
        }

        void zeroBlockDst(uint8_t* dst_layer_base, uint64_t dst_depth_bytes, uint64_t dst_row_bytes,
                          uint32_t gz_begin, uint32_t gz_end, uint32_t gy_begin, uint32_t gy_end,
                          uint64_t dst_x_off, uint64_t row_span_bytes) noexcept
        {
            if (dst_x_off == 0 && row_span_bytes == dst_row_bytes)
            {
                const uint64_t slice_span = uint64_t{gy_end - gy_begin} * dst_row_bytes;
                if (gy_begin == 0 && slice_span == dst_depth_bytes)
                {
                    std::memset(dst_layer_base + uint64_t{gz_begin} * dst_depth_bytes, 0,
                                uint64_t{gz_end - gz_begin} * dst_depth_bytes);
                    return;
                }
                for (uint32_t gz = gz_begin; gz < gz_end; ++gz)
                {
                    std::memset(dst_layer_base + uint64_t{gz} * dst_depth_bytes + uint64_t{gy_begin} * dst_row_bytes, 0,
                                slice_span);
                }
                return;
            }
            for (uint32_t gz = gz_begin; gz < gz_end; ++gz)
            {
                uint8_t* row =
                    dst_layer_base + uint64_t{gz} * dst_depth_bytes + uint64_t{gy_begin} * dst_row_bytes + dst_x_off;
                for (uint32_t gy = gy_begin; gy < gy_end; ++gy, row += dst_row_bytes)
                {
                    std::memset(row, 0, row_span_bytes);
                }
            }
        }

        template <uint32_t kRunBytes, bool kTrackZero, bool kWideX>
        bool detileBlockFastImpl(const PreparedPattern& prep, const uint8_t* blk_src, uint32_t block_xor,
                                 uint8_t* dst_layer_base, uint64_t dst_depth_bytes, uint64_t dst_row_bytes,
                                 uint32_t tail_x, uint32_t tail_y, uint32_t tail_z,
                                 uint32_t sz0, uint32_t sz1, uint32_t sy0, uint32_t sy1,
                                 uint32_t sx0, uint32_t sx1) noexcept
        {
            const SwizzlePattern& sp = prep.pattern;
            const uint32_t bpe = prep.bpe;
            const uint32_t x_mask = (1u << sp.x_bits) - 1u;
            const uint32_t y_mask = (1u << sp.y_bits) - 1u;
            const uint32_t z_mask = (1u << sp.z_bits) - 1u;
            const uint32_t run_elems = prep.run_elems;
            const uint32_t run_mask = run_elems - 1u;
            const uint32_t run_bytes = prep.run_bytes;
            const uint16_t* const x_lo = prep.x_lo.data();
            const uint16_t* const x_hi = prep.x_hi.data();
            const uint16_t* const y_lo = prep.y_lo.data();
            const uint16_t* const y_hi = prep.y_hi.data();
            const uint16_t* const z_lo = prep.z_lo.data();
            const uint16_t* const z_hi = prep.z_hi.data();
            const bool wide_y = sp.y_bits > 8u;
            const bool wide_z = sp.z_bits > 8u;

            const uint32_t ix_start = sx0 & x_mask;
            const uint32_t ix_end = ix_start + (sx1 - sx0);
            const uint64_t dst_x_off = uint64_t{sx0 - tail_x} * bpe;

            auto x_offset_at = [&](uint32_t ix) noexcept -> uint32_t {
                if constexpr (kWideX)
                {
                    return uint32_t{x_lo[ix & 0xFFu]} ^ uint32_t{x_hi[ix >> 8]};
                }
                else
                {
                    return x_lo[ix];
                }
            };

            uint64_t nonzero_acc = 0;

            for (uint32_t sz = sz0; sz < sz1; ++sz)
            {
                const uint32_t iz = sz & z_mask;
                const uint32_t z_xor = block_xor ^ uint32_t{z_lo[iz & 0xFFu]} ^ (wide_z ? uint32_t{z_hi[iz >> 8]} : 0u);
                uint8_t* dst_row = dst_layer_base + uint64_t{sz - tail_z} * dst_depth_bytes +
                                   uint64_t{sy0 - tail_y} * dst_row_bytes + dst_x_off;

                for (uint32_t sy = sy0; sy < sy1; ++sy, dst_row += dst_row_bytes)
                {
                    const uint32_t iy = sy & y_mask;
                    const uint32_t row_xor =
                        z_xor ^ uint32_t{y_lo[iy & 0xFFu]} ^ (wide_y ? uint32_t{y_hi[iy >> 8]} : 0u);

                    uint8_t* dst_p = dst_row;
                    uint32_t ix = ix_start;

                    // Phase 1: Unaligned leading elements up to the next run_elems boundary.
                    if (const uint32_t rem_align = ix & run_mask; rem_align != 0)
                    {
                        const uint32_t take = std::min(run_elems - rem_align, ix_end - ix);
                        const uint32_t off = row_xor ^ x_offset_at(ix);
                        const size_t nbytes = size_t{take} * bpe;
                        std::memcpy(dst_p, blk_src + off, nbytes);
                        if constexpr (kTrackZero)
                        {
                            if (nonzero_acc == 0 && !isRangeAllZero(blk_src + off, nbytes))
                            {
                                nonzero_acc = 1u;
                            }
                        }
                        ix += take;
                        dst_p += nbytes;
                    }

                    // Phase 2: Main aligned contiguous runs.
                    while (ix + run_elems <= ix_end)
                    {
                        const uint32_t off = row_xor ^ x_offset_at(ix);
                        if constexpr (kRunBytes > 0)
                        {
                            if constexpr (kTrackZero)
                            {
                                nonzero_acc |= copyFixedAndOr<kRunBytes>(dst_p, blk_src + off);
                            }
                            else
                            {
                                std::memcpy(dst_p, blk_src + off, kRunBytes);
                            }
                            dst_p += kRunBytes;
                        }
                        else
                        {
                            std::memcpy(dst_p, blk_src + off, run_bytes);
                            if constexpr (kTrackZero)
                            {
                                if (nonzero_acc == 0 && !isRangeAllZero(blk_src + off, run_bytes))
                                {
                                    nonzero_acc = 1u;
                                }
                            }
                            dst_p += run_bytes;
                        }
                        ix += run_elems;
                    }

                    // Phase 3: Trailing partial run.
                    if (ix < ix_end)
                    {
                        const uint32_t take = ix_end - ix;
                        const uint32_t off = row_xor ^ x_offset_at(ix);
                        const size_t nbytes = size_t{take} * bpe;
                        std::memcpy(dst_p, blk_src + off, nbytes);
                        if constexpr (kTrackZero)
                        {
                            if (nonzero_acc == 0 && !isRangeAllZero(blk_src + off, nbytes))
                            {
                                nonzero_acc = 1u;
                            }
                        }
                    }
                }
            }

            return nonzero_acc != 0;
        }

        template <bool kTrackZero>
        bool detileBlockFastDispatch(const PreparedPattern& prep, const uint8_t* blk_src, uint32_t block_xor,
                                     uint8_t* dst_layer_base, uint64_t dst_depth_bytes, uint64_t dst_row_bytes,
                                     uint32_t tail_x, uint32_t tail_y, uint32_t tail_z,
                                     uint32_t sz0, uint32_t sz1, uint32_t sy0, uint32_t sy1,
                                     uint32_t sx0, uint32_t sx1) noexcept
        {
            if (prep.pattern.x_bits > 8u)
            {
                return detileBlockFastImpl<0, kTrackZero, true>(prep, blk_src, block_xor, dst_layer_base,
                                                                dst_depth_bytes, dst_row_bytes, tail_x, tail_y, tail_z,
                                                                sz0, sz1, sy0, sy1, sx0, sx1);
            }
            switch (prep.run_bytes)
            {
            case 64:
                return detileBlockFastImpl<64, kTrackZero, false>(prep, blk_src, block_xor, dst_layer_base,
                                                                  dst_depth_bytes, dst_row_bytes, tail_x, tail_y,
                                                                  tail_z, sz0, sz1, sy0, sy1, sx0, sx1);
            case 32:
                return detileBlockFastImpl<32, kTrackZero, false>(prep, blk_src, block_xor, dst_layer_base,
                                                                  dst_depth_bytes, dst_row_bytes, tail_x, tail_y,
                                                                  tail_z, sz0, sz1, sy0, sy1, sx0, sx1);
            case 16:
                return detileBlockFastImpl<16, kTrackZero, false>(prep, blk_src, block_xor, dst_layer_base,
                                                                  dst_depth_bytes, dst_row_bytes, tail_x, tail_y,
                                                                  tail_z, sz0, sz1, sy0, sy1, sx0, sx1);
            case 8:
                return detileBlockFastImpl<8, kTrackZero, false>(prep, blk_src, block_xor, dst_layer_base,
                                                                 dst_depth_bytes, dst_row_bytes, tail_x, tail_y, tail_z,
                                                                 sz0, sz1, sy0, sy1, sx0, sx1);
            case 4:
                return detileBlockFastImpl<4, kTrackZero, false>(prep, blk_src, block_xor, dst_layer_base,
                                                                 dst_depth_bytes, dst_row_bytes, tail_x, tail_y, tail_z,
                                                                 sz0, sz1, sy0, sy1, sx0, sx1);
            case 2:
                return detileBlockFastImpl<2, kTrackZero, false>(prep, blk_src, block_xor, dst_layer_base,
                                                                 dst_depth_bytes, dst_row_bytes, tail_x, tail_y, tail_z,
                                                                 sz0, sz1, sy0, sy1, sx0, sx1);
            case 1:
                return detileBlockFastImpl<1, kTrackZero, false>(prep, blk_src, block_xor, dst_layer_base,
                                                                 dst_depth_bytes, dst_row_bytes, tail_x, tail_y, tail_z,
                                                                 sz0, sz1, sy0, sy1, sx0, sx1);
            default:
                return detileBlockFastImpl<0, kTrackZero, false>(prep, blk_src, block_xor, dst_layer_base,
                                                                 dst_depth_bytes, dst_row_bytes, tail_x, tail_y, tail_z,
                                                                 sz0, sz1, sy0, sy1, sx0, sx1);
            }
        }

        // Safe per-element bounds-checked fallback when a block extends past task.src_limit.
        bool detileBlockChecked(const CpuDetileTask& task, const PreparedPattern& prep,
                                uint64_t block_off, uint32_t block_xor,
                                uint8_t* dst_layer_base, uint64_t dst_depth_bytes, uint64_t dst_row_bytes,
                                uint32_t sz0, uint32_t sz1, uint32_t sy0, uint32_t sy1,
                                uint32_t sx0, uint32_t sx1, bool track_zero) noexcept
        {
            const SwizzlePattern& sp = prep.pattern;
            const uint32_t bpe = task.bpe;
            const uint32_t x_mask = (1u << sp.x_bits) - 1u;
            const uint32_t y_mask = (1u << sp.y_bits) - 1u;
            const uint32_t z_mask = (1u << sp.z_bits) - 1u;
            const bool wide_x = sp.x_bits > 8u;
            const bool wide_y = sp.y_bits > 8u;
            const bool wide_z = sp.z_bits > 8u;
            const uint32_t ix_start = sx0 & x_mask;
            const uint32_t ix_end = ix_start + (sx1 - sx0);
            const uint64_t dst_x_off = uint64_t{sx0 - task.tail_x} * bpe;

            bool any_nonzero = false;

            for (uint32_t sz = sz0; sz < sz1; ++sz)
            {
                const uint32_t iz = sz & z_mask;
                const uint32_t z_xor = block_xor ^ uint32_t{prep.z_lo[iz & 0xFFu]} ^
                                       (wide_z ? uint32_t{prep.z_hi[iz >> 8]} : 0u);
                uint8_t* dst_row = dst_layer_base + uint64_t{sz - task.tail_z} * dst_depth_bytes +
                                   uint64_t{sy0 - task.tail_y} * dst_row_bytes + dst_x_off;

                for (uint32_t sy = sy0; sy < sy1; ++sy, dst_row += dst_row_bytes)
                {
                    const uint32_t iy = sy & y_mask;
                    const uint32_t row_xor = z_xor ^ uint32_t{prep.y_lo[iy & 0xFFu]} ^
                                             (wide_y ? uint32_t{prep.y_hi[iy >> 8]} : 0u);
                    uint8_t* dst_p = dst_row;

                    for (uint32_t ix = ix_start; ix < ix_end; ++ix, dst_p += bpe)
                    {
                        const uint32_t x_xor = uint32_t{prep.x_lo[ix & 0xFFu]} ^
                                               (wide_x ? uint32_t{prep.x_hi[ix >> 8]} : 0u);
                        const uint64_t s = block_off + uint64_t{row_xor ^ x_xor};
                        if (s <= task.src_limit && uint64_t{bpe} <= task.src_limit - s)
                        {
                            std::memcpy(dst_p, task.src + s, bpe);
                            if (track_zero && !isRangeAllZero(task.src + s, bpe))
                            {
                                any_nonzero = true;
                                track_zero = false;
                            }
                        }
                        else
                        {
                            std::memset(dst_p, 0, bpe);
                        }
                    }
                }
            }
            return any_nonzero;
        }

        // Detiles a disjoint [layer_begin, layer_end) x [bz_begin, bz_end) x [by_begin, by_end) block-slab region.
        // Returns true if every copied element in this region was zero.
        bool detileMipRange(const CpuDetileTask& task, const PreparedPattern& prep,
                            uint32_t layer_begin, uint32_t layer_end,
                            uint32_t bz_begin, uint32_t bz_end,
                            uint32_t by_begin, uint32_t by_end) noexcept
        {
            const SwizzlePattern& sp = prep.pattern;
            const uint32_t bpe = task.bpe;
            const uint32_t block_bits = sp.block_bits;
            const uint32_t block_size = 1u << block_bits;
            const uint32_t x_bits = sp.x_bits;
            const uint32_t y_bits = sp.y_bits;
            const uint32_t z_bits = sp.z_bits;
            const uint32_t block_w = 1u << x_bits;
            const uint32_t block_h = 1u << y_bits;
            const uint32_t block_d = 1u << z_bits;
            const uint32_t pitch_blocks = task.pitch_elements >> x_bits;

            const uint64_t min_row_bytes = uint64_t{task.width} * bpe;
            const uint64_t dst_row_bytes = task.dst_row_bytes ? uint64_t{task.dst_row_bytes} : alignUp4(min_row_bytes);
            const uint64_t dst_depth_bytes =
                task.dst_depth_bytes ? uint64_t{task.dst_depth_bytes} : dst_row_bytes * task.height;
            const uint64_t dst_slice_bytes =
                task.dst_slice_bytes ? uint64_t{task.dst_slice_bytes} : dst_depth_bytes * task.depth;
            const uint64_t pad_end = std::min<uint64_t>(dst_row_bytes, alignUp4(min_row_bytes));
            const uint64_t pad_bytes = pad_end > min_row_bytes ? (pad_end - min_row_bytes) : 0u;

            const uint64_t sx_start = task.tail_x;
            const uint64_t sx_end = uint64_t{task.tail_x} + task.width;
            const uint64_t sy_start = task.tail_y;
            const uint64_t sy_end = uint64_t{task.tail_y} + task.height;
            const uint64_t sz_start = task.tail_z;
            const uint64_t sz_end = uint64_t{task.tail_z} + task.depth;

            const uint32_t bx_begin = static_cast<uint32_t>(sx_start >> x_bits);
            const uint32_t bx_end = static_cast<uint32_t>((sx_end - 1u) >> x_bits) + 1u;

            bool any_nonzero = false;

            for (uint32_t layer = layer_begin; layer < layer_end; ++layer)
            {
                uint8_t* const dst_layer_base = task.dst + uint64_t{layer} * dst_slice_bytes;

                for (uint32_t bz = bz_begin; bz < bz_end; ++bz)
                {
                    const uint32_t sz0 = static_cast<uint32_t>(std::max<uint64_t>(sz_start, uint64_t{bz} << z_bits));
                    const uint32_t sz1 =
                        static_cast<uint32_t>(std::min<uint64_t>(sz_end, uint64_t{bz + 1u} << z_bits));
                    const uint32_t outer_z = prep.has_outer_z ? prep.evalOuterZ(bz) : 0u;
                    const uint64_t slice_src_base = uint64_t{layer + bz} * task.src_slice_bytes;

                    for (uint32_t by = by_begin; by < by_end; ++by)
                    {
                        const uint32_t sy0 =
                            static_cast<uint32_t>(std::max<uint64_t>(sy_start, uint64_t{by} << y_bits));
                        const uint32_t sy1 =
                            static_cast<uint32_t>(std::min<uint64_t>(sy_end, uint64_t{by + 1u} << y_bits));
                        const uint32_t outer_yz = outer_z ^ (prep.has_outer_y ? prep.evalOuterY(by) : 0u);
                        const uint64_t block_row_idx = uint64_t{by} * pitch_blocks;

                        for (uint32_t bx = bx_begin; bx < bx_end; ++bx)
                        {
                            const uint32_t sx0 =
                                static_cast<uint32_t>(std::max<uint64_t>(sx_start, uint64_t{bx} << x_bits));
                            const uint32_t sx1 =
                                static_cast<uint32_t>(std::min<uint64_t>(sx_end, uint64_t{bx + 1u} << x_bits));
                            const uint32_t block_xor = outer_yz ^ (prep.has_outer_x ? prep.evalOuterX(bx) : 0u);

                            const uint64_t block_off = slice_src_base + ((block_row_idx + bx) << block_bits);
                            const uint32_t x_count = sx1 - sx0;
                            const uint32_t y_count = sy1 - sy0;
                            const uint32_t z_count = sz1 - sz0;
                            const uint64_t gx0 = sx0 - task.tail_x;

                            if (block_off >= task.src_limit)
                            {
                                zeroBlockDst(dst_layer_base, dst_depth_bytes, dst_row_bytes,
                                             sz0 - task.tail_z, sz1 - task.tail_z,
                                             sy0 - task.tail_y, sy1 - task.tail_y,
                                             gx0 * bpe, uint64_t{x_count} * bpe);
                                continue;
                            }

                            const bool block_in_bounds = prep.offsets_within_block &&
                                                         block_off <= task.src_limit &&
                                                         uint64_t{block_size} <= task.src_limit - block_off;
                            if (!block_in_bounds)
                            {
                                if (detileBlockChecked(task, prep, block_off, block_xor, dst_layer_base,
                                                       dst_depth_bytes, dst_row_bytes, sz0, sz1, sy0, sy1, sx0, sx1,
                                                       !any_nonzero))
                                {
                                    any_nonzero = true;
                                }
                                continue;
                            }

                            const uint8_t* const blk_src = task.src + block_off;
                            const uint64_t active_bytes = uint64_t{x_count} * y_count * z_count * bpe;
                            const bool full_block = prep.bijective_full_block && x_count == block_w &&
                                                    y_count == block_h && z_count == block_d;

                            // When at least half of this source tile is active, pre-scan with SIMD OR reduction:
                            // exits in ~2 ns on non-zero tiles, replaces scattered copies with memset on zero tiles.
                            if (full_block || active_bytes >= (block_size >> 1))
                            {
                                if (isRangeAllZero(blk_src, block_size))
                                {
                                    zeroBlockDst(dst_layer_base, dst_depth_bytes, dst_row_bytes,
                                                 sz0 - task.tail_z, sz1 - task.tail_z,
                                                 sy0 - task.tail_y, sy1 - task.tail_y,
                                                 gx0 * bpe, uint64_t{x_count} * bpe);
                                    continue;
                                }
                                if (full_block)
                                {
                                    any_nonzero = true;
                                }
                            }

                            if (any_nonzero)
                            {
                                detileBlockFastDispatch<false>(prep, blk_src, block_xor, dst_layer_base,
                                                               dst_depth_bytes, dst_row_bytes, task.tail_x, task.tail_y,
                                                               task.tail_z, sz0, sz1, sy0, sy1, sx0, sx1);
                            }
                            else
                            {
                                if (detileBlockFastDispatch<true>(prep, blk_src, block_xor, dst_layer_base,
                                                                  dst_depth_bytes, dst_row_bytes, task.tail_x,
                                                                  task.tail_y, task.tail_z, sz0, sz1, sy0, sy1, sx0,
                                                                  sx1))
                                {
                                    any_nonzero = true;
                                }
                            }
                        }

                        // Match detile.comp dword writes: zero trailing 1..3 padding bytes when (width * bpe) % 4 != 0.
                        if (pad_bytes != 0)
                        {
                            for (uint32_t sz = sz0; sz < sz1; ++sz)
                            {
                                uint8_t* const dst_z_base =
                                    dst_layer_base + uint64_t{sz - task.tail_z} * dst_depth_bytes;
                                for (uint32_t sy = sy0; sy < sy1; ++sy)
                                {
                                    std::memset(dst_z_base + uint64_t{sy - task.tail_y} * dst_row_bytes + min_row_bytes,
                                                0, pad_bytes);
                                }
                            }
                        }
                    }
                }
            }

            return !any_nonzero;
        }

        struct WorkSlice
        {
            uint32_t task_index{0};
            uint32_t layer_begin{0};
            uint32_t layer_end{0};
            uint32_t bz_begin{0};
            uint32_t bz_end{0};
            uint32_t by_begin{0};
            uint32_t by_end{0};
            bool whole_task{true};
        };

        struct SplitTaskRange
        {
            uint32_t task_index{0};
            uint32_t slice_begin{0};
            uint32_t slice_end{0};
        };
    } // namespace

    void detileMipCpu(CpuDetileTask& task) noexcept
    {
        if (!isValidTask(task))
        {
            task.all_zero = false;
            return;
        }
        const PreparedPattern& prep = getPreparedPattern(*task.pattern, task.bpe);
        const SwizzlePattern& sp = prep.pattern;

        const uint64_t sy_start = task.tail_y;
        const uint64_t sy_end = uint64_t{task.tail_y} + task.height;
        const uint64_t sz_start = task.tail_z;
        const uint64_t sz_end = uint64_t{task.tail_z} + task.depth;

        const uint32_t by_begin = static_cast<uint32_t>(sy_start >> sp.y_bits);
        const uint32_t by_end = static_cast<uint32_t>((sy_end - 1u) >> sp.y_bits) + 1u;
        const uint32_t bz_begin = static_cast<uint32_t>(sz_start >> sp.z_bits);
        const uint32_t bz_end = static_cast<uint32_t>((sz_end - 1u) >> sp.z_bits) + 1u;

        task.all_zero = detileMipRange(task, prep, 0u, task.layers, bz_begin, bz_end, by_begin, by_end);
    }

    struct CpuDetilePool::BatchState
    {
        CpuDetileTask* tasks{nullptr};
        const WorkSlice* slices{nullptr};
        uint8_t* slice_all_zero{nullptr};
        size_t split_slice_count{0};
        size_t item_count{0};
        std::atomic<size_t> next_item{0};
    };

    CpuDetilePool::CpuDetilePool(uint32_t worker_count)
    {
        if (worker_count == 0)
        {
            const uint32_t hw = std::thread::hardware_concurrency();
            worker_count_ = std::clamp(hw / 2u, 2u, 16u);
        }
        else
        {
            worker_count_ = std::clamp(worker_count, 1u, 64u);
        }
    }

    CpuDetilePool::~CpuDetilePool()
    {
        std::lock_guard batch_lock(batch_mutex_);
        if (workers_.empty())
        {
            return;
        }
        {
            std::lock_guard lock(state_mutex_);
            stopping_ = true;
        }
        work_cv_.notify_all();
        for (std::thread& t : workers_)
        {
            if (t.joinable())
            {
                t.join();
            }
        }
        workers_.clear();
    }

    void CpuDetilePool::ensureStarted()
    {
        if (!workers_.empty())
        {
            return;
        }
        workers_.reserve(worker_count_);
        for (uint32_t i = 0; i < worker_count_; ++i)
        {
            workers_.emplace_back([this] { workerMain(); });
        }
    }

    void CpuDetilePool::workerMain()
    {
        uint64_t seen_gen = 0;
        for (;;)
        {
            BatchState* batch = nullptr;
            {
                std::unique_lock lock(state_mutex_);
                work_cv_.wait(lock, [&] { return stopping_ || generation_ != seen_gen; });
                if (stopping_)
                {
                    return;
                }
                seen_gen = generation_;
                batch = active_batch_;
            }

            executeBatch(*batch);

            {
                std::lock_guard lock(state_mutex_);
                if (--workers_remaining_ == 0)
                {
                    done_cv_.notify_one();
                }
            }
        }
    }

    void CpuDetilePool::executeBatch(BatchState& batch) noexcept
    {
        const size_t total = batch.item_count;
        const size_t split_count = batch.split_slice_count;
        const size_t denom = size_t{worker_count_ + 1u} * 4u;

        for (;;)
        {
            const size_t cur = batch.next_item.load(std::memory_order_relaxed);
            if (cur >= total)
            {
                break;
            }
            size_t chunk = 1u;
            if (cur >= split_count && (total - cur) > 64u)
            {
                chunk = std::clamp<size_t>((total - cur) / denom, 1u, 32u);
            }
            const size_t begin = batch.next_item.fetch_add(chunk, std::memory_order_relaxed);
            if (begin >= total)
            {
                break;
            }
            const size_t end = std::min(begin + chunk, total);

            if (batch.slices == nullptr)
            {
                for (size_t i = begin; i < end; ++i)
                {
                    detileMipCpu(batch.tasks[i]);
                }
            }
            else
            {
                for (size_t i = begin; i < end; ++i)
                {
                    const WorkSlice& s = batch.slices[i];
                    CpuDetileTask& task = batch.tasks[s.task_index];
                    if (s.whole_task)
                    {
                        detileMipCpu(task);
                    }
                    else
                    {
                        const PreparedPattern& prep = getPreparedPattern(*task.pattern, task.bpe);
                        const bool all_zero = detileMipRange(task, prep, s.layer_begin, s.layer_end,
                                                             s.bz_begin, s.bz_end, s.by_begin, s.by_end);
                        batch.slice_all_zero[i] = all_zero ? 1u : 0u;
                    }
                }
            }
        }
    }

    void CpuDetilePool::runBatch(std::span<CpuDetileTask> tasks)
    {
        if (tasks.empty())
        {
            return;
        }

        uint64_t total_bytes = 0;
        uint64_t max_task_bytes = 0;
        for (const CpuDetileTask& t : tasks)
        {
            const uint64_t bytes = uint64_t{t.width} * t.height * t.depth * t.layers * t.bpe;
            total_bytes += bytes;
            max_task_bytes = std::max(max_task_bytes, bytes);
        }

        // Fast inline path for tiny batches: zero lock and zero thread wakeup overhead.
        if (tasks.size() < kInlineMaxTasks && total_bytes < kInlineMaxBytes)
        {
            for (CpuDetileTask& t : tasks)
            {
                detileMipCpu(t);
            }
            return;
        }

        std::lock_guard batch_lock(batch_mutex_);

        const uint32_t total_threads = worker_count_ + 1u;
        const uint64_t split_threshold =
            tasks.size() < size_t{total_threads} * 4u ? kSplitMinTaskBytes : kSplitLargeBatchMinBytes;

        std::vector<WorkSlice> slices;
        std::vector<WorkSlice> small_slices;
        std::vector<SplitTaskRange> split_ranges;
        std::vector<uint8_t> slice_all_zero;

        BatchState batch{};
        batch.tasks = tasks.data();

        if (max_task_bytes >= split_threshold)
        {
            const uint32_t max_slices = std::min(total_threads * 4u, kMaxSlicesPerTask);
            slices.reserve(tasks.size());
            small_slices.reserve(tasks.size());

            for (uint32_t idx = 0; idx < static_cast<uint32_t>(tasks.size()); ++idx)
            {
                const CpuDetileTask& t = tasks[idx];
                const uint64_t task_bytes = uint64_t{t.width} * t.height * t.depth * t.layers * t.bpe;
                if (task_bytes >= split_threshold && isValidTask(t))
                {
                    const SwizzlePattern& sp = *t.pattern;
                    const uint32_t by_begin = static_cast<uint32_t>(uint64_t{t.tail_y} >> sp.y_bits);
                    const uint32_t by_end =
                        static_cast<uint32_t>((uint64_t{t.tail_y} + t.height - 1u) >> sp.y_bits) + 1u;
                    const uint32_t bz_begin = static_cast<uint32_t>(uint64_t{t.tail_z} >> sp.z_bits);
                    const uint32_t bz_end =
                        static_cast<uint32_t>((uint64_t{t.tail_z} + t.depth - 1u) >> sp.z_bits) + 1u;
                    const uint32_t by_count = by_end - by_begin;
                    const uint32_t bz_count = bz_end - bz_begin;
                    const uint32_t want =
                        std::clamp<uint32_t>(static_cast<uint32_t>(task_bytes / kTargetSliceBytes), 2u, max_slices);

                    if (t.layers >= 2u || by_count >= 2u || bz_count >= 2u)
                    {
                        const uint32_t slice_begin = static_cast<uint32_t>(slices.size());
                        if (t.layers >= 2u && t.layers >= by_count && t.layers >= bz_count)
                        {
                            const uint32_t n = std::min(want, t.layers);
                            for (uint32_t k = 0; k < n; ++k)
                            {
                                const uint32_t l0 = static_cast<uint32_t>(uint64_t{k} * t.layers / n);
                                const uint32_t l1 = static_cast<uint32_t>(uint64_t{k + 1u} * t.layers / n);
                                slices.push_back({idx, l0, l1, bz_begin, bz_end, by_begin, by_end, false});
                            }
                        }
                        else if (by_count >= 2u && by_count >= bz_count)
                        {
                            const uint32_t n = std::min(want, by_count);
                            for (uint32_t k = 0; k < n; ++k)
                            {
                                const uint32_t y0 = by_begin + static_cast<uint32_t>(uint64_t{k} * by_count / n);
                                const uint32_t y1 = by_begin + static_cast<uint32_t>(uint64_t{k + 1u} * by_count / n);
                                slices.push_back({idx, 0u, t.layers, bz_begin, bz_end, y0, y1, false});
                            }
                        }
                        else
                        {
                            const uint32_t n = std::min(want, bz_count);
                            for (uint32_t k = 0; k < n; ++k)
                            {
                                const uint32_t z0 = bz_begin + static_cast<uint32_t>(uint64_t{k} * bz_count / n);
                                const uint32_t z1 = bz_begin + static_cast<uint32_t>(uint64_t{k + 1u} * bz_count / n);
                                slices.push_back({idx, 0u, t.layers, z0, z1, by_begin, by_end, false});
                            }
                        }
                        split_ranges.push_back({idx, slice_begin, static_cast<uint32_t>(slices.size())});
                        continue;
                    }
                }
                WorkSlice ws{};
                ws.task_index = idx;
                ws.whole_task = true;
                small_slices.push_back(ws);
            }

            if (!split_ranges.empty())
            {
                // Place large split slices first (LPT order) and smaller whole tasks after.
                batch.split_slice_count = slices.size();
                slices.insert(slices.end(), small_slices.begin(), small_slices.end());
                slice_all_zero.assign(batch.split_slice_count, 0u);
                batch.slices = slices.data();
                batch.slice_all_zero = slice_all_zero.data();
                batch.item_count = slices.size();
            }
            else
            {
                batch.item_count = tasks.size();
            }
        }
        else
        {
            batch.item_count = tasks.size();
        }

        if (batch.item_count <= 1u)
        {
            for (CpuDetileTask& t : tasks)
            {
                detileMipCpu(t);
            }
            return;
        }

        ensureStarted();

        {
            std::lock_guard lock(state_mutex_);
            active_batch_ = &batch;
            workers_remaining_ = static_cast<uint32_t>(workers_.size());
            ++generation_;
        }
        work_cv_.notify_all();

        executeBatch(batch);

        {
            std::unique_lock lock(state_mutex_);
            done_cv_.wait(lock, [&] { return workers_remaining_ == 0; });
            active_batch_ = nullptr;
        }

        for (const SplitTaskRange& r : split_ranges)
        {
            bool all_zero = true;
            for (uint32_t s = r.slice_begin; s < r.slice_end; ++s)
            {
                if (slice_all_zero[s] == 0)
                {
                    all_zero = false;
                    break;
                }
            }
            tasks[r.task_index].all_zero = all_zero;
        }
    }
} // namespace ame::xbox::d3d12
