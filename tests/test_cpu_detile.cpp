// Standalone unit tests for the CPU block-slab detiler (cpu_detile.hpp / cpu_detile.cpp).
// Verifies bit-for-bit agreement with the exact detile.comp bit equation across 256B, 4KB_S, 4KB_S_X, 64KB_S,
// 64KB_D, 64KB_R_X, thick 3D, 1D wide-X, adversarial XOR patterns, non-zero mip tails, non-power-of-two extents,
// all-zero detection, src_limit bounds handling, and multi-threaded CpuDetilePool batching.

#include "xbox/d3d12/cpu_detile.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace
{
    namespace d3d = ame::xbox::d3d12;

    int g_failures = 0;

#define CHECK(cond)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);                                     \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

    constexpr uint64_t alignUp(uint64_t v, uint64_t a) noexcept
    {
        return (v + a - 1u) / a * a;
    }

    // Exact bit-for-bit replica of detile.comp's in_block(x, y, z) and main().
    uint32_t refInBlock(const d3d::SwizzlePattern& sp, uint32_t x, uint32_t y, uint32_t z) noexcept
    {
        uint32_t off = 0;
        for (uint32_t b = 0; b < d3d::SwizzlePattern::kAxisBits; ++b)
        {
            off ^= ((x >> b) & 1u) ? sp.x_offset[b] : 0u;
            off ^= ((y >> b) & 1u) ? sp.y_offset[b] : 0u;
            off ^= ((z >> b) & 1u) ? sp.z_offset[b] : 0u;
        }
        return off;
    }

    uint64_t refSrcOffset(const d3d::CpuDetileTask& t, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t layer) noexcept
    {
        const d3d::SwizzlePattern& sp = *t.pattern;
        const uint32_t x = gx + t.tail_x;
        const uint32_t y = gy + t.tail_y;
        const uint32_t z = gz + t.tail_z;
        const uint32_t pitch_blocks = t.pitch_elements >> sp.x_bits;
        const uint64_t block = uint64_t{y >> sp.y_bits} * pitch_blocks + (x >> sp.x_bits);
        return uint64_t{layer + (z >> sp.z_bits)} * t.src_slice_bytes + (block << sp.block_bits) +
               refInBlock(sp, x, y, z);
    }

    // Runs the reference detiler into `dst` (matching detile.comp, including 4-byte dword zero padding for bpe < 4)
    // and returns whether every copied element byte was zero.
    bool refDetile(const d3d::CpuDetileTask& t, uint8_t* dst) noexcept
    {
        const uint64_t min_row = uint64_t{t.width} * t.bpe;
        const uint64_t row_bytes = t.dst_row_bytes ? uint64_t{t.dst_row_bytes} : alignUp(min_row, 4);
        const uint64_t depth_bytes = t.dst_depth_bytes ? uint64_t{t.dst_depth_bytes} : row_bytes * t.height;
        const uint64_t slice_bytes = t.dst_slice_bytes ? uint64_t{t.dst_slice_bytes} : depth_bytes * t.depth;
        const uint64_t pad_end = std::min<uint64_t>(row_bytes, alignUp(min_row, 4));
        bool all_zero = true;

        for (uint32_t layer = 0; layer < t.layers; ++layer)
        {
            for (uint32_t z = 0; z < t.depth; ++z)
            {
                for (uint32_t y = 0; y < t.height; ++y)
                {
                    uint8_t* row = dst + uint64_t{layer} * slice_bytes + uint64_t{z} * depth_bytes +
                                   uint64_t{y} * row_bytes;
                    for (uint32_t x = 0; x < t.width; ++x)
                    {
                        const uint64_t s = refSrcOffset(t, x, y, z, layer);
                        uint8_t* d = row + uint64_t{x} * t.bpe;
                        if (s <= t.src_limit && t.bpe <= t.src_limit - s)
                        {
                            std::memcpy(d, t.src + s, t.bpe);
                            for (uint32_t i = 0; i < t.bpe; ++i)
                            {
                                if (d[i] != 0)
                                {
                                    all_zero = false;
                                }
                            }
                        }
                        else
                        {
                            std::memset(d, 0, t.bpe);
                        }
                    }
                    if (pad_end > min_row)
                    {
                        std::memset(row + min_row, 0, pad_end - min_row);
                    }
                }
            }
        }
        return all_zero;
    }

    // Builds an interleaved/standard 2D SwizzlePattern for a given block_bits, bpe, and micro-tile style.
    // Standard (_S): fills 256B micro-tile with wider X run first, then alternates X/Y macro bits up to block_bits.
    // Display (_D): tightly interleaves X and Y from bit 0.
    // XOR (_X): adds realistic GFX10 pipe/bank XOR contributions on coordinate bits >= block extent (and pipe bits >= 8).
    d3d::SwizzlePattern make2DPattern(uint32_t block_bits, uint32_t bpe, bool display_interleave, bool add_xor)
    {
        d3d::SwizzlePattern sp{};
        sp.block_bits = block_bits;
        const uint32_t bpe_log2 = static_cast<uint32_t>(std::countr_zero(bpe));
        const uint32_t elem_bits = block_bits - bpe_log2;

        uint32_t cur_bit = bpe_log2;
        uint32_t xb = 0;
        uint32_t yb = 0;

        if (!display_interleave)
        {
            // Micro-tile (up to 256 bytes, bit 8): give contiguous horizontal run first, matching GFX10 *_S.
            const uint32_t micro_elem_bits = std::min(elem_bits, 8u - bpe_log2);
            const uint32_t micro_x = (micro_elem_bits + 1u) / 2u;
            const uint32_t micro_y = micro_elem_bits - micro_x;
            for (uint32_t i = 0; i < micro_x; ++i)
            {
                sp.x_offset[xb++] = static_cast<uint16_t>(1u << cur_bit++);
            }
            for (uint32_t i = 0; i < micro_y; ++i)
            {
                sp.y_offset[yb++] = static_cast<uint16_t>(1u << cur_bit++);
            }
        }

        // Remaining bits up to block_bits: interleave Y and X (or X and Y).
        bool next_x = true;
        while (cur_bit < block_bits)
        {
            if (next_x)
            {
                sp.x_offset[xb++] = static_cast<uint16_t>(1u << cur_bit++);
            }
            else
            {
                sp.y_offset[yb++] = static_cast<uint16_t>(1u << cur_bit++);
            }
            next_x = !next_x;
        }
        sp.x_bits = xb;
        sp.y_bits = yb;
        sp.z_bits = 0;

        if (add_xor && block_bits >= 12u)
        {
            // Pipe/bank XOR bits live at byte offsets >= 256 (bit 8..block_bits-1), toggling from both
            // upper intra-block bits and outer coordinate bits (>= x_bits / >= y_bits), as in GFX10 _X modes.
            const uint32_t xor_span = block_bits - 8u;
            for (uint32_t b = sp.x_bits; b < d3d::SwizzlePattern::kAxisBits; ++b)
            {
                const uint32_t target_bit = 8u + ((b - sp.x_bits) % xor_span);
                sp.x_offset[b] = static_cast<uint16_t>(1u << target_bit);
            }
            for (uint32_t b = sp.y_bits; b < d3d::SwizzlePattern::kAxisBits; ++b)
            {
                const uint32_t target_bit = 8u + ((b - sp.y_bits + 1u) % xor_span);
                sp.y_offset[b] = static_cast<uint16_t>(1u << target_bit);
            }
            // Also cross-XOR an upper intra-block Y bit into a pipe bit (like 64KB_R_X).
            if (sp.y_bits >= 3u)
            {
                sp.y_offset[sp.y_bits - 1u] ^= static_cast<uint16_t>(1u << 8u);
            }
        }
        return sp;
    }

    // Thick 3D pattern (z_bits > 0), optionally with outer X/Y/Z XOR contributions.
    d3d::SwizzlePattern make3DPattern(uint32_t block_bits, uint32_t bpe, bool add_xor)
    {
        d3d::SwizzlePattern sp{};
        sp.block_bits = block_bits;
        const uint32_t bpe_log2 = static_cast<uint32_t>(std::countr_zero(bpe));
        const uint32_t elem_bits = block_bits - bpe_log2;

        // First 2 bits along X (if available) for realistic micro-run, then cycle X, Y, Z.
        uint32_t cur_bit = bpe_log2;
        uint32_t xb = 0;
        uint32_t yb = 0;
        uint32_t zb = 0;
        const uint32_t init_x = std::min(elem_bits, 2u);
        for (uint32_t i = 0; i < init_x; ++i)
        {
            sp.x_offset[xb++] = static_cast<uint16_t>(1u << cur_bit++);
        }
        uint32_t axis = 1; // start with Y, then Z, then X
        while (cur_bit < block_bits)
        {
            if (axis == 0)
            {
                sp.x_offset[xb++] = static_cast<uint16_t>(1u << cur_bit++);
            }
            else if (axis == 1)
            {
                sp.y_offset[yb++] = static_cast<uint16_t>(1u << cur_bit++);
            }
            else
            {
                sp.z_offset[zb++] = static_cast<uint16_t>(1u << cur_bit++);
            }
            axis = (axis + 1u) % 3u;
        }
        sp.x_bits = xb;
        sp.y_bits = yb;
        sp.z_bits = zb;

        if (add_xor && block_bits >= 12u)
        {
            const uint32_t xor_span = block_bits - 8u;
            for (uint32_t b = sp.x_bits; b < d3d::SwizzlePattern::kAxisBits; ++b)
            {
                sp.x_offset[b] = static_cast<uint16_t>(1u << (8u + (b % xor_span)));
            }
            for (uint32_t b = sp.y_bits; b < d3d::SwizzlePattern::kAxisBits; ++b)
            {
                sp.y_offset[b] = static_cast<uint16_t>(1u << (8u + ((b + 1u) % xor_span)));
            }
            for (uint32_t b = sp.z_bits; b < d3d::SwizzlePattern::kAxisBits; ++b)
            {
                sp.z_offset[b] = static_cast<uint16_t>(1u << (8u + ((b + 2u) % xor_span)));
            }
        }
        return sp;
    }

    // 1D texture pattern where x_bits > 8 (tests wide-X lookup path beyond 256 entries).
    d3d::SwizzlePattern make1DPattern(uint32_t block_bits, uint32_t bpe)
    {
        d3d::SwizzlePattern sp{};
        sp.block_bits = block_bits;
        const uint32_t bpe_log2 = static_cast<uint32_t>(std::countr_zero(bpe));
        const uint32_t xb = block_bits - bpe_log2;
        sp.x_bits = xb;
        sp.y_bits = 0;
        sp.z_bits = 0;
        // Permute a couple of upper X bits so run_bits < x_bits and XOR swizzling is non-trivial.
        for (uint32_t b = 0; b < xb; ++b)
        {
            sp.x_offset[b] = static_cast<uint16_t>(1u << (bpe_log2 + b));
        }
        if (xb >= 6u)
        {
            std::swap(sp.x_offset[3], sp.x_offset[5]);
        }
        return sp;
    }

    // Adversarial pattern: x_offset[0..2] looks linear (bpe, 2*bpe, 4*bpe), but y_offset[0] ALSO toggles 2*bpe
    // and outer x_offset[x_bits] toggles bpe — verifying run_bits does NOT conflate XOR with addition!
    d3d::SwizzlePattern makeAdversarialXorPattern(uint32_t bpe)
    {
        d3d::SwizzlePattern sp = make2DPattern(12u, bpe, false, false);
        const uint32_t bpe_log2 = static_cast<uint32_t>(std::countr_zero(bpe));
        if (sp.y_bits > 0)
        {
            sp.y_offset[0] ^= static_cast<uint16_t>(1u << (bpe_log2 + 1u));
        }
        if (sp.x_bits < d3d::SwizzlePattern::kAxisBits)
        {
            sp.x_offset[sp.x_bits] ^= static_cast<uint16_t>(1u << bpe_log2);
        }
        return sp;
    }

    uint8_t hashByte(uint64_t seed, uint64_t idx) noexcept
    {
        uint64_t h = (idx + 1u) * 0x9E3779B97F4A7C15ull ^ seed;
        h ^= h >> 29;
        h *= 0xBF58476D1CE4E5B9ull;
        return static_cast<uint8_t>(h >> 32);
    }

    struct CaseBuffers
    {
        std::vector<uint8_t> src{};
        std::vector<uint8_t> dst_got{};
        std::vector<uint8_t> dst_ref{};
        d3d::CpuDetileTask task{};
    };

    CaseBuffers buildCase(const d3d::SwizzlePattern& sp, uint32_t bpe, uint32_t w, uint32_t h, uint32_t d,
                          uint32_t layers, uint32_t tail_x, uint32_t tail_y, uint32_t tail_z,
                          uint64_t seed, bool all_zero_src = false, uint32_t extra_row_pad = 0)
    {
        CaseBuffers cb{};
        const uint32_t block_size = 1u << sp.block_bits;
        const uint32_t block_w = 1u << sp.x_bits;
        const uint32_t block_h = 1u << sp.y_bits;
        const uint32_t block_d = 1u << sp.z_bits;

        const uint32_t max_x = tail_x + w;
        const uint32_t max_y = tail_y + h;
        const uint32_t max_z = tail_z + d;

        const uint32_t pitch_blocks = (max_x + block_w - 1u) / block_w;
        const uint32_t pitch_elements = pitch_blocks << sp.x_bits;
        const uint32_t rows_blocks = (max_y + block_h - 1u) / block_h;
        const uint32_t z_blocks = (max_z + block_d - 1u) / block_d;
        const uint32_t slice_bytes = static_cast<uint32_t>(uint64_t{pitch_blocks} * rows_blocks * block_size);
        const uint64_t total_src_slices = uint64_t{layers - 1u} + z_blocks;
        const uint64_t total_src_bytes = std::max<uint64_t>(total_src_slices * slice_bytes, block_size);

        cb.src.resize(total_src_bytes);
        if (all_zero_src)
        {
            std::memset(cb.src.data(), 0, cb.src.size());
        }
        else
        {
            for (size_t i = 0; i < cb.src.size(); ++i)
            {
                cb.src[i] = hashByte(seed, i);
            }
        }

        const uint32_t dst_row = static_cast<uint32_t>(alignUp(uint64_t{w} * bpe, 4)) + extra_row_pad;
        const uint32_t dst_depth = dst_row * h;
        const uint32_t dst_slice = dst_depth * d;
        const uint64_t total_dst = uint64_t{dst_slice} * layers;

        // Pre-fill dst with a non-zero sentinel to verify exact writes and 4-byte row padding behavior.
        cb.dst_got.assign(total_dst, 0xA5);
        cb.dst_ref.assign(total_dst, 0xA5);

        cb.task.src = cb.src.data();
        cb.task.src_limit = cb.src.size();
        cb.task.dst = cb.dst_got.data();
        cb.task.bpe = bpe;
        cb.task.width = w;
        cb.task.height = h;
        cb.task.depth = d;
        cb.task.layers = layers;
        cb.task.src_slice_bytes = slice_bytes;
        cb.task.dst_row_bytes = dst_row;
        cb.task.dst_depth_bytes = dst_depth;
        cb.task.dst_slice_bytes = dst_slice;
        cb.task.pitch_elements = pitch_elements;
        cb.task.tail_x = tail_x;
        cb.task.tail_y = tail_y;
        cb.task.tail_z = tail_z;
        cb.task.pattern = &sp;
        cb.task.all_zero = false;
        return cb;
    }

    void verifyCase(const char* label, CaseBuffers& cb)
    {
        const bool ref_zero = refDetile(cb.task, cb.dst_ref.data());
        d3d::detileMipCpu(cb.task);
        if (cb.dst_got != cb.dst_ref)
        {
            size_t diff = 0;
            while (diff < cb.dst_got.size() && cb.dst_got[diff] == cb.dst_ref[diff])
            {
                ++diff;
            }
            std::fprintf(stderr, "[FAIL] %s: byte mismatch at offset %zu (got 0x%02X, want 0x%02X)\n",
                         label, diff, cb.dst_got[diff], cb.dst_ref[diff]);
            ++g_failures;
            return;
        }
        if (cb.task.all_zero != ref_zero)
        {
            std::fprintf(stderr, "[FAIL] %s: all_zero mismatch (got %d, want %d)\n",
                         label, cb.task.all_zero ? 1 : 0, ref_zero ? 1 : 0);
            ++g_failures;
        }
    }

    void testModesAndBpes()
    {
        constexpr uint32_t kBpes[] = {1, 2, 4, 8, 16};
        struct Extent
        {
            uint32_t w;
            uint32_t h;
            uint32_t extra_pad;
        };
        constexpr Extent kExtents[] = {
            {1, 1, 0},
            {3, 5, 0},
            {5, 7, 0},
            {13, 17, 12},
            {64, 64, 0},
            {65, 33, 0},
            {129, 131, 0},
            {257, 193, 0},
        };

        uint64_t seed = 0x1000;
        for (uint32_t bpe : kBpes)
        {
            const d3d::SwizzlePattern patterns[] = {
                make2DPattern(8, bpe, false, false),  // 256B_S
                make2DPattern(8, bpe, true, false),   // 256B_D
                make2DPattern(12, bpe, false, false), // 4KB_S
                make2DPattern(12, bpe, false, true),  // 4KB_S_X
                make2DPattern(16, bpe, false, false), // 64KB_S
                make2DPattern(16, bpe, true, false),  // 64KB_D
                make2DPattern(16, bpe, true, true),   // 64KB_D_X / R_X style
            };
            for (size_t pi = 0; pi < std::size(patterns); ++pi)
            {
                for (const Extent& e : kExtents)
                {
                    CaseBuffers cb = buildCase(patterns[pi], bpe, e.w, e.h, 1, 1, 0, 0, 0, ++seed, false, e.extra_pad);
                    char name[128];
                    std::snprintf(name, sizeof(name), "2D bpe=%u pat=%zu %ux%u pad=%u", bpe, pi, e.w, e.h, e.extra_pad);
                    verifyCase(name, cb);
                }
            }
        }
        std::printf("[PASS] 2D modes (256B/4KB/64KB S/D/X) x all BPEs {1,2,4,8,16} x POT & NPOT extents\n");
    }

    void testMipTailsAndArraysAnd3D()
    {
        uint64_t seed = 0x20000;
        // 1. Non-zero mip tails inside single block AND crossing block boundaries (unaligned head/tail runs!).
        for (uint32_t bpe : {1u, 2u, 4u, 8u, 16u})
        {
            const d3d::SwizzlePattern p4k = make2DPattern(12, bpe, false, true);
            const d3d::SwizzlePattern p64k = make2DPattern(16, bpe, false, false);
            const uint32_t tails[][2] = {{1, 0}, {3, 5}, {7, 13}, {15, 17}, {31, 29}};
            for (const auto& t : tails)
            {
                CaseBuffers c1 = buildCase(p4k, bpe, 9, 11, 1, 1, t[0], t[1], 0, ++seed);
                verifyCase("mip_tail_4k_x", c1);
                CaseBuffers c2 = buildCase(p64k, bpe, 37, 41, 1, 1, t[0], t[1], 0, ++seed);
                verifyCase("mip_tail_64k_cross", c2);
            }
        }

        // 2. 2D arrays (with and without mip tail).
        for (uint32_t bpe : {1u, 2u, 4u, 8u, 16u})
        {
            const d3d::SwizzlePattern p = make2DPattern(12, bpe, false, true);
            CaseBuffers cb = buildCase(p, bpe, 35, 29, 1, 7, 3, 5, 0, ++seed);
            verifyCase("2D_array", cb);
        }

        // 3. Thin 3D (z_bits == 0) and thick 3D (z_bits > 0, with and without outer XOR and tail_z).
        for (uint32_t bpe : {1u, 2u, 4u, 8u, 16u})
        {
            const d3d::SwizzlePattern thin3d = make2DPattern(12, bpe, false, false);
            CaseBuffers c_thin = buildCase(thin3d, bpe, 19, 17, 9, 1, 1, 2, 3, ++seed);
            verifyCase("thin_3D", c_thin);

            const d3d::SwizzlePattern thick4k = make3DPattern(12, bpe, false);
            CaseBuffers c_thick4k = buildCase(thick4k, bpe, 17, 15, 13, 1, 2, 1, 3, ++seed);
            verifyCase("thick_3D_4k", c_thick4k);

            const d3d::SwizzlePattern thick64k_x = make3DPattern(16, bpe, true);
            CaseBuffers c_thick64k = buildCase(thick64k_x, bpe, 33, 27, 21, 1, 3, 5, 2, ++seed);
            verifyCase("thick_3D_64k_X", c_thick64k);

            // Combined depth > 1 and layers > 1 (matches detile.comp layer + (z >> z_bits)).
            CaseBuffers c_both = buildCase(thick4k, bpe, 11, 9, 7, 3, 1, 1, 1, ++seed);
            verifyCase("thick_3D_multi_layer", c_both);
        }

        std::printf("[PASS] mip tails (in-block & cross-block), 2D arrays, thin 3D & thick 3D volumes\n");
    }

    void testWide1DAndAdversarialXor()
    {
        uint64_t seed = 0x30000;
        // 1D textures with x_bits > 8 (x_bits = 10..14) exercise the wide-X path!
        for (uint32_t bpe : {1u, 2u, 4u, 8u, 16u})
        {
            const d3d::SwizzlePattern p1d_4k = make1DPattern(12, bpe);
            CaseBuffers c1 = buildCase(p1d_4k, bpe, 4103, 1, 1, 1, 7, 0, 0, ++seed);
            verifyCase("1D_4k_wideX", c1);

            const d3d::SwizzlePattern p1d_64k = make1DPattern(16, bpe);
            CaseBuffers c2 = buildCase(p1d_64k, bpe, 8199, 1, 1, 1, 13, 0, 0, ++seed);
            verifyCase("1D_64k_wideX", c2);

            // Adversarial pattern where other axes/outer bits collide with linear x_offset bits.
            const d3d::SwizzlePattern adv = makeAdversarialXorPattern(bpe);
            CaseBuffers c3 = buildCase(adv, bpe, 73, 47, 1, 2, 3, 5, 0, ++seed);
            verifyCase("adversarial_xor", c3);
        }
        std::printf("[PASS] 1D wide-X (x_bits > 8) and adversarial overlapping-XOR patterns\n");
    }

    void testAllZeroDetection()
    {
        const d3d::SwizzlePattern p64k = make2DPattern(16, 4, false, false);
        const d3d::SwizzlePattern p4k = make2DPattern(12, 16, false, true);
        const d3d::SwizzlePattern p3d = make3DPattern(12, 8, false);

        // 1. Pure all-zero multi-block texture -> all_zero == true.
        {
            CaseBuffers cb = buildCase(p64k, 4, 256, 256, 1, 1, 0, 0, 0, 1, true);
            verifyCase("all_zero_full_64k", cb);
            CHECK(cb.task.all_zero == true);
        }

        // 2. Single bit set at first, middle, and last pixel -> all_zero == false.
        {
            const uint32_t coords[][2] = {{0, 0}, {127, 128}, {255, 255}};
            for (const auto& pt : coords)
            {
                CaseBuffers cb = buildCase(p64k, 4, 256, 256, 1, 1, 0, 0, 0, 2, true);
                const uint64_t off = refSrcOffset(cb.task, pt[0], pt[1], 0, 0);
                cb.src[off + 3] = 0x01;
                verifyCase("single_bit_full_64k", cb);
                CHECK(cb.task.all_zero == false);
            }
        }

        // 3. Partial NPOT / mip-tail block filled with 0xCD outside the active rect, 0x00 inside -> all_zero == true!
        {
            CaseBuffers cb = buildCase(p4k, 16, 7, 5, 1, 1, 3, 2, 0, 3, true);
            std::memset(cb.src.data(), 0xCD, cb.src.size());
            for (uint32_t y = 0; y < cb.task.height; ++y)
            {
                for (uint32_t x = 0; x < cb.task.width; ++x)
                {
                    const uint64_t off = refSrcOffset(cb.task, x, y, 0, 0);
                    std::memset(cb.src.data() + off, 0, cb.task.bpe);
                }
            }
            verifyCase("partial_block_garbage_outside_zero_inside", cb);
            CHECK(cb.task.all_zero == true);

            // Flip 1 single bit inside the active rect -> all_zero == false!
            const uint64_t hit = refSrcOffset(cb.task, 6, 4, 0, 0);
            cb.src[hit + 15] = 0x80;
            std::fill(cb.dst_got.begin(), cb.dst_got.end(), 0xA5);
            std::fill(cb.dst_ref.begin(), cb.dst_ref.end(), 0xA5);
            verifyCase("partial_block_garbage_outside_one_bit_inside", cb);
            CHECK(cb.task.all_zero == false);
        }

        // 4. All-zero thick 3D with single bit in last voxel.
        {
            CaseBuffers cb = buildCase(p3d, 8, 19, 13, 11, 1, 1, 2, 1, 4, true);
            verifyCase("all_zero_3d", cb);
            CHECK(cb.task.all_zero == true);

            const uint64_t hit = refSrcOffset(cb.task, 18, 12, 10, 0);
            cb.src[hit + 7] = 0x40;
            std::fill(cb.dst_got.begin(), cb.dst_got.end(), 0xA5);
            std::fill(cb.dst_ref.begin(), cb.dst_ref.end(), 0xA5);
            verifyCase("single_bit_3d", cb);
            CHECK(cb.task.all_zero == false);
        }

        std::printf("[PASS] all_zero detection (full, single-bit edges, 0xCD partial-block padding, 3D)\n");
    }

    void testBoundsAndInvalidInputsAndPatternCacheMutation()
    {
        const d3d::SwizzlePattern p4k = make2DPattern(12, 4, false, false);

        // 1. Truncated src_limit (mid-block, partial blocks, and zero).
        {
            CaseBuffers cb = buildCase(p4k, 4, 67, 65, 1, 1, 0, 0, 0, 0x999);
            cb.task.src_limit = cb.src.size() / 2 + 17;
            verifyCase("truncated_src_limit_mid", cb);
        }
        {
            CaseBuffers cb = buildCase(p4k, 1, 13, 9, 1, 1, 0, 0, 0, 0x99A);
            cb.task.src_limit = 0;
            verifyCase("truncated_src_limit_zero", cb);
            CHECK(cb.task.all_zero == true);
        }

        // 2. Invalid task inputs must fail safely without UB or crash and set all_zero = false.
        {
            uint8_t buf[64]{};
            d3d::CpuDetileTask bad{};
            bad.all_zero = true;
            d3d::detileMipCpu(bad);
            CHECK(bad.all_zero == false);

            bad.src = buf;
            bad.dst = buf;
            bad.pattern = &p4k;
            bad.bpe = 3; // invalid bpe
            bad.all_zero = true;
            d3d::detileMipCpu(bad);
            CHECK(bad.all_zero == false);

            d3d::SwizzlePattern msaa = p4k;
            msaa.s_bits = 2;
            bad.bpe = 4;
            bad.pattern = &msaa;
            bad.all_zero = true;
            d3d::detileMipCpu(bad);
            CHECK(bad.all_zero == false);

            bad.pattern = &p4k;
            bad.width = 16;
            bad.dst_row_bytes = 8; // smaller than width * bpe
            bad.all_zero = true;
            d3d::detileMipCpu(bad);
            CHECK(bad.all_zero == false);
        }

        // 3. Mutating a SwizzlePattern in-place at the exact same address must never hit stale LUTs!
        {
            d3d::SwizzlePattern mut = make2DPattern(12, 4, false, false);
            CaseBuffers c1 = buildCase(mut, 4, 64, 64, 1, 1, 0, 0, 0, 0xABCD);
            verifyCase("pattern_cache_before_mutation", c1);

            mut = make2DPattern(12, 4, true, true); // overwrite same address with completely different pattern!
            CaseBuffers c2 = buildCase(mut, 4, 64, 64, 1, 1, 0, 0, 0, 0xABCE);
            verifyCase("pattern_cache_after_mutation", c2);
        }

        std::printf("[PASS] src_limit bounds, invalid task safety, and pattern cache mutation safety\n");
    }

    void testMultiThreadedPool()
    {
        const d3d::SwizzlePattern p64k_4 = make2DPattern(16, 4, false, false);
        const d3d::SwizzlePattern p64k_16 = make2DPattern(16, 16, false, true);
        const d3d::SwizzlePattern p4k_1 = make2DPattern(12, 1, false, false);
        const d3d::SwizzlePattern p4k_2 = make2DPattern(12, 2, true, false);
        const d3d::SwizzlePattern p4k_8 = make2DPattern(12, 8, false, true);
        const d3d::SwizzlePattern p3d_4 = make3DPattern(16, 4, true);

        // 0. Lifecycle: unused pool and inline-only pool shut down cleanly without starting workers.
        {
            d3d::CpuDetilePool unused_pool{};
            CHECK(unused_pool.workerCount() >= 2u && unused_pool.workerCount() <= 16u);
        }
        {
            d3d::CpuDetilePool inline_only_pool(2);
            CaseBuffers cb = buildCase(p4k_1, 1, 7, 5, 1, 1, 0, 0, 0, 99);
            d3d::CpuDetileTask t = cb.task;
            inline_only_pool.runBatch(std::span(&t, 1));
            CHECK(refDetile(cb.task, cb.dst_ref.data()) == t.all_zero);
            CHECK(cb.dst_got == cb.dst_ref);
        }

        d3d::CpuDetilePool pool(4);
        CHECK(pool.workerCount() == 4u);

        // 1. Small inline batch (< 4 tasks && < 256 KiB): runs inline without waking workers.
        {
            std::vector<CaseBuffers> cases;
            cases.push_back(buildCase(p4k_1, 1, 31, 19, 1, 1, 0, 0, 0, 100));
            cases.push_back(buildCase(p4k_2, 2, 23, 27, 1, 1, 2, 1, 0, 101));
            std::vector<d3d::CpuDetileTask> tasks;
            for (auto& c : cases)
            {
                tasks.push_back(c.task);
            }
            pool.runBatch(tasks);
            for (size_t i = 0; i < cases.size(); ++i)
            {
                const bool ref_zero = refDetile(cases[i].task, cases[i].dst_ref.data());
                CHECK(cases[i].dst_got == cases[i].dst_ref);
                CHECK(tasks[i].all_zero == ref_zero);
            }
        }

        // 2. Single large 2D texture (1024x1024x4 = 4 MiB) -> triggers internal block-row splitting!
        {
            CaseBuffers c_nz = buildCase(p64k_4, 4, 1024, 1024, 1, 1, 0, 0, 0, 200);
            d3d::CpuDetileTask t = c_nz.task;
            pool.runBatch(std::span(&t, 1));
            const bool ref_zero = refDetile(c_nz.task, c_nz.dst_ref.data());
            CHECK(c_nz.dst_got == c_nz.dst_ref);
            CHECK(t.all_zero == ref_zero && !t.all_zero);

            // Same size, all-zero -> all_zero must aggregate true across all split slices!
            CaseBuffers c_z = buildCase(p64k_4, 4, 1024, 1024, 1, 1, 0, 0, 0, 201, true);
            t = c_z.task;
            pool.runBatch(std::span(&t, 1));
            CHECK(refDetile(c_z.task, c_z.dst_ref.data()) == true);
            CHECK(c_z.dst_got == c_z.dst_ref);
            CHECK(t.all_zero == true);

            // Flip 1 bit in the very last row -> split aggregation must report all_zero == false!
            const uint64_t last_off = refSrcOffset(c_z.task, 1023, 1023, 0, 0);
            c_z.src[last_off] = 0x02;
            std::fill(c_z.dst_got.begin(), c_z.dst_got.end(), 0xA5);
            std::fill(c_z.dst_ref.begin(), c_z.dst_ref.end(), 0xA5);
            t = c_z.task;
            pool.runBatch(std::span(&t, 1));
            CHECK(refDetile(c_z.task, c_z.dst_ref.data()) == false);
            CHECK(c_z.dst_got == c_z.dst_ref);
            CHECK(t.all_zero == false);

            // Split NPOT 2-BPE texture with non-zero tail_x/tail_y and odd width (exercises split + padding + tail).
            CaseBuffers c_npot = buildCase(p4k_2, 2, 513, 517, 1, 1, 13, 30, 0, 202);
            t = c_npot.task;
            pool.runBatch(std::span(&t, 1));
            const bool ref_npot_zero = refDetile(c_npot.task, c_npot.dst_ref.data());
            CHECK(c_npot.dst_got == c_npot.dst_ref);
            CHECK(t.all_zero == ref_npot_zero);
        }

        // 3. Single large 2D array (16 layers) -> triggers layer splitting!
        {
            CaseBuffers c_arr = buildCase(p4k_8, 8, 67, 65, 1, 16, 0, 0, 0, 300);
            d3d::CpuDetileTask t = c_arr.task;
            pool.runBatch(std::span(&t, 1));
            const bool ref_zero = refDetile(c_arr.task, c_arr.dst_ref.data());
            CHECK(c_arr.dst_got == c_arr.dst_ref);
            CHECK(t.all_zero == ref_zero);
        }

        // 4. Single large thick 3D volume (64x64x64x4 = 1 MiB) -> triggers bz splitting!
        {
            CaseBuffers c_vol = buildCase(p3d_4, 4, 64, 64, 64, 1, 0, 0, 0, 400);
            d3d::CpuDetileTask t = c_vol.task;
            pool.runBatch(std::span(&t, 1));
            const bool ref_zero = refDetile(c_vol.task, c_vol.dst_ref.data());
            CHECK(c_vol.dst_got == c_vol.dst_ref);
            CHECK(t.all_zero == ref_zero);
        }

        // 5. Large heterogeneous batch (300 tasks: tiny mip tails, medium, large split, 3D, arrays, all-zero).
        {
            d3d::CpuDetilePool default_pool{}; // tests default hardware_concurrency() / 2 clamped [2, 16]
            CHECK(default_pool.workerCount() >= 2u && default_pool.workerCount() <= 16u);

            std::vector<CaseBuffers> cases;
            cases.reserve(300);
            for (uint32_t i = 0; i < 300; ++i)
            {
                const bool zero = (i % 5 == 0);
                if (i % 60 == 0)
                {
                    // Large 512x256 BC7/16BPE (2 MiB) -> triggers split inside large batch!
                    cases.push_back(buildCase(p64k_16, 16, 512, 256, 1, 1, 0, 0, 0, 1000 + i, zero));
                }
                else if (i % 7 == 0)
                {
                    cases.push_back(buildCase(p4k_1, 1, 1 + (i % 37), 1 + (i % 29), 1, 1, i % 5, i % 7, 0, 1000 + i,
                                              zero));
                }
                else if (i % 7 == 1)
                {
                    cases.push_back(buildCase(p4k_2, 2, 1 + (i % 41), 1 + (i % 31), 1, 2, i % 3, i % 5, 0, 1000 + i,
                                              zero));
                }
                else if (i % 7 == 2)
                {
                    cases.push_back(buildCase(p4k_8, 8, 1 + (i % 53), 1 + (i % 43), 1, 1, 0, 0, 0, 1000 + i, zero));
                }
                else if (i % 7 == 3)
                {
                    cases.push_back(buildCase(p3d_4, 4, 17, 15, 19, 1, 1, 2, 1, 1000 + i, zero));
                }
                else
                {
                    cases.push_back(buildCase(p64k_4, 4, 1 + (i % 131), 1 + (i % 97), 1, 1, 0, 0, 0, 1000 + i, zero));
                }
            }

            std::vector<d3d::CpuDetileTask> tasks;
            tasks.reserve(cases.size());
            for (auto& c : cases)
            {
                tasks.push_back(c.task);
            }
            default_pool.runBatch(tasks);

            for (size_t i = 0; i < cases.size(); ++i)
            {
                const bool ref_zero = refDetile(cases[i].task, cases[i].dst_ref.data());
                if (cases[i].dst_got != cases[i].dst_ref || tasks[i].all_zero != ref_zero)
                {
                    std::fprintf(stderr, "[FAIL] heterogeneous batch task %zu mismatch (all_zero got %d want %d)\n",
                                 i, tasks[i].all_zero ? 1 : 0, ref_zero ? 1 : 0);
                    ++g_failures;
                    break;
                }
            }
        }

        // 6. Concurrent callers sharing one CpuDetilePool simultaneously.
        {
            constexpr uint32_t kCallers = 4;
            std::vector<std::thread> callers;
            for (uint32_t c = 0; c < kCallers; ++c)
            {
                callers.emplace_back([&, c] {
                    std::vector<CaseBuffers> cases;
                    for (uint32_t i = 0; i < 16; ++i)
                    {
                        cases.push_back(buildCase(p4k_8, 8, 33 + i, 29 + c, 1, 1, 0, 0, 0,
                                                  uint64_t{c} * 1000 + i, (i % 3 == 0)));
                    }
                    std::vector<d3d::CpuDetileTask> tasks;
                    for (auto& cb : cases)
                    {
                        tasks.push_back(cb.task);
                    }
                    pool.runBatch(tasks);
                    for (size_t i = 0; i < cases.size(); ++i)
                    {
                        const bool ref_zero = refDetile(cases[i].task, cases[i].dst_ref.data());
                        CHECK(cases[i].dst_got == cases[i].dst_ref);
                        CHECK(tasks[i].all_zero == ref_zero);
                    }
                });
            }
            for (auto& th : callers)
            {
                th.join();
            }
        }

        std::printf("[PASS] CpuDetilePool multi-threaded batching (inline, split 2D/array/3D, 300 mixed, concurrent)\n");
    }

    void runThroughputBenchmark()
    {
        d3d::CpuDetilePool pool{};
        const d3d::SwizzlePattern p64k_bc7 = make2DPattern(16, 16, false, true); // 64KB_S_X 16 BPE (BC7)
        const d3d::SwizzlePattern p64k_rgba = make2DPattern(16, 4, false, false); // 64KB_S 4 BPE

        // 64 MiB of BC7 512x512 blocks (= 2048x2048 px = 4 MiB each x 16 textures).
        constexpr size_t kTextures = 16;
        constexpr uint32_t kDim = 512; // 512x512 BC7 blocks = 4 MiB
        constexpr size_t kBytesPerTex = size_t{kDim} * kDim * 16;
        std::vector<uint8_t> src(kBytesPerTex * kTextures, 0x5A);
        std::vector<uint8_t> dst(kBytesPerTex * kTextures, 0);
        std::vector<d3d::CpuDetileTask> tasks(kTextures);
        for (size_t i = 0; i < kTextures; ++i)
        {
            auto& t = tasks[i];
            t.src = src.data() + i * kBytesPerTex;
            t.src_limit = kBytesPerTex;
            t.dst = dst.data() + i * kBytesPerTex;
            t.bpe = 16;
            t.width = kDim;
            t.height = kDim;
            t.depth = 1;
            t.layers = 1;
            t.src_slice_bytes = static_cast<uint32_t>(kBytesPerTex);
            t.dst_row_bytes = kDim * 16;
            t.dst_depth_bytes = static_cast<uint32_t>(kBytesPerTex);
            t.dst_slice_bytes = static_cast<uint32_t>(kBytesPerTex);
            t.pitch_elements = kDim;
            t.pattern = &p64k_bc7;
        }
        // Warm up workers & caches.
        pool.runBatch(tasks);

        const auto t0 = std::chrono::steady_clock::now();
        pool.runBatch(tasks);
        const double ms_nz = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double total_mb = static_cast<double>(kBytesPerTex * kTextures) / (1024.0 * 1024.0);

        // Zero-input benchmark.
        std::memset(src.data(), 0, src.size());
        const auto t1 = std::chrono::steady_clock::now();
        pool.runBatch(tasks);
        const double ms_z = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        CHECK(tasks[0].all_zero && tasks[kTextures - 1].all_zero);

        // 10,000 tiny mip levels (16x16 RGBA8 = 1 KiB each) batch overhead benchmark.
        constexpr size_t kTiny = 10000;
        std::vector<uint8_t> tiny_src(65536, 0x33);
        std::vector<uint8_t> tiny_dst(kTiny * 1024, 0);
        std::vector<d3d::CpuDetileTask> tiny_tasks(kTiny);
        for (size_t i = 0; i < kTiny; ++i)
        {
            auto& t = tiny_tasks[i];
            t.src = tiny_src.data();
            t.src_limit = tiny_src.size();
            t.dst = tiny_dst.data() + i * 1024;
            t.bpe = 4;
            t.width = 16;
            t.height = 16;
            t.depth = 1;
            t.layers = 1;
            t.src_slice_bytes = 65536;
            t.dst_row_bytes = 64;
            t.dst_depth_bytes = 1024;
            t.dst_slice_bytes = 1024;
            t.pitch_elements = 128;
            t.tail_x = 16;
            t.tail_y = 0;
            t.pattern = &p64k_rgba;
        }
        const auto t2 = std::chrono::steady_clock::now();
        pool.runBatch(tiny_tasks);
        const double ms_tiny = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();

        std::printf("[PERF] %u workers: 64 MiB BC7 64KB_S_X = %.2f ms (%.2f GiB/s) | all-zero = %.2f ms (%.2f GiB/s) | "
                    "10k tiny mips = %.2f ms\n",
                    pool.workerCount(), ms_nz, (total_mb / 1024.0) / (ms_nz / 1000.0), ms_z,
                    (total_mb / 1024.0) / (ms_z / 1000.0), ms_tiny);
    }
} // namespace

int main()
{
    testModesAndBpes();
    testMipTailsAndArraysAnd3D();
    testWide1DAndAdversarialXor();
    testAllZeroDetection();
    testBoundsAndInvalidInputsAndPatternCacheMutation();
    testMultiThreadedPool();
    runThroughputBenchmark();

    if (g_failures != 0)
    {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL CPU DETILE TESTS PASSED\n");
    return 0;
}
