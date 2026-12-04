#pragma once

// CPU reference for image_bvh_intersect_ray and image_bvh64_intersect_ray, fitted to the RDNA2 (gfx10.3)
// by the sweeps in test_rdna2_oracle_bvh.cpp. The SPIR-V lowering follows it. Not modelled: f32 overflow in
// triangle tests, T# types other than 8, and big_page (bit 123) on 4 KiB memory.

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>

#pragma clang fp contract(off)

namespace ame::bvh_ref
{
    inline float f32(uint32_t bits) noexcept
    {
        return std::bit_cast<float>(bits);
    }

    inline uint32_t u32(float v) noexcept
    {
        return std::bit_cast<uint32_t>(v);
    }

    inline float halfToFloat(uint16_t h) noexcept
    {
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t exp = (h >> 10) & 0x1Fu;
        uint32_t mant = h & 0x3FFu;
        if (exp == 0x1Fu)
        {
            return f32(sign | 0x7F800000u | (mant << 13));
        }
        if (exp == 0u)
        {
            if (mant == 0u)
            {
                return f32(sign);
            }
            int e = -1;
            do
            {
                ++e;
                mant <<= 1;
            } while ((mant & 0x400u) == 0u);
            return f32(sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((mant & 0x3FFu) << 13));
        }
        return f32(sign | ((exp + 112u) << 23) | (mant << 13));
    }

    struct Tsharp
    {
        uint64_t base{0};      // byte address
        uint32_t grow_ulps{0}; // [62:55]
        bool sort{false};      // [63]
        uint64_t size{0};      // [105:64]: node count minus 1
        bool return_ij{false}; // [120]
        uint32_t type{0};      // [127:124]

        static Tsharp decode(const std::array<uint32_t, 4>& w) noexcept
        {
            Tsharp t{};
            t.base = (static_cast<uint64_t>(w[0]) | (static_cast<uint64_t>(w[1] & 0xFFu) << 32)) << 8;
            t.grow_ulps = (w[1] >> 23) & 0xFFu;
            t.sort = (w[1] >> 31) != 0u;
            t.size = static_cast<uint64_t>(w[2]) | (static_cast<uint64_t>(w[3] & 0x3FFu) << 32);
            t.return_ij = ((w[3] >> 24) & 1u) != 0u;
            t.type = w[3] >> 28;
            return t;
        }
    };

    struct Ray
    {
        uint64_t node{0};
        float extent{0};
        std::array<float, 3> origin{};
        std::array<float, 3> dir{};
        std::array<float, 3> inv_dir{};

        // The address VGPRs in instruction order (ISA table 48).
        static Ray decode(const uint32_t* v, bool bvh64, bool a16) noexcept
        {
            Ray r{};
            uint32_t i = 0;
            r.node = v[i++];
            if (bvh64)
            {
                r.node |= static_cast<uint64_t>(v[i++]) << 32;
            }
            r.extent = f32(v[i++]);
            for (auto& o : r.origin)
            {
                o = f32(v[i++]);
            }
            if (a16)
            {
                const uint16_t h[6] = {static_cast<uint16_t>(v[i]),     static_cast<uint16_t>(v[i] >> 16),
                                       static_cast<uint16_t>(v[i + 1]), static_cast<uint16_t>(v[i + 1] >> 16),
                                       static_cast<uint16_t>(v[i + 2]), static_cast<uint16_t>(v[i + 2] >> 16)};
                for (uint32_t k = 0; k < 3; ++k)
                {
                    r.dir[k] = halfToFloat(h[k]);
                    r.inv_dir[k] = halfToFloat(h[3 + k]);
                }
            }
            else
            {
                for (auto& d : r.dir)
                {
                    d = f32(v[i++]);
                }
                for (auto& d : r.inv_dir)
                {
                    d = f32(v[i++]);
                }
            }
            return r;
        }
    };

    // Reads the dword at a byte address (relative to whatever the caller's memory is).
    using MemoryReader = std::function<uint32_t(uint64_t)>;

    inline float flush(float v) noexcept
    {
        return (std::fpclassify(v) == FP_SUBNORMAL) ? std::copysign(0.0f, v) : v;
    }

    // The intersection unit rounds every f32 operation toward zero and flushes denormal results. An RNE result is
    // exact or one ulp away from the RTZ one; the exact error term (TwoSum / FMA) says which, which is also how the
    // SPIR-V lowering computes it. Overflow saturates at the largest finite value.
    inline float towardZero(float rne, float err) noexcept
    {
        if (err == 0.0f || std::isnan(rne) || rne == 0.0f || std::signbit(err) == std::signbit(rne))
        {
            return flush(rne);
        }
        if (std::isinf(rne))
        {
            return std::copysign(3.40282347e38f, rne);
        }
        return flush(f32(u32(rne) - 1u));
    }

    inline float addRtz(float a, float b) noexcept
    {
        const float s = a + b;
        const float bb = s - a;
        const float err = (a - (s - bb)) + (b - bb);
        if (std::isinf(s) && std::isfinite(a) && std::isfinite(b))
        {
            return std::copysign(3.40282347e38f, s);
        }
        return towardZero(s, std::isfinite(s) ? err : 0.0f);
    }

    inline float subRtz(float a, float b) noexcept
    {
        return addRtz(a, -b);
    }

    inline float mulRtz(float a, float b) noexcept
    {
        const float p = a * b;
        if (std::isinf(p) && std::isfinite(a) && std::isfinite(b))
        {
            return std::copysign(3.40282347e38f, p);
        }
        return towardZero(p, std::isfinite(p) ? std::fma(a, b, -p) : 0.0f);
    }

    inline float fminIeee(float a, float b) noexcept
    {
        if (std::isnan(a)) return b;
        if (std::isnan(b)) return a;
        if (a == b) return std::signbit(a) ? a : b;
        return a < b ? a : b;
    }

    inline float fmaxIeee(float a, float b) noexcept
    {
        if (std::isnan(a)) return b;
        if (std::isnan(b)) return a;
        if (a == b) return std::signbit(a) ? b : a;
        return a > b ? a : b;
    }

    // x plus `ulps` units in the last place, saturating at +inf; negative values stay as they are (they fail the
    // comparisons the grown value is used in either way).
    inline float grow(float x, uint32_t ulps) noexcept
    {
        if (x < 0.0f)
        {
            return x;
        }
        return f32(std::min<uint32_t>(u32(std::fabs(x)) + ulps, 0x7F800000u));
    }

    // A NaN anywhere in the ray, or an infinite origin, makes the whole result a miss.
    inline bool rayValid(const Ray& r) noexcept
    {
        bool ok = !std::isnan(r.extent);
        for (uint32_t k = 0; k < 3; ++k)
        {
            ok &= std::isfinite(r.origin[k]) && !std::isnan(r.dir[k]) && !std::isnan(r.inv_dir[k]);
        }
        return ok;
    }

    inline std::array<uint32_t, 4> intersectBox(const Tsharp& t, const Ray& r, uint64_t addr, bool box32,
                                                 const MemoryReader& mem)
    {
        std::array<uint32_t, 4> child{};
        std::array<float, 4> dist{};
        auto word = [&](uint32_t i) { return mem(addr + 4u * i); };
        const bool valid = rayValid(r);
        // Denormal inputs and slab distances are flushed to zero.
        const float extent = flush(r.extent);
        float origin[3], inv[3];
        for (uint32_t k = 0; k < 3; ++k)
        {
            origin[k] = flush(r.origin[k]);
            inv[k] = flush(r.inv_dir[k]);
        }
        for (uint32_t c = 0; c < 4; ++c)
        {
            float lo[3], hi[3];
            if (box32)
            {
                for (uint32_t k = 0; k < 3; ++k)
                {
                    lo[k] = f32(word(4u + 6u * c + k));
                    hi[k] = f32(word(4u + 6u * c + 3u + k));
                }
            }
            else
            {
                float h[6];
                for (uint32_t p = 0; p < 3; ++p)
                {
                    const uint32_t w = word(4u + 3u * c + p);
                    h[2 * p] = halfToFloat(static_cast<uint16_t>(w));
                    h[2 * p + 1] = halfToFloat(static_cast<uint16_t>(w >> 16));
                }
                for (uint32_t k = 0; k < 3; ++k)
                {
                    lo[k] = h[k];
                    hi[k] = h[3 + k];
                }
            }
            float tn[3], tf[3];
            for (uint32_t k = 0; k < 3; ++k)
            {
                const float a = flush(mulRtz(subRtz(flush(lo[k]), origin[k]), inv[k]));
                const float b = flush(mulRtz(subRtz(flush(hi[k]), origin[k]), inv[k]));
                const bool fwd = inv[k] >= 0.0f;
                tn[k] = fwd ? a : b;
                tf[k] = fwd ? b : a;
            }
            const float near_t = fmaxIeee(fmaxIeee(tn[0], tn[1]), tn[2]);
            const float far_t = fminIeee(fminIeee(tf[0], tf[1]), tf[2]);
            const float entry = near_t > 0.0f ? near_t : 0.0f;
            const uint32_t ptr = word(c);
            // An invalid child pointer is a miss, so sorting moves it behind the hits.
            const bool hit = valid && ptr != 0xFFFFFFFFu && far_t >= 0.0f && entry <= grow(extent, t.grow_ulps) &&
                             near_t <= grow(far_t, t.grow_ulps);
            child[c] = hit ? ptr : 0xFFFFFFFFu;
            dist[c] = hit ? entry : INFINITY;
        }
        if (t.sort)
        {
            constexpr std::array<std::pair<uint32_t, uint32_t>, 5> net{{{0, 2}, {1, 3}, {0, 1}, {2, 3}, {1, 2}}};
            for (const auto& [a, b] : net)
            {
                if (dist[b] < dist[a])
                {
                    std::swap(dist[a], dist[b]);
                    std::swap(child[a], child[b]);
                }
            }
        }
        return child;
    }

    inline std::array<uint32_t, 4> intersectTriangle(const Tsharp& t, const Ray& r, uint64_t addr, uint32_t kind,
                                                      const MemoryReader& mem)
    {
        auto word = [&](uint32_t i) { return mem(addr + 4u * i); };
        const uint32_t id_word = word(15);
        if (!rayValid(r))
        {
            return {0x7F800000u, 0x3F800000u, t.return_ij ? 0u : 0xFFFFFFFFu, 0u};
        }
        // The four triangles of a node's five vertices.
        constexpr uint32_t tri[4][3] = {{0, 1, 2}, {1, 3, 2}, {2, 3, 4}, {2, 4, 0}};
        std::array<std::array<float, 3>, 3> p{};
        for (uint32_t v = 0; v < 3; ++v)
        {
            for (uint32_t k = 0; k < 3; ++k)
            {
                p[v][k] = flush(f32(word(tri[kind][v] * 3u + k)));
            }
        }
        std::array<float, 3> o0{}, d0{};
        for (uint32_t k = 0; k < 3; ++k)
        {
            o0[k] = flush(r.origin[k]);
            d0[k] = flush(r.dir[k]);
        }
        // The axis of the largest direction component becomes z (x before y before z on ties), the others keep
        // their cyclic order.
        const bool y_largest = std::fabs(d0[0]) < std::fabs(d0[1]);
        const bool z_largest = (y_largest ? std::fabs(d0[1]) : std::fabs(d0[0])) < std::fabs(d0[2]);
        auto rotate = [&](const std::array<float, 3>& v) {
            std::array<float, 3> o{};
            for (uint32_t i = 0; i < 3; ++i)
            {
                o[i] = z_largest ? v[i] : (y_largest ? v[(i + 2) % 3] : v[(i + 1) % 3]);
            }
            return o;
        };
        const auto org = rotate(o0);
        const auto dir = rotate(d0);
        // Vertices relative to the origin, sheared along the ray (scaled by dir.z instead of divided by it).
        std::array<std::array<float, 3>, 3> proj{};
        for (uint32_t v = 0; v < 3; ++v)
        {
            const auto pos = rotate(p[v]);
            float rel[3];
            for (uint32_t k = 0; k < 3; ++k)
            {
                rel[k] = subRtz(pos[k], org[k]);
            }
            const float x0 = mulRtz(rel[0], dir[2]);
            const float x1 = mulRtz(dir[0], rel[2]);
            const float y0 = mulRtz(rel[1], dir[2]);
            const float y1 = mulRtz(dir[1], rel[2]);
            proj[v] = {subRtz(x0, x1), subRtz(y0, y1), rel[2]};
        }
        float edge[3], weighted[3];
        for (uint32_t i = 0; i < 3; ++i)
        {
            const auto& a = proj[(i + 1) % 3];
            const auto& b = proj[(i + 2) % 3];
            const float m0 = mulRtz(b[0], a[1]);
            const float m1 = mulRtz(b[1], a[0]);
            edge[i] = subRtz(m0, m1);
            weighted[i] = mulRtz(edge[i], dir[2]);
        }
        const float n0 = mulRtz(edge[0], proj[0][2]);
        const float n1 = mulRtz(edge[1], proj[1][2]);
        const float n2 = mulRtz(edge[2], proj[2][2]);
        const float num = addRtz(addRtz(n0, n1), n2);
        const float den = addRtz(addRtz(weighted[0], weighted[1]), weighted[2]);
        bool neg = false, pos = false;
        for (float e : edge)
        {
            neg |= e < 0.0f;
            pos |= e > 0.0f;
        }
        const bool winding = den > 0.0f;
        bool missed = (neg && pos) || den == 0.0f || std::isnan(num) || ((winding ? num : -num) < 0.0f);
        // An edge through the ray belongs to the triangle on its left (by the sheared y, then for horizontal edges
        // by the opposite vertex), so a ray through a shared edge hits only one of two triangles.
        for (uint32_t i = 0; i < 3; ++i)
        {
            const float f = proj[(i + 1) % 3][1], s = proj[(i + 2) % 3][1];
            const bool horizontal = f == 0.0f && s == 0.0f;
            const bool below = f < 0.0f || (f == 0.0f && s > 0.0f);
            const bool excluded = horizontal ? proj[i][1] > 0.0f : below != winding;
            missed |= edge[i] == 0.0f && excluded;
        }
        // Zero results are +0 and NaN results the negative default NaN.
        auto out_bits = [](float x) { return std::isnan(x) ? 0xFFC00000u : (x == 0.0f ? 0u : u32(x)); };
        const uint32_t remap = id_word >> (kind * 8u);
        auto coord = [&](uint32_t shift) {
            const uint32_t idx = (remap >> shift) & 3u;
            return out_bits(idx == 1u ? weighted[1] : (idx == 2u ? weighted[2] : weighted[0]));
        };
        std::array<uint32_t, 4> out{};
        if (t.return_ij)
        {
            out[0] = missed ? (out_bits(den) & 0x80000000u) | 0x7F800000u : out_bits(num);
            out[1] = out_bits(den);
            out[2] = coord(0);
            out[3] = coord(2);
        }
        else
        {
            out[0] = missed ? 0x7F800000u : out_bits(num);
            out[1] = missed ? 0x3F800000u : out_bits(den);
            out[2] = id_word + kind;
            out[3] = missed ? 0u : 1u;
        }
        return out;
    }

    inline std::array<uint32_t, 4> intersect(const std::array<uint32_t, 4>& tw, const uint32_t* vaddr, bool bvh64,
                                             bool a16, const MemoryReader& mem)
    {
        const Tsharp t = Tsharp::decode(tw);
        const Ray r = Ray::decode(vaddr, bvh64, a16);
        const uint32_t kind = static_cast<uint32_t>(r.node & 7u);
        const uint64_t index = r.node >> 3;
        const uint64_t addr = t.base + (index << 6);
        const bool is_tri = kind < 4u;
        const std::array<uint32_t, 4> tri_miss{0x7F800000u, 0x3F800000u, t.return_ij ? 0u : 0xFFFFFFFFu, 0u};
        const std::array<uint32_t, 4> box_miss{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
        if (kind > 5u || index + (kind == 5u ? 1u : 0u) > t.size)
        {
            return is_tri ? tri_miss : box_miss;
        }
        if (is_tri)
        {
            return intersectTriangle(t, r, addr, kind, mem);
        }
        return intersectBox(t, r, addr, kind == 5u, mem);
    }
} // namespace ame::bvh_ref
