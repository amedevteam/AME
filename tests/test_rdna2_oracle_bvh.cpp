// image_bvh_intersect_ray and image_bvh64_intersect_ray on the Radeon: randomized and edge-case sweeps against
// the CPU reference (shader/bvh_reference.hpp), and oracle cases built from them.

#include "shader/bvh_reference.hpp"
#include "rdna2_oracle/amdgpu_umd.hpp"
#include "rdna2_oracle/validator.hpp"
#include "shader/resource_tracker.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace ame::bvh_probe
{
    using VerifyFn = bool (*)(const rdna2_oracle::DispatchSpec&, const std::vector<uint32_t>&, std::string_view);

    namespace
    {
        using bvh_ref::f32;
        using bvh_ref::u32;

        // Input buffer layout of a probe dispatch (bytes). Each workgroup owns a slot of kSlotNodes 64-byte nodes.
        // Each lane has one T# and one 64-byte record holding its address VGPRs.
        constexpr uint32_t kSlotNodes = 64;
        constexpr uint32_t kSlotBytes = kSlotNodes * 64u;
        constexpr uint32_t kMaxGroups = 64;
        constexpr uint32_t kNodeBytes = kMaxGroups * kSlotBytes;
        constexpr uint32_t kTsharpOffset = kNodeBytes;
        constexpr uint32_t kRayOffset = kTsharpOffset + kMaxGroups * 16u;
        constexpr uint32_t kRecordDwords = 16;

        struct Variant
        {
            bool bvh64{false};
            bool a16{false};
            bool wave64{false};
            // bvh64 only: the T# is used as stored and the buffer VA >> 3, masked to 45 bits, is added to each lane's
            // node pointer.
            bool node_relative{false};
        };

        std::vector<uint32_t> probeKernel(const Variant& v)
        {
            std::vector<uint32_t> c = {
                v.wave64 ? 0x8F098608u : 0x8F098508u, // s_lshl_b32 s9, s8, 6 / 5
                0x4A020009u,                          // v_add_nc_u32 v1, s9, v0
                0x34040286u,                          // v_lshlrev_b32 v2, 6, v1
                0x800A0400u,                          // s_add_u32 s10, s0, s4
                0x820B8001u,                          // s_addc_u32 s11, s1, 0
                0x8F108408u,                          // s_lshl_b32 s16, s8, 4
                0x80100510u,                          // s_add_u32 s16, s16, s5
                0xF4080300u, 0x20000000u,             // s_load_dwordx4 s[12:15], s[0:1], s16
                0xDC388000u, 0x080A0002u,             // global_load_dwordx4 v[8:11], v2, s[10:11]
                0xDC388010u, 0x0C0A0002u,             // global_load_dwordx4 v[12:15], v2, s[10:11] offset:16
                0xDC388020u, 0x100A0002u,             // global_load_dwordx4 v[16:19], v2, s[10:11] offset:32
                0x90948800u,                          // s_lshr_b64 s[20:21], s[0:1], 8
                0xBF8CC07Fu,                          // s_waitcnt lgkmcnt(0)
            };
            if (v.node_relative)
            {
                c.insert(c.end(), {
                                      0x90968300u,              // s_lshr_b64 s[22:23], s[0:1], 3
                                      0x8717FF17u, 0x00001FFFu, // s_and_b32 s23, s23, 0x1fff
                                      0xBF8C3F70u,              // s_waitcnt vmcnt(0)
                                      0xD70F6A08u, 0x00021016u, // v_add_co_u32 v8, vcc, s22, v8
                                      0x50121217u,              // v_add_co_ci_u32 v9, vcc, s23, v9, vcc
                                  });
            }
            else
            {
                c.insert(c.end(), {
                                      0x8715FF15u, 0x000000FFu, // s_and_b32 s21, s21, 0xff (VA bits 47:40)
                                      0x800C140Cu,              // s_add_u32 s12, s12, s20
                                      0x820D150Du,              // s_addc_u32 s13, s13, s21
                                      0xBF8C3F70u, // s_waitcnt vmcnt(0)
                                  });
            }
            // image_bvh[64]_intersect_ray v[4:7], v[8:...], s[12:15] [a16]
            c.push_back(v.bvh64 ? 0xF19C9F01u : 0xF1989F01u);
            c.push_back(v.a16 ? 0x40030408u : 0x00030408u);
            c.insert(c.end(), {
                                  0xBF8C3F70u,              // s_waitcnt vmcnt(0)
                                  0x34060284u,              // v_lshlrev_b32 v3, 4, v1
                                  0xDC788000u, 0x00020403u, // global_store_dwordx4 v3, v[4:7], s[2:3]
                                  0xBF810000u,              // s_endpgm
                              });
            return c;
        }

        // One workgroup's worth of inputs: its T#, its node slot and the per-lane address VGPRs.
        struct GroupCase
        {
            std::string family{};
            std::array<uint32_t, 4> tsharp{};
            std::array<uint32_t, kSlotNodes * 16u> nodes{};
            std::vector<std::array<uint32_t, 12>> lanes{};
        };

        struct Batch
        {
            Variant var{};
            std::vector<GroupCase> groups{};
        };

        uint32_t lanesPerGroup(const Variant& v)
        {
            return v.wave64 ? 64u : 32u;
        }

        // Dword layout of the input buffer for a batch.
        std::vector<uint32_t> batchInput(const Batch& b)
        {
            const uint32_t lanes = lanesPerGroup(b.var);
            std::vector<uint32_t> in((kRayOffset + kMaxGroups * lanes * kRecordDwords * 4u) / 4u, 0u);
            for (size_t g = 0; g < b.groups.size(); ++g)
            {
                const auto& gc = b.groups[g];
                std::memcpy(&in[(g * kSlotBytes) / 4u], gc.nodes.data(), sizeof(gc.nodes));
                std::memcpy(&in[(kTsharpOffset + g * 16u) / 4u], gc.tsharp.data(), 16u);
                for (uint32_t l = 0; l < lanes && l < gc.lanes.size(); ++l)
                {
                    std::memcpy(&in[kRayOffset / 4u + (g * lanes + l) * kRecordDwords], gc.lanes[l].data(), 48u);
                }
            }
            return in;
        }

        std::array<uint32_t, 4> model(const Batch& b, const std::vector<uint32_t>& in, size_t g, uint32_t l)
        {
            const auto& gc = b.groups[g];
            const bvh_ref::MemoryReader mem = [&](uint64_t addr) -> uint32_t {
                return (addr / 4u < in.size()) ? in[addr / 4u] : 0u;
            };
            return bvh_ref::intersect(gc.tsharp, gc.lanes[l].data(), b.var.bvh64, b.var.a16, mem);
        }

        // generators
        struct Rng
        {
            std::mt19937_64 gen;
            explicit Rng(uint64_t seed) : gen(seed) {}
            float uniform(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(gen); }
            uint32_t below(uint32_t n) { return static_cast<uint32_t>(gen() % n); }
            bool chance(uint32_t pct) { return below(100) < pct; }
            uint32_t bits() { return static_cast<uint32_t>(gen()); }
        };

        uint16_t toHalf(float f)
        {
            // Round to nearest even through the hardware-independent path: f32 -> f16.
            const uint32_t x = u32(f);
            const uint32_t sign = (x >> 16) & 0x8000u;
            const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = x & 0x7FFFFFu;
            if (((x >> 23) & 0xFFu) == 0xFFu)
            {
                return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u | (mant >> 13) : 0u));
            }
            if (exp >= 31)
            {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
            if (exp <= 0)
            {
                if (exp < -10)
                {
                    return static_cast<uint16_t>(sign);
                }
                mant |= 0x800000u;
                const uint32_t shift = static_cast<uint32_t>(14 - exp);
                uint32_t h = mant >> shift;
                const uint32_t rem = mant & ((1u << shift) - 1u);
                const uint32_t half = 1u << (shift - 1u);
                if (rem > half || (rem == half && (h & 1u)))
                {
                    ++h;
                }
                return static_cast<uint16_t>(sign | h);
            }
            uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
            const uint32_t rem = mant & 0x1FFFu;
            if (rem > 0x1000u || (rem == 0x1000u && (h & 1u)))
            {
                ++h;
            }
            return static_cast<uint16_t>(sign | h);
        }

        struct RayIn
        {
            uint64_t node{0};
            float extent{INFINITY};
            std::array<float, 3> o{}, d{}, inv{};
        };

        std::array<uint32_t, 12> encodeRay(const Variant& v, const RayIn& r)
        {
            std::array<uint32_t, 12> a{};
            uint32_t i = 0;
            a[i++] = static_cast<uint32_t>(r.node);
            if (v.bvh64)
            {
                a[i++] = static_cast<uint32_t>(r.node >> 32);
            }
            a[i++] = u32(r.extent);
            for (float x : r.o)
            {
                a[i++] = u32(x);
            }
            if (v.a16)
            {
                a[i++] = toHalf(r.d[0]) | (static_cast<uint32_t>(toHalf(r.d[1])) << 16);
                a[i++] = toHalf(r.d[2]) | (static_cast<uint32_t>(toHalf(r.inv[0])) << 16);
                a[i++] = toHalf(r.inv[1]) | (static_cast<uint32_t>(toHalf(r.inv[2])) << 16);
            }
            else
            {
                for (float x : r.d)
                {
                    a[i++] = u32(x);
                }
                for (float x : r.inv)
                {
                    a[i++] = u32(x);
                }
            }
            return a;
        }

        RayIn randomRay(Rng& R)
        {
            RayIn r{};
            for (auto& x : r.o)
            {
                x = R.uniform(-4.0f, 4.0f);
            }
            float len = 0.0f;
            do
            {
                for (auto& x : r.d)
                {
                    x = R.uniform(-1.0f, 1.0f);
                }
                len = std::sqrt(r.d[0] * r.d[0] + r.d[1] * r.d[1] + r.d[2] * r.d[2]);
            } while (len < 0.1f);
            for (uint32_t k = 0; k < 3; ++k)
            {
                r.d[k] /= len;
                r.inv[k] = 1.0f / r.d[k];
            }
            r.extent = R.chance(20) ? INFINITY : R.uniform(0.0f, 16.0f);
            return r;
        }

        // A T# over a group's node slot (word 0 is relative to the input buffer; the kernel adds its VA).
        std::array<uint32_t, 4> slotTsharp(size_t g, uint32_t grow, bool sort, uint64_t size, bool ij)
        {
            return {static_cast<uint32_t>((g * kSlotBytes) >> 8), (grow << 23) | (sort ? 0x80000000u : 0u),
                    static_cast<uint32_t>(size), static_cast<uint32_t>(size >> 32) | (ij ? (1u << 24) : 0u) | 0x80000000u};
        }

        void putNodeWord(GroupCase& gc, uint32_t node, uint32_t w, uint32_t v)
        {
            gc.nodes[node * 16u + w] = v;
        }

        void randomBoxNode(Rng& R, GroupCase& gc, uint32_t node, bool box32, const RayIn& r)
        {
            // Two 64-byte halves for box32 (node and node + 1).
            for (uint32_t c = 0; c < 4; ++c)
            {
                putNodeWord(gc, node, c, R.chance(10) ? 0xFFFFFFFFu : R.bits());
                float lo[3], hi[3];
                const float t = R.uniform(-2.0f, 12.0f);
                for (uint32_t k = 0; k < 3; ++k)
                {
                    const float center = r.o[k] + r.d[k] * t + R.uniform(-1.5f, 1.5f);
                    const float ext = R.uniform(0.0f, 1.5f);
                    lo[k] = center - ext;
                    hi[k] = center + ext;
                    if (R.chance(3))
                    {
                        std::swap(lo[k], hi[k]);
                    }
                }
                if (box32)
                {
                    for (uint32_t k = 0; k < 3; ++k)
                    {
                        const uint32_t wl = 4u + 6u * c + k;
                        const uint32_t wh = wl + 3u;
                        putNodeWord(gc, node + wl / 16u, wl % 16u, u32(lo[k]));
                        putNodeWord(gc, node + wh / 16u, wh % 16u, u32(hi[k]));
                    }
                }
                else
                {
                    const uint16_t h[6] = {toHalf(lo[0]), toHalf(lo[1]), toHalf(lo[2]),
                                           toHalf(hi[0]), toHalf(hi[1]), toHalf(hi[2])};
                    for (uint32_t p = 0; p < 3; ++p)
                    {
                        putNodeWord(gc, node, 4u + 3u * c + p, h[2 * p] | (static_cast<uint32_t>(h[2 * p + 1]) << 16));
                    }
                }
            }
        }

        GroupCase genBox(Rng& R, const Variant& v, size_t g, bool box32)
        {
            GroupCase gc{};
            gc.family = box32 ? "box32" : "box16";
            gc.tsharp = slotTsharp(g, R.chance(50) ? 0u : R.below(256), R.chance(70), kSlotNodes - 1u, R.chance(50));
            const uint32_t lanes = lanesPerGroup(v);
            const uint32_t step = box32 ? 2u : 1u;
            for (uint32_t l = 0; l < lanes; ++l)
            {
                RayIn r = randomRay(R);
                const uint32_t node = (l * step) % kSlotNodes;
                randomBoxNode(R, gc, node, box32, r);
                r.node = (static_cast<uint64_t>(node) << 3) | (box32 ? 5u : 4u);
                gc.lanes.push_back(encodeRay(v, r));
            }
            return gc;
        }

        GroupCase genTriangle(Rng& R, const Variant& v, size_t g)
        {
            GroupCase gc{};
            gc.family = "triangle";
            gc.tsharp = slotTsharp(g, R.below(4), R.chance(50), kSlotNodes - 1u, R.chance(50));
            const uint32_t lanes = lanesPerGroup(v);
            for (uint32_t l = 0; l < lanes; ++l)
            {
                RayIn r = randomRay(R);
                const uint32_t node = l % kSlotNodes;
                const float t = R.uniform(-1.0f, 10.0f);
                const float c[3] = {r.o[0] + r.d[0] * t, r.o[1] + r.d[1] * t, r.o[2] + r.d[2] * t};
                for (uint32_t w = 0; w < 15; ++w)
                {
                    putNodeWord(gc, node, w, u32(c[w % 3] + R.uniform(-1.0f, 1.0f)));
                }
                putNodeWord(gc, node, 15, R.chance(50) ? 9u : R.bits());
                r.node = (static_cast<uint64_t>(node) << 3) | R.below(4);
                gc.lanes.push_back(encodeRay(v, r));
            }
            return gc;
        }

        float special(Rng& R)
        {
            constexpr uint32_t bits[] = {0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00000u, 0x7F800001u, 0x00000000u,
                                         0x80000000u, 0x00000001u, 0x80000001u, 0x007FFFFFu, 0x7F7FFFFFu, 0xFF7FFFFFu,
                                         0x3F800000u, 0xBF800000u, 0x00800000u, 0x80800000u};
            return f32(bits[R.below(sizeof(bits) / sizeof(bits[0]))]);
        }

        uint16_t specialHalf(Rng& R)
        {
            constexpr uint16_t bits[] = {0x7C00u, 0xFC00u, 0x7E00u, 0xFE00u, 0x7C01u, 0x0000u,
                                         0x8000u, 0x0001u, 0x8001u, 0x03FFu, 0x7BFFu, 0xFBFFu};
            return bits[R.below(sizeof(bits) / sizeof(bits[0]))];
        }

        // v moved by up to max_ulps representable values either way (finite values only).
        float nudge(Rng& R, float v, uint32_t max_ulps)
        {
            const int32_t k = static_cast<int32_t>(R.below(2u * max_ulps + 1u)) - static_cast<int32_t>(max_ulps);
            float r = v;
            for (int32_t i = 0; i < (k < 0 ? -k : k) && std::isfinite(r); ++i)
            {
                r = std::nextafter(r, k < 0 ? -INFINITY : INFINITY);
            }
            return std::isfinite(r) ? r : v;
        }

        void setHalf(uint32_t& w, uint32_t hi, uint16_t h)
        {
            const uint32_t shift = hi * 16u;
            w = (w & ~(0xFFFFu << shift)) | (static_cast<uint32_t>(h) << shift);
        }

        // Grazing and degenerate boxes, special values in every input, extents at the entry distance.
        GroupCase genBoxEdge(Rng& R, const Variant& v, size_t g, bool box32)
        {
            GroupCase gc = genBox(R, v, g, box32);
            gc.family = box32 ? "box32_edge" : "box16_edge";
            const uint32_t grow_pick = R.below(4);
            const uint32_t grow = grow_pick == 0 ? 0u : grow_pick == 1 ? R.below(4) : grow_pick == 2 ? R.below(256) : 255u;
            gc.tsharp[1] = (gc.tsharp[1] & 0x807FFFFFu) | (grow << 23);
            const uint32_t step = box32 ? 2u : 1u;
            const uint32_t first = v.bvh64 ? 2u : 1u; // extent; origin at first + 1, dir / inv_dir after it
            for (uint32_t l = 0; l < gc.lanes.size(); ++l)
            {
                const uint32_t node = (l * step) % kSlotNodes;
                auto& a = gc.lanes[l];
                auto box_word = [&](uint32_t w) -> uint32_t& { return gc.nodes[(node + w / 16u) * 16u + w % 16u]; };
                switch (R.below(8))
                {
                case 0: a[first] = u32(special(R)); break;
                case 1: a[first + 1u + R.below(3)] = u32(special(R)); break;
                case 2:
                    if (!v.a16)
                    {
                        const uint32_t k = R.below(3);
                        a[first + 4u + k] = u32(R.chance(50) ? 0.0f : -0.0f);
                        a[first + 7u + k] = u32(R.chance(50) ? INFINITY : -INFINITY);
                    }
                    break;
                case 3:
                    if (v.a16)
                    {
                        const uint32_t k = R.below(6);
                        setHalf(a[first + 4u + k / 2u], k & 1u, specialHalf(R));
                    }
                    else
                    {
                        a[first + 4u + R.below(6)] = u32(special(R));
                    }
                    break;
                default: break;
                }
                const bvh_ref::Ray ry = bvh_ref::Ray::decode(a.data(), v.bvh64, v.a16);
                for (uint32_t c = 0; c < 4; ++c)
                {
                    const uint32_t what = R.below(5);
                    const uint32_t k = R.below(3);
                    if (box32)
                    {
                        uint32_t& lo = box_word(4u + 6u * c + k);
                        uint32_t& hi = box_word(4u + 6u * c + 3u + k);
                        switch (what)
                        {
                        case 0: hi = lo; break;
                        case 1: (R.chance(50) ? lo : hi) = u32(special(R)); break;
                        case 2: hi = u32(nudge(R, f32(lo), 3)); break;
                        case 3:
                            if (std::isfinite(ry.origin[k])) (R.chance(50) ? lo : hi) = u32(nudge(R, ry.origin[k], 2));
                            break;
                        default: break;
                        }
                    }
                    else
                    {
                        // Halves: lo k at slot k, hi k at slot 3 + k of the three words.
                        auto half_slot = [&](uint32_t s) -> std::pair<uint32_t*, uint32_t> {
                            return {&gc.nodes[node * 16u + 4u + 3u * c + s / 2u], s & 1u};
                        };
                        auto [lw, ls] = half_slot(k);
                        auto [hw, hs] = half_slot(3u + k);
                        switch (what)
                        {
                        case 0: setHalf(*hw, hs, static_cast<uint16_t>(*lw >> (ls * 16u))); break;
                        case 1:
                            if (R.chance(50)) setHalf(*lw, ls, specialHalf(R));
                            else setHalf(*hw, hs, specialHalf(R));
                            break;
                        case 3:
                            if (std::isfinite(ry.origin[k]))
                            {
                                const uint16_t h = toHalf(ry.origin[k]);
                                if (R.chance(50)) setHalf(*lw, ls, h);
                                else setHalf(*hw, hs, h);
                            }
                            break;
                        default: break;
                        }
                    }
                }
                // The extent at a child's entry distance (round to nearest), give or take an ulp.
                if (box32 && R.chance(30))
                {
                    const uint32_t c = R.below(4);
                    float near_t = -INFINITY;
                    for (uint32_t k = 0; k < 3; ++k)
                    {
                        const float lo = f32(box_word(4u + 6u * c + k));
                        const float hi = f32(box_word(4u + 6u * c + 3u + k));
                        const float t0 = (lo - ry.origin[k]) * ry.inv_dir[k];
                        const float t1 = (hi - ry.origin[k]) * ry.inv_dir[k];
                        near_t = std::max(near_t, std::min(t0, t1));
                    }
                    if (std::isfinite(near_t))
                    {
                        a[first] = u32(nudge(R, near_t, 1));
                    }
                }
            }
            return gc;
        }

        // Triangles on a small integer grid around axis-aligned and diagonal rays, plus degenerate cases and special
        // values.
        GroupCase genTriangleEdge(Rng& R, const Variant& v, size_t g)
        {
            GroupCase gc{};
            gc.family = "triangle_edge";
            gc.tsharp = slotTsharp(g, R.below(4), R.chance(50), kSlotNodes - 1u, R.chance(50));
            const uint32_t lanes = lanesPerGroup(v);
            const uint32_t first = v.bvh64 ? 2u : 1u;
            for (uint32_t l = 0; l < lanes; ++l)
            {
                RayIn r{};
                const uint32_t axis = R.below(3);
                for (uint32_t k = 0; k < 3; ++k)
                {
                    r.o[k] = static_cast<float>(static_cast<int32_t>(R.below(5)) - 2);
                    r.d[k] = (k == axis) ? (R.chance(50) ? 1.0f : -1.0f) : 0.0f;
                }
                if (R.chance(30))
                {
                    // Diagonal and tied directions exercise the axis choice.
                    for (uint32_t k = 0; k < 3; ++k)
                    {
                        r.d[k] = static_cast<float>(static_cast<int32_t>(R.below(5)) - 2) * 0.5f;
                    }
                }
                for (uint32_t k = 0; k < 3; ++k)
                {
                    r.inv[k] = 1.0f / r.d[k];
                }
                r.o[axis] -= 8.0f * r.d[axis];
                r.extent = R.chance(50) ? INFINITY : R.uniform(0.0f, 16.0f);
                const uint32_t node = l % kSlotNodes;
                for (uint32_t w = 0; w < 15; ++w)
                {
                    float c = static_cast<float>(static_cast<int32_t>(R.below(5)) - 2);
                    if (R.chance(25))
                    {
                        c += R.uniform(-0.5f, 0.5f);
                    }
                    putNodeWord(gc, node, w, u32(c));
                }
                if (R.chance(15))
                {
                    // A degenerate triangle: one vertex repeated.
                    const uint32_t src = R.below(5), dst = R.below(5);
                    for (uint32_t k = 0; k < 3; ++k)
                    {
                        putNodeWord(gc, node, dst * 3u + k, gc.nodes[node * 16u + src * 3u + k]);
                    }
                }
                if (R.chance(15))
                {
                    putNodeWord(gc, node, R.below(15), u32(special(R)));
                }
                putNodeWord(gc, node, 15, R.chance(50) ? 9u : R.bits());
                r.node = (static_cast<uint64_t>(node) << 3) | R.below(4);
                auto a = encodeRay(v, r);
                if (R.chance(15))
                {
                    const uint32_t k = R.below(v.a16 ? 7u : 10u);
                    if (k == 0) a[first] = u32(special(R));
                    else if (k < 4) a[first + k] = u32(special(R));
                    else if (v.a16) setHalf(a[first + 4u + (k - 4u) / 2u], (k - 4u) & 1u, specialHalf(R));
                    else a[first + k] = u32(special(R));
                }
                gc.lanes.push_back(a);
            }
            return gc;
        }

        // Node types 6 and 7, pointers past the T# size, reserved T# bits, a box32 past the size.
        GroupCase genStructure(Rng& R, const Variant& v, size_t g)
        {
            GroupCase gc = R.chance(50) ? genBox(R, v, g, R.chance(50)) : genTriangle(R, v, g);
            gc.family = "structure";
            const uint64_t size = R.below(kSlotNodes);
            gc.tsharp[2] = static_cast<uint32_t>(size);
            gc.tsharp[3] = (gc.tsharp[3] & ~0x3FFu) | (R.chance(10) ? 0x3FFu : 0u);
            if (R.chance(20))
            {
                gc.tsharp[2] = R.chance(50) ? 0xFFFFFFFFu : gc.tsharp[2];
            }
            if (R.chance(30))
            {
                // One reserved bit. big_page (bit 123) is left clear: the probe buffers use 4 KiB pages, and with it
                // set the unit fetches wrong data from them; the lowering ignores it.
                const uint32_t bit = R.below(15 + 14 + 2);
                if (bit < 15) gc.tsharp[1] |= 1u << (8u + bit);
                else if (bit < 29) gc.tsharp[3] |= 1u << (10u + bit - 15u);
                else gc.tsharp[3] |= 1u << (25u + bit - 29u);
                gc.family = "structure_reserved";
            }
            if (R.chance(25))
            {
                // The T# the corpus builds (sort, no growth, size 2^42 - 1, IJ return) without big_page.
                gc.tsharp[1] = 0x80000000u;
                gc.tsharp[2] = 0xFFFFFFFFu;
                gc.tsharp[3] = 0x810003FFu;
                gc.family = "structure_corpus";
            }
            for (auto& a : gc.lanes)
            {
                uint64_t node = a[0];
                if (R.chance(20))
                {
                    // Another type of the same class, or 6 / 7. Box data read as triangles overflows f32 (not modelled).
                    const bool tri = (node & 7u) < 4u;
                    const uint32_t pick = R.below(tri ? 6u : 4u);
                    node = (node & ~7ull) | (tri ? (pick < 4u ? pick : pick + 2u) : 4u + pick);
                }
                a[0] = static_cast<uint32_t>(node);
            }
            return gc;
        }

        // 64-bit node pointers as the corpus uses them: a T# with base 0 and the full address in the pointer.
        void makeNodeRelative(Batch& b)
        {
            b.var.node_relative = true;
            for (size_t g = 0; g < b.groups.size(); ++g)
            {
                auto& gc = b.groups[g];
                gc.tsharp[0] = 0u;
                gc.tsharp[1] &= ~0xFFu;
                gc.tsharp[2] = 0xFFFFFFFFu;
                gc.tsharp[3] |= 0x3FFu;
                for (auto& a : gc.lanes)
                {
                    const uint64_t node = (a[0] | (static_cast<uint64_t>(a[1]) << 32)) + ((g * kSlotBytes) >> 3);
                    a[0] = static_cast<uint32_t>(node);
                    a[1] = static_cast<uint32_t>(node >> 32);
                }
                gc.family += "_ptr64";
            }
        }

        struct FamilyStats
        {
            uint64_t lanes{0};
            uint64_t mismatches{0};
            uint32_t printed{0};
        };

        void printCase(const Batch& b, const std::vector<uint32_t>& in, size_t g, uint32_t l,
                        const std::array<uint32_t, 4>& hw, const std::array<uint32_t, 4>& ref)
        {
            const auto& gc = b.groups[g];
            const auto& a = gc.lanes[l];
            std::printf("  [%s g%zu l%u] T# %08X %08X %08X %08X\n    vaddr", gc.family.c_str(), g, l, gc.tsharp[0],
                        gc.tsharp[1], gc.tsharp[2], gc.tsharp[3]);
            for (uint32_t i = 0; i < 12; ++i)
            {
                std::printf(" %08X", a[i]);
            }
            const auto r = bvh_ref::Ray::decode(a.data(), b.var.bvh64, b.var.a16);
            std::printf("\n    node %llX ext %g o(%g %g %g) d(%g %g %g) inv(%g %g %g)\n",
                        static_cast<unsigned long long>(r.node), r.extent, r.origin[0], r.origin[1], r.origin[2],
                        r.dir[0], r.dir[1], r.dir[2], r.inv_dir[0], r.inv_dir[1], r.inv_dir[2]);
            const auto t = bvh_ref::Tsharp::decode(gc.tsharp);
            const uint64_t addr = t.base + ((r.node >> 3) << 6);
            const uint32_t words = ((r.node & 7u) == 5u) ? 32u : 16u;
            std::printf("    node words:");
            for (uint32_t w = 0; w < words; ++w)
            {
                const uint64_t at = addr / 4u + w;
                const uint32_t x = at < in.size() ? in[at] : 0u;
                std::printf(" %08X", x);
                if (w == 15)
                {
                    std::printf("\n               ");
                }
            }
            std::printf("\n    hw  %08X %08X %08X %08X (%g %g %g %g)\n    ref %08X %08X %08X %08X (%g %g %g %g)\n",
                        hw[0], hw[1], hw[2], hw[3], f32(hw[0]), f32(hw[1]), f32(hw[2]), f32(hw[3]), ref[0], ref[1],
                        ref[2], ref[3], f32(ref[0]), f32(ref[1]), f32(ref[2]), f32(ref[3]));
        }

        // FSSM root layout over the UMD's user SGPRs: s[0:3] (the buffer VAs) and s[4:7] (params) as root constants.
        std::vector<shader::RootLayoutEntry> rootConstantsLayout()
        {
            std::vector<shader::RootLayoutEntry> layout(2);
            for (uint32_t i = 0; i < 2; ++i)
            {
                layout[i].root_type = shader::root_entry::constants;
                layout[i].first_user_data_dword = static_cast<uint8_t>(4u * i);
                layout[i].user_sgprs = 4u;
                layout[i].root_slot = static_cast<uint8_t>(i);
            }
            return layout;
        }

        std::FILE* dumpFile()
        {
            static std::FILE* f = [] {
                const char* path = std::getenv("AME_BVH_DUMP");
                return path ? std::fopen(path, "w") : nullptr;
            }();
            return f;
        }

        bool runBatch(rdna2_oracle::AmdgpuComputeDevice& gpu, const Batch& b,
                       std::map<std::string, FamilyStats>& stats, uint32_t print_limit)
        {
            const auto code = probeKernel(b.var);
            const auto in = batchInput(b);
            const uint32_t lanes = lanesPerGroup(b.var);
            rdna2_oracle::ComputeDispatchParams p{};
            p.code = code;
            p.workgroup_size = {lanes, 1, 1};
            p.grid_size = {static_cast<uint32_t>(b.groups.size()), 1, 1};
            p.params = {kRayOffset, kTsharpOffset, 0, 0};
            p.input_dwords = in;
            p.output_dword_count = b.groups.size() * lanes * 4u;
            p.vgpr_count = 32;
            p.sgpr_count = 32;
            p.user_sgprs = 8;
            p.wave32 = !b.var.wave64;
            p.tgid_x_en = true;
            p.timeout_ns = 1'000'000'000ull;
            std::vector<uint32_t> out;
            std::string err;
            if (!gpu.dispatchCompute(p, out, &err))
            {
                std::fprintf(stderr, "dispatch failed: %s\n", err.c_str());
                return false;
            }
            for (size_t g = 0; g < b.groups.size(); ++g)
            {
                for (uint32_t l = 0; l < lanes && l < b.groups[g].lanes.size(); ++l)
                {
                    const size_t o = (g * lanes + l) * 4u;
                    const std::array<uint32_t, 4> hw{out[o], out[o + 1], out[o + 2], out[o + 3]};
                    const auto ref = model(b, in, g, l);
                    if (std::FILE* dump = dumpFile())
                    {
                        const auto& gc = b.groups[g];
                        std::fprintf(dump, "%s %d %d", gc.family.c_str(), b.var.bvh64, b.var.a16);
                        for (uint32_t w : gc.tsharp) std::fprintf(dump, " %08X", w);
                        for (uint32_t w : gc.lanes[l]) std::fprintf(dump, " %08X", w);
                        const auto t = bvh_ref::Tsharp::decode(gc.tsharp);
                        const auto r = bvh_ref::Ray::decode(gc.lanes[l].data(), b.var.bvh64, b.var.a16);
                        const uint64_t at = (t.base + ((r.node >> 3) << 6)) / 4u;
                        for (uint32_t w = 0; w < 32; ++w) std::fprintf(dump, " %08X", at + w < in.size() ? in[at + w] : 0u);
                        for (uint32_t w : hw) std::fprintf(dump, " %08X", w);
                        std::fprintf(dump, "\n");
                    }
                    auto& st = stats[b.groups[g].family + (b.var.a16 ? "/a16" : "") + (b.var.bvh64 ? "/64" : "")];
                    ++st.lanes;
                    if (hw != ref)
                    {
                        ++st.mismatches;
                        if (st.printed < print_limit)
                        {
                            ++st.printed;
                            printCase(b, in, g, l, hw, ref);
                        }
                    }
                }
            }
            return true;
        }
    } // namespace

    // Oracle cases: fixed-seed batches of every family in FSSM mode with the buffer VAs as root constants.
    bool runOracleCases(VerifyFn verify, std::string_view preferred_vk, bool wave64)
    {
        bool ok = true;
        for (uint32_t form = 0; form < 4; ++form)
        {
            Batch b{};
            b.var.bvh64 = (form & 1u) != 0u;
            b.var.a16 = (form & 2u) != 0u;
            b.var.wave64 = wave64;
            Rng R(0xB4B0u + form * 7u + (wave64 ? 100u : 0u));
            constexpr size_t kGroups = 14;
            for (size_t g = 0; g < kGroups; ++g)
            {
                switch (g % 7u)
                {
                case 0: b.groups.push_back(genBox(R, b.var, g, true)); break;
                case 1: b.groups.push_back(genBox(R, b.var, g, false)); break;
                case 2: b.groups.push_back(genTriangle(R, b.var, g)); break;
                case 3: b.groups.push_back(genBoxEdge(R, b.var, g, true)); break;
                case 4: b.groups.push_back(genBoxEdge(R, b.var, g, false)); break;
                case 5: b.groups.push_back(genTriangleEdge(R, b.var, g)); break;
                default: b.groups.push_back(genStructure(R, b.var, g)); break;
                }
            }
            // wave64 bvh64 cases take 64-bit node pointers (base-0 T#), the corpus' form.
            if (b.var.bvh64 && wave64)
            {
                makeNodeRelative(b);
            }
            const uint32_t lanes = lanesPerGroup(b.var);
            rdna2_oracle::DispatchSpec spec{};
            spec.name = std::string(b.var.bvh64 ? "image_bvh64_intersect_ray" : "image_bvh_intersect_ray") +
                        (b.var.a16 ? "_a16" : "") + (b.var.node_relative ? "_ptr64" : "") + (wave64 ? "_wave64" : "");
            spec.gfx10_code = probeKernel(b.var);
            spec.compile_opts.wave32 = !wave64;
            // The probe is lane-local, so 32-wide subgroups would run it as half waves; the corpus kernels are
            // dual-banked there, so test that layout.
            spec.compile_opts.features.half_waves = false;
            spec.compile_opts.workgroup_size = {lanes, 1u, 1u};
            spec.grid_size = {static_cast<uint32_t>(b.groups.size()), 1u, 1u};
            spec.params = {kRayOffset, kTsharpOffset, 0u, 0u};
            spec.input_dwords = batchInput(b);
            spec.output_dword_count = b.groups.size() * lanes * 4u;
            spec.vgpr_count = 32u;
            spec.sgpr_count = 32u;
            spec.root_layout = rootConstantsLayout();
            std::vector<uint32_t> expected(spec.output_dword_count, 0u);
            for (size_t g = 0; g < b.groups.size(); ++g)
            {
                for (uint32_t l = 0; l < lanes; ++l)
                {
                    const auto r = model(b, spec.input_dwords, g, l);
                    std::copy(r.begin(), r.end(), expected.begin() + static_cast<std::ptrdiff_t>((g * lanes + l) * 4u));
                }
            }
            ok &= verify(spec, expected, preferred_vk);
        }
        return ok;
    }

    // s_load and s_buffer_load from computed bases, read through the address table: an s_buffer_load dword reads
    // 0 unless wholly below NUM_RECORDS; unaligned offsets drop their low bits.
    bool runSmemGuestCase(VerifyFn verify, std::string_view preferred_vk)
    {
        rdna2_oracle::DispatchSpec spec{};
        spec.name = "smem_guest_address";
        spec.vgpr_count = 24u;
        spec.sgpr_count = 40u;
        spec.gfx10_code = {
            0xBE8C0300u,              // s_mov_b32 s12, s0
            0x870DFF01u, 0x0000FFFFu, // s_and_b32 s13, s1, 0xffff
            0xBE8E0304u,              // s_mov_b32 s14, s4
            0xBE8F03FFu, 0x31014FACu, // s_mov_b32 s15, 0x31014fac
            0xF42C0406u, 0xFA000000u, // s_buffer_load_dwordx8 s[16:23], s[12:15], 0x0
            0xF4280606u, 0x0A000000u, // s_buffer_load_dwordx4 s[24:27], s[12:15], s5
            0x80080600u,              // s_add_u32 s8, s0, s6
            0x82098001u,              // s_addc_u32 s9, s1, 0
            0xF4080704u, 0xFA000010u, // s_load_dwordx4 s[28:31], s[8:9], 0x10
            0xF4000804u, 0x0E000000u, // s_load_dword s32, s[8:9], s7
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0x7E020210u,              // v_mov_b32 v1, s16
            0x7E040211u,              // v_mov_b32 v2, s17
            0x7E060212u,              // v_mov_b32 v3, s18
            0x7E080213u,              // v_mov_b32 v4, s19
            0x7E0A0214u,              // v_mov_b32 v5, s20
            0x7E0C0215u,              // v_mov_b32 v6, s21
            0x7E0E0216u,              // v_mov_b32 v7, s22
            0x7E100217u,              // v_mov_b32 v8, s23
            0x7E120218u,              // v_mov_b32 v9, s24
            0x7E140219u,              // v_mov_b32 v10, s25
            0x7E16021Au,              // v_mov_b32 v11, s26
            0x7E18021Bu,              // v_mov_b32 v12, s27
            0x7E1A021Cu,              // v_mov_b32 v13, s28
            0x7E1C021Du,              // v_mov_b32 v14, s29
            0x7E1E021Eu,              // v_mov_b32 v15, s30
            0x7E20021Fu,              // v_mov_b32 v16, s31
            0x7E220220u,              // v_mov_b32 v17, s32
            0x34000082u,              // v_lshlrev_b32 v0, 2, v0
            0xDC708000u, 0x00020100u, // global_store_dword v0, v1, s[2:3]
            0xDC708080u, 0x00020200u, // global_store_dword v0, v2, s[2:3] offset:128
            0xDC708100u, 0x00020300u, // global_store_dword v0, v3, s[2:3] offset:256
            0xDC708180u, 0x00020400u, // global_store_dword v0, v4, s[2:3] offset:384
            0xDC708200u, 0x00020500u, // global_store_dword v0, v5, s[2:3] offset:512
            0xDC708280u, 0x00020600u, // global_store_dword v0, v6, s[2:3] offset:640
            0xDC708300u, 0x00020700u, // global_store_dword v0, v7, s[2:3] offset:768
            0xDC708380u, 0x00020800u, // global_store_dword v0, v8, s[2:3] offset:896
            0xDC708400u, 0x00020900u, // global_store_dword v0, v9, s[2:3] offset:1024
            0xDC708480u, 0x00020A00u, // global_store_dword v0, v10, s[2:3] offset:1152
            0xDC708500u, 0x00020B00u, // global_store_dword v0, v11, s[2:3] offset:1280
            0xDC708580u, 0x00020C00u, // global_store_dword v0, v12, s[2:3] offset:1408
            0xDC708600u, 0x00020D00u, // global_store_dword v0, v13, s[2:3] offset:1536
            0xDC708680u, 0x00020E00u, // global_store_dword v0, v14, s[2:3] offset:1664
            0xDC708700u, 0x00020F00u, // global_store_dword v0, v15, s[2:3] offset:1792
            0xDC708780u, 0x00021000u, // global_store_dword v0, v16, s[2:3] offset:1920
            0x4A2400FFu, 0x00000800u, // v_add_nc_u32 v18, 0x800, v0
            0xDC708000u, 0x00021112u, // global_store_dword v18, v17, s[2:3]
            0xBF810000u,              // s_endpgm
        };
        spec.root_layout = rootConstantsLayout();
        // NUM_RECORDS 18 bytes, s_buffer_load soffset 14, s_load base offset 0x40 and soffset 0x26.
        spec.params = {18u, 14u, 0x40u, 0x26u};
        spec.input_dwords.resize(64);
        for (uint32_t i = 0; i < spec.input_dwords.size(); ++i)
        {
            spec.input_dwords[i] = 0xA5000000u + i * 0x10203u;
        }
        spec.output_dword_count = 17u * 32u;
        const auto& in = spec.input_dwords;
        std::array<uint32_t, 17> v{};
        for (uint32_t k = 0; k < 8; ++k)
        {
            v[k] = (4u * k + 4u <= 18u) ? in[k] : 0u;
        }
        for (uint32_t k = 0; k < 4; ++k)
        {
            const uint32_t at = (14u & ~3u) + 4u * k;
            v[8u + k] = (at + 4u <= 18u) ? in[at / 4u] : 0u;
        }
        for (uint32_t k = 0; k < 4; ++k)
        {
            v[12u + k] = in[(0x40u + 0x10u) / 4u + k];
        }
        v[16] = in[((0x40u + 0x26u) & ~3u) / 4u];
        std::vector<uint32_t> expected(spec.output_dword_count);
        for (uint32_t s = 0; s < 17; ++s)
        {
            for (uint32_t l = 0; l < 32; ++l)
            {
                expected[s * 32u + l] = v[s];
            }
        }
        return verify(spec, expected, preferred_vk);
    }

    int runSweep(int argc, char** argv)
    {
        const uint64_t seed = argc > 0 ? std::strtoull(argv[0], nullptr, 0) : 1u;
        const uint32_t batches = argc > 1 ? static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 0)) : 8u;
        const std::string_view only = argc > 2 ? std::string_view(argv[2]) : std::string_view{};
        const uint32_t print_limit = argc > 3 ? static_cast<uint32_t>(std::strtoul(argv[3], nullptr, 0)) : 4u;
        std::string err;
        auto gpu = rdna2_oracle::AmdgpuComputeDevice::openFirstAmdGpu(&err);
        if (!gpu)
        {
            std::fprintf(stderr, "no Radeon: %s\n", err.c_str());
            return 1;
        }
        Rng R(seed);
        std::map<std::string, FamilyStats> stats;
        for (uint32_t i = 0; i < batches; ++i)
        {
            Batch b{};
            b.var.bvh64 = (i & 1u) != 0u;
            b.var.a16 = (i & 2u) != 0u;
            for (size_t g = 0; g < 32; ++g)
            {
                static constexpr std::string_view kFamilies[] = {"box32",      "box16",         "triangle", "box32_edge",
                                                                 "box16_edge", "triangle_edge", "structure"};
                const uint32_t pick = R.below(7);
                if (!only.empty() && only != kFamilies[pick])
                {
                    --g;
                    continue;
                }
                switch (pick)
                {
                case 0: b.groups.push_back(genBox(R, b.var, g, true)); break;
                case 1: b.groups.push_back(genBox(R, b.var, g, false)); break;
                case 2: b.groups.push_back(genTriangle(R, b.var, g)); break;
                case 3: b.groups.push_back(genBoxEdge(R, b.var, g, true)); break;
                case 4: b.groups.push_back(genBoxEdge(R, b.var, g, false)); break;
                case 5: b.groups.push_back(genTriangleEdge(R, b.var, g)); break;
                default: b.groups.push_back(genStructure(R, b.var, g)); break;
                }
            }
            if (b.var.bvh64 && (i & 4u) != 0u)
            {
                makeNodeRelative(b);
            }
            if (!runBatch(*gpu, b, stats, print_limit))
            {
                return 1;
            }
        }
        bool clean = true;
        for (const auto& [name, st] : stats)
        {
            std::printf("%-20s %8llu lanes %8llu mismatches\n", name.c_str(), static_cast<unsigned long long>(st.lanes),
                        static_cast<unsigned long long>(st.mismatches));
            clean &= st.mismatches == 0;
        }
        return clean ? 0 : 2;
    }
} // namespace ame::bvh_probe
