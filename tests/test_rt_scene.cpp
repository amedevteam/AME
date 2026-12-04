// The ray tracing differential test's CPU-written XDXR structures (apps/dev/rt_scene): headers, parent tables and
// instance nodes are consistent, and a walk of the nodes with the intersection unit's model (shader/bvh_reference.hpp,
// what the image_bvh emulation follows) finds the same closest hit as a brute-force test of every triangle, for
// random rays and for rays aimed at vertices and edge midpoints. The shadow tables hold the same leaves and instance
// nodes under the pointers the lift computes.

#include "apps/dev/rt_scene.hpp"
#include "check.hpp"
#include "shader/xdxr.hpp"
#include "shader/xdxr_shadow.hpp"

#include <bit>
#include <cstdio>
#include <cstring>
#include <random>

namespace
{
    namespace rt = ame::dev::rt;
    namespace x = ame::shader::xdxr;

    constexpr uint64_t kBase = 0x2'4000'0000ull;

    bool sameHit(const rt::Hit& a, const rt::Hit& b)
    {
        if (a.hit != b.hit) return false;
        if (!a.hit) return true;
        return a.instance == b.instance && a.geometry == b.geometry && a.primitive == b.primitive &&
               std::bit_cast<uint32_t>(a.t) == std::bit_cast<uint32_t>(b.t) &&
               std::bit_cast<uint32_t>(a.u) == std::bit_cast<uint32_t>(b.u) &&
               std::bit_cast<uint32_t>(a.v) == std::bit_cast<uint32_t>(b.v);
    }

    std::vector<rt::Ray> makeRays(const rt::Scene& scene, uint32_t random_rays)
    {
        std::vector<rt::Ray> rays;
        std::mt19937 rng(77);
        std::uniform_real_distribution<float> pos(-3.0f, 3.0f);
        std::uniform_real_distribution<float> dir(-1.0f, 1.0f);
        for (uint32_t i = 0; i < random_rays; ++i)
        {
            rt::Ray r{};
            r.origin = {pos(rng), pos(rng), pos(rng)};
            r.dir = {dir(rng), dir(rng), dir(rng)};
            r.tmin = (i % 7u == 0u) ? 0.5f : 0.0f;
            r.tmax = (i % 5u == 0u) ? 2.0f : 1000.0f;
            r.mask = (i % 11u == 0u) ? 0x0Fu : 0xFFu;
            rays.push_back(r);
        }
        // Aimed at the vertices and edge midpoints of every world-space triangle of the first two instances.
        for (uint32_t ii = 0; ii < 2u && ii < scene.instances.size(); ++ii)
        {
            const auto& in = scene.instances[ii];
            const auto& m = scene.meshes[in.mesh];
            for (size_t t = 0; t * 3u < m.indices.size(); t += 3u)
            {
                for (uint32_t e = 0; e < 3u; ++e)
                {
                    const auto& a = m.vertices[m.indices[t * 3u + e]];
                    const auto& b = m.vertices[m.indices[t * 3u + (e + 1u) % 3u]];
                    for (const float f : {0.0f, 0.5f})
                    {
                        std::array<float, 3> p{};
                        for (int k = 0; k < 3; ++k) p[k] = a[k] + (b[k] - a[k]) * f;
                        std::array<float, 3> w{};
                        for (int k = 0; k < 3; ++k)
                        {
                            w[k] = in.transform[k * 4] * p[0] + in.transform[k * 4 + 1] * p[1] +
                                   in.transform[k * 4 + 2] * p[2] + in.transform[k * 4 + 3];
                        }
                        rt::Ray r{};
                        r.origin = {0.25f, 0.5f, 0.125f};
                        for (int k = 0; k < 3; ++k) r.dir[k] = w[k] - r.origin[k];
                        r.tmax = 1000.0f;
                        rays.push_back(r);
                    }
                }
            }
        }
        return rays;
    }

    // With the builder's verbatim bounds (pad_ulps 0) a ray grazing a box face can miss a triangle brute force
    // hits; those must all be hits near an edge or vertex. Padded bounds must find every hit.
    void checkScene(rt::SceneMode mode, const rt::XdxrOptions& opt)
    {
        const rt::Scene scene = rt::makeScene(mode);
        const rt::GuestBvh bvh = rt::writeXdxr(scene, kBase, opt);
        char name[64];
        std::snprintf(name, sizeof(name), "%s%s%s pad %u", rt::sceneModeName(mode), opt.box16 ? " box16" : "",
                      opt.pair_triangles ? "" : " unpaired", opt.pad_ulps);
        const std::string err = rt::checkXdxr(scene, bvh);
        if (!err.empty()) std::fprintf(stderr, "[FAIL] %s: %s\n", name, err.c_str());
        CHECK(err.empty());
        CHECK(bvh.tlas_va % 256u == 0u);

        const std::vector<rt::Ray> rays = makeRays(scene, 4096);
        const rt::BruteForce brute(scene, opt);
        CHECK(bvh.tlas_va == kBase);
        uint32_t hits = 0, ties = 0, edge = 0, differ = 0, differ_inner = 0, tests = 0;
        for (const rt::Ray& r : rays)
        {
            const rt::Hit a = brute.trace(r);
            uint32_t visited = 0;
            const rt::Hit b = rt::traceXdxr(bvh, r, &visited);
            tests += visited;
            hits += a.hit;
            if (a.tie || b.tie)
            {
                ++ties;
                CHECK(a.hit == b.hit && std::bit_cast<uint32_t>(a.t) == std::bit_cast<uint32_t>(b.t));
                continue;
            }
            edge += a.near_edge;
            if (!sameHit(a, b))
            {
                ++differ;
                if (!a.near_edge && differ_inner++ < 5)
                {
                    std::fprintf(stderr, "  ray (%g %g %g) -> (%g %g %g): brute %d i%u g%u p%u t%a, walk %d i%u g%u p%u t%a\n",
                                 r.origin[0], r.origin[1], r.origin[2], r.dir[0], r.dir[1], r.dir[2], a.hit, a.instance,
                                 a.geometry, a.primitive, a.t, b.hit, b.instance, b.geometry, b.primitive, b.t);
                }
            }
        }
        CHECK(differ_inner == 0u);
        CHECK(opt.pad_ulps == 0u || differ == 0u);
        // Most rays start inside the room and hit it.
        CHECK(mode == rt::SceneMode::empty ? hits == 0u : hits * 2u > rays.size());
        std::printf("[INFO] %s: %zu rays, %u hits, %u ties, %u near an edge, %u different (%u away from edges), "
                    "%.1f node tests per ray\n",
                    name, rays.size(), hits, ties, edge, differ, differ_inner,
                    static_cast<double>(tests) / static_cast<double>(rays.size()));

        // Shadow tables: the leaf and instance node under each pointer the lift computes match the XDXR ones.
        const rt::GuestBvh shadow = rt::writeShadow(scene, kBase + 0x100000u);
        CHECK(shadow.tlas_va % 256u == 0u);
        // Programs gate their walks on the root's validity outside them.
        const auto valid = [](uint32_t p) { return static_cast<int32_t>(p) > 0; };
        CHECK(valid(shadow.read(shadow.tlas_va + offsetof(x::XboxBvh4Header, rootNodePtr))) ==
              valid(bvh.read(bvh.tlas_va + offsetof(x::XboxBvh4Header, rootNodePtr))));
        for (uint32_t i = 0; i < scene.instances.size(); ++i)
        {
            if (scene.instances[i].mask == 0u) continue; // not in the XDXR TLAS
            const uint64_t node = shadow.tlas_va + x::nodeOffset(ame::shader::xdxr_shadow::instanceNodePointer(i));
            CHECK(shadow.read(node + offsetof(x::XboxBvh4Instance, InstanceIndex_remove)) == i);
            const uint64_t blas = uint64_t{shadow.read(node + offsetof(x::XboxBvh4Instance, AccelerationStructure256BAligned))} << 8;
            CHECK(blas == shadow.blas_va[scene.instances[i].mesh]);
            // Every field but the BLAS address, root and parent pointers equals the XDXR instance node's.
            const uint64_t xdxr_elems = bvh.tlas_va + bvh.read(bvh.tlas_va + offsetof(x::XboxBvh4Header, offsetToElements));
            bool found = false;
            for (uint32_t k = 0; k < scene.instances.size() && !found; ++k)
            {
                const uint64_t xn = xdxr_elems + uint64_t{k} * sizeof(x::XboxBvh4Instance);
                if (bvh.read(xn + offsetof(x::XboxBvh4Instance, InstanceIndex_remove)) != i) continue;
                found = true;
                for (uint32_t w = 0; w < 32u; ++w)
                {
                    const uint32_t off = w * 4u;
                    if (off == 56u || off == 60u || off == 116u) continue;
                    CHECK(bvh.read(xn + off) == shadow.read(node + off));
                }
            }
            CHECK(found);
        }
        for (size_t mi = 0; mi < scene.meshes.size(); ++mi)
        {
            const auto& m = scene.meshes[mi];
            const uint64_t blas = shadow.blas_va[mi];
            for (uint32_t g = 0; g + 1u < m.first_tri.size(); ++g)
            {
                const uint32_t first = shadow.read(blas + ame::shader::xdxr_shadow::kHeaderBytes + g * 4u);
                for (uint32_t p = 0; p < m.first_tri[g + 1u] - m.first_tri[g]; ++p)
                {
                    const uint64_t leaf =
                        blas + x::nodeOffset(ame::shader::xdxr_shadow::leafNodePointer(first + p * ame::shader::xdxr_shadow::kLeafBytes));
                    CHECK(shadow.read(leaf + offsetof(x::XboxBvh4Leaf, BasePrimitiveIndex)) == p);
                    CHECK(shadow.read(leaf + offsetof(x::XboxBvh4Leaf, GeometryIndexAndFlags)) >> 8 == g);
                }
            }
        }
    }
} // namespace

int main()
{
    for (const rt::SceneMode mode : {rt::SceneMode::clean, rt::SceneMode::edges, rt::SceneMode::empty})
    {
        checkScene(mode, {});
        checkScene(mode, {.pad_ulps = 2});
        checkScene(mode, {.box16 = true});
        checkScene(mode, {.pair_triangles = false, .pad_ulps = 2});
    }
    // The builder pairs the triangles of every grid quad, in both scenes (clean keeps the diagonals shared).
    for (const rt::SceneMode mode : {rt::SceneMode::clean, rt::SceneMode::edges})
    {
        const rt::Scene scene = rt::makeScene(mode);
        const rt::GuestBvh bvh = rt::writeXdxr(scene, kBase);
        const uint64_t blas = bvh.blas_va[0];
        const uint32_t elems = bvh.read(blas + offsetof(x::XboxBvh4Header, offsetToElements));
        const uint32_t n = bvh.read(blas + offsetof(x::XboxBvh4Header, numElements));
        uint32_t quads = 0;
        for (uint32_t i = 0; i < n; ++i)
        {
            quads += (bvh.read(blas + elems + i * 64u + offsetof(x::XboxBvh4Leaf, GeometryIndexAndFlags)) &
                      x::kGeometryFlagQuadPrim) != 0u;
        }
        CHECK(quads * 2u == scene.meshes[0].indices.size() / 3u);
    }
    if (g_failures != 0)
    {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] rt_scene\n");
    return 0;
}
