#pragma once

// Synthetic two-level ray tracing scenes for the ray tracing differential test (ame-dev diff-rt): the scene as
// Vulkan build inputs, as a CPU-written XDXR acceleration structure in guest memory (what XboxBvhBuilder.dll
// leaves and the emulated image_bvh traversal reads), as the native path's shadow tables (shader/xdxr.hpp), and
// CPU reference traversals of both built on the RDNA2 intersection model (shader/bvh_reference.hpp).

#include "apps/dev/diff_runner.hpp"
#include "shader/xdxr.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace ame::dev::rt
{
    enum class SceneMode : uint8_t
    {
        // No two triangles share an edge (each is shrunk around its centroid) and no vertex sits on a short binary
        // fraction, so the rays the programs compute from synthetic inputs do not hit edges exactly.
        clean,
        // Watertight grids on integer coordinates and translation-only instances: rays through integer points hit
        // shared edges and vertices, where vendors pick different triangles.
        edges,
        // The instances of `clean` with every instance mask 0: every ray misses. Outputs that do not change against
        // `clean` do not depend on what the rays hit.
        empty,
        // `clean` plus a 12 x 12 x 12 lattice of small copies of its object mesh filling the room (1,733 instances,
        // most rays pass many instance boxes and non-opaque candidates): for timing traversals at game-like
        // instance counts (diff-rt --time), not a differential check of edge cases.
        crowd,
    };

    const char* sceneModeName(SceneMode m) noexcept;

    // Instance flags are D3D12_RAYTRACING_INSTANCE_FLAG_* (the same bits as VkGeometryInstanceFlagsKHR).
    struct Scene
    {
        std::vector<DiffAccelMesh> meshes{};
        std::vector<DiffAccelInstance> instances{};
    };

    // Where the scene sits in world space: every instance transform scaled by `scale`, then moved by `offset`
    // (programs that only count hits far from the camera need the geometry there).
    struct Placement
    {
        float scale{1.0f};
        std::array<float, 3> offset{};
    };

    Scene makeScene(SceneMode mode, const Placement& place = {});

    // A scene's acceleration structures in guest memory as one region from base_va: the TLAS at base_va (the same
    // address in both layouts), the BLASes 256-byte aligned from base_va + 2 MiB.
    struct GuestBvh
    {
        uint64_t base_va{0};
        std::vector<uint32_t> words{};
        uint64_t tlas_va{0};
        std::vector<uint64_t> blas_va{};

        uint32_t read(uint64_t va) const noexcept;
    };

    // writeXdxr follows XboxBvhBuilder.dll's layout for a PREFER_FAST_TRACE, non-updatable build (Box32 nodes,
    // triangle pairs in QUAD_PRIM leaves, the parent table ahead of the elements, mask-0 instances dropped); the
    // tree shape and element order are its own.
    struct XdxrOptions
    {
        bool box16{false};         // Box16 (fp16 bounds) instead of Box32 internal nodes
        bool pair_triangles{true}; // the builder's triangle pairing
        // Child bounds grown by this many ulps. The builder copies them verbatim, so a ray grazing a box face (a
        // flat wall, a vertex on the box corner) can miss the box while the triangle test would hit.
        uint32_t pad_ulps{0};
    };

    GuestBvh writeXdxr(const Scene& scene, uint64_t base_va, const XdxrOptions& options = {});
    GuestBvh writeShadow(const Scene& scene, uint64_t base_va);

    // The RTAS SRV d3d12_xs writes for an acceleration structure at `va` (a buffer descriptor whose base is the
    // address); traversal code takes the TLAS base from its first two words.
    std::array<uint32_t, 4> tlasDescriptor(uint64_t va) noexcept;

    struct Ray
    {
        std::array<float, 3> origin{};
        std::array<float, 3> dir{};
        float tmin{0.0f};
        float tmax{0.0f};
        uint8_t mask{0xFF};
    };

    struct Hit
    {
        bool hit{false};
        uint32_t instance{0};
        uint32_t geometry{0};
        uint32_t primitive{0};
        float t{0.0f};
        float u{0.0f};
        float v{0.0f};
        // Another triangle at the same T (an edge or vertex shared by both, or coplanar geometry).
        bool tie{false};
        // The hit's barycentrics put it within a small distance of an edge.
        bool near_edge{false};
    };

    // Closest hit (the interval [tmin, t) of XboxRayQuery) over every instance and every leaf writeXdxr(options)
    // makes, with the intersection unit's triangle test on object-space rays transformed as the traversal code
    // does. Every triangle counts as opaque; instance masks apply. u and v are in the leaf's vertex slot order.
    // Keeps a reference to `scene`.
    class BruteForce
    {
      public:
        explicit BruteForce(const Scene& scene, const XdxrOptions& options = {});
        Hit trace(const Ray& ray) const;

      private:
        const Scene* scene_;
        std::vector<std::vector<shader::xdxr::XboxBvh4Leaf>> leaves_{}; // per mesh
        std::vector<shader::xdxr::XboxBvh4Instance> nodes_{};            // per instance
    };

    // The same through the nodes of `bvh` (writeXdxr), every node test done by the intersection unit's model.
    // `visited` counts the node tests.
    Hit traceXdxr(const GuestBvh& bvh, const Ray& ray, uint32_t* visited = nullptr);

    // Structural checks of an XDXR image: headers, parent table entries of every reachable node, instance node
    // fields against the scene, every triangle reachable once. Empty when all hold.
    std::string checkXdxr(const Scene& scene, const GuestBvh& bvh);
} // namespace ame::dev::rt
