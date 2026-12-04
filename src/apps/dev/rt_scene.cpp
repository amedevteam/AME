#include "apps/dev/rt_scene.hpp"

#include "shader/bvh_reference.hpp"
#include "shader/xdxr_shadow.hpp"
#include "shader/xdxr.hpp"

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <numeric>
#include <set>

#pragma clang fp contract(off)

namespace ame::dev::rt
{
    namespace x = shader::xdxr;

    namespace
    {
        using Vec3 = std::array<float, 3>;
        using Mat34 = std::array<float, 12>;

        struct Box
        {
            Vec3 lo{INFINITY, INFINITY, INFINITY};
            Vec3 hi{-INFINITY, -INFINITY, -INFINITY};

            void add(const Vec3& p) noexcept
            {
                for (int k = 0; k < 3; ++k)
                {
                    lo[k] = std::min(lo[k], p[k]);
                    hi[k] = std::max(hi[k], p[k]);
                }
            }
            void add(const Box& b) noexcept
            {
                add(b.lo);
                add(b.hi);
            }
            Vec3 centre() const noexcept { return {(lo[0] + hi[0]) * 0.5f, (lo[1] + hi[1]) * 0.5f, (lo[2] + hi[2]) * 0.5f}; }
        };

        Vec3 transformPoint(const Mat34& m, const Vec3& p) noexcept
        {
            return {m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3], m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
                    m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11]};
        }

        Mat34 makeTransform(float yaw, float pitch, const Vec3& scale, const Vec3& t) noexcept
        {
            const float cy = std::cos(yaw), sy = std::sin(yaw), cp = std::cos(pitch), sp = std::sin(pitch);
            // R = Ry(yaw) * Rx(pitch), then scaled per column.
            const float r[9] = {cy, sy * sp, sy * cp, 0.0f, cp, -sp, -sy, cy * sp, cy * cp};
            return {r[0] * scale[0], r[1] * scale[1], r[2] * scale[2], t[0], r[3] * scale[0], r[4] * scale[1],
                    r[5] * scale[2], t[1], r[6] * scale[0], r[7] * scale[1], r[8] * scale[2], t[2]};
        }

        Mat34 translation(const Vec3& t) noexcept
        {
            return {1.0f, 0.0f, 0.0f, t[0], 0.0f, 1.0f, 0.0f, t[1], 0.0f, 0.0f, 1.0f, t[2]};
        }

        // An n x n grid of quads spanning `origin` + [0, 1] * `u` + [0, 1] * `v`, two triangles per quad.
        void addGrid(DiffAccelMesh& m, const Vec3& origin, const Vec3& u, const Vec3& v, uint32_t n)
        {
            const auto base = static_cast<uint32_t>(m.vertices.size());
            for (uint32_t j = 0; j <= n; ++j)
            {
                for (uint32_t i = 0; i <= n; ++i)
                {
                    const float s = static_cast<float>(i) / static_cast<float>(n);
                    const float t = static_cast<float>(j) / static_cast<float>(n);
                    m.vertices.push_back({origin[0] + s * u[0] + t * v[0], origin[1] + s * u[1] + t * v[1],
                                          origin[2] + s * u[2] + t * v[2]});
                }
            }
            for (uint32_t j = 0; j < n; ++j)
            {
                for (uint32_t i = 0; i < n; ++i)
                {
                    const uint32_t a = base + j * (n + 1) + i;
                    m.indices.insert(m.indices.end(), {a, a + 1, a + n + 2, a, a + n + 2, a + n + 1});
                }
            }
        }

        void addOctahedron(DiffAccelMesh& m, const Vec3& c, float r)
        {
            const auto base = static_cast<uint32_t>(m.vertices.size());
            const Vec3 p[6] = {{c[0] + r, c[1], c[2]}, {c[0] - r, c[1], c[2]}, {c[0], c[1] + r, c[2]},
                               {c[0], c[1] - r, c[2]}, {c[0], c[1], c[2] + r}, {c[0], c[1], c[2] - r}};
            m.vertices.insert(m.vertices.end(), std::begin(p), std::end(p));
            const uint32_t f[8][3] = {{0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4}, {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5}};
            for (const auto& t : f)
            {
                m.indices.insert(m.indices.end(), {base + t[0], base + t[1], base + t[2]});
            }
        }

        void endGeometry(DiffAccelMesh& m, bool opaque)
        {
            if (m.first_tri.empty()) m.first_tri.push_back(0);
            m.first_tri.push_back(static_cast<uint32_t>(m.indices.size() / 3));
            m.opaque.push_back(opaque);
        }

        uint32_t sharedIndices(const uint32_t* a, const uint32_t* b) noexcept
        {
            uint32_t n = 0;
            for (uint32_t i = 0; i < 3; ++i) n += a[i] == b[0] || a[i] == b[1] || a[i] == b[2];
            return n;
        }

        // Triangles 2k and 2k + 1 that share an edge (a grid quad, two faces of an octahedron) keep sharing it and
        // are pulled towards their joint centroid; every other edge is split apart, so only the diagonals the
        // builder pairs triangles across remain shared.
        void separateTriangles(DiffAccelMesh& m, float keep)
        {
            std::vector<Vec3> verts;
            const auto tris = static_cast<uint32_t>(m.indices.size() / 3u);
            for (uint32_t t = 0; t < tris;)
            {
                const uint32_t group = (t % 2u == 0u && t + 1u < tris &&
                                        sharedIndices(&m.indices[t * 3u], &m.indices[(t + 1u) * 3u]) == 2u)
                                           ? 2u
                                           : 1u;
                std::vector<uint32_t> old;
                for (uint32_t i = t * 3u; i < (t + group) * 3u; ++i)
                {
                    if (std::find(old.begin(), old.end(), m.indices[i]) == old.end()) old.push_back(m.indices[i]);
                }
                Vec3 c{};
                for (const uint32_t o : old)
                {
                    for (int k = 0; k < 3; ++k) c[k] += m.vertices[o][k] / static_cast<float>(old.size());
                }
                const auto base = static_cast<uint32_t>(verts.size());
                for (const uint32_t o : old)
                {
                    Vec3 p = m.vertices[o];
                    for (int k = 0; k < 3; ++k) p[k] = c[k] + (p[k] - c[k]) * keep;
                    verts.push_back(p);
                }
                for (uint32_t i = t * 3u; i < (t + group) * 3u; ++i)
                {
                    m.indices[i] = base + static_cast<uint32_t>(std::find(old.begin(), old.end(), m.indices[i]) - old.begin());
                }
                t += group;
            }
            m.vertices = std::move(verts);
        }

        Vec3 triangleVertex(const DiffAccelMesh& m, uint32_t tri, uint32_t v) noexcept
        {
            return m.vertices[m.indices[tri * 3 + v]];
        }

        // ---- Leaves as XboxBvhBuilder.dll's LoadTriangles emits them ----

        uint32_t baryRemapFor(uint32_t u) noexcept
        {
            return u == 0u ? 9u : (u == 1u ? 4u : 2u);
        }

        // Triangles 2k and 2k + 1 of a geometry share a leaf (QUAD_PRIM) when the geometry has at least three
        // triangles and the two share exactly two indices along an edge they run in opposite directions; every
        // other triangle gets a leaf of its own. Leaves are in (geometry, primitive) order.
        std::vector<x::XboxBvh4Leaf> makeLeaves(const DiffAccelMesh& m, bool pair)
        {
            std::vector<x::XboxBvh4Leaf> leaves;
            for (uint32_t g = 0; g + 1u < m.first_tri.size(); ++g)
            {
                const uint32_t first = m.first_tri[g];
                const uint32_t count = m.first_tri[g + 1u] - first;
                const uint32_t geom = (g << x::kGeometryIndexShift) | (m.opaque[g] ? x::kGeometryFlagOpaque : 0u);
                auto single = [&](uint32_t p) {
                    x::XboxBvh4Leaf leaf{};
                    for (uint32_t v = 0; v < 3; ++v)
                    {
                        const Vec3 q = triangleVertex(m, first + p, v);
                        std::copy(q.begin(), q.end(), leaf.vertices[v]);
                    }
                    leaf.GeometryIndexAndFlags = geom;
                    leaf.BasePrimitiveIndex = p;
                    leaf.PrimitiveIndex2 = x::kInvalidNodePtr;
                    leaf.baryRemap = baryRemapFor(0);
                    leaves.push_back(leaf);
                };
                for (uint32_t p = 0; p < count; p += 2u)
                {
                    if (p + 1u == count)
                    {
                        single(p);
                        continue;
                    }
                    const uint32_t* a = &m.indices[(first + p) * 3u];
                    const uint32_t* b = &m.indices[(first + p + 1u) * 3u];
                    // u: a's vertex not in b; w: b's vertex not in a.
                    uint32_t u = 3, w = 3;
                    for (uint32_t i = 0; i < 3; ++i)
                    {
                        if (!(a[i] == b[0] || a[i] == b[1] || a[i] == b[2])) u = i;
                        if (!(b[i] == a[0] || b[i] == a[1] || b[i] == a[2])) w = i;
                    }
                    // a's shared edge runs a[u + 1] -> a[u + 2]; b must hold it as a[u + 2] -> a[u + 1].
                    const bool opposite = sharedIndices(a, b) == 2u && u < 3u && w < 3u &&
                                          b[(w + 1u) % 3u] == a[(u + 2u) % 3u] && b[(w + 2u) % 3u] == a[(u + 1u) % 3u];
                    if (!pair || count < 3u || !opposite)
                    {
                        single(p);
                        single(p + 1u);
                        continue;
                    }
                    const uint32_t b0 = baryRemapFor(u);
                    const uint32_t b1 = baryRemapFor((w + 2u) % 3u); // b's vertices counted in the order v1, v2, v0
                    const uint32_t s1 = b0 & 3u, s2 = (b0 >> 2) & 3u;
                    const uint32_t slot[3] = {3u - s1 - s2, s1, s2};
                    x::XboxBvh4Leaf leaf{};
                    for (uint32_t v = 0; v < 3; ++v)
                    {
                        const Vec3 q = triangleVertex(m, first + p, v);
                        std::copy(q.begin(), q.end(), leaf.vertices[slot[v]]);
                    }
                    const Vec3 q = m.vertices[b[w]];
                    std::copy(q.begin(), q.end(), leaf.vertices[3]);
                    leaf.GeometryIndexAndFlags = geom | x::kGeometryFlagQuadPrim;
                    leaf.BasePrimitiveIndex = p;
                    leaf.PrimitiveIndex2 = p + 1u;
                    leaf.baryRemap = b0 | (b1 << 8);
                    leaves.push_back(leaf);
                }
            }
            return leaves;
        }

        bool isQuad(const x::XboxBvh4Leaf& leaf) noexcept
        {
            return (leaf.GeometryIndexAndFlags & x::kGeometryFlagQuadPrim) != 0u;
        }

        Box leafBounds(const x::XboxBvh4Leaf& leaf) noexcept
        {
            Box b{};
            for (uint32_t v = 0; v < (isQuad(leaf) ? 4u : 3u); ++v)
            {
                b.add(Vec3{leaf.vertices[v][0], leaf.vertices[v][1], leaf.vertices[v][2]});
            }
            return b;
        }

        // ---- Building: top-down splits into four children, one element per leaf ----

        struct BuildNode
        {
            Box bounds{};
            int32_t prim{-1};                 // leaf: the element
            std::vector<uint32_t> children{}; // box: node indices
        };

        uint32_t buildTree(std::vector<BuildNode>& nodes, std::span<const Box> prim_bounds, std::vector<uint32_t> prims)
        {
            const auto index = static_cast<uint32_t>(nodes.size());
            nodes.emplace_back();
            Box b{};
            for (const uint32_t p : prims) b.add(prim_bounds[p]);
            nodes[index].bounds = b;
            // The root is always a box, so a structure of one element still has a box above its leaf.
            if (prims.size() == 1u && index != 0u)
            {
                nodes[index].prim = static_cast<int32_t>(prims[0]);
                return index;
            }
            std::vector<std::vector<uint32_t>> groups;
            if (prims.size() <= 4u)
            {
                for (const uint32_t p : prims) groups.push_back({p});
            }
            else
            {
                Box cb{};
                for (const uint32_t p : prims) cb.add(prim_bounds[p].centre());
                int axis = 0;
                for (int k = 1; k < 3; ++k)
                {
                    if (cb.hi[k] - cb.lo[k] > cb.hi[axis] - cb.lo[axis]) axis = k;
                }
                std::stable_sort(prims.begin(), prims.end(), [&](uint32_t a, uint32_t c) {
                    return prim_bounds[a].centre()[axis] < prim_bounds[c].centre()[axis];
                });
                const size_t n = prims.size();
                for (size_t q = 0; q < 4u; ++q)
                {
                    groups.emplace_back(prims.begin() + static_cast<ptrdiff_t>(n * q / 4u),
                                        prims.begin() + static_cast<ptrdiff_t>(n * (q + 1u) / 4u));
                }
            }
            for (auto& g : groups)
            {
                if (g.empty()) continue;
                const uint32_t child = buildTree(nodes, prim_bounds, std::move(g));
                nodes[index].children.push_back(child);
            }
            return index;
        }

        // Box16 bounds rounded outwards as the builder does: the f32 mantissa cut to 10 bits towards -inf for a
        // minimum and towards +inf for a maximum, magnitudes below the fp16 normal range flushed outwards.
        uint16_t halfBits(float f, bool is_max) noexcept
        {
            constexpr float kMinNormal = 6.10351562e-05f;
            if (!is_max)
            {
                if (f < 0.0f) f = std::min(f, -kMinNormal);
                else if (f < kMinNormal) f = 0.0f;
            }
            else
            {
                if (f > 0.0f) f = std::max(f, kMinNormal);
                else if (f > -kMinNormal) f = 0.0f;
            }
            uint32_t bits = std::bit_cast<uint32_t>(f);
            const bool negative = (bits >> 31) != 0u;
            if ((bits & 0x1FFFu) != 0u && negative != is_max) bits += 0x2000u; // the magnitude grows
            bits &= ~0x1FFFu;
            const uint32_t sign = (bits >> 16) & 0x8000u;
            if ((bits << 1) == 0u) return static_cast<uint16_t>(sign);
            const int e = static_cast<int>((bits >> 23) & 0xFFu) - 127;
            if (e > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e + 15) << 10) | ((bits >> 13) & 0x3FFu));
        }

        float grow(float f, float direction, uint32_t ulps) noexcept
        {
            for (uint32_t i = 0; i < ulps; ++i) f = std::nextafter(f, direction * INFINITY);
            return f;
        }

        // BLASes go from base_va + kBlasOffset on; the TLAS, written last, at base_va.
        constexpr uint64_t kBlasOffset = 0x200000u;

        struct Writer
        {
            std::vector<uint32_t>& words;
            uint64_t base_va;
            bool tlas_next{false}; // the next reserve is the TLAS's

            void put(uint64_t va, const void* data, size_t bytes)
            {
                const size_t at = static_cast<size_t>((va - base_va) / 4u);
                if (words.size() < at + bytes / 4u) words.resize(at + bytes / 4u, 0u);
                std::memcpy(words.data() + at, data, bytes);
            }
            uint64_t reserve(uint64_t bytes)
            {
                if (tlas_next)
                {
                    tlas_next = false;
                    if (bytes > kBlasOffset) std::abort(); // far beyond the synthetic scenes
                    return base_va;
                }
                const uint64_t va = base_va + std::max<uint64_t>(kBlasOffset, (words.size() * 4u + 255u) / 256u * 256u);
                words.resize(static_cast<size_t>((va - base_va + bytes) / 4u), 0u);
                return va;
            }
        };

        constexpr uint32_t align(uint32_t v, uint32_t a) noexcept
        {
            return (v + a - 1u) / a * a;
        }

        // One XDXR structure in the builder's layout: the header; at offsetToParents (64) one dword per 64-byte
        // block from offsetToElements on, the parent box pointer of the node starting there; the elements (64-byte
        // aligned in a BLAS, 128 in a TLAS); box nodes from offsetToNodes, children before parents, the root last.
        // `element(i, parent_ptr, out)` writes element `i` (elem_bytes) to `out`.
        template <typename ElementFn>
        uint64_t writeStructure(Writer& w, const std::vector<BuildNode>& nodes, uint32_t elements, uint32_t elem_bytes,
                                uint32_t elem_type, bool bottom, const XdxrOptions& opt, ElementFn&& element)
        {
            const uint32_t box_bytes = opt.box16 ? 64u : 128u;
            const uint32_t box_type = opt.box16 ? x::kNodeBox16 : x::kNodeBox32;
            std::vector<uint32_t> order; // breadth-first, then reversed
            std::vector<uint32_t> box_slot(nodes.size(), UINT32_MAX);
            if (elements != 0u)
            {
                order.push_back(0);
                for (size_t q = 0; q < order.size(); ++q)
                {
                    for (const uint32_t c : nodes[order[q]].children)
                    {
                        if (nodes[c].prim < 0) order.push_back(c);
                    }
                }
                std::reverse(order.begin(), order.end());
                for (size_t s = 0; s < order.size(); ++s) box_slot[order[s]] = static_cast<uint32_t>(s);
            }
            const auto boxes = static_cast<uint32_t>(order.size());
            // Blocks the parent table covers: the elements, alignment, the box nodes.
            const uint32_t blocks = (elements * elem_bytes) / 64u + 2u + boxes * (box_bytes / 64u);
            const uint32_t offset_to_parents = 64u;
            const uint32_t offset_to_elements = align(offset_to_parents + 4u * blocks, bottom ? 64u : 128u);
            const uint32_t offset_to_nodes = align(offset_to_elements + elements * elem_bytes, 128u);
            const uint64_t va = w.reserve(offset_to_nodes + boxes * box_bytes);

            auto box_ptr = [&](uint32_t node) {
                return x::nodePtr(offset_to_nodes + box_slot[node] * box_bytes, box_type);
            };
            auto elem_ptr = [&](uint32_t i) { return x::nodePtr(offset_to_elements + i * elem_bytes, elem_type); };
            std::vector<uint32_t> parents(blocks, 0u);
            auto parent_slot = [&](uint32_t ptr) -> uint32_t& { return parents[(ptr >> 3) - offset_to_elements / 64u]; };

            for (const uint32_t ni : order)
            {
                const BuildNode& n = nodes[ni];
                const uint32_t self = box_ptr(ni);
                std::array<uint32_t, 4> child{x::kInvalidNodePtr, x::kInvalidNodePtr, x::kInvalidNodePtr, x::kInvalidNodePtr};
                std::array<Box, 4> cb{};
                for (size_t k = 0; k < n.children.size(); ++k)
                {
                    const BuildNode& c = nodes[n.children[k]];
                    child[k] = c.prim >= 0 ? elem_ptr(static_cast<uint32_t>(c.prim)) : box_ptr(n.children[k]);
                    cb[k] = c.bounds;
                    parent_slot(child[k]) = self;
                }
                const uint64_t at = va + offset_to_nodes + uint64_t{box_slot[ni]} * box_bytes;
                // Unused slots: an invalid pointer and an inverted box.
                if (opt.box16)
                {
                    x::XboxBvh4Node16 node{};
                    for (int k = 0; k < 4; ++k)
                    {
                        const bool used = child[k] != x::kInvalidNodePtr;
                        node.children[k] = child[k];
                        for (int a = 0; a < 3; ++a)
                        {
                            node.bounds[k].min[a] = used ? halfBits(grow(cb[k].lo[a], -1.0f, opt.pad_ulps), false) : 0x7BFFu;
                            node.bounds[k].max[a] = used ? halfBits(grow(cb[k].hi[a], 1.0f, opt.pad_ulps), true) : 0xFBFFu;
                        }
                    }
                    w.put(at, &node, sizeof(node));
                }
                else
                {
                    x::XboxBvh4Node32 node{};
                    for (int k = 0; k < 4; ++k)
                    {
                        const bool used = child[k] != x::kInvalidNodePtr;
                        node.children[k] = child[k];
                        for (int a = 0; a < 3; ++a)
                        {
                            node.bounds[k].min[a] = used ? grow(cb[k].lo[a], -1.0f, opt.pad_ulps) : FLT_MAX;
                            node.bounds[k].max[a] = used ? grow(cb[k].hi[a], 1.0f, opt.pad_ulps) : -FLT_MAX;
                        }
                    }
                    w.put(at, &node, sizeof(node));
                }
            }
            x::XboxBvh4Header h{};
            h.flags = x::kVersion2403 | (bottom ? x::kHeaderBottomLevel : 0u);
            h.numElements = elements;
            std::fill(std::begin(h.sceneBounds.min), std::end(h.sceneBounds.min), FLT_MAX);
            std::fill(std::begin(h.sceneBounds.max), std::end(h.sceneBounds.max), -FLT_MAX);
            h.offsetToNodes = offset_to_nodes;
            h.rootNodePtr = x::kInvalidNodePtr;
            h.offsetToElements = offset_to_elements;
            h.offsetToParents = offset_to_parents;
            h.compressionParams = x::kUnscaledPackedExponents;
            if (elements != 0u)
            {
                h.rootNodePtr = box_ptr(0);
                parent_slot(h.rootNodePtr) = x::kInvalidNodePtr;
                h.totalSizeIn64BNodes = (x::nodeOffset(h.rootNodePtr) >> 6) + (opt.box16 ? 0u : 1u);
                const Box& root = nodes[0].bounds;
                std::copy(root.lo.begin(), root.lo.end(), h.sceneBounds.min);
                std::copy(root.hi.begin(), root.hi.end(), h.sceneBounds.max);
            }
            std::vector<uint8_t> elem(elem_bytes);
            for (uint32_t i = 0; i < elements; ++i)
            {
                std::fill(elem.begin(), elem.end(), uint8_t{0});
                element(i, parent_slot(elem_ptr(i)), elem.data());
                w.put(va + offset_to_elements + uint64_t{i} * elem_bytes, elem.data(), elem_bytes);
            }
            w.put(va + offset_to_parents, parents.data(), parents.size() * 4u);
            w.put(va, &h, sizeof(h));
            return va;
        }

        // The builder bounds an instance by the transformed corners of its BLAS root's child boxes.
        Box instanceBounds(const DiffAccelInstance& in, std::span<const Box> object) noexcept
        {
            Box b{};
            for (const Box& o : object)
            {
                for (int c = 0; c < 8; ++c)
                {
                    const Vec3 p{(c & 1) ? o.hi[0] : o.lo[0], (c & 2) ? o.hi[1] : o.lo[1], (c & 4) ? o.hi[2] : o.lo[2]};
                    b.add(transformPoint(in.transform, p));
                }
            }
            return b;
        }

        // ObjectToWorld's inverse as the builder computes it: cofactors times 1 / det (all zero for a singular
        // matrix), the translation -inverse * (m03, m13, m23).
        Mat34 invert(const Mat34& m, float* det_out) noexcept
        {
            const float m00 = m[0], m01 = m[1], m02 = m[2], m10 = m[4], m11 = m[5], m12 = m[6], m20 = m[8], m21 = m[9],
                        m22 = m[10];
            const float c00 = m11 * m22 - m12 * m21, c10 = m02 * m21 - m01 * m22, c20 = m01 * m12 - m02 * m11;
            const float c01 = m12 * m20 - m10 * m22, c11 = m00 * m22 - m02 * m20, c21 = m02 * m10 - m00 * m12;
            const float c02 = m10 * m21 - m11 * m20, c12 = m01 * m20 - m00 * m21, c22 = m00 * m11 - m01 * m10;
            const float det = m00 * c00 + m10 * c10 + m20 * c20;
            *det_out = det;
            Mat34 out{};
            if (det == 0.0f) return out;
            const float r = 1.0f / det;
            const float inv[9] = {c00 * r, c10 * r, c20 * r, c01 * r, c11 * r, c21 * r, c02 * r, c12 * r, c22 * r};
            for (int row = 0; row < 3; ++row)
            {
                for (int k = 0; k < 3; ++k) out[row * 4 + k] = inv[row * 3 + k];
                out[row * 4 + 3] = -(inv[row * 3] * m[3] + inv[row * 3 + 1] * m[7] + inv[row * 3 + 2] * m[11]);
            }
            return out;
        }

        void fillInstanceNode(x::XboxBvh4Instance& node, const DiffAccelInstance& in, uint32_t index, uint64_t blas_va,
                              uint32_t blas_root, uint32_t parent)
        {
            for (int r = 0; r < 3; ++r)
            {
                for (int c = 0; c < 4; ++c) node.Transform[r][c] = in.transform[r * 4 + c];
            }
            node.InstanceIDAndMask = (in.custom_index & x::kInstanceIdMask) | (uint32_t{in.mask} << x::kInstanceMaskShift);
            node.InstanceContributionToHitGroupIndexAndFlags = (in.flags & 0xFFu) << x::kInstanceFlagsShift;
            float det = 0.0f;
            const Mat34 w2o = invert(in.transform, &det);
            // The builder compares only the determinant and the inverse's diagonal.
            const bool identity = det == 1.0f && w2o[0] == 1.0f && w2o[5] == 1.0f && w2o[10] == 1.0f;
            node.InternalFlags_RootNodePtr =
                (blas_root & 0x3FFFFFFFu) | (identity ? x::kInstanceInternalIdentityRotation : 0u);
            node.AccelerationStructure256BAligned = static_cast<uint32_t>(blas_va >> 8);
            const float packed[12] = {w2o[3], w2o[7], w2o[11], w2o[0], w2o[1], w2o[2],
                                      w2o[4], w2o[5], w2o[6],  w2o[8], w2o[9], w2o[10]};
            std::memcpy(node.WorldToObject, packed, sizeof(packed));
            node.InstanceIndex_remove = index;
            node.ParentNode = parent;
            node.CompressionParams = x::kUnscaledPackedExponents;
        }

        // The object-space ray of an instance as the traversal code computes it from the instance node.
        bvh_ref::Ray objectRay(const x::XboxBvh4Instance& node, const Ray& ray, float extent)
        {
            bvh_ref::Ray r{};
            r.extent = extent;
            Vec3 o = ray.origin, d = ray.dir;
            const float* w = reinterpret_cast<const float*>(node.WorldToObject);
            if ((node.InternalFlags_RootNodePtr & x::kInstanceInternalIdentityRotation) == 0u)
            {
                // XdxrMatrix_UnpackInstanceWorldToObject: rows (w[3], w[4], w[5]), (w[6], w[7], w[8]), (w[9], w[10], w[11]).
                for (int k = 0; k < 3; ++k)
                {
                    const float* row = w + 3 + 3 * k;
                    o[k] = row[0] * ray.origin[0] + row[1] * ray.origin[1] + row[2] * ray.origin[2];
                    d[k] = row[0] * ray.dir[0] + row[1] * ray.dir[1] + row[2] * ray.dir[2];
                }
            }
            for (int k = 0; k < 3; ++k)
            {
                r.origin[k] = o[k] + w[k];
                r.dir[k] = d[k];
                r.inv_dir[k] = 1.0f / d[k];
            }
            return r;
        }

        // The closest-hit bookkeeping of XboxRayQuery over intersect results in triangle-return mode: a candidate
        // counts when !(t < TMin || t >= the closest so far). Barycentrics stay in the leaf's vertex slot order, as
        // the traversal reports them.
        void offer(Hit& best, const std::array<uint32_t, 4>& out, float tmin, float tmax, uint32_t instance,
                   uint32_t geometry, uint32_t primitive)
        {
            const float rcp = 1.0f / bvh_ref::f32(out[1]);
            const float t = bvh_ref::f32(out[0]) * rcp;
            if (t < tmin || t >= tmax) return;
            if (best.hit && t == best.t)
            {
                best.tie = true;
                return;
            }
            if (best.hit && t > best.t) return;
            best = Hit{};
            best.hit = true;
            best.t = t;
            best.u = bvh_ref::f32(out[2]) * rcp;
            best.v = bvh_ref::f32(out[3]) * rcp;
            best.instance = instance;
            best.geometry = geometry;
            best.primitive = primitive;
            constexpr float kEdge = 1e-4f;
            best.near_edge = std::min({best.u, best.v, 1.0f - best.u - best.v}) < kEdge;
        }

        // T# of XboxRayQuery's intersect calls: base 0, the largest size, sorted boxes, triangle-return mode.
        constexpr std::array<uint32_t, 4> kTraversalTsharp{0u, 0x80000000u, 0xFFFFFFFFu, 0x890003FFu};

        std::array<uint32_t, 4> intersectAt(uint64_t structure_va, uint32_t ptr, const bvh_ref::Ray& r,
                                            const bvh_ref::MemoryReader& mem)
        {
            // image_bvh64_intersect_ray address VGPRs: node lo / hi, extent, origin, direction, inverse direction.
            const uint64_t node = ((structure_va >> 6) << 3) + ptr;
            uint32_t v[12];
            v[0] = static_cast<uint32_t>(node);
            v[1] = static_cast<uint32_t>(node >> 32);
            v[2] = bvh_ref::u32(r.extent);
            for (int k = 0; k < 3; ++k)
            {
                v[3 + k] = bvh_ref::u32(r.origin[k]);
                v[6 + k] = bvh_ref::u32(r.dir[k]);
                v[9 + k] = bvh_ref::u32(r.inv_dir[k]);
            }
            return bvh_ref::intersect(kTraversalTsharp, v, true, false, mem);
        }

        // Both triangles of a quad leaf, as the traversal tests TRI1 of a QUAD_PRIM leaf right after TRI0.
        template <typename Intersect>
        void offerLeaf(Hit& best, const x::XboxBvh4Leaf& leaf, const Ray& ray, uint32_t instance, Intersect&& intersect)
        {
            const uint32_t g = leaf.GeometryIndexAndFlags >> x::kGeometryIndexShift;
            offer(best, intersect(x::kNodeTri0), ray.tmin, ray.tmax, instance, g, leaf.BasePrimitiveIndex);
            if (isQuad(leaf)) offer(best, intersect(x::kNodeTri1), ray.tmin, ray.tmax, instance, g, leaf.PrimitiveIndex2);
        }

        template <typename T>
        T readStruct(const GuestBvh& bvh, uint64_t va)
        {
            T out{};
            uint32_t w[sizeof(T) / 4];
            for (size_t i = 0; i < sizeof(T) / 4u; ++i) w[i] = bvh.read(va + i * 4u);
            std::memcpy(&out, w, sizeof(T));
            return out;
        }
    } // namespace

    const char* sceneModeName(SceneMode m) noexcept
    {
        switch (m)
        {
        case SceneMode::clean: return "clean";
        case SceneMode::edges: return "edges";
        case SceneMode::empty: return "empty";
        case SceneMode::crowd: return "crowd";
        }
        return "?";
    }

    Scene makeScene(SceneMode mode, const Placement& place)
    {
        Scene s{};
        const bool edges = mode == SceneMode::edges;
        // Mesh 0: a room around the region synthetic rays start in (opaque walls, a non-opaque ceiling); mesh 1:
        // octahedra (opaque) and a non-opaque quad grid.
        DiffAccelMesh room{};
        {
            const float lo = edges ? -4.0f : -4.0731f;
            const float hi = edges ? 4.0f : 4.1279f;
            const float span = hi - lo;
            const uint32_t n = edges ? 8u : 7u;
            addGrid(room, {lo, lo, lo}, {span, 0, 0}, {0, span, 0}, n); // z = lo
            addGrid(room, {lo, lo, hi}, {0, span, 0}, {span, 0, 0}, n); // z = hi
            addGrid(room, {lo, lo, lo}, {0, 0, span}, {span, 0, 0}, n); // y = lo
            addGrid(room, {lo, lo, lo}, {0, span, 0}, {0, 0, span}, n); // x = lo
            addGrid(room, {hi, lo, lo}, {0, 0, span}, {0, span, 0}, n); // x = hi
            endGeometry(room, true);
            addGrid(room, {lo, hi, lo}, {span, 0, 0}, {0, 0, span}, n); // y = hi
            endGeometry(room, false);
        }
        DiffAccelMesh objects{};
        {
            const float r = edges ? 1.0f : 0.8713f;
            addOctahedron(objects, {0.0f, 0.0f, 0.0f}, r);
            addOctahedron(objects, edges ? Vec3{2.0f, 0.0f, 0.0f} : Vec3{1.9137f, 0.1173f, -0.0711f}, r * 0.5f);
            endGeometry(objects, true);
            addGrid(objects, edges ? Vec3{-1.0f, -1.0f, 1.5f} : Vec3{-1.0391f, -0.9817f, 1.4519f},
                    edges ? Vec3{2.0f, 0.0f, 0.0f} : Vec3{2.0717f, 0.0313f, 0.0f}, {0.0f, edges ? 2.0f : 1.9583f, 0.0f},
                    edges ? 2u : 3u);
            endGeometry(objects, false);
        }
        if (!edges)
        {
            separateTriangles(room, 0.999f);
            separateTriangles(objects, 0.999f);
        }
        s.meshes = {std::move(room), std::move(objects)};

        s.instances.push_back({translation({0.0f, 0.0f, 0.0f}), 7u, 0xFF, 0u, 0u});
        if (edges)
        {
            // Translation only, integer offsets: shared edges stay on integer coordinates in world space.
            s.instances.push_back({translation({1.0f, 1.0f, 1.0f}), 100u, 0xFF, 0u, 1u});
            s.instances.push_back({translation({-2.0f, 0.0f, -1.0f}), 101u, 0xFF, x::kInstanceFlagForceOpaque, 1u});
            s.instances.push_back({translation({0.0f, -2.0f, 2.0f}), 102u, 0x0F, x::kInstanceFlagTriangleCullDisable, 1u});
        }
        else
        {
            s.instances.push_back({makeTransform(0.4137f, 0.2211f, {1.0f, 1.0f, 1.0f}, {1.1173f, 0.8731f, 0.9311f}), 100u,
                                   0xFF, 0u, 1u});
            s.instances.push_back({makeTransform(-1.1931f, 0.7071f, {0.7f, 1.3f, 1.1f}, {-2.0173f, 0.1137f, -1.2093f}),
                                   101u, 0xFF, x::kInstanceFlagForceOpaque, 1u});
            s.instances.push_back(
                {translation({0.3119f, -1.9373f, 1.8817f}), 102u, 0x0F, x::kInstanceFlagTriangleCullDisable, 1u});
            s.instances.push_back({makeTransform(2.6173f, -0.3313f, {1.0f, 0.6f, 1.0f}, {-1.4417f, 2.0911f, 0.7131f}),
                                   103u, 0xF0, x::kInstanceFlagTriangleFrontCounterclockwise, 1u});
        }
        if (mode == SceneMode::crowd)
        {
            constexpr uint32_t kSide = 12u;
            for (uint32_t i = 0; i < kSide * kSide * kSide; ++i)
            {
                const uint32_t x = i % kSide, y = i / kSide % kSide, z = i / (kSide * kSide);
                const auto at = [](uint32_t k) { return -3.6173f + 7.2091f * (float(k) + 0.5f) / float(kSide); };
                s.instances.push_back({makeTransform(0.7311f * float(i % 7u), 0.4173f * float(i % 5u), {0.13f, 0.17f, 0.15f},
                                                     {at(x), at(y), at(z)}),
                                       100u + i % 4u, 0xFF, 0u, 1u});
            }
        }
        if (mode == SceneMode::empty)
        {
            for (DiffAccelInstance& in : s.instances) in.mask = 0u;
        }
        for (DiffAccelInstance& in : s.instances)
        {
            for (float& v : in.transform) v *= place.scale;
            for (size_t r = 0; r < 3u; ++r) in.transform[r * 4u + 3u] += place.offset[r];
        }
        return s;
    }

    uint32_t GuestBvh::read(uint64_t va) const noexcept
    {
        if (va < base_va || (va - base_va) / 4u >= words.size()) return 0u;
        return words[static_cast<size_t>((va - base_va) / 4u)];
    }

    GuestBvh writeXdxr(const Scene& scene, uint64_t base_va, const XdxrOptions& options)
    {
        GuestBvh out{};
        out.base_va = base_va;
        Writer w{out.words, base_va};
        std::vector<uint32_t> roots;
        std::vector<std::vector<Box>> root_children;
        for (const DiffAccelMesh& m : scene.meshes)
        {
            const std::vector<x::XboxBvh4Leaf> leaves = makeLeaves(m, options.pair_triangles);
            const auto count = static_cast<uint32_t>(leaves.size());
            std::vector<Box> bounds(count);
            for (uint32_t i = 0; i < count; ++i) bounds[i] = leafBounds(leaves[i]);
            std::vector<uint32_t> prims(count);
            std::iota(prims.begin(), prims.end(), 0u);
            std::vector<BuildNode> nodes;
            buildTree(nodes, bounds, std::move(prims));
            const uint64_t va = writeStructure(w, nodes, count, sizeof(x::XboxBvh4Leaf), x::kNodeTri0, true, options,
                                               [&](uint32_t i, uint32_t, uint8_t* dst) {
                                                   std::memcpy(dst, &leaves[i], sizeof(x::XboxBvh4Leaf));
                                               });
            out.blas_va.push_back(va);
            roots.push_back(out.read(va + offsetof(x::XboxBvh4Header, rootNodePtr)));
            std::vector<Box> children;
            for (const uint32_t c : nodes[0].children) children.push_back(nodes[c].bounds);
            root_children.push_back(std::move(children));
        }
        // Instances with mask 0 are dropped by the build (a non-updatable TLAS).
        std::vector<uint32_t> live;
        for (uint32_t i = 0; i < scene.instances.size(); ++i)
        {
            if (scene.instances[i].mask != 0u) live.push_back(i);
        }
        const auto count = static_cast<uint32_t>(live.size());
        std::vector<Box> bounds(count);
        for (uint32_t k = 0; k < count; ++k)
        {
            const DiffAccelInstance& in = scene.instances[live[k]];
            bounds[k] = instanceBounds(in, root_children[in.mesh]);
        }
        std::vector<uint32_t> prims(count);
        std::iota(prims.begin(), prims.end(), 0u);
        std::vector<BuildNode> nodes;
        if (count != 0u) buildTree(nodes, bounds, std::move(prims));
        w.tlas_next = true;
        out.tlas_va = writeStructure(w, nodes, count, sizeof(x::XboxBvh4Instance), x::kNodeInstance, false, options,
                                     [&](uint32_t k, uint32_t parent, uint8_t* dst) {
                                         const DiffAccelInstance& in = scene.instances[live[k]];
                                         x::XboxBvh4Instance node{};
                                         fillInstanceNode(node, in, live[k], out.blas_va[in.mesh], roots[in.mesh], parent);
                                         std::memcpy(dst, &node, sizeof(node));
                                     });
        return out;
    }

    GuestBvh writeShadow(const Scene& scene, uint64_t base_va)
    {
        GuestBvh out{};
        out.base_va = base_va;
        Writer w{out.words, base_va};
        for (const DiffAccelMesh& m : scene.meshes)
        {
            const auto geometries = static_cast<uint32_t>(m.opaque.size());
            const std::vector<x::XboxBvh4Leaf> leaves = makeLeaves(m, false);
            const auto count = static_cast<uint32_t>(leaves.size());
            const uint32_t elements = (shader::xdxr_shadow::kHeaderBytes + geometries * 4u + 63u) / 64u * 64u;
            const uint64_t va = w.reserve(elements + uint64_t{count} * sizeof(x::XboxBvh4Leaf));
            std::vector<uint32_t> first_leaf(geometries);
            for (uint32_t g = 0; g < geometries; ++g)
            {
                first_leaf[g] = elements + m.first_tri[g] * shader::xdxr_shadow::kLeafBytes;
            }
            w.put(va + shader::xdxr_shadow::kHeaderBytes, first_leaf.data(), first_leaf.size() * 4u);
            w.put(va + elements, leaves.data(), leaves.size() * sizeof(x::XboxBvh4Leaf));
            x::XboxBvh4Header h{};
            h.flags = x::kVersion2403 | x::kHeaderBottomLevel;
            h.totalSizeIn64BNodes = (elements + count * 64u) / 64u - 1u;
            h.numElements = count;
            h.offsetToElements = elements;
            h.rootNodePtr = x::kInvalidNodePtr;
            h.compressionParams = x::kUnscaledPackedExponents;
            w.put(va, &h, sizeof(h));
            out.blas_va.push_back(va);
        }
        const auto count = static_cast<uint32_t>(scene.instances.size());
        w.tlas_next = true;
        constexpr uint32_t kElements = shader::xdxr_shadow::kHeaderBytes;
        const uint64_t va = w.reserve(kElements + uint64_t{count} * sizeof(x::XboxBvh4Instance));
        for (uint32_t i = 0; i < count; ++i)
        {
            const DiffAccelInstance& in = scene.instances[i];
            x::XboxBvh4Instance node{};
            fillInstanceNode(node, in, i, out.blas_va[in.mesh], 0u, x::kInvalidNodePtr);
            w.put(va + kElements + uint64_t{i} * sizeof(node), &node, sizeof(node));
        }
        x::XboxBvh4Header h{};
        h.flags = x::kVersion2403;
        h.totalSizeIn64BNodes = (kElements + count * 128u) / 64u - 1u;
        h.numElements = count;
        h.offsetToElements = kElements;
        // The XDXR TLAS has a root once an instance survives the build (mask-0 ones are dropped).
        const bool rooted = std::any_of(scene.instances.begin(), scene.instances.end(),
                                        [](const DiffAccelInstance& in) { return in.mask != 0u; });
        h.rootNodePtr = rooted ? shader::xdxr_shadow::kTlasRootNodePointer : x::kInvalidNodePtr;
        h.compressionParams = x::kUnscaledPackedExponents;
        w.put(va, &h, sizeof(h));
        out.tlas_va = va;
        return out;
    }

    std::array<uint32_t, 4> tlasDescriptor(uint64_t va) noexcept
    {
        return {static_cast<uint32_t>(va), static_cast<uint32_t>((va >> 32) & 0xFFFFu), 0u, 0x14000u};
    }

    BruteForce::BruteForce(const Scene& scene, const XdxrOptions& options) : scene_(&scene)
    {
        for (const DiffAccelMesh& m : scene.meshes) leaves_.push_back(makeLeaves(m, options.pair_triangles));
        nodes_.resize(scene.instances.size());
        for (uint32_t i = 0; i < scene.instances.size(); ++i) fillInstanceNode(nodes_[i], scene.instances[i], i, 0u, 0u, 0u);
    }

    Hit BruteForce::trace(const Ray& ray) const
    {
        Hit best{};
        const x::XboxBvh4Leaf* leaf = nullptr;
        const bvh_ref::MemoryReader mem = [&](uint64_t a) {
            uint32_t w;
            std::memcpy(&w, reinterpret_cast<const uint8_t*>(leaf) + (a & 63u), sizeof(w));
            return w;
        };
        for (uint32_t i = 0; i < scene_->instances.size(); ++i)
        {
            const DiffAccelInstance& in = scene_->instances[i];
            if ((in.mask & ray.mask) == 0u) continue;
            const bvh_ref::Ray r = objectRay(nodes_[i], ray, ray.tmax);
            for (const x::XboxBvh4Leaf& l : leaves_[in.mesh])
            {
                leaf = &l;
                offerLeaf(best, l, ray, i, [&](uint32_t kind) { return intersectAt(0u, kind, r, mem); });
            }
        }
        return best;
    }

    Hit traceXdxr(const GuestBvh& bvh, const Ray& ray, uint32_t* visited)
    {
        Hit best{};
        uint32_t tests = 0;
        const bvh_ref::MemoryReader mem = [&](uint64_t a) { return bvh.read(a); };
        struct Entry
        {
            uint64_t structure;
            uint32_t ptr;
            uint64_t instance_va; // 0 in the TLAS
        };
        // Three entries per level at most besides the one taken: far beyond the synthetic scenes' depth.
        std::array<Entry, 256> stack;
        size_t depth = 0;
        stack[depth++] = {bvh.tlas_va, bvh.read(bvh.tlas_va + offsetof(x::XboxBvh4Header, rootNodePtr)), 0u};
        while (depth != 0u)
        {
            const Entry e = stack[--depth];
            if (!x::validNodePtr(e.ptr)) continue;
            const uint32_t type = e.ptr & x::kNodeTypeMask;
            const uint64_t node_va = e.structure + x::nodeOffset(e.ptr);
            if (type == x::kNodeInstance)
            {
                const auto node = readStruct<x::XboxBvh4Instance>(bvh, node_va);
                if (((node.InstanceIDAndMask >> x::kInstanceMaskShift) & ray.mask) == 0u) continue;
                const uint64_t blas = uint64_t{node.AccelerationStructure256BAligned} << 8;
                const uint32_t root = node.InternalFlags_RootNodePtr & 0x3FFFFFFFu;
                if (depth < stack.size()) stack[depth++] = {blas, root, node_va};
                continue;
            }
            bvh_ref::Ray r{};
            uint32_t instance = 0;
            const float extent = best.hit ? best.t : ray.tmax;
            if (e.instance_va != 0u)
            {
                const auto node = readStruct<x::XboxBvh4Instance>(bvh, e.instance_va);
                instance = node.InstanceIndex_remove;
                r = objectRay(node, ray, extent);
            }
            else
            {
                r.extent = extent;
                for (int k = 0; k < 3; ++k)
                {
                    r.origin[k] = ray.origin[k];
                    r.dir[k] = ray.dir[k];
                    r.inv_dir[k] = 1.0f / ray.dir[k];
                }
            }
            if (type <= x::kNodeTri3)
            {
                const auto leaf = readStruct<x::XboxBvh4Leaf>(bvh, node_va);
                offerLeaf(best, leaf, ray, instance, [&](uint32_t kind) {
                    ++tests;
                    return intersectAt(e.structure, (e.ptr & ~uint32_t{x::kNodeTypeMask}) | kind, r, mem);
                });
                continue;
            }
            ++tests;
            const auto out = intersectAt(e.structure, e.ptr, r, mem);
            // Children nearest first: push them in reverse.
            for (int k = 3; k >= 0; --k)
            {
                if (out[k] != x::kInvalidNodePtr && depth < stack.size()) stack[depth++] = {e.structure, out[k], e.instance_va};
            }
        }
        if (visited != nullptr) *visited = tests;
        return best;
    }

    std::string checkXdxr(const Scene& scene, const GuestBvh& bvh)
    {
        std::string err;
        const auto bad = [&](const std::string& what) {
            if (err.empty()) err = what;
        };
        // Every element reachable once from the root, each child's parent table entry naming its box.
        auto check_structure = [&](uint64_t va, bool bottom) {
            const auto h = readStruct<x::XboxBvh4Header>(bvh, va);
            if (((h.flags & x::kHeaderBottomLevel) != 0u) != bottom || (h.flags & x::kHeaderVersionMask) != x::kVersion2403)
            {
                bad("header flags");
            }
            const uint32_t table_offset = h.offsetToElements / 64u - h.offsetToParents / 4u;
            auto parent_of = [&](uint32_t ptr) { return bvh.read(va + 4u * ((ptr >> 3) - table_offset)); };
            std::set<uint32_t> elements;
            if (h.rootNodePtr == x::kInvalidNodePtr)
            {
                if (h.numElements != 0u) bad("no root");
                return elements;
            }
            if (parent_of(h.rootNodePtr) != x::kInvalidNodePtr) bad("root parent");
            const uint32_t root_end = x::nodeOffset(h.rootNodePtr) + ((h.rootNodePtr & 7u) == x::kNodeBox32 ? 128u : 64u);
            if ((h.totalSizeIn64BNodes + 1u) * 64u != root_end) bad("totalSizeIn64BNodes");
            std::vector<uint32_t> todo{h.rootNodePtr};
            while (!todo.empty())
            {
                const uint32_t p = todo.back();
                todo.pop_back();
                const uint32_t type = p & x::kNodeTypeMask;
                if (type != x::kNodeBox16 && type != x::kNodeBox32)
                {
                    if (!elements.insert(p).second) bad("element reached twice");
                    continue;
                }
                for (uint32_t k = 0; k < 4; ++k)
                {
                    const uint32_t c = bvh.read(va + x::nodeOffset(p) + 4u * k);
                    if (c == x::kInvalidNodePtr) continue;
                    if (parent_of(c) != p) bad("parent table entry");
                    todo.push_back(c);
                }
            }
            if (elements.size() != h.numElements) bad("elements reachable");
            return elements;
        };
        for (size_t m = 0; m < scene.meshes.size(); ++m)
        {
            uint32_t triangles = 0;
            for (const uint32_t p : check_structure(bvh.blas_va[m], true))
            {
                const auto leaf = readStruct<x::XboxBvh4Leaf>(bvh, bvh.blas_va[m] + x::nodeOffset(p));
                triangles += isQuad(leaf) ? 2u : 1u;
            }
            if (triangles != scene.meshes[m].indices.size() / 3u) bad("triangles reachable");
        }
        const auto instances = check_structure(bvh.tlas_va, false);
        size_t live = 0;
        for (const DiffAccelInstance& in : scene.instances) live += in.mask != 0u;
        if (instances.size() != live) bad("instances reachable");
        const auto h = readStruct<x::XboxBvh4Header>(bvh, bvh.tlas_va);
        const uint32_t table_offset = h.offsetToElements / 64u - h.offsetToParents / 4u;
        for (const uint32_t p : instances)
        {
            const auto node = readStruct<x::XboxBvh4Instance>(bvh, bvh.tlas_va + x::nodeOffset(p));
            const uint32_t i = node.InstanceIndex_remove;
            if (i >= scene.instances.size())
            {
                bad("instance index");
                continue;
            }
            const DiffAccelInstance& in = scene.instances[i];
            if ((uint64_t{node.AccelerationStructure256BAligned} << 8) != bvh.blas_va[in.mesh]) bad("instance BLAS");
            if ((node.InstanceIDAndMask & x::kInstanceIdMask) != in.custom_index) bad("instance ID");
            if (node.ParentNode != bvh.read(bvh.tlas_va + 4u * ((p >> 3) - table_offset))) bad("instance ParentNode");
        }
        return err;
    }
} // namespace ame::dev::rt
