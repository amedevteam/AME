#include "shader/spirv_module.hpp"

#include <spirv/unified1/GLSL.std.450.h>

#include <limits>
#include <tuple>

// image_bvh_intersect_ray / image_bvh64_intersect_ray in software: the bvh_intersect function (descriptor and node
// decode, node fetch through the address table, box and triangle tests, result packing) and the arithmetic it uses.
// Ids are allocated in emission order, so the routines run in a fixed order.
namespace ame::shader
{
    // The intersection unit's arithmetic as measured on the Radeon (shader/bvh_reference.hpp is the CPU model
    // and the record of what the sweeps found): every f32 operation rounds toward zero and flushes denormal
    // results, so each one is an RNE operation plus its exact error (TwoSum, FMA residual), stepped one ulp
    // toward zero when the error points that way.
    uint32_t SpirvModule::bvhNc(uint32_t id)
    {
        pushInst(annotations_, spv::OpDecorate, {id, spv::DecorationNoContraction});
        return id;
    }

    // Comparisons are exact too, so no driver reorders them around the error terms.
    uint32_t SpirvModule::bvhCmp(uint16_t op, uint32_t a, uint32_t b) { return bvhNc(emitBinop(op, ty_bool_, a, b)); }

    uint32_t SpirvModule::bvhBits(uint32_t f) { return bitcastF32ToU32(f); }

    uint32_t SpirvModule::bvhFlush(uint32_t f)
    {
        const uint32_t b = bvhBits(f);
        const uint32_t denorm = emitBinop(spv::OpIEqual, ty_bool_, laneAnd(b, 0x7F800000u), constU32(0u));
        return bitcastU32ToF32(emitSelect(ty_u32_, denorm, laneAnd(b, 0x80000000u), b));
    }

    uint32_t SpirvModule::bvhTowardZero(uint32_t rne, uint32_t err, uint32_t a, uint32_t b)
    {
        const uint32_t bits = bvhBits(rne);
        const uint32_t opposite =
            emitBinop(spv::OpINotEqual, ty_bool_, emitBinop(spv::OpShiftRightLogical, ty_u32_, bvhBits(err), constU32(31u)),
                       emitBinop(spv::OpShiftRightLogical, ty_u32_, bits, constU32(31u)));
        const uint32_t inf = emitUnop(spv::OpIsInf, ty_bool_, rne);
        uint32_t adj = emitBinop(spv::OpLogicalAnd, ty_bool_, bvhCmp(spv::OpFOrdNotEqual, err, constF32(0.0f)),
                                  opposite);
        adj = emitBinop(spv::OpLogicalAnd, ty_bool_, adj, bvhCmp(spv::OpFOrdNotEqual, rne, constF32(0.0f)));
        adj = emitBinop(spv::OpLogicalAnd, ty_bool_, adj, emitUnop(spv::OpLogicalNot, ty_bool_, inf));
        uint32_t r = emitSelect(ty_u32_, adj, emitBinop(spv::OpISub, ty_u32_, bits, constU32(1u)), bits);
        // Overflow of finite operands saturates at the largest finite value.
        const uint32_t finite_in = emitUnop(spv::OpLogicalNot, ty_bool_,
                                             emitBinop(spv::OpLogicalOr, ty_bool_, emitUnop(spv::OpIsInf, ty_bool_, a),
                                                        emitUnop(spv::OpIsInf, ty_bool_, b)));
        const uint32_t ovf = emitBinop(spv::OpLogicalAnd, ty_bool_, inf, finite_in);
        r = emitSelect(ty_u32_, ovf, emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(bits, 0x80000000u), constU32(0x7F7FFFFFu)), r);
        return bvhFlush(bitcastU32ToF32(r));
    }

    uint32_t SpirvModule::bvhAdd(uint32_t a, uint32_t b)
    {
        const uint32_t s = bvhNc(emitBinop(spv::OpFAdd, ty_f32_, a, b));
        const uint32_t bb = bvhNc(emitBinop(spv::OpFSub, ty_f32_, s, a));
        const uint32_t ea = bvhNc(emitBinop(spv::OpFSub, ty_f32_, a, bvhNc(emitBinop(spv::OpFSub, ty_f32_, s, bb))));
        const uint32_t eb = bvhNc(emitBinop(spv::OpFSub, ty_f32_, b, bb));
        return bvhTowardZero(s, bvhNc(emitBinop(spv::OpFAdd, ty_f32_, ea, eb)), a, b);
    }

    uint32_t SpirvModule::bvhSub(uint32_t a, uint32_t b) { return bvhAdd(a, emitUnop(spv::OpFNegate, ty_f32_, b)); }

    uint32_t SpirvModule::bvhMul(uint32_t a, uint32_t b)
    {
        const uint32_t p = bvhNc(emitBinop(spv::OpFMul, ty_f32_, a, b));
        const uint32_t err = bvhNc(emitGlsl3(GLSLstd450Fma, ty_f32_, a, b, emitUnop(spv::OpFNegate, ty_f32_, p)));
        return bvhTowardZero(p, err, a, b);
    }

    // IEEE minNum / maxNum (a NaN operand gives the other one); the sign of a zero result does not matter
    // where these are used.
    uint32_t SpirvModule::bvhMin(uint32_t a, uint32_t b)
    {
        const uint32_t pick_b = emitBinop(spv::OpLogicalOr, ty_bool_, emitUnop(spv::OpIsNan, ty_bool_, a),
                                           bvhCmp(spv::OpFOrdLessThan, b, a));
        return emitSelect(ty_f32_, pick_b, b, a);
    }

    uint32_t SpirvModule::bvhMax(uint32_t a, uint32_t b)
    {
        const uint32_t pick_b = emitBinop(spv::OpLogicalOr, ty_bool_, emitUnop(spv::OpIsNan, ty_bool_, a),
                                           bvhCmp(spv::OpFOrdGreaterThan, b, a));
        return emitSelect(ty_f32_, pick_b, b, a);
    }

    // x grown by `ulps` units in the last place, saturating at +inf; negative x is returned unchanged.
    uint32_t SpirvModule::bvhGrow(uint32_t x, uint32_t ulps)
    {
        const uint32_t mag = laneAnd(bvhBits(x), 0x7FFFFFFFu);
        const uint32_t grown = emitGlsl2(GLSLstd450UMin, ty_u32_, emitBinop(spv::OpIAdd, ty_u32_, mag, ulps),
                                          constU32(0x7F800000u));
        return emitSelect(ty_f32_, bvhCmp(spv::OpFOrdLessThan, x, constF32(0.0f)), x,
                           bitcastU32ToF32(grown));
    }

    // A triangle result word: zeros are +0 and NaNs the negative default NaN.
    uint32_t SpirvModule::bvhOutBits(uint32_t f)
    {
        const uint32_t b = emitSelect(ty_u32_, bvhCmp(spv::OpFOrdEqual, f, constF32(0.0f)),
                                       constU32(0u), bvhBits(f));
        return emitSelect(ty_u32_, emitUnop(spv::OpIsNan, ty_bool_, f), constU32(0xFFC00000u), b);
    }

    uint32_t SpirvModule::bvhAnd(uint32_t a, uint32_t b) { return emitBinop(spv::OpLogicalAnd, ty_bool_, a, b); }
    uint32_t SpirvModule::bvhOr(uint32_t a, uint32_t b) { return emitBinop(spv::OpLogicalOr, ty_bool_, a, b); }
    uint32_t SpirvModule::bvhNot(uint32_t a) { return emitUnop(spv::OpLogicalNot, ty_bool_, a); }

    // One axis of a box: entry and exit distances of the slab [lo, hi], ordered by the direction's sign.
    std::pair<uint32_t, uint32_t> SpirvModule::bvhSlab(uint32_t lo, uint32_t hi, uint32_t org, uint32_t inv)
    {
        const uint32_t a = bvhMul(bvhSub(bvhFlush(lo), org), inv);
        const uint32_t b = bvhMul(bvhSub(bvhFlush(hi), org), inv);
        const uint32_t fwd = bvhCmp(spv::OpFOrdGreaterThanEqual, inv, constF32(0.0f));
        return {emitSelect(ty_f32_, fwd, a, b), emitSelect(ty_f32_, fwd, b, a)};
    }

    // Child `c` of a box node (f16 bounds, or f32 when box32): its pointer and entry distance, or
    // 0xFFFFFFFF / +inf when the ray misses it.
    std::pair<uint32_t, uint32_t> SpirvModule::bvhBoxChild(const BvhWords& w, uint32_t c, uint32_t box32,
                                                           uint32_t valid, uint32_t ext_grown, const BvhVec3& org,
                                                           const BvhVec3& inv, uint32_t grow_ulps)
    {
        std::array<uint32_t, 6> h{};
        for (uint32_t p = 0; p < 3; ++p)
        {
            const auto [x, y] = emitUnpackHalf2x16(w[4u + 3u * c + p]);
            h[2u * p] = x;
            h[2u * p + 1u] = y;
        }
        BvhVec3 tn{}, tf{};
        for (uint32_t k = 0; k < 3; ++k)
        {
            const uint32_t lo = emitSelect(ty_f32_, box32, bitcastU32ToF32(w[4u + 6u * c + k]), h[k]);
            const uint32_t hi = emitSelect(ty_f32_, box32, bitcastU32ToF32(w[4u + 6u * c + 3u + k]), h[3u + k]);
            std::tie(tn[k], tf[k]) = bvhSlab(lo, hi, org[k], inv[k]);
        }
        const uint32_t near_t = bvhMax(bvhMax(tn[0], tn[1]), tn[2]);
        const uint32_t far_t = bvhMin(bvhMin(tf[0], tf[1]), tf[2]);
        const uint32_t entry = emitSelect(ty_f32_, bvhCmp(spv::OpFOrdGreaterThan, near_t, constF32(0.0f)),
                                           near_t, constF32(0.0f));
        uint32_t hit = bvhAnd(valid, emitBinop(spv::OpINotEqual, ty_bool_, w[c], constU32(0xFFFFFFFFu)));
        hit = bvhAnd(hit, bvhCmp(spv::OpFOrdGreaterThanEqual, far_t, constF32(0.0f)));
        hit = bvhAnd(hit, bvhCmp(spv::OpFOrdLessThanEqual, entry, ext_grown));
        hit = bvhAnd(hit, bvhCmp(spv::OpFOrdLessThanEqual, near_t, bvhGrow(far_t, grow_ulps)));
        return {emitSelect(ty_u32_, hit, w[c], constU32(0xFFFFFFFFu)),
                emitSelect(ty_f32_, hit, entry, constF32(std::numeric_limits<float>::infinity()))};
    }

    // Children by ascending entry distance (a stable network; misses are +inf and sink), when `sort` holds.
    void SpirvModule::bvhSortChildren(BvhResult& child, std::array<uint32_t, 4>& dist, uint32_t sort)
    {
        constexpr std::array<std::pair<uint32_t, uint32_t>, 5> net{{{0, 2}, {1, 3}, {0, 1}, {2, 3}, {1, 2}}};
        for (const auto& [a, b] : net)
        {
            const uint32_t swap = bvhAnd(sort, bvhCmp(spv::OpFOrdLessThan, dist[b], dist[a]));
            const uint32_t da = dist[a], ca = child[a];
            dist[a] = emitSelect(ty_f32_, swap, dist[b], da);
            dist[b] = emitSelect(ty_f32_, swap, da, dist[b]);
            child[a] = emitSelect(ty_u32_, swap, child[b], ca);
            child[b] = emitSelect(ty_u32_, swap, ca, child[b]);
        }
    }

    // Box node: four slab tests, children sorted by entry distance when the T# asks for it.
    SpirvModule::BvhResult SpirvModule::bvhBox(const BvhWords& w, uint32_t box32, uint32_t valid, uint32_t extent,
                                               const BvhVec3& org, const BvhVec3& inv, uint32_t grow_ulps,
                                               uint32_t sort)
    {
        BvhResult child{};
        std::array<uint32_t, 4> dist{};
        const uint32_t ext_grown = bvhGrow(extent, grow_ulps);
        for (uint32_t c = 0; c < 4; ++c)
        {
            std::tie(child[c], dist[c]) = bvhBoxChild(w, c, box32, valid, ext_grown, org, inv, grow_ulps);
        }
        bvhSortChildren(child, dist, sort);
        return child;
    }

    // The three vertices of triangle `kind` (0..3) of the node's five, flushed.
    std::array<SpirvModule::BvhVec3, 3> SpirvModule::bvhTriangleVertices(const BvhWords& w, uint32_t kind)
    {
        constexpr uint32_t tri[4][3] = {{0, 1, 2}, {1, 3, 2}, {2, 3, 4}, {2, 4, 0}};
        std::array<BvhVec3, 3> p{};
        for (uint32_t v = 0; v < 3; ++v)
        {
            for (uint32_t k = 0; k < 3; ++k)
            {
                uint32_t word = w[tri[0][v] * 3u + k];
                for (uint32_t kk = 1; kk < 4; ++kk)
                {
                    word = emitSelect(ty_u32_, emitBinop(spv::OpIEqual, ty_bool_, kind, constU32(kk)),
                                       w[tri[kk][v] * 3u + k], word);
                }
                p[v][k] = bvhFlush(bitcastU32ToF32(word));
            }
        }
        return p;
    }

    SpirvModule::BvhFrame SpirvModule::bvhRayFrame(const BvhVec3& org_in, const BvhVec3& dir_in)
    {
        BvhVec3 o0{}, d0{}, ad{};
        for (uint32_t k = 0; k < 3; ++k)
        {
            o0[k] = bvhFlush(org_in[k]);
            d0[k] = bvhFlush(dir_in[k]);
            ad[k] = emitGlsl1(GLSLstd450FAbs, ty_f32_, d0[k]);
        }
        BvhFrame frame{};
        frame.y_largest = bvhCmp(spv::OpFOrdLessThan, ad[0], ad[1]);
        frame.z_largest =
            bvhCmp(spv::OpFOrdLessThan, emitSelect(ty_f32_, frame.y_largest, ad[1], ad[0]), ad[2]);
        frame.org = bvhRotate(frame, o0);
        frame.dir = bvhRotate(frame, d0);
        return frame;
    }

    SpirvModule::BvhVec3 SpirvModule::bvhRotate(const BvhFrame& frame, const BvhVec3& v)
    {
        BvhVec3 o{};
        for (uint32_t i = 0; i < 3; ++i)
        {
            o[i] = emitSelect(ty_f32_, frame.z_largest, v[i],
                               emitSelect(ty_f32_, frame.y_largest, v[(i + 2u) % 3u], v[(i + 1u) % 3u]));
        }
        return o;
    }

    // Vertices relative to the origin, sheared so the ray runs along +z (x and y scaled by dir.z).
    std::array<SpirvModule::BvhVec3, 3> SpirvModule::bvhTriangleProject(const std::array<BvhVec3, 3>& p,
                                                                       const BvhFrame& frame)
    {
        const BvhVec3& org = frame.org;
        const BvhVec3& dir = frame.dir;
        std::array<BvhVec3, 3> proj{};
        for (uint32_t v = 0; v < 3; ++v)
        {
            const auto pos = bvhRotate(frame, p[v]);
            BvhVec3 rel{};
            for (uint32_t k = 0; k < 3; ++k)
            {
                rel[k] = bvhSub(pos[k], org[k]);
            }
            proj[v] = {bvhSub(bvhMul(rel[0], dir[2]), bvhMul(dir[0], rel[2])),
                       bvhSub(bvhMul(rel[1], dir[2]), bvhMul(dir[1], rel[2])), rel[2]};
        }
        return proj;
    }

    SpirvModule::BvhTriangleEdges SpirvModule::bvhTriangleEdges(const std::array<BvhVec3, 3>& proj, uint32_t dir_z)
    {
        BvhTriangleEdges e{};
        for (uint32_t i = 0; i < 3; ++i)
        {
            const auto& a = proj[(i + 1u) % 3u];
            const auto& b = proj[(i + 2u) % 3u];
            e.edge[i] = bvhSub(bvhMul(b[0], a[1]), bvhMul(b[1], a[0]));
            e.weighted[i] = bvhMul(e.edge[i], dir_z);
        }
        e.num = bvhAdd(bvhAdd(bvhMul(e.edge[0], proj[0][2]), bvhMul(e.edge[1], proj[1][2])),
                       bvhMul(e.edge[2], proj[2][2]));
        e.den = bvhAdd(bvhAdd(e.weighted[0], e.weighted[1]), e.weighted[2]);
        return e;
    }

    // The watertight inside test: mixed edge signs, a degenerate or NaN solve, a hit behind the origin, or the
    // ray on an edge the fill rule gives to the neighbour.
    uint32_t SpirvModule::bvhTriangleMissed(const std::array<BvhVec3, 3>& proj, const BvhTriangleEdges& e)
    {
        const uint32_t zero = constF32(0.0f);
        uint32_t neg = 0, pos = 0;
        for (uint32_t i = 0; i < 3; ++i)
        {
            const uint32_t n = bvhCmp(spv::OpFOrdLessThan, e.edge[i], zero);
            const uint32_t g = bvhCmp(spv::OpFOrdGreaterThan, e.edge[i], zero);
            neg = (i == 0u) ? n : bvhOr(neg, n);
            pos = (i == 0u) ? g : bvhOr(pos, g);
        }
        const uint32_t winding = bvhCmp(spv::OpFOrdGreaterThan, e.den, zero);
        uint32_t missed = bvhOr(bvhAnd(neg, pos), bvhCmp(spv::OpFOrdEqual, e.den, zero));
        missed = bvhOr(missed, emitUnop(spv::OpIsNan, ty_bool_, e.num));
        missed = bvhOr(missed, emitBinop(spv::OpFOrdLessThan, ty_bool_,
                                           emitSelect(ty_f32_, winding, e.num, emitUnop(spv::OpFNegate, ty_f32_, e.num)), zero));
        // An edge through the ray belongs to the triangle on its left (by sheared y, horizontal edges by the
        // opposite vertex).
        for (uint32_t i = 0; i < 3; ++i)
        {
            const uint32_t f = proj[(i + 1u) % 3u][1], s = proj[(i + 2u) % 3u][1];
            const uint32_t f0 = bvhCmp(spv::OpFOrdEqual, f, zero);
            const uint32_t horizontal = bvhAnd(f0, bvhCmp(spv::OpFOrdEqual, s, zero));
            const uint32_t below = bvhOr(bvhCmp(spv::OpFOrdLessThan, f, zero),
                                          bvhAnd(f0, bvhCmp(spv::OpFOrdGreaterThan, s, zero)));
            const uint32_t excluded =
                emitSelect(ty_bool_, horizontal, bvhCmp(spv::OpFOrdGreaterThan, proj[i][1], zero),
                            emitBinop(spv::OpLogicalNotEqual, ty_bool_, below, winding));
            missed = bvhOr(missed, bvhAnd(bvhCmp(spv::OpFOrdEqual, e.edge[i], zero), excluded));
        }
        return missed;
    }

    // The four result words, by the T#'s return mode (IJ or id), and the miss result of an invalid ray.
    SpirvModule::BvhResult SpirvModule::bvhTriangleResult(const BvhWords& w, uint32_t kind, uint32_t valid,
                                                          uint32_t return_ij, uint32_t missed,
                                                          const BvhTriangleEdges& e)
    {
        const uint32_t id_word = w[15];
        const uint32_t remap = emitBinop(spv::OpShiftRightLogical, ty_u32_, id_word,
                                          emitBinop(spv::OpShiftLeftLogical, ty_u32_, kind, constU32(3u)));
        auto coord = [&](uint32_t shift) {
            const uint32_t idx = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, remap, constU32(shift)), 3u);
            const uint32_t f = emitSelect(ty_f32_, emitBinop(spv::OpIEqual, ty_bool_, idx, constU32(1u)), e.weighted[1],
                                           emitSelect(ty_f32_, emitBinop(spv::OpIEqual, ty_bool_, idx, constU32(2u)),
                                                       e.weighted[2], e.weighted[0]));
            return bvhOutBits(f);
        };
        const uint32_t num_bits = bvhOutBits(e.num);
        const uint32_t den_bits = bvhOutBits(e.den);
        const uint32_t inf_bits = constU32(0x7F800000u);
        const uint32_t one_bits = constU32(0x3F800000u);
        // IJ mode: a miss keeps den and gets t_num = inf with den's sign. Otherwise (inf, 1.0, id, status).
        const uint32_t ij_miss_num = emitBinop(spv::OpBitwiseOr, ty_u32_, laneAnd(den_bits, 0x80000000u), inf_bits);
        BvhResult ij{emitSelect(ty_u32_, missed, ij_miss_num, num_bits), den_bits, coord(0u), coord(2u)};
        BvhResult id{emitSelect(ty_u32_, missed, inf_bits, num_bits),
                     emitSelect(ty_u32_, missed, one_bits, den_bits),
                     emitBinop(spv::OpIAdd, ty_u32_, id_word, kind),
                     emitSelect(ty_u32_, missed, constU32(0u), constU32(1u))};
        BvhResult out{};
        for (uint32_t i = 0; i < 4; ++i)
        {
            out[i] = emitSelect(ty_u32_, return_ij, ij[i], id[i]);
        }
        // An invalid ray (NaN anywhere, infinite origin) misses.
        const BvhResult invalid{inf_bits, one_bits, emitSelect(ty_u32_, return_ij, constU32(0u), constU32(0xFFFFFFFFu)),
                                constU32(0u)};
        for (uint32_t i = 0; i < 4; ++i)
        {
            out[i] = emitSelect(ty_u32_, valid, out[i], invalid[i]);
        }
        return out;
    }

    // Triangle node: one of the four triangles over its five vertices, a watertight test in a frame whose
    // z is the largest direction axis.
    SpirvModule::BvhResult SpirvModule::bvhTriangle(const BvhWords& w, uint32_t kind, uint32_t valid,
                                                    const BvhVec3& org_in, const BvhVec3& dir_in, uint32_t return_ij)
    {
        const auto p = bvhTriangleVertices(w, kind);
        const BvhFrame frame = bvhRayFrame(org_in, dir_in);
        const auto proj = bvhTriangleProject(p, frame);
        const BvhTriangleEdges e = bvhTriangleEdges(proj, frame.dir[2]);
        const uint32_t missed = bvhTriangleMissed(proj, e);
        return bvhTriangleResult(w, kind, valid, return_ij, missed, e);
    }

    // T#: base [39:0] in 256-byte units, box growing ulps [62:55], sort [63], size [105:64] (nodes - 1),
    // triangle return mode [120].
    SpirvModule::BvhDescriptor SpirvModule::bvhDecodeDescriptor(const std::array<uint32_t, 4>& t)
    {
        const uint32_t u64 = u64Type();
        BvhDescriptor d{};
        d.base = emitBinop(spv::OpShiftLeftLogical, u64, makeU64(t[0], laneAnd(t[1], 0xFFu)), constU32(8u));
        d.grow_ulps = laneAnd(emitBinop(spv::OpShiftRightLogical, ty_u32_, t[1], constU32(23u)), 0xFFu);
        d.sort = emitBinop(spv::OpINotEqual, ty_bool_, laneAnd(t[1], 0x80000000u), constU32(0u));
        d.size = makeU64(t[2], laneAnd(t[3], 0x3FFu));
        d.return_ij = emitBinop(spv::OpINotEqual, ty_bool_, laneAnd(t[3], 1u << 24), constU32(0u));
        return d;
    }

    // Node pointer: type [2:0] (0..3 triangle, 4 box16, 5 box32), index of its 64-byte block above.
    SpirvModule::BvhNode SpirvModule::bvhDecodeNode(uint32_t node, const BvhDescriptor& desc)
    {
        const uint32_t u64 = u64Type();
        BvhNode n{};
        n.kind = laneAnd(emitUnop(spv::OpUConvert, ty_u32_, node), 7u);
        const uint32_t index = emitBinop(spv::OpShiftRightLogical, u64, node, constU32(3u));
        // The node address is a 48-bit GPU VA (RADV's own BVH pointers use the canonical upper half).
        n.addr = emitSext48(
            emitBinop(spv::OpIAdd, u64, desc.base, emitBinop(spv::OpShiftLeftLogical, u64, index, constU32(6u))));
        n.is_tri = emitBinop(spv::OpULessThan, ty_bool_, n.kind, constU32(4u));
        n.box32 = emitBinop(spv::OpIEqual, ty_bool_, n.kind, constU32(5u));
        const uint32_t last =
            emitBinop(spv::OpIAdd, u64, index, emitSelect(u64, n.box32, constU64(1u), constU64(0u)));
        n.in_range = bvhAnd(emitBinop(spv::OpULessThanEqual, ty_bool_, n.kind, constU32(5u)),
                            emitBinop(spv::OpULessThanEqual, ty_bool_, last, desc.size));
        return n;
    }

    uint32_t SpirvModule::bvhRayValid(uint32_t extent, const BvhVec3& org, const BvhVec3& dir, const BvhVec3& inv)
    {
        uint32_t valid = bvhNot(emitUnop(spv::OpIsNan, ty_bool_, extent));
        for (uint32_t k = 0; k < 3; ++k)
        {
            valid = bvhAnd(valid, bvhNot(bvhOr(emitUnop(spv::OpIsNan, ty_bool_, org[k]), emitUnop(spv::OpIsInf, ty_bool_, org[k]))));
            valid = bvhAnd(valid, bvhNot(bvhOr(emitUnop(spv::OpIsNan, ty_bool_, dir[k]), emitUnop(spv::OpIsNan, ty_bool_, inv[k]))));
        }
        return valid;
    }

    // Out of range or node types 6 / 7: the miss result of the node kind.
    SpirvModule::BvhResult SpirvModule::bvhMissResult(uint32_t is_tri, uint32_t return_ij)
    {
        const uint32_t tri_miss_id = emitSelect(ty_u32_, return_ij, constU32(0u), constU32(0xFFFFFFFFu));
        return {emitSelect(ty_u32_, is_tri, constU32(0x7F800000u), constU32(0xFFFFFFFFu)),
                emitSelect(ty_u32_, is_tri, constU32(0x3F800000u), constU32(0xFFFFFFFFu)),
                emitSelect(ty_u32_, is_tri, tri_miss_id, constU32(0xFFFFFFFFu)),
                emitSelect(ty_u32_, is_tri, constU32(0u), constU32(0xFFFFFFFFu))};
    }

    // 64 bytes of the node at guest address `va` into word_vars[first..first + 15]; an address outside the
    // table leaves them 0.
    void SpirvModule::bvhFetchHalf(uint32_t va, uint32_t ptr_ty, const BvhWords& word_vars, uint32_t first)
    {
        const uint32_t u64 = u64Type();
        const uint32_t device = emitTranslateGuestAddress(va, 64u);
        const uint32_t merge = openIf(emitBinop(spv::OpINotEqual, ty_bool_, device, constU64(0u)));
        for (uint32_t i = 0; i < 16; ++i)
        {
            const uint32_t at = (i == 0u) ? device : emitBinop(spv::OpIAdd, u64, device, constU64(4u * i));
            const uint32_t val = allocId();
            pushInst(body_, spv::OpLoad, {ty_u32_, val, emitUnop(spv::OpConvertUToPtr, ptr_ty, at),
                                           spv::MemoryAccessAlignedMask, 4u});
            emitStore(word_vars[first + i], val);
        }
        closeIf(merge);
    }

    void SpirvModule::bvhStoreResult(const BvhResult& vars, const BvhResult& vals)
    {
        for (uint32_t i = 0; i < 4; ++i)
        {
            emitStore(vars[i], vals[i]);
        }
    }

    // bvh_intersect(uvec4 T#, u64 node, f32 extent, vec3 origin, vec3 dir, vec3 inv_dir) -> uvec4, emitted
    // once per module. Nodes are fetched through the guest address table; an address outside it reads 0.
    uint32_t SpirvModule::emitBvhFunction()
    {
        if (bvh_fn_ != 0u)
        {
            return bvh_fn_;
        }
        const uint32_t u64 = u64Type();
        const uint32_t fn_ty = allocId();
        pushInst(types_consts_, spv::OpTypeFunction,
                  {fn_ty, ty_uvec4_, ty_uvec4_, u64, ty_f32_, ty_vec3_f32_, ty_vec3_f32_, ty_vec3_f32_});
        bvh_fn_ = allocId();
        emitName(bvh_fn_, "bvh_intersect");
        // The emulation computes with infinities and NaNs; without this RADV may fold comparisons and
        // selects assuming there are none (shaderSignedZeroInfNanPreserveFloat32 holds on RADV and NVIDIA).
        requireCap(spv::CapabilitySignedZeroInfNanPreserve);
        pushInst(entry_sec_, spv::OpExecutionMode, {main_fn_, spv::ExecutionModeSignedZeroInfNanPreserve, 32u});

        std::vector<uint32_t> main_body;
        std::swap(main_body, body_);
        const uint32_t p_t = allocId(), p_node = allocId(), p_ext = allocId(), p_org = allocId(),
                       p_dir = allocId(), p_inv = allocId();
        pushInst(body_, spv::OpFunction, {ty_uvec4_, bvh_fn_, spv::FunctionControlMaskNone, fn_ty});
        bvh_control_word_ = body_.size() - 2u;
        pushInst(body_, spv::OpFunctionParameter, {ty_uvec4_, p_t});
        pushInst(body_, spv::OpFunctionParameter, {u64, p_node});
        pushInst(body_, spv::OpFunctionParameter, {ty_f32_, p_ext});
        pushInst(body_, spv::OpFunctionParameter, {ty_vec3_f32_, p_org});
        pushInst(body_, spv::OpFunctionParameter, {ty_vec3_f32_, p_dir});
        pushInst(body_, spv::OpFunctionParameter, {ty_vec3_f32_, p_inv});
        pushInst(body_, spv::OpLabel, {allocId()});
        BvhWords word_vars{};
        for (auto& v : word_vars)
        {
            v = allocId();
            pushInst(body_, spv::OpVariable, {ty_ptr_fn_u32_, v, spv::StorageClassFunction});
        }
        BvhResult out_vars{};
        for (auto& v : out_vars)
        {
            v = allocId();
            pushInst(body_, spv::OpVariable, {ty_ptr_fn_u32_, v, spv::StorageClassFunction});
        }

        std::array<uint32_t, 4> t{};
        for (uint32_t i = 0; i < 4; ++i)
        {
            t[i] = extract(ty_u32_, p_t, i);
        }
        BvhVec3 org{}, dir{}, inv{};
        for (uint32_t k = 0; k < 3; ++k)
        {
            org[k] = extract(ty_f32_, p_org, k);
            dir[k] = extract(ty_f32_, p_dir, k);
            inv[k] = extract(ty_f32_, p_inv, k);
        }
        const BvhDescriptor desc = bvhDecodeDescriptor(t);
        const BvhNode node = bvhDecodeNode(p_node, desc);
        const uint32_t valid = bvhRayValid(p_ext, org, dir, inv);
        bvhStoreResult(out_vars, bvhMissResult(node.is_tri, desc.return_ij));
        for (const uint32_t v : word_vars)
        {
            emitStore(v, constU32(0u));
        }

        const uint32_t ptr_ty = typePtr(spv::StorageClassPhysicalStorageBuffer, ty_u32_);
        const uint32_t range_merge = openIf(node.in_range);
        bvhFetchHalf(node.addr, ptr_ty, word_vars, 0u);
        const uint32_t box32_merge = openIf(node.box32);
        bvhFetchHalf(emitSext48(emitBinop(spv::OpIAdd, u64, node.addr, constU64(64u))), ptr_ty, word_vars, 16u);
        closeIf(box32_merge);
        BvhWords w{};
        for (uint32_t i = 0; i < 32; ++i)
        {
            w[i] = emitLoad(ty_u32_, word_vars[i]);
        }
        const uint32_t tri_lbl = allocId();
        const uint32_t box_lbl = allocId();
        const uint32_t kind_merge = allocId();
        pushInst(body_, spv::OpSelectionMerge, {kind_merge, 0u});
        pushInst(body_, spv::OpBranchConditional, {node.is_tri, tri_lbl, box_lbl});
        pushInst(body_, spv::OpLabel, {tri_lbl});
        bvhStoreResult(out_vars, bvhTriangle(w, node.kind, valid, org, dir, desc.return_ij));
        pushInst(body_, spv::OpBranch, {kind_merge});
        pushInst(body_, spv::OpLabel, {box_lbl});
        BvhVec3 org_f{}, inv_f{};
        for (uint32_t k = 0; k < 3; ++k)
        {
            org_f[k] = bvhFlush(org[k]);
            inv_f[k] = bvhFlush(inv[k]);
        }
        bvhStoreResult(out_vars, bvhBox(w, node.box32, valid, bvhFlush(p_ext), org_f, inv_f, desc.grow_ulps, desc.sort));
        pushInst(body_, spv::OpBranch, {kind_merge});
        pushInst(body_, spv::OpLabel, {kind_merge});
        closeIf(range_merge);

        const uint32_t res = makeVector(ty_u32_, {emitLoad(ty_u32_, out_vars[0]), emitLoad(ty_u32_, out_vars[1]),
                                                  emitLoad(ty_u32_, out_vars[2]), emitLoad(ty_u32_, out_vars[3])});
        pushInst(body_, spv::OpReturnValue, {res});
        pushInst(body_, spv::OpFunctionEnd, {});
        bvh_control_word_ += extra_functions_.size();
        extra_functions_.insert(extra_functions_.end(), body_.begin(), body_.end());
        std::swap(main_body, body_);
        return bvh_fn_;
    }
} // namespace ame::shader
