#pragma once

// XDXR acceleration structure memory layout (Xbox Series ray tracing), transcribed from the GDK's
// XDXRStandaloneTraverseShortStack.hlsli: the nodes XboxBvhBuilder.dll writes and the XboxRayQuery traversal code
// compiled into the title's shaders reads. Node pointers are ((offset from the 256-byte-aligned structure base) >> 6)
// << 3 | type; a pointer is valid when it is positive as an int32.

#include <array>
#include <cstddef>
#include <cstdint>

namespace ame::shader::xdxr
{
    enum NodeType : uint32_t
    {
        kNodeTri0 = 0,
        kNodeTri1 = 1,
        kNodeTri2 = 2,
        kNodeTri3 = 3,
        kNodeBox16 = 4,
        kNodeBox32 = 5,
        kNodeInstance = 6,
        kNodeAabbGeometry = 7,
        kNodeTypeMask = 7,
    };

    constexpr uint32_t kInvalidNodePtr = 0xFFFFFFFFu;

    constexpr uint32_t nodePtr(uint32_t offset, uint32_t type) noexcept
    {
        return ((offset >> 6) << 3) | type;
    }

    constexpr uint32_t nodeOffset(uint32_t ptr) noexcept
    {
        return (ptr >> 3) << 6;
    }

    constexpr bool validNodePtr(uint32_t ptr) noexcept
    {
        return static_cast<int32_t>(ptr) > 0;
    }

    struct XdxrBoundingBox32
    {
        float min[3];
        float max[3];
    };
    static_assert(sizeof(XdxrBoundingBox32) == 24);

    // half3 min, half3 max
    struct XdxrBoundingBox16
    {
        uint16_t min[3];
        uint16_t max[3];
    };
    static_assert(sizeof(XdxrBoundingBox16) == 12);

    struct XboxBvh4Node16
    {
        uint32_t children[4];
        XdxrBoundingBox16 bounds[4];
    };
    static_assert(sizeof(XboxBvh4Node16) == 64);

    struct XboxBvh4Node32
    {
        uint32_t children[4];
        XdxrBoundingBox32 bounds[4];
        uint32_t padding[4];
    };
    static_assert(sizeof(XboxBvh4Node32) == 128);

    struct XboxBvh4Leaf
    {
        float vertices[4][3]; // a fifth vertex overlaps the three index words in compressed leaves
        uint32_t GeometryIndexAndFlags;
        uint32_t BasePrimitiveIndex;
        uint32_t PrimitiveIndex2;
        uint32_t baryRemap; // 8 bits per triangle of the node
    };
    static_assert(sizeof(XboxBvh4Leaf) == 64);
    static_assert(offsetof(XboxBvh4Leaf, GeometryIndexAndFlags) == 48);
    static_assert(offsetof(XboxBvh4Leaf, BasePrimitiveIndex) == 52);
    static_assert(offsetof(XboxBvh4Leaf, PrimitiveIndex2) == 56);
    static_assert(offsetof(XboxBvh4Leaf, baryRemap) == 60);

    constexpr uint32_t kGeometryIndexShift = 8;
    constexpr uint32_t kGeometryFlagOpaque = 0x1u;
    constexpr uint32_t kGeometryFlagFlipTri1 = 0x40u;
    constexpr uint32_t kGeometryFlagQuadPrim = 0x80u;

    struct XboxBvh4Instance
    {
        float Transform[3][4]; // ObjectToWorld, rows
        uint32_t InstanceIDAndMask;
        uint32_t InstanceContributionToHitGroupIndexAndFlags;
        uint32_t InternalFlags_RootNodePtr;
        uint32_t AccelerationStructure256BAligned;
        uint32_t WorldToObject[12]; // XdxrMatrix_PackInstanceWorldToObject order: translation xyz, then the 3x3
        uint32_t InstanceIndex_remove;
        uint32_t ParentNode;
        uint32_t CompressionParams;
        uint32_t _Pad;
    };
    static_assert(sizeof(XboxBvh4Instance) == 128);
    static_assert(offsetof(XboxBvh4Instance, InstanceIDAndMask) == 48);
    static_assert(offsetof(XboxBvh4Instance, InternalFlags_RootNodePtr) == 56);
    static_assert(offsetof(XboxBvh4Instance, AccelerationStructure256BAligned) == 60);
    static_assert(offsetof(XboxBvh4Instance, WorldToObject) == 64);
    static_assert(offsetof(XboxBvh4Instance, InstanceIndex_remove) == 112);
    static_assert(offsetof(XboxBvh4Instance, ParentNode) == 116);
    static_assert(offsetof(XboxBvh4Instance, CompressionParams) == 120);

    constexpr uint32_t kInstanceIdMask = 0x00FFFFFFu;
    constexpr uint32_t kInstanceMaskShift = 24;
    constexpr uint32_t kInstanceFlagsShift = 24;
    constexpr uint32_t kInstanceInternalIdentityRotation = 0x80000000u;
    constexpr uint32_t kInstanceInternalScaledLocalSpace = 0x40000000u;
    constexpr uint32_t kUnscaledPackedExponents = 0x007F7F7Fu;

    // D3D12_RAYTRACING_INSTANCE_FLAG_*
    constexpr uint32_t kInstanceFlagTriangleCullDisable = 0x1u;
    constexpr uint32_t kInstanceFlagTriangleFrontCounterclockwise = 0x2u;
    constexpr uint32_t kInstanceFlagForceOpaque = 0x4u;
    constexpr uint32_t kInstanceFlagForceNonOpaque = 0x8u;

    struct XboxBvh4Header
    {
        uint32_t flags;
        uint32_t totalSizeIn64BNodes;
        uint32_t crc32;
        uint32_t numElements;
        XdxrBoundingBox32 sceneBounds;
        uint32_t offsetToNodes;
        int32_t offsetToPrimRemap;
        uint32_t rootNodePtr;
        uint32_t offsetToElements;
        uint32_t offsetToParents;
        uint32_t compressionParams;
    };
    static_assert(sizeof(XboxBvh4Header) == 64);
    static_assert(offsetof(XboxBvh4Header, sceneBounds) == 16);
    static_assert(offsetof(XboxBvh4Header, offsetToNodes) == 40);
    static_assert(offsetof(XboxBvh4Header, rootNodePtr) == 48);
    static_assert(offsetof(XboxBvh4Header, offsetToElements) == 52);
    static_assert(offsetof(XboxBvh4Header, offsetToParents) == 56);
    static_assert(offsetof(XboxBvh4Header, compressionParams) == 60);

    constexpr uint32_t kHeaderVersionMask = 0x0000FFFFu;
    constexpr uint32_t kHeaderBottomLevel = 0x80000000u;
    constexpr uint32_t kHeaderUpdateable = 0x00040000u;
    constexpr uint32_t kVersion2403 = 0x00000006u;

    // Vertex slots of triangle `type` (0-3) of a leaf (XdxrGetVertexIndicesForNodeType).
    constexpr std::array<std::array<uint32_t, 3>, 4> kLeafTriangleVertices{{{0, 1, 2}, {1, 3, 2}, {2, 3, 4}, {2, 4, 0}}};
} // namespace ame::shader::xdxr
