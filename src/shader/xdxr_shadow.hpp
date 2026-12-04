#pragma once

#include <cstdint>

// The reduced XDXR image the native ray tracing path keeps in the guest buffer the title allocated for each
// acceleration structure ("shadow tables"), so that code after a lifted traversal and its any-hit code can keep
// reading instance and leaf nodes through the committed and candidate node pointers (XDXRStandaloneTraverse*.hlsli
// node formats). Lifted shaders (tir::liftTraversals) compute node pointers from ray query getters with this layout;
// whatever writes the tables must follow it.
//
// TLAS: the 64-byte XboxBvh4Header, then one 128-byte XboxBvh4Instance per instance in TLAS order (instance index
// i at byte 64 + 128 * i, node pointer ((64 + 128 * i) >> 6 << 3) | 6). The header's rootNodePtr is valid exactly
// when the XDXR TLAS has a root (kTlasRootNodePointer, or XdxrInvalidNodePtr for a TLAS without instances): code
// outside the lifted walk reads it, as the HT header's Initialize does to ballot the lanes that traverse at all.
// BLAS: the 64-byte XboxBvh4Header, then one u32 per geometry (geometry g at byte 64 + 4 * g): the byte offset from
// the BLAS base of the geometry's first leaf. Each triangle (geometry g, primitive p) is one 64-byte XboxBvh4Leaf at
// that offset + 64 * p, holding the triangle as the leaf's triangle 0 (node pointer offset >> 6 << 3, type 0).
// Instance nodes carry the BLAS base >> 8 at XboxBvh4Instance_OffsetToBlasPointer as the builder writes it; a BLAS
// whose tables do not fit the buffer the title gave it (a rehydrated blob) has them in memory of ours, and its
// instance nodes carry that base instead (native_rt.hpp AsBuildRecord::capacity).
namespace ame::shader::xdxr_shadow
{
    inline constexpr uint32_t kHeaderBytes = 64;
    inline constexpr uint32_t kInstanceBytes = 128;
    inline constexpr uint32_t kInstanceBlasPointer = 60; // XboxBvh4Instance_OffsetToBlasPointer
    inline constexpr uint32_t kLeafBytes = 64;
    inline constexpr uint32_t kNodeTypeInstance = 6;

    constexpr uint32_t instanceNodePointer(uint32_t index) noexcept
    {
        return ((kHeaderBytes + kInstanceBytes * index) >> 6 << 3) | kNodeTypeInstance;
    }
    constexpr uint32_t leafNodePointer(uint32_t byte_offset) noexcept { return byte_offset >> 6 << 3; }
    // XdxrIsValidNodePointer holds for it ((int32_t)p > 0); it names instance 0's node.
    inline constexpr uint32_t kTlasRootNodePointer = instanceNodePointer(0);
} // namespace ame::shader::xdxr_shadow
