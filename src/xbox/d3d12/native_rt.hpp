#pragma once

// Native acceleration structures for the HLE XboxBvhBuilder.dll (bvh_builder.cpp, AME_RT_NATIVE=1): Vulkan
// acceleration structures keyed by the guest VA the title built at, and the reduced XDXR image ("shadow tables",
// shader/xdxr_shadow.hpp) written into the guest buffer the title allocated for each, which code after a lifted
// traversal reads. docs/native_raytracing.md has the design.

#include "xbox/d3d12/d3d12x_types.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace ame::xbox::d3d12
{
    struct Device;
    struct CommandListObj;

    namespace native_rt
    {
        // Bytes of the shadow tables of a BLAS (header, per-geometry first-leaf offsets, one 64-byte leaf per
        // triangle) and of a TLAS (header, one 128-byte instance node per instance). PrebuildInfo reports these as
        // ResultDataMaxSize and postbuild queries as the compacted and current sizes.
        uint64_t blasShadowBytes(uint32_t geometries, uint64_t triangles) noexcept;
        uint64_t tlasShadowBytes(uint64_t instances) noexcept;
        // Byte offset from the BLAS base of the first leaf.
        uint32_t blasLeavesOffset(uint32_t geometries) noexcept;

        // How XboxBvhBuilder.dll's LoadTriangles kernel reads a geometry's indices, by IndexFormat (the values are
        // native_as.comp's). R16_TYPELESS is not plain 16-bit indices: it selects the title's packed index stream
        // (docs/native_raytracing.md "Title geometry encodings").
        enum class IndexEncoding : uint32_t
        {
            none = 0,
            packed = 1,
            u16 = 16,
            u32 = 32,
        };
        IndexEncoding indexEncoding(uint32_t dxgi) noexcept;
        // Triangles a geometry desc contributes (AABB geometries: none, they are not built natively).
        uint32_t triangleCount(const RaytracingGeometryDesc& g) noexcept;
        // The vertex stride LoadTriangles uses: the low 15 bits of StrideInBytes. Bit 15 reverses the winding of
        // packed-index triangles (packedWindingFlip).
        uint32_t vertexStride(const RaytracingGeometryTrianglesDesc& t) noexcept;
        bool packedWindingFlip(const RaytracingGeometryTrianglesDesc& t) noexcept;

        // Guest index data as LoadTriangles reads it on the GPU. indexBytes: the bytes the first `tris` triangles
        // read, from IndexBuffer (packed: from IndexBuffer rounded down to a dword, after reading the stream on the
        // CPU); 0 when not indexed. triangleIndices: their vertex indices on the CPU, three per triangle. Both are
        // false when guest memory they read is not mapped.
        bool indexBytes(const RaytracingGeometryTrianglesDesc& t, uint32_t tris, uint64_t& bytes);
        bool triangleIndices(const RaytracingGeometryTrianglesDesc& t, uint32_t tris, std::vector<uint32_t>& out);

        // One acceleration structure of a build_as command (RecordedCommand::Kind::build_as); the geometry descs
        // and postbuild descs follow all records in the command's payload, copied at record time.
        struct AsBuildRecord
        {
            GpuVa dest;
            GpuVa source;    // PERFORM_UPDATE: the structure updated (may equal dest)
            GpuVa instances; // TLAS: the guest D3D12_RAYTRACING_INSTANCE_DESC array (read on the GPU)
            // Bytes the title holds at dest: kSizedByPrebuild for builds (PrebuildInfo reported the shadow size), a
            // rehydrated blob's size from its header (0 when unreadable). A BLAS whose shadow tables do not fit there
            // gets them in memory of ours instead (shadowAddressAt).
            uint64_t capacity;
            uint32_t type;   // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE
            uint32_t flags;  // D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS
            uint32_t count;  // geometries (BLAS) or instances (TLAS)
            uint32_t first_geometry;
            uint32_t num_postbuild;
            uint32_t first_postbuild;
        };
        static_assert(sizeof(AsBuildRecord) == 56);
        inline constexpr uint64_t kSizedByPrebuild = ~uint64_t{0};

        struct AsBuildBatch
        {
            std::vector<AsBuildRecord> records{};
            std::vector<RaytracingGeometryDesc> geometries{};
            std::vector<RaytracingPostbuildInfoDesc> postbuild{};
        };

        // The device can build natively (ray queries on).
        bool available(const Device& dev) noexcept;

        // Makes room for `bytes` of relocated shadow tables (AsBuildRecord::capacity) before builds that need them
        // are recorded. Runs on the title's thread: growing the room allocates guest memory through its XMem hooks,
        // which the threads that execute command lists must not call.
        void reserveShadowSpace(Device& dev, uint64_t bytes);

        // Appends a build_as / copy_as command to an open command list. False if the list is closed.
        bool recordBuild(CommandListObj& list, const AsBuildBatch& batch);
        bool recordCopy(CommandListObj& list, GpuVa dst, GpuVa src, uint32_t mode);

        // The is_as_table contents (shader::address_table_layout): each native TLAS's shadow header range ->
        // its device address, as of now in translation order.
        std::vector<uint32_t> asTableWords(Device& dev);

        // What build_as and copy_as commands did since the last call (AME_BVH_LOG summaries).
        struct ExecStats
        {
            uint64_t blas_builds{0};
            uint64_t blas_build_triangles{0};
            uint64_t blas_refits{0}; // MODE_UPDATE
            uint64_t blas_refit_triangles{0};
            uint64_t update_fallbacks{0}; // PERFORM_UPDATE built in full (no updatable source with the same counts)
            uint64_t tlas_builds{0};
            uint64_t tlas_instances{0};
            uint64_t compact_copies{0};     // COMPACT copies (the destination shares the source structure)
            uint64_t structures_created{0}; // new VkAccelerationStructureKHR and storage
        };
        ExecStats takeStats() noexcept;

        // For tests: the device address of the native structure built at `va`, 0 when there is none.
        uint64_t deviceAddressAt(Device& dev, GpuVa va);
        // For tests: the guest VA of the shadow tables of the structure built at `va` (`va` itself unless they were
        // relocated), 0 when there is none.
        uint64_t shadowAddressAt(Device& dev, GpuVa va);
    } // namespace native_rt
} // namespace ame::xbox::d3d12
