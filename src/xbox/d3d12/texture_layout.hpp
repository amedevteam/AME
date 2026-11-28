#pragma once

// Console texture layouts: sizes, offsets, pitches and swizzle modes from xg_xs.dll.

#include "xbox/d3d12/d3d12x_types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>

namespace ame::xbox::d3d12
{
    namespace xg
    {
        constexpr uint32_t kSwizzleLinear = 0;        // XG_SWIZZLE_MODE_LINEAR
        constexpr uint32_t kLayoutSwizzleBase = 0x100; // XG_TEXTURE_LAYOUT_SWIZZLE_MODE_LINEAR
        constexpr uint32_t kLayoutSwizzleMask = 0x11F; // XG_TEXTURE_LAYOUT_SWIZZLE_MODE_MASK
        constexpr uint32_t kMaxMips = 15;
        constexpr uint32_t kMaxPlanes = 4;
        constexpr uint32_t kPlaneUsageDefault = 1; // XG_PLANE_USAGE
        constexpr uint32_t kPlaneUsageLuma = 5;
        constexpr uint32_t kPlaneUsageDepth = 7;

        struct MipLevelLayout // XG_MIPLEVEL_LAYOUT
        {
            uint64_t size_bytes;
            uint64_t offset_bytes;
            uint64_t slice_2d_size_bytes;
            uint32_t pitch_pixels;
            uint32_t pitch_bytes;
            uint32_t alignment_bytes;
            uint32_t padded_width_elements;
            uint32_t padded_height_elements;
            uint32_t padded_depth_or_array_size;
            uint32_t width_elements;
            uint32_t height_elements;
            uint32_t width_pixels;
            uint32_t height_pixels;
            uint32_t depth_or_array_size;
            uint32_t sample_count;
            uint32_t swizzle_mode; // XG_SWIZZLE_MODE
            uint32_t pad0;
            uint64_t bank_rotation_address_bit_mask;
            uint64_t bank_rotation_bytes_per_slice;
            uint32_t slice_depth_elements;
            uint32_t is_mip_tail;
            uint32_t mip_tail_offset_elements; // X : 11, Y : 11, Z : 10
            uint32_t pad1;
        };
        static_assert(sizeof(MipLevelLayout) == 112);
        static_assert(offsetof(MipLevelLayout, pitch_pixels) == 24);
        static_assert(offsetof(MipLevelLayout, swizzle_mode) == 72);
        static_assert(offsetof(MipLevelLayout, bank_rotation_address_bit_mask) == 80);
        static_assert(offsetof(MipLevelLayout, slice_depth_elements) == 96);
        static_assert(offsetof(MipLevelLayout, mip_tail_offset_elements) == 104);

        struct PlaneLayout // XG_PLANE_LAYOUT
        {
            uint32_t usage; // XG_PLANE_USAGE
            uint32_t pad0;
            uint64_t size_bytes;
            uint64_t slice_size_bytes;
            uint64_t base_offset_bytes;
            uint64_t base_alignment_bytes;
            uint32_t bytes_per_element;
            uint32_t standard_mip_count;
            uint32_t mip_tail_mip_count;
            uint32_t pad1;
            MipLevelLayout mip_layout[kMaxMips];
        };
        static_assert(sizeof(PlaneLayout) == 1736);
        static_assert(offsetof(PlaneLayout, bytes_per_element) == 40);
        static_assert(offsetof(PlaneLayout, mip_layout) == 56);

        struct ResourceLayout // XG_RESOURCE_LAYOUT
        {
            uint64_t size_bytes;
            uint64_t base_alignment_bytes;
            uint32_t mip_levels;
            uint32_t planes;
            PlaneLayout plane[kMaxPlanes];
            uint32_t dimension; // XG_RESOURCE_DIMENSION
            uint32_t pad0;
        };
        // xg_xs CTextureAddressComputer::GetResourceLayout copies 0x1B40 bytes.
        static_assert(sizeof(ResourceLayout) == 0x1B40);
        static_assert(offsetof(ResourceLayout, plane) == 24);
        static_assert(offsetof(ResourceLayout, dimension) == 6968);

        // XGTextureAddressComputer method slots (xg_xs.h declaration order; matches ??_7CTextureAddressComputer).
        enum : uint32_t
        {
            kComputerAddRef = 0,
            kComputerRelease = 1,
            kComputerGetResourceLayout = 2,
            kComputerGetResourceSizeBytes = 3,
            kComputerGetResourceBaseAlignmentBytes = 4,
            kComputerGetMipLevelOffsetBytes = 5,
            kComputerGetTexelElementOffsetBytes = 6,
            kComputerGetTexelCoordinate = 7,
            kComputerCopyIntoSubresource = 8,
            kComputerCopyFromSubresource = 9,
        };
    } // namespace xg

    // Addressing of a swizzle mode for one element size and resource type. RDNA2 lays a level out in blocks
    // (256 B, 4 KiB or 64 KiB) row-major by block; address bits inside a block are an XOR of coordinate bits.
    // For _X modes the pattern depends on GB_ADDR_CONFIG's pipe and packer counts and on coordinate bits above
    // the block. Contributions are probed from xg_xs and checked on other coordinates.
    struct SwizzlePattern
    {
        static constexpr uint32_t kAxisBits = 16;

        uint32_t block_bits{0}; // log2 of the block size in bytes
        uint32_t x_bits{0};     // log2 of the block extent in elements (BC blocks)
        uint32_t y_bits{0};
        uint32_t z_bits{0};     // thick 3D blocks
        uint32_t s_bits{0};     // samples inside the block
        // The in-block byte offset each coordinate bit toggles (bits at or above the extent too).
        std::array<uint16_t, kAxisBits> x_offset{};
        std::array<uint16_t, kAxisBits> y_offset{};
        std::array<uint16_t, kAxisBits> z_offset{};
        std::array<uint16_t, 4> s_offset{};

        uint32_t inBlock(uint32_t x, uint32_t y, uint32_t z, uint32_t sample) const noexcept;
    };

    // The parts of an XG_RESOURCE_LAYOUT d3d12_xs uses, for the primary plane (DEFAULT, DEPTH or LUMA; metadata
    // planes such as HTILE, CMASK and FMASK only count in the totals), plus the totals.
    struct TextureLayout
    {
        struct Mip
        {
            uint64_t offset{0};      // from the resource base, array slice 0
            uint64_t size{0};        // all depth slices of this mip, one array slice
            uint64_t slice_2d_bytes{0};
            uint32_t pitch_bytes{0};
            uint32_t pitch_elements{0};       // row pitch in elements (BC blocks)
            uint32_t padded_height_elements{0};
            uint32_t swizzle_mode{0};         // XG_SWIZZLE_MODE
            bool mip_tail{false};
            // Tiled levels: the block addressing (null when xg_xs could not be probed for it), and where this level's
            // texels start inside the mip tail's block (0 outside the tail).
            const SwizzlePattern* swizzle{nullptr};
            uint32_t tail_x{0};
            uint32_t tail_y{0};
            uint32_t tail_z{0};
        };

        uint64_t size{0};           // whole resource, every plane (metadata included)
        uint64_t base_alignment{0}; // XG BaseAlignmentBytes
        uint64_t array_slice_bytes{0}; // primary plane: one array slice = a whole mip chain
        uint32_t bytes_per_element{0};
        uint32_t mips{0};
        uint32_t planes{0};
        uint32_t primary_plane{0};
        uint64_t plane_offset{0}; // primary plane from the resource base (after HTILE for depth)
        std::array<Mip, xg::kMaxMips> mip_levels{};
        bool volume{false};

        bool linear() const noexcept { return mips && mip_levels[0].swizzle_mode == xg::kSwizzleLinear; }
        // Whether `mip` can be addressed (linear, or tiled with a known pattern).
        bool addressable(uint32_t mip) const noexcept
        {
            return mip < mips && (mip_levels[mip].swizzle_mode == xg::kSwizzleLinear || mip_levels[mip].swizzle);
        }
        // Byte offset of an element from the resource base, as GetTexelElementOffsetBytes + the plane offset
        // computes it (z is the depth for volumes, else the array slice). Requires addressable(mip).
        uint64_t elementOffset(uint32_t mip, uint32_t x, uint32_t y, uint32_t z_or_slice,
                                uint32_t sample = 0) const noexcept;
        // Where a tiled level's first block starts (for mip-tail levels the tail block), array slice 0.
        uint64_t blockBase(uint32_t mip) const noexcept;
    };

    // Layout of a texture desc (alignment ignored). Cached; computed through xg_xs on a miss, which loads
    // xg_xs.dll into the guest if needed. Must run on a guest thread. Null for buffers, when xg_xs is
    // unavailable, or when XG rejects the desc. Pointers stay valid for the process lifetime.
    const TextureLayout* textureLayoutOf(const ResourceDesc& desc);
    // Cached layout only, never calls guest code (any thread).
    const TextureLayout* findTextureLayout(const ResourceDesc& desc) noexcept;

    // Size and alignment of one resource as GetResourceAllocationInfo reports them. Textures use xg_xs when
    // available (guest thread, see textureLayoutOf), else the 64 KiB-tile estimate.
    struct ResourceFootprintInfo
    {
        uint64_t size{0};      // a multiple of alignment
        uint64_t alignment{0};
        const TextureLayout* layout{nullptr};
    };
    ResourceFootprintInfo resourceAllocation(const ResourceDesc& desc);

    // ID3D12Device::GetCopyableFootprints with the Xbox alignments (row pitch and placement 256 bytes).
    void copyableFootprints(const ResourceDesc& desc, uint32_t first, uint32_t count, uint64_t base_offset,
                             PlacedSubresourceFootprint* layouts, uint32_t* num_rows, uint64_t* row_sizes,
                             uint64_t* total_bytes) noexcept;
} // namespace ame::xbox::d3d12
