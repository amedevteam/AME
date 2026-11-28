#pragma once

// DirectStorage data stages (zlib, BCPack, swizzle), exposed for tests.

#include "xbox/hle_com.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace ame::xbox::dstorage
{
    // DSTORAGE_SWIZZLE_MODE_* (1..4). Interleave group size in bytes, 0 for NONE and invalid modes.
    size_t swizzleGroupBytes(uint32_t mode) noexcept;

    // The swizzle stage: `in` holds the mode's streams one after another (for 4K_4K_8K: quarter e0, quarter
    // e1, half indices). `out` receives groups of one chunk of each stream in turn (4 KiB e0, 4 KiB e1, 8 KiB
    // indices, ...). Sizes must be equal and a multiple of the group size.
    bool swizzle(uint32_t mode, std::span<const uint8_t> in, std::span<uint8_t> out) noexcept;

    // The BCPack stage for DSTORAGE_BCPACK_MODE `bc_index` (1..7). The native decoder serves BC1, BC3, BC4,
    // BC5 and BC7 streams it can rebuild with certainty. Other streams (BC2, BC6H, undetermined table entries,
    // rejects) go to BCPackDecompress in the GDK's BCPack.dll, loaded into the guest on first use.
    // AME_BCPACK_DECODER=native or =dll selects one decoder. Returns S_OK, a failure code, or E_NOTIMPL.
    Hresult bcpackDecompress(uint32_t bc_index, std::span<const uint8_t> packed, std::span<uint8_t> out);

    // BCPackDecompress from BCPack.dll alone (E_NOTIMPL when it cannot be loaded), for comparisons.
    Hresult bcpackDecompressDll(uint32_t bc_index, std::span<const uint8_t> packed, std::span<uint8_t> out);
} // namespace ame::xbox::dstorage
