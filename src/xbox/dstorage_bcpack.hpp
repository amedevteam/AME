#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace ame::xbox::dstorage::bcpack
{
    enum class Status : uint8_t
    {
        ok,
        // No block rebuild for this format (BC2, BC6H).
        unsupported,
        // The entropy layer did not converge, or bytes after the stream are not zero padding.
        invalid_stream,
        // Decoded, but some blocks depend on table entries the decoder has not determined (BC1 window slots and
        // index references before the chunk, unknown dictionary fields or BC7 headers): those may be wrong.
        incomplete_tables,
    };

    struct DecodeInfo
    {
        size_t uncertain_blocks{};
        size_t dictionary_refs{};
        size_t consumed{}; // stream bytes the lanes read; the rest must be zero padding
    };

    // Decodes one BCPack stream for DSTORAGE_BCPACK_MODE `mode` (1..7) into `out`, whose size gives the block
    // count (8 bytes per BC1/BC4 block, 16 otherwise). Blocks come out in stream order, which is the order of
    // the texture's memory (BCPack does not reorder).
    Status decode(uint32_t mode, std::span<const uint8_t> packed, std::span<uint8_t> out,
                  DecodeInfo* info = nullptr);
} // namespace ame::xbox::dstorage::bcpack
