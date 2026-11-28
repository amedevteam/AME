#pragma once

#include <cstdint>

namespace ame::xbox::dstorage::bcpack::tables
{
    // MDU rANS models, [eab][q][seg] flattened as (eab * 16 + q) * 10 + seg: eab = alphabet bits - 1 (0..8),
    // q = model (0..15), seg 0 for symbol 0 and k >= 1 for symbols [2^(k-1), 2^k).
    extern const uint16_t kBase[9 * 16 * 10];
    extern const uint16_t kFreq[9 * 16 * 10];
    extern const uint32_t kRf[9 * 16 * 10];
    extern const uint8_t kRs[9 * 16 * 10];
    extern const uint16_t kRn[9 * 16 * 10];

    // BC1: the 256-slot endpoint window read by references before block 0 (R0 G0 B0 R1 G1 B1; slots without a
    // fitted value are zero and flagged), and the index codebook (symbol -> TL TR BL BR pixel codes).
    extern const uint8_t kBc1Window[256 * 6];
    extern const bool kBc1WindowFitted[256];
    extern const uint8_t kBc1Quads[256 * 4];

    // BC3 / BC4 / BC5: alpha index pair ranks, BC3 colour quadrant ranks, and the 255-entry dictionary that
    // stands in for the blocks before the chunk (unknown values are marked in the unknown masks).
    struct BcnDictionaryEntry
    {
        uint8_t ep[8];
        uint8_t ix[32];
        uint8_t unknown_ep;
        uint32_t unknown_ix;
    };
    struct BcnTables
    {
        uint8_t pairs[64 * 2];
        bool pair_known[64];
        uint8_t quads[256 * 4];
        bool quad_known[256];
        BcnDictionaryEntry dictionary[255];
    };
    extern const BcnTables kBc3Tables;
    extern const BcnTables kBc4Tables;
    extern const BcnTables kBc5Tables;

    // BC7: block headers by control code, and the dictionary with the number of known high bits per field.
    struct Bc7Control
    {
        bool valid;
        uint8_t mode;
        uint8_t partition;
        uint8_t rotation;
        uint8_t index_selection;
    };
    struct Bc7DictionaryEntry
    {
        uint8_t subsets;
        bool subsets_known;
        uint8_t ep[24];      // [subset][R0 R1 G0 G1 B0 B1 A0 A1], 8-bit left-aligned
        uint8_t ep_bits[24]; // known high bits of each
        uint8_t ix[32];      // [index set][pixel], 4-bit left-aligned
        uint8_t ix_bits[32];
    };
    extern const Bc7Control kBc7Control[512];
    extern const Bc7DictionaryEntry kBc7Dictionary[255];
} // namespace ame::xbox::dstorage::bcpack::tables
