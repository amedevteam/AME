#pragma once

#include <cstdint>

namespace ame::xbox::xma2::tables
{
    struct Codebook
    {
        const uint16_t* symbols;
        const uint8_t* lengths;
        uint16_t count;
        uint8_t max_len;
        int16_t offset;
    };

    extern const Codebook kScale;
    extern const Codebook kScaleRl;
    extern const Codebook kCoef0;
    extern const Codebook kCoef1;
    extern const Codebook kVec4;
    extern const Codebook kVec2;
    extern const Codebook kVec1;
} // namespace ame::xbox::xma2::tables
