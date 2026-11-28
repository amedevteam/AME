#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace ame::xbox
{
#pragma pack(push, 1)
    // WAVEFORMATEX (mmreg.h, pack(1))
    struct Waveformatex
    {
        uint16_t format_tag{};
        uint16_t channels{};
        uint32_t samples_per_sec{};
        uint32_t avg_bytes_per_sec{};
        uint16_t block_align{};
        uint16_t bits_per_sample{};
        uint16_t cb_size{};
    };
#pragma pack(pop)
    static_assert(sizeof(Waveformatex) == 18);

    constexpr uint16_t kWaveFormatPcm = 0x0001;
    constexpr uint16_t kWaveFormatIeeeFloat = 0x0003;
    constexpr uint16_t kWaveFormatXma2 = 0x0166;
    constexpr uint16_t kWaveFormatExtensible = 0xfffe;

    // A RIFF/WAVE header for `data_bytes` of interleaved PCM (16-bit integer or 32-bit float).
    inline std::vector<uint8_t> wavHeader(uint16_t format_tag, uint16_t channels, uint32_t sample_rate,
                                           uint16_t bits_per_sample, uint32_t data_bytes)
    {
        Waveformatex fmt{};
        fmt.format_tag = format_tag;
        fmt.channels = channels;
        fmt.samples_per_sec = sample_rate;
        fmt.block_align = static_cast<uint16_t>(channels * bits_per_sample / 8);
        fmt.avg_bytes_per_sec = sample_rate * fmt.block_align;
        fmt.bits_per_sample = bits_per_sample;
        std::vector<uint8_t> out;
        auto put = [&](const void* p, size_t n) {
            const auto* b = static_cast<const uint8_t*>(p);
            out.insert(out.end(), b, b + n);
        };
        auto put32 = [&](uint32_t v) { put(&v, 4); };
        const uint32_t fmt_bytes = sizeof(fmt);
        put("RIFF", 4);
        put32(4 + 8 + fmt_bytes + 8 + data_bytes);
        put("WAVEfmt ", 8);
        put32(fmt_bytes);
        put(&fmt, fmt_bytes);
        put("data", 4);
        put32(data_bytes);
        return out;
    }
} // namespace ame::xbox
