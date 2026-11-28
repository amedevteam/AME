#pragma once

// The XApu Opus decoder (XApuProcessType::DecodeOpus): one libopus decoder per activated stream.

#include <cstdint>
#include <memory>
#include <span>

namespace ame::xbox::xapu
{
    // Per mf_x/xapu.h, DecodeOpus streams are mono or stereo at 48 kHz.
    constexpr uint32_t kOpusSampleRate = 48000;
    constexpr uint32_t kOpusMaxFramesPerPacket = 5760; // 120 ms, the longest packet RFC 6716 allows

    class OpusStream
    {
      public:
        // Null when libopus is unavailable in this build or the channel count is not 1 or 2.
        static std::unique_ptr<OpusStream> create(uint32_t channels);
        virtual ~OpusStream() = default;

        // Decodes one packet into interleaved float frames; returns the frame count, or -1 for a bad packet.
        virtual int32_t decode(std::span<const uint8_t> packet, std::span<float> interleaved) = 0;
        virtual void reset() = 0;
        virtual uint32_t channels() const = 0;
    };

    bool opusAvailable();
} // namespace ame::xbox::xapu
