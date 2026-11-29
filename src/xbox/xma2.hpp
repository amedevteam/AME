#pragma once

#include "xbox/wave_format.hpp"
#include "xbox/xma2_tables.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace ame::xbox::xma2
{
    constexpr uint32_t kPacketBytes = 2048;
    constexpr uint32_t kFrameSamples = 512;
    constexpr uint32_t kSubframeSamples = 128;
    constexpr uint32_t kOverlapSamples = 256;
    constexpr uint32_t kMaxFrameBytes = 32768;
    constexpr uint32_t kMaxSubstreamChannels = 2;

    enum class Status : uint8_t
    {
        ok,
        malformed,
        unsupported,
    };

    // One decoded frame of a substream: 512 planar samples per channel, nominally in [-1, 1).
    struct Frame
    {
        const float* samples[kMaxSubstreamChannels]{};
        uint32_t channels{};
        int32_t trim_start{-1}; // -1 when the frame header carries none
        int32_t trim_end{-1};
        bool more_frames{};
    };

    // The 32-bit packet header (5.1).
    struct PacketHeader
    {
        uint32_t frame_count;
        uint32_t num_bits_prev_frame;
        uint32_t metadata;
        uint32_t packet_skip;
    };
    PacketHeader readPacketHeader(const uint8_t* packet);

    // One substream of 1 or 2 channels (sections 5.2 to 8).
    class SubstreamDecoder
    {
      public:
        using FrameCallback = std::function<void(const Frame&)>;

        SubstreamDecoder(uint32_t sample_rate, uint32_t channels);
        ~SubstreamDecoder();
        SubstreamDecoder(const SubstreamDecoder&) = delete;
        SubstreamDecoder& operator=(const SubstreamDecoder&) = delete;

        // As after a seek (9.5): the next packet resynchronises and its first complete frame is discarded.
        void reset();
        // Decodes one packet; every frame not discarded by skip_frame reaches `on_frame`. After an error the
        // decoder resynchronises on the next packet.
        Status decodePacket(std::span<const uint8_t, kPacketBytes> packet, const FrameCallback& on_frame);
        // Decodes a single frame whose 15-bit length and body start at bit 0 of `frame_bits` (`bit_len` bits).
        // Uses the decoder's overlap-add state without touching the packet carry buffer or skip_frame.
        Status decodeSingleFrame(std::span<const uint8_t> frame_bits, uint32_t bit_len, bool& more_frames,
                                 const FrameCallback& on_frame);
        // The 256-sample overlap tail of channel `c` left by the last frame (the end-of-stream flush, 9.1).
        const float* tail(uint32_t c) const;
        uint32_t channels() const;
        uint32_t sampleRate() const;

      private:
        struct State;
        std::unique_ptr<State> st_;
    };

#pragma pack(push, 1)
    // XMA2WAVEFORMATEX (xma2defs.h)
    struct Xma2WaveFormatEx
    {
        Waveformatex wfx;
        uint16_t num_streams;
        uint32_t channel_mask;
        uint32_t samples_encoded;
        uint32_t bytes_per_block;
        uint32_t play_begin;
        uint32_t play_length;
        uint32_t loop_begin;
        uint32_t loop_length;
        uint8_t loop_count;
        uint8_t encoder_version;
        uint16_t block_count;
    };
#pragma pack(pop)
    static_assert(sizeof(Xma2WaveFormatEx) == 52);
    static_assert(offsetof(Xma2WaveFormatEx, samples_encoded) == 0x18);
    static_assert(offsetof(Xma2WaveFormatEx, block_count) == 0x32);

    struct StreamFormat
    {
        uint32_t sample_rate{};
        uint32_t channels{};
        uint32_t num_streams{}; // clamped per 2.1
        Xma2WaveFormatEx wfx{};
    };

    uint32_t substreamChannels(uint32_t channels, uint32_t substream);

    // A RIFF/WAVE file with an XMA2WAVEFORMATEX `fmt ` chunk (2.1 to 2.3); `data` is the packet data.
    bool parseRiff(std::span<const uint8_t> file, StreamFormat& format, std::span<const uint8_t>& data);

    // Decodes a whole packet stream from its start into interleaved float32, trimmed per 9.2. Returns the first
    // error seen; decoding continues past errors, so the output is usable either way.
    Status decodeStream(const StreamFormat& format, std::span<const uint8_t> data, std::vector<float>& interleaved);

    // 9.6
    int16_t toPcm16(float sample);

    // Exposed for the tests.
    namespace detail
    {
        struct Codeword
        {
            uint32_t code;
            uint8_t len;
            int32_t value; // symbol + offset
        };
        // The listing-order prefix code of 4.3; false when the book violates its invariants (overlap, Kraft sum).
        bool buildCodes(const tables::Codebook& book, std::vector<Codeword>& out);

        // 8.3: spec[0..n) -> out[0..n), n in {128, 256, 512}, with the 1 / ((n / 2) * 32768) normalisation.
        void halfImdct(const float* spec, float* out, uint32_t n);
        // 8.4: the overlap butterfly over buf[0..winlen) with the sine window of length winlen.
        void overlapButterfly(float* buf, uint32_t winlen);
        // 4.4 for the snapped band rate of `sample_rate`.
        struct BandLayout
        {
            uint16_t sfb_offsets[3][30];
            uint8_t num_sfb[3];
            uint8_t sf_offsets[3][3][29];
        };
        void buildBandLayout(uint32_t sample_rate, BandLayout& out);
    } // namespace detail
} // namespace ame::xbox::xma2
