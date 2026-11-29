#include "xbox/shape_xma.hpp"

#include "xbox/xma2.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace ame::xbox::shape
{
    namespace
    {
        constexpr std::array<uint32_t, 4> kSampleRates = {24000, 32000, 44100, 48000}; // SHAPE_XMA_SAMPLE_RATE
        constexpr uint32_t kPacketBits = kXmaInputBlockBytes * 8;
        constexpr uint32_t kHeaderBits = 32;
        constexpr uint32_t kPayloadBits = kPacketBits - kHeaderBits;
        constexpr uint32_t kFrameLenBits = 15;
        constexpr uint32_t kFinalFrameMarker = 0x7FFF;
        constexpr uint32_t kSubframesPerFrame = xma2::kFrameSamples / kXmaSubframeSamples;

        uint32_t inputBlocks(const XmaContext& c, uint32_t buffer)
        {
            return buffer ? c.size_read1 : c.size_read0;
        }

        ApuAddress inputBase(const XmaContext& c, uint32_t buffer)
        {
            return (buffer ? c.ptr_read1 : c.ptr_read0) & ~(kXmaInputBlockBytes - 1);
        }

        // GetShapeXmaOutputBufferNumFramesAvailable: equal offsets with validWrite clear mean a full ring.
        uint32_t outputBlocksUsed(const XmaContext& c)
        {
            const uint32_t r = c.write_buffer_offset_read;
            const uint32_t w = c.offset_write;
            if (r > w)
            {
                return w + (c.size_write - r);
            }
            if (w > r)
            {
                return w - r;
            }
            return c.valid_write ? 0 : c.size_write;
        }

        // Appends `count` MSB-first bits from `src` starting at `src_bit` into `dst` at `dst_bit`.
        void appendBits(uint8_t* dst, uint32_t& dst_bit, const uint8_t* src, uint32_t src_bit, uint32_t count)
        {
            while (count > 0)
            {
                const uint32_t src_avail = 8 - (src_bit & 7);
                const uint32_t dst_avail = 8 - (dst_bit & 7);
                const uint32_t take = std::min({count, src_avail, dst_avail});
                const uint32_t shift_src = src_avail - take;
                const uint32_t bits = (src[src_bit >> 3] >> shift_src) & ((1u << take) - 1u);
                const uint32_t shift_dst = dst_avail - take;
                if ((dst_bit & 7) == 0)
                {
                    dst[dst_bit >> 3] = 0;
                }
                dst[dst_bit >> 3] |= static_cast<uint8_t>(bits << shift_dst);
                src_bit += take;
                dst_bit += take;
                count -= take;
            }
        }

        bool bitsAreUniformPadding(const uint8_t* buf, uint32_t count)
        {
            if (count == 0)
            {
                return true;
            }
            const uint32_t first = (buf[0] >> 7) & 1u;
            for (uint32_t i = 1; i < count; ++i)
            {
                const uint32_t b = (buf[i >> 3] >> (7 - (i & 7))) & 1u;
                if (b != first)
                {
                    return false;
                }
            }
            return true;
        }
    } // namespace

    struct XmaEngine::Voice
    {
        bool enabled{false};
        std::unique_ptr<xma2::SubstreamDecoder> decoder;
        uint32_t channels{};
        uint32_t sample_rate{};
        std::vector<int16_t> pcm; // interleaved, not yet written out
        size_t pcm_read{0};
        uint32_t skip_subframes{0};
        std::vector<uint8_t> frame_buf = std::vector<uint8_t>(xma2::kMaxFrameBytes + 8, 0);
    };

    XmaEngine::XmaEngine(XmaContext* contexts, uint32_t count, MemoryFn memory)
        : contexts_(contexts), count_(count), memory_(std::move(memory))
    {
        voices_.resize(count);
        for (auto& v : voices_)
        {
            v = std::make_unique<Voice>();
        }
    }

    XmaEngine::~XmaEngine() = default;

    void XmaEngine::setEnabled(uint32_t index, bool enabled)
    {
        if (index >= count_)
        {
            return;
        }
        Voice& v = *voices_[index];
        if (enabled == v.enabled)
        {
            return;
        }
        v.enabled = enabled;
        if (enabled)
        {
            const XmaContext& c = contexts_[index];
            v.channels = c.num_channels + 1u;
            v.sample_rate = kSampleRates[c.sample_rate];
            v.decoder = std::make_unique<xma2::SubstreamDecoder>(v.sample_rate, v.channels);
            v.pcm.clear();
            v.pcm_read = 0;
            v.skip_subframes = c.num_subframes_to_skip;
        }
    }

    void XmaEngine::disableAll()
    {
        for (uint32_t i = 0; i < count_; ++i)
        {
            setEnabled(i, false);
        }
    }

    bool XmaEngine::enabled(uint32_t index) const
    {
        return index < count_ && voices_[index]->enabled;
    }

    void XmaEngine::update(uint32_t index, uint32_t mask, const XmaContext& f)
    {
        if (index >= count_)
        {
            return;
        }
        XmaContext& c = contexts_[index];
        Voice& v = *voices_[index];
        auto take = [&](uint32_t bit, auto apply) {
            if (mask & bit)
            {
                apply();
            }
        };
        take(kXmaUpdateSizeRead0, [&] { c.size_read0 = f.size_read0; });
        take(kXmaUpdateSizeRead1, [&] { c.size_read1 = f.size_read1; });
        take(kXmaUpdateNumLoops, [&] { c.num_loops = f.num_loops; });
        take(kXmaUpdateValidBuffer, [&] { c.valid_buffer = f.valid_buffer; });
        take(kXmaUpdateValidBuffer0, [&] { c.valid_buffer = (c.valid_buffer & 2u) | (f.valid_buffer & 1u); });
        take(kXmaUpdateValidBuffer1, [&] { c.valid_buffer = (c.valid_buffer & 1u) | (f.valid_buffer & 2u); });
        take(kXmaUpdateSizeWrite, [&] { c.size_write = f.size_write; });
        take(kXmaUpdateLoopSubframeEnd, [&] { c.loop_subframe_end = f.loop_subframe_end; });
        take(kXmaUpdateLoopSubframeSkip, [&] { c.loop_subframe_skip = f.loop_subframe_skip; });
        take(kXmaUpdateNumSubframesToDecode, [&] { c.num_subframes_to_decode = f.num_subframes_to_decode; });
        take(kXmaUpdateNumSubframesToSkip, [&] {
            c.num_subframes_to_skip = f.num_subframes_to_skip;
            if (v.enabled)
            {
                v.skip_subframes = c.num_subframes_to_skip;
            }
        });
        take(kXmaUpdateSampleRate, [&] { c.sample_rate = f.sample_rate; });
        take(kXmaUpdateNumChannels, [&] { c.num_channels = f.num_channels; });
        take(kXmaUpdateValidWrite, [&] { c.valid_write = f.valid_write; });
        take(kXmaUpdateOffsetRead, [&] { c.offset_read = f.offset_read; });
        take(kXmaUpdateLoopStartOffset, [&] { c.loop_start_offset = f.loop_start_offset; });
        take(kXmaUpdateLoopEndOffset, [&] { c.loop_end_offset = f.loop_end_offset; });
        take(kXmaUpdatePacketMetadata, [&] { c.packet_metadata = f.packet_metadata; });
        take(kXmaUpdateCurrentBuffer, [&] { c.current_buffer = f.current_buffer; });
        take(kXmaUpdatePtrRead0, [&] { c.ptr_read0 = f.ptr_read0; });
        take(kXmaUpdatePtrRead1, [&] { c.ptr_read1 = f.ptr_read1; });
        take(kXmaUpdatePtrWrite, [&] { c.ptr_write = f.ptr_write; });
        take(kXmaUpdatePtrOverlapAdd, [&] { c.ptr_overlap_add = f.ptr_overlap_add; });
        take(kXmaUpdateWriteBufferOffsetRead, [&] { c.write_buffer_offset_read = f.write_buffer_offset_read; });
        take(kXmaUpdateOffsetWrite, [&] { c.offset_write = f.offset_write; });

        if (v.enabled)
        {
            const uint32_t new_channels = c.num_channels + 1u;
            const uint32_t new_rate = kSampleRates[c.sample_rate];
            if (new_channels != v.channels || new_rate != v.sample_rate)
            {
                v.channels = new_channels;
                v.sample_rate = new_rate;
                v.decoder = std::make_unique<xma2::SubstreamDecoder>(v.sample_rate, v.channels);
                v.pcm.clear();
                v.pcm_read = 0;
            }
            else if (mask & (kXmaUpdateOffsetRead | kXmaUpdateCurrentBuffer))
            {
                v.pcm.clear();
                v.pcm_read = 0;
            }
        }
    }

    void XmaEngine::update(const XmaUpdateEntry& e)
    {
        if (e.context_index >= count_)
        {
            return;
        }
        XmaContext& c = contexts_[e.context_index];
        c.ptr_read0 = e.ptr_read0;
        c.ptr_read1 = e.ptr_read1;
        c.size_read0 = e.size_read0;
        c.size_read1 = e.size_read1;
        if (e.write_buffer_offset_read != c.write_buffer_offset_read)
        {
            c.write_buffer_offset_read = e.write_buffer_offset_read;
            c.valid_write = 1;
        }
        c.valid_buffer = c.valid_buffer | (e.valid_buffer & 3u);
    }

    void XmaEngine::updateReadBuffer(uint32_t index, uint32_t buffer, uint32_t size_blocks, bool change_size,
                                     bool change_address, ApuAddress address)
    {
        if (index >= count_)
        {
            return;
        }
        XmaContext& c = contexts_[index];
        if (change_size && buffer)
        {
            c.size_read1 = size_blocks;
        }
        else if (change_size)
        {
            c.size_read0 = size_blocks;
        }
        if (change_address)
        {
            (buffer ? c.ptr_read1 : c.ptr_read0) = address;
        }
    }

    void XmaEngine::incrementOutputRead(uint32_t index, uint32_t blocks)
    {
        if (index >= count_ || contexts_[index].size_write == 0)
        {
            return;
        }
        XmaContext& c = contexts_[index];
        c.write_buffer_offset_read = (c.write_buffer_offset_read + blocks) % c.size_write;
        if (blocks > 0)
        {
            c.valid_write = 1;
        }
    }

    // Decodes the single XMA frame at `c.offset_read` in `c.current_buffer`, crossing packet and input-buffer
    // boundaries when a frame spans packets, and applying hardware loop points (numLoops, loopStartOffset,
    // loopEndOffset, loopSubframeEnd, loopSubframeSkip). Returns false when no valid input is available.
    bool XmaEngine::pullFrame(XmaContext& c, Voice& v)
    {
        auto map_packet = [&](uint32_t buf, uint32_t pkt_idx) -> const uint8_t* {
            return memory_(inputBase(c, buf) + pkt_idx * kXmaInputBlockBytes, kXmaInputBlockBytes);
        };
        auto finish_buffer = [&](uint32_t buf) {
            c.valid_buffer = c.valid_buffer & ~(1u << buf);
            c.current_buffer = buf ^ 1u;
            c.offset_read = 0;
        };

        for (uint32_t step = 0; step < 32; ++step)
        {
            const uint32_t start_buf = c.current_buffer;
            if ((c.valid_buffer & (1u << start_buf)) == 0)
            {
                c.error_status = kXmaErrorReadBufferInvalid;
                c.error_set = 1;
                return false;
            }
            const uint32_t start_blocks = inputBlocks(c, start_buf);
            const uint32_t start_pkt = c.offset_read / kPacketBits;
            uint32_t start_bit = c.offset_read % kPacketBits;
            if (start_pkt >= start_blocks)
            {
                finish_buffer(start_buf);
                continue;
            }
            const uint8_t* start_ptr = map_packet(start_buf, start_pkt);
            if (!start_ptr)
            {
                c.error_status = kXmaErrorReadBufferInvalid;
                c.error_set = 1;
                return false;
            }
            const xma2::PacketHeader start_hdr = xma2::readPacketHeader(start_ptr);

            // Offset inside the 32-bit packet header (e.g. 0 at the start of a buffer/packet): locate the first
            // complete frame starting in this packet.
            if (start_bit < kHeaderBits)
            {
                if (start_hdr.num_bits_prev_frame >= kPayloadBits)
                {
                    const uint32_t next_pkt = start_pkt + 1 + start_hdr.packet_skip;
                    if (next_pkt >= start_blocks)
                    {
                        finish_buffer(start_buf);
                    }
                    else
                    {
                        c.offset_read = next_pkt * kPacketBits;
                    }
                    continue;
                }
                start_bit = kHeaderBits + start_hdr.num_bits_prev_frame;
                c.offset_read = start_pkt * kPacketBits + start_bit;
            }

            const uint32_t frame_bit_offset = start_pkt * kPacketBits + start_bit;
            uint32_t cur_buf = start_buf;
            uint32_t cur_pkt = start_pkt;
            uint32_t cur_bit = start_bit;
            const uint8_t* cur_ptr = start_ptr;
            xma2::PacketHeader cur_hdr = start_hdr;
            uint32_t crossed_buffers = 0;

            enum class StepResult
            {
                ok,
                padding_reset, // next packet has num_bits_prev_frame == 0; trailing bits were padding
                error,
            };

            uint32_t step_error = 0;
            auto advance_packet = [&]() -> StepResult {
                const uint32_t next_pkt = cur_pkt + 1 + cur_hdr.packet_skip;
                const uint32_t cur_blocks = inputBlocks(c, cur_buf);
                uint32_t next_buf = cur_buf;
                uint32_t next_idx = next_pkt;
                if (next_pkt >= cur_blocks)
                {
                    if (crossed_buffers >= 1)
                    {
                        step_error = kXmaErrorFrameCrossesBothReadBuffers;
                        return StepResult::error;
                    }
                    const uint32_t other = cur_buf ^ 1u;
                    if ((c.valid_buffer & (1u << other)) == 0)
                    {
                        step_error = kXmaErrorFrameCrossesInvalidReadBuffer;
                        return StepResult::error;
                    }
                    const uint32_t other_blocks = inputBlocks(c, other);
                    const uint32_t overflow = next_pkt - cur_blocks;
                    if (overflow >= other_blocks)
                    {
                        step_error = kXmaErrorFrameCrossesBothReadBuffers;
                        return StepResult::error;
                    }
                    ++crossed_buffers;
                    next_buf = other;
                    next_idx = overflow;
                }
                const uint8_t* next_ptr = map_packet(next_buf, next_idx);
                if (!next_ptr)
                {
                    step_error = kXmaErrorReadBufferInvalid;
                    return StepResult::error;
                }
                const xma2::PacketHeader next_hdr = xma2::readPacketHeader(next_ptr);
                if (next_hdr.num_bits_prev_frame == 0)
                {
                    if (next_buf != start_buf)
                    {
                        c.valid_buffer = c.valid_buffer & ~(1u << start_buf);
                        c.current_buffer = next_buf;
                    }
                    c.offset_read = next_idx * kPacketBits + kHeaderBits;
                    return StepResult::padding_reset;
                }
                cur_buf = next_buf;
                cur_pkt = next_idx;
                cur_bit = kHeaderBits;
                cur_ptr = next_ptr;
                cur_hdr = next_hdr;
                return StepResult::ok;
            };

            // Read the 15-bit frame length, crossing into the next packet if fewer than 15 bits remain.
            uint32_t out_bit = 0;
            bool restart = false;
            while (out_bit < kFrameLenBits)
            {
                if (cur_bit >= kPacketBits)
                {
                    const StepResult sr = advance_packet();
                    if (sr == StepResult::padding_reset)
                    {
                        restart = true;
                        break;
                    }
                    if (sr == StepResult::error)
                    {
                        if (step_error == kXmaErrorFrameCrossesInvalidReadBuffer &&
                            bitsAreUniformPadding(v.frame_buf.data(), out_bit))
                        {
                            finish_buffer(start_buf);
                            restart = true;
                            break;
                        }
                        c.error_status = step_error;
                        c.error_set = 1;
                        return false;
                    }
                }
                const uint32_t take = std::min(kFrameLenBits - out_bit, kPacketBits - cur_bit);
                appendBits(v.frame_buf.data(), out_bit, cur_ptr, cur_bit, take);
                cur_bit += take;
            }
            if (restart)
            {
                continue;
            }

            const uint32_t frame_len = ((uint32_t{v.frame_buf[0]} << 8) | v.frame_buf[1]) >> 1;
            if (frame_len == 0 || frame_len == kFinalFrameMarker)
            {
                const uint32_t next_pkt = start_pkt + 1 + start_hdr.packet_skip;
                if (next_pkt >= start_blocks)
                {
                    finish_buffer(start_buf);
                }
                else
                {
                    c.offset_read = next_pkt * kPacketBits;
                }
                continue;
            }
            if (frame_len <= kFrameLenBits)
            {
                c.parser_error_status = kXmaParserErrorBitstreamCorruption;
                c.parser_error_set = 1;
                const uint32_t next_pkt = start_pkt + 1 + start_hdr.packet_skip;
                if (next_pkt >= start_blocks)
                {
                    finish_buffer(start_buf);
                }
                else
                {
                    c.offset_read = next_pkt * kPacketBits;
                }
                continue;
            }

            // Collect the remainder of this frame across any continuation packets.
            while (out_bit < frame_len)
            {
                if (cur_bit >= kPacketBits)
                {
                    const StepResult sr = advance_packet();
                    if (sr == StepResult::padding_reset)
                    {
                        restart = true;
                        break;
                    }
                    if (sr == StepResult::error)
                    {
                        c.error_status = step_error;
                        c.error_set = 1;
                        return false;
                    }
                }
                const uint32_t take = std::min(frame_len - out_bit, kPacketBits - cur_bit);
                appendBits(v.frame_buf.data(), out_bit, cur_ptr, cur_bit, take);
                cur_bit += take;
            }
            if (restart)
            {
                continue;
            }

            // Zero guard bytes after the frame bits so BitReader's 64-bit peek window stays clean.
            const size_t frame_bytes = (size_t{frame_len} + 7) / 8;
            std::memset(v.frame_buf.data() + frame_bytes, 0, 8);

            const bool loop_triggered = c.num_loops > 0 && frame_bit_offset == c.loop_end_offset;
            const uint32_t emit_subframes = loop_triggered ? (c.loop_subframe_end + 1u) : kSubframesPerFrame;

            bool more_frames = false;
            const uint32_t channels = v.channels;
            const xma2::Status st = v.decoder->decodeSingleFrame(
                std::span<const uint8_t>(v.frame_buf.data(), frame_bytes + 8), frame_len, more_frames,
                [&](const xma2::Frame& f) {
                    for (uint32_t sf = 0; sf < emit_subframes; ++sf)
                    {
                        if (v.skip_subframes > 0)
                        {
                            --v.skip_subframes;
                            continue;
                        }
                        const size_t at = v.pcm.size();
                        v.pcm.resize(at + size_t{kXmaSubframeSamples} * channels);
                        int16_t* dst = v.pcm.data() + at;
                        const uint32_t base = sf * kXmaSubframeSamples;
                        for (uint32_t i = 0; i < kXmaSubframeSamples; ++i)
                        {
                            for (uint32_t ch = 0; ch < channels; ++ch)
                            {
                                dst[i * channels + ch] = xma2::toPcm16(f.samples[ch][base + i]);
                            }
                        }
                    }
                });
            if (st != xma2::Status::ok)
            {
                c.parser_error_status = kXmaParserErrorBitstreamCorruption;
                c.parser_error_set = 1;
            }

            if (loop_triggered)
            {
                if (c.num_loops != kXmaInfiniteLoopCount)
                {
                    c.num_loops = c.num_loops - 1u;
                }
                c.offset_read = c.loop_start_offset;
                v.skip_subframes = c.loop_subframe_skip;
            }
            else
            {
                if (cur_buf != start_buf)
                {
                    c.valid_buffer = c.valid_buffer & ~(1u << start_buf);
                    c.current_buffer = cur_buf;
                }
                const bool crossed_packet = cur_buf != start_buf || cur_pkt != start_pkt;
                if ((!crossed_packet && !more_frames) || cur_bit >= kPacketBits)
                {
                    const uint32_t cur_blocks = inputBlocks(c, cur_buf);
                    const uint32_t next_pkt = cur_pkt + 1 + cur_hdr.packet_skip;
                    if (next_pkt >= cur_blocks)
                    {
                        finish_buffer(cur_buf);
                    }
                    else
                    {
                        c.offset_read = next_pkt * kPacketBits;
                    }
                }
                else
                {
                    c.offset_read = cur_pkt * kPacketBits + cur_bit;
                }
            }
            return true;
        }
        return false;
    }

    void XmaEngine::process(uint32_t index)
    {
        Voice& v = *voices_[index];
        XmaContext& c = contexts_[index];
        const uint32_t blocks = v.channels; // one subframe of 128 16-bit samples per channel
        const uint32_t subframe_values = kXmaSubframeSamples * v.channels;
        const uint32_t passes = std::max<uint32_t>(c.num_subframes_to_decode, 1);
        uint8_t* out = c.size_write ? memory_(c.ptr_write & ~63u, c.size_write * kXmaOutputBlockBytes) : nullptr;
        for (uint32_t n = 0; n < passes && out;)
        {
            if (outputBlocksUsed(c) + blocks > c.size_write)
            {
                break;
            }
            uint32_t pulls = 0;
            while (v.pcm.size() - v.pcm_read < subframe_values)
            {
                if (++pulls > 16 || !pullFrame(c, v))
                {
                    return;
                }
            }
            const int16_t* src = v.pcm.data() + v.pcm_read;
            v.pcm_read += subframe_values;
            for (uint32_t b = 0; b < blocks; ++b)
            {
                std::memcpy(out + ((c.offset_write + b) % c.size_write) * kXmaOutputBlockBytes,
                            src + b * (kXmaOutputBlockBytes / 2), kXmaOutputBlockBytes);
            }
            c.offset_write = (c.offset_write + blocks) % c.size_write;
            if (c.offset_write == c.write_buffer_offset_read)
            {
                c.valid_write = 0;
            }
            ++n;
        }
        if (v.pcm_read == v.pcm.size())
        {
            v.pcm.clear();
            v.pcm_read = 0;
        }
        else if (v.pcm_read > (size_t{64} << 10))
        {
            v.pcm.erase(v.pcm.begin(), v.pcm.begin() + static_cast<ptrdiff_t>(v.pcm_read));
            v.pcm_read = 0;
        }
    }

    void XmaEngine::processFrame()
    {
        for (uint32_t i = 0; i < count_; ++i)
        {
            if (voices_[i]->enabled)
            {
                process(i);
            }
        }
    }
} // namespace ame::xbox::shape
