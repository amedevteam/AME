#include "xbox/shape_xma.hpp"

#include "xbox/xma2.hpp"

#include <algorithm>
#include <cstring>

namespace ame::xbox::shape
{
    namespace
    {
        constexpr std::array<uint32_t, 4> kSampleRates = {24000, 32000, 44100, 48000}; // SHAPE_XMA_SAMPLE_RATE

        uint32_t inputBytes(const XmaContext& c, uint32_t buffer)
        {
            return (buffer ? c.size_read1 : c.size_read0) * kXmaInputBlockBytes;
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
            // A context starts decoding from its current read offset with a fresh decoder (5.2: a stream that
            // starts mid-frame resynchronises on the next frame).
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
        take(kXmaUpdateNumSubframesToSkip, [&] { c.num_subframes_to_skip = f.num_subframes_to_skip; });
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
        c.write_buffer_offset_read = e.write_buffer_offset_read;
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
    }

    // Decodes the packet at the read offset of the current input buffer, moving to the other buffer (and
    // clearing this one's valid bit) at its end. False when there is no valid input.
    bool XmaEngine::pullPacket(XmaContext& c, Voice& v)
    {
        for (int attempt = 0; attempt < 2; ++attempt)
        {
            const uint32_t buffer = c.current_buffer;
            if ((c.valid_buffer & (1u << buffer)) == 0)
            {
                c.error_status = kXmaErrorReadBufferInvalid;
                c.error_set = 1;
                return false;
            }
            const uint32_t size = inputBytes(c, buffer);
            const uint32_t offset = (c.offset_read / 8) & ~(kXmaInputBlockBytes - 1);
            if (offset >= size)
            {
                c.valid_buffer = c.valid_buffer & ~(1u << buffer);
                c.current_buffer = buffer ^ 1u;
                c.offset_read = 0;
                continue;
            }
            const uint8_t* packet = memory_(inputBase(c, buffer) + offset, kXmaInputBlockBytes);
            if (!packet)
            {
                c.error_status = kXmaErrorReadBufferInvalid;
                c.error_set = 1;
                return false;
            }
            const uint32_t channels = v.channels;
            v.decoder->decodePacket(std::span<const uint8_t, kXmaInputBlockBytes>(packet, kXmaInputBlockBytes),
                                     [&](const xma2::Frame& f) {
                                         const size_t at = v.pcm.size();
                                         v.pcm.resize(at + size_t{xma2::kFrameSamples} * channels);
                                         int16_t* dst = v.pcm.data() + at;
                                         for (uint32_t i = 0; i < xma2::kFrameSamples; ++i)
                                         {
                                             for (uint32_t ch = 0; ch < channels; ++ch)
                                             {
                                                 dst[i * channels + ch] = xma2::toPcm16(f.samples[ch][i]);
                                             }
                                         }
                                     });
            const uint32_t next = offset + kXmaInputBlockBytes * (1 + xma2::readPacketHeader(packet).packet_skip);
            if (next >= size)
            {
                c.valid_buffer = c.valid_buffer & ~(1u << buffer);
                c.current_buffer = buffer ^ 1u;
                c.offset_read = 0;
            }
            else
            {
                c.offset_read = next * 8;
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
            while (v.pcm.size() - v.pcm_read < subframe_values)
            {
                if (!pullPacket(c, v))
                {
                    return;
                }
            }
            const int16_t* src = v.pcm.data() + v.pcm_read;
            v.pcm_read += subframe_values;
            if (v.skip_subframes > 0)
            {
                --v.skip_subframes;
                continue;
            }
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
        if (v.pcm_read > (size_t{64} << 10))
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
