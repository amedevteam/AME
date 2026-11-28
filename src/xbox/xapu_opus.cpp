#include "xbox/xapu_opus.hpp"

#if AME_HAVE_OPUS
#include <opus.h>
#endif

namespace ame::xbox::xapu
{
#if AME_HAVE_OPUS
    namespace
    {
        class LibopusStream final : public OpusStream
        {
          public:
            LibopusStream(OpusDecoder* dec, uint32_t channels)
                : dec_(dec), channels_(channels)
            {
            }

            ~LibopusStream() override
            {
                opus_decoder_destroy(dec_);
            }

            int32_t decode(std::span<const uint8_t> packet, std::span<float> interleaved) override
            {
                const int max_frames = static_cast<int>(interleaved.size() / channels_);
                const int n = opus_decode_float(dec_, packet.data(), static_cast<opus_int32>(packet.size()),
                                                interleaved.data(), max_frames, 0);
                return n < 0 ? -1 : n;
            }

            void reset() override
            {
                opus_decoder_ctl(dec_, OPUS_RESET_STATE);
            }

            uint32_t channels() const override
            {
                return channels_;
            }

          private:
            OpusDecoder* dec_;
            uint32_t channels_;
        };
    } // namespace

    std::unique_ptr<OpusStream> OpusStream::create(uint32_t channels)
    {
        if (channels != 1 && channels != 2)
        {
            return nullptr;
        }
        int err = 0;
        OpusDecoder* dec = opus_decoder_create(kOpusSampleRate, static_cast<int>(channels), &err);
        if (!dec || err != OPUS_OK)
        {
            return nullptr;
        }
        return std::make_unique<LibopusStream>(dec, channels);
    }

    bool opusAvailable()
    {
        return true;
    }
#else
    std::unique_ptr<OpusStream> OpusStream::create(uint32_t)
    {
        return nullptr;
    }

    bool opusAvailable()
    {
        return false;
    }
#endif
} // namespace ame::xbox::xapu
