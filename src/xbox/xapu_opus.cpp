#include "xbox/xapu_opus.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>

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
            LibopusStream(OpusDecoder* dec, uint32_t channels) : dec_(dec), channels_(channels)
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

    namespace
    {
        // XApuProcessType::DecodeOpus: one packet to float frames, after dropping firstFrameIndex frames and keeping
        // at most frameCount (0xFFFFFFFF: all).
        void decodeOpus(OpusStream& opus, const DecodeConvertCommand& cmd, bool deinterleave, std::vector<float>& pcm,
                        Result& r)
        {
            const uint32_t channels = opus.channels();
            pcm.resize(size_t{kOpusMaxFramesPerPacket} * channels);
            const int32_t n =
                (cmd.input_data && cmd.input_data_length > 0)
                    ? opus.decode({static_cast<const uint8_t*>(cmd.input_data), cmd.input_data_length}, pcm)
                    : -1;
            if (n < 0)
            {
                r.error_code = kHrBadOpusPacket;
                return;
            }
            const uint32_t first = std::min<uint32_t>(cmd.first_frame_index, static_cast<uint32_t>(n));
            const uint32_t count = std::min<uint32_t>(cmd.frame_count, static_cast<uint32_t>(n) - first);
            const uint32_t bytes = count * channels * uint32_t{sizeof(float)};
            if (bytes > cmd.max_output_data_length || (bytes && !cmd.output_data))
            {
                r.error_code = kHrBufferTooSmall;
                return;
            }
            auto* out = static_cast<float*>(cmd.output_data);
            const float* __restrict src = pcm.data() + size_t{first} * channels;
            if (channels == 2 && deinterleave)
            {
                float* __restrict left = out;
                float* __restrict right = out + count;
                for (uint32_t i = 0; i < count; ++i)
                {
                    left[i] = src[2 * i];
                    right[i] = src[2 * i + 1];
                }
            }
            else if (bytes)
            {
                std::memcpy(out, src, bytes);
            }
            r.output_frame_count = count;
            r.output_data_length = bytes;
        }
    } // namespace

    Client::Client(const ConnectInput& params)
        : params_(params), memory_(params.base_data_length, 0), streams_(params.max_stream_count)
    {
        worker_ = std::thread(&Client::workerMain, this);
    }

    Client::~Client()
    {
        (void)shutdown();
    }

    Hresult Client::enqueueCommand(const CommandId* command, uint32_t* total)
    {
        if (!command)
        {
            return kHrInvalidArg;
        }
        CommandId id{};
        std::memcpy(&id, command, sizeof(id));
        if (id.type == CommandType::none ||
            static_cast<uint32_t>(id.type) > static_cast<uint32_t>(CommandType::reset))
        {
            return kHrInvalidCommand;
        }
        PendingCommand pc{};
        pc.id = id;
        if (id.type == CommandType::activate)
        {
            ActivateCommand cmd{};
            std::memcpy(&cmd, command, sizeof(cmd));
            pc.activate_channels = cmd.channel_count;
        }
        else if (id.type == CommandType::process)
        {
            std::memcpy(&pc.process, command, sizeof(pc.process));
        }
        {
            std::lock_guard lock(mutex_);
            if (id.stream_index >= streams_.size())
            {
                return kHrInvalidStreamIndex;
            }
            StreamState& s = streams_[id.stream_index];
            if (s.queued >= params_.max_queued_commands_per_stream)
            {
                return kHrQueueFull;
            }
            ++s.queued;
            ++total_commands_;
            pending_.push_back(pc);
            if (total)
            {
                *total = total_commands_;
            }
        }
        cv_.notify_one();
        return kHrOk;
    }

    Hresult Client::dequeueResult(Result* out)
    {
        if (!out)
        {
            return kHrInvalidArg;
        }
        std::lock_guard lock(mutex_);
        if (results_.empty())
        {
            return kHrPendingResults;
        }
        const Result r = results_.front();
        results_.pop_front();
        --streams_[r.id.stream_index].queued;
        std::memcpy(out, &r, sizeof(r));
        return kHrOk;
    }

    uint32_t Client::resultCount(uint32_t* total)
    {
        std::lock_guard lock(mutex_);
        if (total)
        {
            *total = total_results_;
        }
        return static_cast<uint32_t>(results_.size());
    }

    bool Client::shutdown()
    {
        bool pending = false;
        {
            std::lock_guard lock(mutex_);
            pending = !pending_.empty() || in_flight_ || !results_.empty();
            stop_ = true;
        }
        cv_.notify_all();
        if (worker_.joinable())
        {
            worker_.join();
        }
        std::lock_guard lock(mutex_);
        pending = pending || !pending_.empty() || !results_.empty();
        return pending;
    }

    void Client::executeCommand(const PendingCommand& cmd, std::vector<float>& pcm, Result& r)
    {
        StreamState& s = streams_[cmd.id.stream_index];
        switch (cmd.id.type)
        {
        case CommandType::activate:
            r.error_code = s.active ? kHrAlreadyActive : kHrOk;
            s.active = true;
            if (params_.process_type == ProcessType::decode_opus && !s.opus)
            {
                s.opus = OpusStream::create(cmd.activate_channels);
            }
            break;
        case CommandType::deactivate:
            s.active = false;
            s.opus.reset();
            break;
        case CommandType::reset:
            if (s.opus)
            {
                s.opus->reset();
            }
            break;
        case CommandType::process:
            r.output_data = cmd.process.output_data;
            r.input_data = cmd.process.input_data;
            r.input_data_length = cmd.process.input_data_length;
            r.current_pitch = cmd.process.target_pitch;
            // Without a decoder (inactive stream or no libopus in this build) the result carries no frames.
            if (s.opus)
            {
                decodeOpus(*s.opus, cmd.process, (params_.options & kConnectDeinterleavedOutput) != 0, pcm, r);
            }
            break;
        default: break;
        }
    }

    void Client::workerMain()
    {
        std::vector<float> pcm;
        for (;;)
        {
            PendingCommand cmd{};
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [&] { return stop_ || !pending_.empty(); });
                if (stop_)
                {
                    break;
                }
                cmd = pending_.front();
                pending_.pop_front();
                in_flight_ = true;
            }
            const auto t0 = std::chrono::steady_clock::now();
            Result r{};
            r.id = cmd.id;
            r.error_code = kHrOk;
            executeCommand(cmd, pcm, r);
            const auto elapsed =
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0);
            r.total_execution_time = static_cast<uint64_t>(std::max<int64_t>(elapsed.count(), 0));
            {
                std::lock_guard lock(mutex_);
                in_flight_ = false;
                results_.push_back(r);
                ++total_results_;
            }
        }
    }
} // namespace ame::xbox::xapu
