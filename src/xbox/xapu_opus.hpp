#pragma once

// The XApu Opus decoder (XApuProcessType::DecodeOpus): one libopus decoder per activated stream and an
// asynchronous worker thread so title audio threads never stall on decoding.

#include "xbox/hle_com.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

namespace ame::xbox::xapu
{
    // Per mf_x/xapu.h, DecodeOpus streams are mono or stereo at 48 kHz.
    constexpr uint32_t kOpusSampleRate = 48000;
    constexpr uint32_t kOpusMaxFramesPerPacket = 5760; // 120 ms, the longest packet RFC 6716 allows

    constexpr uint32_t kFacilityXapu = 0xAC8;
    constexpr Hresult makeXapuError(uint32_t code)
    {
        return static_cast<Hresult>(0x80000000u | (kFacilityXapu << 16) | code);
    }

    constexpr Hresult kHrQueueFull = makeXapuError(0x1000);
    constexpr Hresult kHrPendingResults = makeXapuError(0x1001);
    constexpr Hresult kHrInvalidCommand = makeXapuError(0x1002);
    constexpr Hresult kHrInvalidStreamIndex = makeXapuError(0x1003);
    constexpr Hresult kHrAlreadyActive = makeXapuError(0x1005);
    constexpr Hresult kHrBufferTooSmall = makeXapuError(0x1006);
    constexpr Hresult kHrBadOpusPacket = makeXapuError(0x1008);

    enum class ProcessType : uint32_t
    {
        none,
        decode_opus,
        decode_convert_opus,
        convert_pcm,
    };

    enum class CommandType : uint32_t
    {
        none,
        activate,
        deactivate,
        process,
        notify,
        reset,
    };

    constexpr uint32_t kConnectDeinterleavedOutput = 4;
    constexpr uint32_t kConnectEnableResultReadyEvent = 8;

#pragma pack(push, 1)
    // XApuConnectInputParameters
    struct ConnectInput
    {
        ProcessType process_type;
        uint32_t max_stream_count;
        uint32_t max_queued_commands_per_stream;
        uint32_t base_data_length;
        uint32_t max_frame_count_per_output;
        uint32_t options;
    };
    static_assert(sizeof(ConnectInput) == 24);

    // XApuConnectOutputParameters
    struct ConnectOutput
    {
        void* base_data;
        void* result_ready_event;
    };
    static_assert(sizeof(ConnectOutput) == 16);

    // XApuCommandId: every command starts with it and its result echoes it.
    struct CommandId
    {
        CommandType type;
        uint32_t stream_index;
        uint32_t sequence;
        uint32_t options;
        void* context;
    };
    static_assert(sizeof(CommandId) == 24);

    // XApuDecodeConvertActivateCommand
    struct ActivateCommand
    {
        CommandId id;
        uint32_t channel_count;
        uint32_t initialize_data_length;
        void* initialize_data;
        float start_pitch;
        uint32_t processing_buffer_length;
        void* processing_buffer;
    };
    static_assert(sizeof(ActivateCommand) == 56);
    static_assert(offsetof(ActivateCommand, processing_buffer) == 48);

    // XApuDecodeConvertCommand
    struct DecodeConvertCommand
    {
        CommandId id;
        float pitch_ramp_rate;
        float target_pitch;
        uint32_t first_frame_index;
        uint32_t frame_count;
        uint32_t input_data_length;
        void* input_data;
        uint32_t max_output_data_length;
        void* output_data;
    };
    static_assert(sizeof(DecodeConvertCommand) == 64);
    static_assert(offsetof(DecodeConvertCommand, input_data) == 44);
    static_assert(offsetof(DecodeConvertCommand, output_data) == 56);

    // XApuResult
    struct Result
    {
        CommandId id;
        uint32_t state;
        uint64_t state_data;
        uint64_t total_execution_time;
        Hresult error_code;
        uint32_t output_frame_count;
        uint32_t output_data_length;
        void* output_data;
        float current_pitch;
        uint32_t input_data_length;
        void* input_data;
    };
    static_assert(sizeof(Result) == 80);
    static_assert(offsetof(Result, error_code) == 44);
    static_assert(offsetof(Result, input_data) == 72);
#pragma pack(pop)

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

    // Asynchronous XApu client session: enqueued commands are executed in FIFO order on a dedicated host worker
    // thread so callers never stall on Opus decoding.
    class Client
    {
      public:
        explicit Client(const ConnectInput& params);
        ~Client();
        Client(const Client&) = delete;
        Client& operator=(const Client&) = delete;

        void* baseData() noexcept
        {
            return memory_.data();
        }
        const ConnectInput& params() const noexcept
        {
            return params_;
        }
        std::thread::id workerThreadId() const noexcept
        {
            return worker_.get_id();
        }

        Hresult enqueueCommand(const CommandId* command, uint32_t* total);
        Hresult dequeueResult(Result* out);
        uint32_t resultCount(uint32_t* total);
        // Stops and joins the worker thread; returns true if commands were still pending or results undequeued.
        bool shutdown();

      private:
        struct PendingCommand
        {
            CommandId id{};
            uint32_t activate_channels{};
            DecodeConvertCommand process{};
        };

        struct StreamState
        {
            uint32_t queued{0}; // pending + in-flight + undequeued results (guarded by mutex_)
            // Owned exclusively by the worker thread:
            bool active{false};
            std::unique_ptr<OpusStream> opus{};
        };

        void workerMain();
        void executeCommand(const PendingCommand& cmd, std::vector<float>& pcm, Result& r);

        ConnectInput params_{};
        std::vector<uint8_t> memory_{};
        std::mutex mutex_{};
        std::condition_variable cv_{};
        std::vector<StreamState> streams_{};
        std::deque<PendingCommand> pending_{};
        std::deque<Result> results_{};
        uint32_t total_commands_{0};
        uint32_t total_results_{0};
        bool in_flight_{false};
        bool stop_{false};
        std::thread worker_{};
    };
} // namespace ame::xbox::xapu
