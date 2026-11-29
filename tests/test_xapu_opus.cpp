// XApu DecodeOpus decoder: a sine encoded with libopus round-trips through OpusStream, and title AWC Opus
// streams from AME_OPUS_SAMPLES (a directory of .opusawc files: 2 KB blocks of u16 length-prefixed packets)
// decode without bad packets (AME_OPUS_WAV_OUT writes their decodes as WAVs). Skips without libopus.

#include "xbox/wave_format.hpp"
#include "xbox/xapu_opus.hpp"

#include "common/file_util.hpp"

#include <opus.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <string>
#include <thread>
#include <vector>

namespace
{
    namespace xapu = ame::xbox::xapu;

    int g_failures = 0;

#define CHECK(cond)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);                                     \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

    void testSineRoundTrip()
    {
        for (const int channels : {1, 2})
        {
            int err = 0;
            OpusEncoder* enc = opus_encoder_create(48000, channels, OPUS_APPLICATION_AUDIO, &err);
            CHECK(enc && err == OPUS_OK);
            if (!enc)
            {
                continue;
            }
            auto dec = xapu::OpusStream::create(static_cast<uint32_t>(channels));
            CHECK(dec != nullptr);
            std::vector<float> in(960 * channels);
            std::vector<float> out(xapu::kOpusMaxFramesPerPacket * channels);
            std::vector<float> decoded;
            uint8_t packet[1500];
            for (int p = 0; p < 50; ++p)
            {
                for (int i = 0; i < 960; ++i)
                {
                    const float v = 0.5f * static_cast<float>(std::sin(2 * std::numbers::pi * 440.0 * (p * 960 + i) / 48000.0));
                    for (int c = 0; c < channels; ++c)
                    {
                        in[i * channels + c] = v;
                    }
                }
                const int n = opus_encode_float(enc, in.data(), 960, packet, sizeof(packet));
                CHECK(n > 0);
                const int32_t frames = dec ? dec->decode({packet, static_cast<size_t>(std::max(n, 0))}, out) : -1;
                CHECK(frames == 960);
                if (frames > 0)
                {
                    decoded.insert(decoded.end(), out.begin(), out.begin() + frames * channels);
                }
            }
            opus_encoder_destroy(enc);
            // After the codec delay the output is the sine: RMS near 0.5 / sqrt(2), and its 440 Hz projection
            // carries nearly all of it.
            double energy = 0;
            double re = 0;
            double im = 0;
            const size_t first = 4800;
            size_t count = 0;
            for (size_t i = first; i < decoded.size() / channels; ++i)
            {
                const double v = decoded[i * channels];
                energy += v * v;
                re += v * std::cos(2 * std::numbers::pi * 440.0 * i / 48000.0);
                im += v * std::sin(2 * std::numbers::pi * 440.0 * i / 48000.0);
                ++count;
            }
            const double rms = std::sqrt(energy / std::max<size_t>(count, 1));
            const double tone = 2 * std::hypot(re, im) / std::max<size_t>(count, 1);
            std::printf("  sine %d ch: rms %.3f, 440 Hz amplitude %.3f\n", channels, rms, tone);
            CHECK(std::abs(rms - 0.3536) < 0.05);
            CHECK(std::abs(tone - 0.5) < 0.07);
        }
    }

    bool waitForResults(xapu::Client& client, uint32_t expected_count, uint32_t* total_out = nullptr)
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline)
        {
            if (client.resultCount(total_out) >= expected_count)
            {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        return client.resultCount(total_out) >= expected_count;
    }

    // Async worker thread tests: off-thread execution, per-stream FIFO ordering, preroll/frameCount trim,
    // deinterleaved stereo output, queue-full backpressure, error codes, and pending-results shutdown.
    void testAsyncClient()
    {
        // Encode 4 stereo packets of a distinct 2-channel signal (L = 440 Hz, R = 880 Hz).
        int err = 0;
        OpusEncoder* enc = opus_encoder_create(48000, 2, OPUS_APPLICATION_AUDIO, &err);
        CHECK(enc && err == OPUS_OK);
        if (!enc)
        {
            return;
        }
        std::vector<std::vector<uint8_t>> packets(4);
        std::vector<std::vector<float>> ref_pcm(4);
        auto ref_dec = xapu::OpusStream::create(2);
        CHECK(ref_dec != nullptr);
        std::vector<float> in(960 * 2);
        for (int p = 0; p < 4; ++p)
        {
            for (int i = 0; i < 960; ++i)
            {
                const double t = static_cast<double>(p * 960 + i) / 48000.0;
                in[2 * i] = 0.5f * static_cast<float>(std::sin(2 * std::numbers::pi * 440.0 * t));
                in[2 * i + 1] = 0.3f * static_cast<float>(std::sin(2 * std::numbers::pi * 880.0 * t));
            }
            packets[p].resize(1500);
            const int n = opus_encode_float(enc, in.data(), 960, packets[p].data(), static_cast<opus_int32>(packets[p].size()));
            CHECK(n > 0);
            packets[p].resize(static_cast<size_t>(std::max(n, 0)));
            ref_pcm[p].resize(xapu::kOpusMaxFramesPerPacket * 2);
            const int32_t frames = ref_dec->decode(packets[p], ref_pcm[p]);
            CHECK(frames == 960);
            ref_pcm[p].resize(static_cast<size_t>(std::max(frames, 0)) * 2);
        }
        opus_encoder_destroy(enc);

        // 1. Deinterleaved stereo + preroll skip (312 frames, matching GTA 6) + frameCount truncation + off-thread check.
        {
            xapu::ConnectInput params{};
            params.process_type = xapu::ProcessType::decode_opus;
            params.max_stream_count = 4;
            params.max_queued_commands_per_stream = 2;
            params.base_data_length = 65536;
            params.options = xapu::kConnectDeinterleavedOutput;

            xapu::Client client(params);
            CHECK(client.workerThreadId() != std::this_thread::get_id());

            // Validation errors happen immediately on enqueue.
            xapu::CommandId bad_cmd{};
            bad_cmd.type = xapu::CommandType::none;
            CHECK(client.enqueueCommand(&bad_cmd, nullptr) == xapu::kHrInvalidCommand);
            bad_cmd.type = xapu::CommandType::activate;
            bad_cmd.stream_index = 4;
            CHECK(client.enqueueCommand(&bad_cmd, nullptr) == xapu::kHrInvalidStreamIndex);

            // Activate stream 0 (2ch) and stream 1 (2ch).
            xapu::ActivateCommand act{};
            act.id.type = xapu::CommandType::activate;
            act.id.stream_index = 0;
            act.id.sequence = 10;
            act.id.context = reinterpret_cast<void*>(0x1234);
            act.channel_count = 2;
            uint32_t total = 0;
            CHECK(client.enqueueCommand(&act.id, &total) == ame::xbox::kHrOk && total == 1);

            // Duplicate activate hits already-active on worker; third command hits queue-full (max_queued == 2).
            act.id.sequence = 11;
            CHECK(client.enqueueCommand(&act.id, &total) == ame::xbox::kHrOk && total == 2);
            act.id.sequence = 12;
            CHECK(client.enqueueCommand(&act.id, &total) == xapu::kHrQueueFull);

            uint32_t total_results = 0;
            CHECK(waitForResults(client, 2, &total_results));
            CHECK(total_results == 2);
            xapu::Result r{};
            CHECK(client.dequeueResult(&r) == ame::xbox::kHrOk);
            CHECK(r.error_code == ame::xbox::kHrOk && r.id.sequence == 10 &&
                  r.id.context == reinterpret_cast<void*>(0x1234));
            CHECK(client.dequeueResult(&r) == ame::xbox::kHrOk);
            CHECK(r.error_code == xapu::kHrAlreadyActive && r.id.sequence == 11);
            CHECK(client.dequeueResult(&r) == xapu::kHrPendingResults);

            // Partition baseData into input/output slots and enqueue packets 0 (preroll skip 312) and 1 (truncate 400).
            auto* base = static_cast<uint8_t*>(client.baseData());
            uint8_t* in0 = base;
            uint8_t* in1 = base + 2048;
            float* out0 = reinterpret_cast<float*>(base + 4096);
            float* out1 = reinterpret_cast<float*>(base + 16384);
            std::memcpy(in0, packets[0].data(), packets[0].size());
            std::memcpy(in1, packets[1].data(), packets[1].size());

            xapu::DecodeConvertCommand p0{};
            p0.id.type = xapu::CommandType::process;
            p0.id.stream_index = 0;
            p0.id.sequence = 100;
            p0.first_frame_index = 312;
            p0.frame_count = 0xFFFFFFFFu;
            p0.input_data = in0;
            p0.input_data_length = static_cast<uint32_t>(packets[0].size());
            p0.output_data = out0;
            p0.max_output_data_length = 960 * 2 * sizeof(float);

            xapu::DecodeConvertCommand p1{};
            p1.id.type = xapu::CommandType::process;
            p1.id.stream_index = 0;
            p1.id.sequence = 101;
            p1.first_frame_index = 100;
            p1.frame_count = 400;
            p1.input_data = in1;
            p1.input_data_length = static_cast<uint32_t>(packets[1].size());
            p1.output_data = out1;
            p1.max_output_data_length = 960 * 2 * sizeof(float);

            CHECK(client.enqueueCommand(&p0.id, &total) == ame::xbox::kHrOk && total == 3);
            CHECK(client.enqueueCommand(&p1.id, &total) == ame::xbox::kHrOk && total == 4);
            CHECK(waitForResults(client, 2, &total_results));
            CHECK(total_results == 4);

            CHECK(client.dequeueResult(&r) == ame::xbox::kHrOk);
            CHECK(r.error_code == ame::xbox::kHrOk && r.id.sequence == 100);
            CHECK(r.output_frame_count == 960 - 312);
            CHECK(r.output_data_length == (960 - 312) * 2 * sizeof(float));
            CHECK(r.output_data == out0 && r.input_data == in0);
            for (uint32_t i = 0; i < 960 - 312; ++i)
            {
                CHECK(out0[i] == ref_pcm[0][(312 + i) * 2]);
                CHECK(out0[(960 - 312) + i] == ref_pcm[0][(312 + i) * 2 + 1]);
            }

            CHECK(client.dequeueResult(&r) == ame::xbox::kHrOk);
            CHECK(r.error_code == ame::xbox::kHrOk && r.id.sequence == 101);
            CHECK(r.output_frame_count == 400);
            CHECK(r.output_data_length == 400 * 2 * sizeof(float));
            for (uint32_t i = 0; i < 400; ++i)
            {
                CHECK(out1[i] == ref_pcm[1][(100 + i) * 2]);
                CHECK(out1[400 + i] == ref_pcm[1][(100 + i) * 2 + 1]);
            }

            // Bad packet & buffer-too-small error handling on worker thread.
            xapu::DecodeConvertCommand bad_pkt = p0;
            bad_pkt.id.sequence = 102;
            bad_pkt.input_data_length = 0;
            xapu::DecodeConvertCommand small_buf = p0;
            small_buf.id.sequence = 103;
            small_buf.first_frame_index = 0;
            small_buf.max_output_data_length = 16;
            CHECK(client.enqueueCommand(&bad_pkt.id, nullptr) == ame::xbox::kHrOk);
            CHECK(client.enqueueCommand(&small_buf.id, nullptr) == ame::xbox::kHrOk);
            CHECK(waitForResults(client, 2));
            CHECK(client.dequeueResult(&r) == ame::xbox::kHrOk && r.id.sequence == 102 &&
                  r.error_code == xapu::kHrBadOpusPacket);
            CHECK(client.dequeueResult(&r) == ame::xbox::kHrOk && r.id.sequence == 103 &&
                  r.error_code == xapu::kHrBufferTooSmall);

            // Reset & Deactivate complete cleanly and shutdown() reports no pending results.
            xapu::CommandId reset_cmd{xapu::CommandType::reset, 0, 104, 0, nullptr};
            xapu::CommandId deact_cmd{xapu::CommandType::deactivate, 0, 105, 0, nullptr};
            CHECK(client.enqueueCommand(&reset_cmd, nullptr) == ame::xbox::kHrOk);
            CHECK(client.enqueueCommand(&deact_cmd, nullptr) == ame::xbox::kHrOk);
            CHECK(waitForResults(client, 2));
            CHECK(client.dequeueResult(&r) == ame::xbox::kHrOk && r.id.sequence == 104 && r.error_code == ame::xbox::kHrOk);
            CHECK(client.dequeueResult(&r) == ame::xbox::kHrOk && r.id.sequence == 105 && r.error_code == ame::xbox::kHrOk);
            CHECK(!client.shutdown());
        }

        // 2. Shutdown with pending/undequeued commands returns true cleanly without racing freed memory.
        {
            xapu::ConnectInput params{};
            params.process_type = xapu::ProcessType::decode_opus;
            params.max_stream_count = 2;
            params.max_queued_commands_per_stream = 4;
            params.base_data_length = 16384;

            xapu::Client client(params);
            xapu::ActivateCommand act{};
            act.id.type = xapu::CommandType::activate;
            act.id.stream_index = 0;
            act.channel_count = 2;
            CHECK(client.enqueueCommand(&act.id, nullptr) == ame::xbox::kHrOk);
            auto* base = static_cast<uint8_t*>(client.baseData());
            std::memcpy(base, packets[0].data(), packets[0].size());
            xapu::DecodeConvertCommand proc{};
            proc.id.type = xapu::CommandType::process;
            proc.id.stream_index = 0;
            proc.frame_count = 0xFFFFFFFFu;
            proc.input_data = base;
            proc.input_data_length = static_cast<uint32_t>(packets[0].size());
            proc.output_data = base + 2048;
            proc.max_output_data_length = 960 * 2 * sizeof(float);
            CHECK(client.enqueueCommand(&proc.id, nullptr) == ame::xbox::kHrOk);
            CHECK(client.shutdown());
        }
    }

    void testTitleStreams()
    {
        const char* dir = std::getenv("AME_OPUS_SAMPLES");
        if (!dir || !std::filesystem::is_directory(dir))
        {
            std::printf("[SKIP] AME_OPUS_SAMPLES not set or missing\n");
            return;
        }
        const char* wav_out = std::getenv("AME_OPUS_WAV_OUT");
        for (const auto& e : std::filesystem::directory_iterator(dir))
        {
            if (e.path().extension() != ".opusawc")
            {
                continue;
            }
            const auto data = ame::readFile(e.path());
            CHECK(data.has_value());
            if (!data)
            {
                continue;
            }
            const uint32_t channels = e.path().filename().string().find("_2ch_") != std::string::npos ? 2 : 1;
            auto dec = xapu::OpusStream::create(channels);
            std::vector<float> out(xapu::kOpusMaxFramesPerPacket * channels);
            std::vector<float> pcm;
            size_t packets = 0;
            size_t bad = 0;
            for (size_t block = 0; block < data->size(); block += 2048)
            {
                for (size_t p = block; p + 2 <= std::min(block + 2048, data->size());)
                {
                    uint16_t len;
                    std::memcpy(&len, data->data() + p, 2);
                    if (len == 0 || p + 2 + len > data->size())
                    {
                        break;
                    }
                    const int32_t n = dec->decode({data->data() + p + 2, len}, out);
                    ++packets;
                    if (n < 0)
                    {
                        ++bad;
                    }
                    else
                    {
                        pcm.insert(pcm.end(), out.begin(), out.begin() + n * channels);
                    }
                    p += 2 + len;
                }
            }
            float peak = 0;
            double energy = 0;
            for (float v : pcm)
            {
                peak = std::max(peak, std::abs(v));
                energy += double(v) * v;
            }
            std::printf("  %s: %zu packets, %zu bad, %zu frames, peak %.3f, rms %.4f\n", e.path().filename().c_str(), packets,
                        bad, pcm.size() / channels, peak, pcm.empty() ? 0.0 : std::sqrt(energy / pcm.size()));
            CHECK(bad == 0);
            CHECK(std::all_of(pcm.begin(), pcm.end(), [](float v) { return std::isfinite(v) && std::abs(v) < 4.0f; }));
            if (wav_out)
            {
                std::filesystem::create_directories(wav_out);
                const auto header = ame::xbox::wavHeader(ame::xbox::kWaveFormatIeeeFloat, static_cast<uint16_t>(channels),
                                                         48000, 32, static_cast<uint32_t>(pcm.size() * 4));
                std::ofstream f(std::filesystem::path(wav_out) / e.path().filename().replace_extension(".wav"), std::ios::binary);
                f.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
                f.write(reinterpret_cast<const char*>(pcm.data()), static_cast<std::streamsize>(pcm.size() * 4));
            }
        }
    }
} // namespace

int main()
{
    if (!xapu::opusAvailable())
    {
        std::printf("[SKIP] built without libopus\n");
        return 77;
    }
    testSineRoundTrip();
    testAsyncClient();
    testTitleStreams();
    if (g_failures)
    {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_xapu_opus: ok\n");
    return 0;
}
