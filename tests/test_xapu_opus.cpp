// XApu DecodeOpus decoder: a sine encoded with libopus round-trips through OpusStream, and title AWC Opus
// streams from AME_OPUS_SAMPLES (a directory of .opusawc files: 2 KB blocks of u16 length-prefixed packets)
// decode without bad packets (AME_OPUS_WAV_OUT writes their decodes as WAVs). Skips without libopus.

#include "xbox/wave_format.hpp"
#include "xbox/xapu_opus.hpp"

#include "common/file_util.hpp"

#include <opus.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <string>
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
    testTitleStreams();
    if (g_failures)
    {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_xapu_opus: ok\n");
    return 0;
}
