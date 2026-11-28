#include "platform/host_audio.hpp"

#include <SDL3/SDL.h>

namespace ame::platform
{
    namespace
    {
        class SdlAudioOutput final : public HostAudioOutput
        {
          public:
            SdlAudioOutput(SDL_AudioStream* stream, const HostAudioDesc& desc) : stream_(stream), desc_(desc)
            {
            }

            ~SdlAudioOutput() override
            {
                SDL_DestroyAudioStream(stream_);
                SDL_QuitSubSystem(SDL_INIT_AUDIO);
            }

            const HostAudioDesc& format() const noexcept override
            {
                return desc_;
            }

            void write(const float* samples, size_t frames) override
            {
                SDL_PutAudioStreamData(stream_, samples, static_cast<int>(frames * desc_.channels * sizeof(float)));
            }

            size_t queuedFrames() const override
            {
                const int bytes = SDL_GetAudioStreamQueued(stream_);
                return bytes > 0 ? static_cast<size_t>(bytes) / (desc_.channels * sizeof(float)) : 0;
            }

          private:
            SDL_AudioStream* stream_;
            HostAudioDesc desc_;
        };
    } // namespace

    std::unique_ptr<HostAudioOutput> HostAudioOutput::create(const HostAudioDesc& desc, std::string* error)
    {
        auto fail = [&](const char* what) -> std::unique_ptr<HostAudioOutput> {
            if (error)
            {
                *error = std::string(what) + ": " + SDL_GetError();
            }
            return nullptr;
        };
        if (!SDL_InitSubSystem(SDL_INIT_AUDIO))
        {
            return fail("SDL_InitSubSystem(AUDIO)");
        }
        const SDL_AudioSpec spec{SDL_AUDIO_F32, static_cast<int>(desc.channels), static_cast<int>(desc.sample_rate)};
        SDL_AudioStream* stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, nullptr, nullptr);
        if (!stream)
        {
            auto result = fail("SDL_OpenAudioDeviceStream");
            SDL_QuitSubSystem(SDL_INIT_AUDIO);
            return result;
        }
        // Device streams start paused.
        if (!SDL_ResumeAudioStreamDevice(stream))
        {
            auto result = fail("SDL_ResumeAudioStreamDevice");
            SDL_DestroyAudioStream(stream);
            SDL_QuitSubSystem(SDL_INIT_AUDIO);
            return result;
        }
        return std::make_unique<SdlAudioOutput>(stream, desc);
    }
} // namespace ame::platform
