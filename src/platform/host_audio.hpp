#pragma once

// Host audio output: interleaved float frames to the default device; launcher only.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace ame::platform
{
    struct HostAudioDesc
    {
        uint32_t sample_rate{48000};
        uint32_t channels{2};
    };

    class HostAudioOutput
    {
      public:
        // Opens the default playback device for `desc`'s format (the backend converts to the device's). Returns
        // null with `error` set when there is no device or no backend.
        static std::unique_ptr<HostAudioOutput> create(const HostAudioDesc& desc, std::string* error = nullptr);

        virtual ~HostAudioOutput() = default;

        virtual const HostAudioDesc& format() const noexcept = 0;
        // Thread-safe: queues `frames` interleaved frames of format().channels floats.
        virtual void write(const float* samples, size_t frames) = 0;
        // Thread-safe: frames queued and not played yet.
        virtual size_t queuedFrames() const = 0;
    };
} // namespace ame::platform
