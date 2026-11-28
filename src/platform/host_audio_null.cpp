// HostAudioOutput stub for builds without SDL3.

#include "platform/host_audio.hpp"

namespace ame::platform
{
    std::unique_ptr<HostAudioOutput> HostAudioOutput::create(const HostAudioDesc&, std::string* error)
    {
        if (error)
        {
            *error = "built without SDL3";
        }
        return nullptr;
    }
} // namespace ame::platform
