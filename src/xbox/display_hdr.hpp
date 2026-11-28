#pragma once

// HDR output: XDisplayTryEnableHdrMode and the presenter's HDR setup (AME_HDR, AME_HDR_LUMINANCE).

#include "platform/host_window.hpp"

#include <optional>
#include <string_view>

namespace ame::xbox
{
    enum class HdrMode
    {
        automatic,
        off,
        on,
    };

    // XDisplayHdrModeInfo (XDisplay.h)
    struct HdrLuminance
    {
        float min_tone_map_luminance;
        float max_tone_map_luminance;
        float max_full_frame_tone_map_luminance;
    };
    static_assert(sizeof(HdrLuminance) == 12);

    // xdisplaytryenablehdrmode.md: the values returned when the console has no calibration.
    constexpr HdrLuminance kDefaultHdrLuminance{0.01f, 1000.0f, 1000.0f};

    // SDR white in an HDR10 signal (ITU-R BT.2408), and the reference luminance Wayland's color management
    // protocol assumes for PQ content: compositors show this level at their SDR brightness setting.
    constexpr float kHdrReferenceWhiteNits = 203.0f;
    // SDR white in linear sRGB units (scRGB, as SDL reports it on Windows).
    constexpr float kScrgbWhiteNits = 80.0f;

    struct HdrDecision
    {
        bool enabled{false};
        HdrLuminance luminance{kDefaultHdrLuminance};
    };

    // Null or unparsable means off.
    HdrMode parseHdrMode(const char* value) noexcept;
    // "min,max[,max_full_frame]"; max_full_frame defaults to max. Nullopt when malformed or not 0 <= min < max.
    std::optional<HdrLuminance> parseHdrLuminance(std::string_view value) noexcept;

    // The luminance a host HDR window can show, in the HDR10 signal's nits: the window's headroom over SDR white
    // with SDR white at kHdrReferenceWhiteNits (or at sdr_white_level * 80 nits when the backend reports it).
    // Default values when the headroom is unknown.
    HdrLuminance hostHdrLuminance(const platform::HostHdrInfo& host) noexcept;

    HdrDecision decideHdr(HdrMode mode, const platform::HostHdrInfo& host,
                            const std::optional<HdrLuminance>& luminance_override) noexcept;

    // The decision of the title's latest XDisplayTryEnableHdrMode call, nullopt before the first one. Thread-safe.
    void setTitleHdr(const HdrDecision& decision) noexcept;
    std::optional<HdrDecision> titleHdr() noexcept;
} // namespace ame::xbox
