// XDisplay: HDR mode and screen timeout deferrals through QueryApiImpl.

#include "xbox/display_hdr.hpp"
#include "xbox/xgameruntime_areas.hpp"
#include "xbox/hle_modules.hpp"

#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>

namespace ame::xbox
{
    namespace
    {
        using SelfT = HleObject*;

        // XDisplayHdrModeResult / XDisplayHdrModePreference
        constexpr uint32_t kHdrModeUnknown = 0;
        constexpr uint32_t kHdrModeEnabled = 1;
        constexpr uint32_t kHdrModeDisabled = 2;
        constexpr uint32_t kPreferRefreshRate = 1;

        // The compositor describes the window's output shortly after it is first shown.
        constexpr auto kHostHdrWait = std::chrono::seconds(1);

        std::mutex& titleHdrMutex()
        {
            static std::mutex m;
            return m;
        }
        std::optional<HdrDecision>& titleHdrState()
        {
            static std::optional<HdrDecision> d;
            return d;
        }

        platform::HostHdrInfo hostHdr()
        {
            platform::HostWindow* win = environment().window;
            if (!win)
            {
                return {};
            }
            const auto until = std::chrono::steady_clock::now() + kHostHdrWait;
            platform::HostHdrInfo info = win->hdrInfo();
            while (!info.known && std::chrono::steady_clock::now() < until)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                info = win->hdrInfo();
            }
            return info;
        }

        uint32_t AME_WINABI display_try_enable_hdr_mode(SelfT, uint32_t preference, HdrLuminance* info)
        {
            static const HdrMode mode = parseHdrMode(std::getenv("AME_HDR"));
            static const std::optional<HdrLuminance> luminance = [] {
                const char* v = std::getenv("AME_HDR_LUMINANCE");
                std::optional<HdrLuminance> l = v ? parseHdrLuminance(v) : std::nullopt;
                if (v && !l)
                {
                    AME_LOG_WARN("xdisplay", "AME_HDR_LUMINANCE=%s is not min,max[,max_full_frame] in nits; ignored",
                                 v);
                }
                return l;
            }();
            if (preference > kPreferRefreshRate)
            {
                return kHdrModeUnknown;
            }
            const platform::HostHdrInfo host = hostHdr();
            const HdrDecision d = decideHdr(mode, host, luminance);
            // Both preferences get HDR: the host refresh rate does not depend on it.
            setTitleHdr(d);
            if (d.enabled && info)
            {
                *info = d.luminance;
            }
            AME_LOG_INFO("xdisplay",
                         "XDisplayTryEnableHdrMode(%s, info %s) -> %s (min %.3f, max %.0f, max full frame %.0f nits; "
                         "host HDR %s, headroom %.2f)",
                         preference == kPreferRefreshRate ? "PreferRefreshRate" : "PreferHdr", info ? "wanted" : "null",
                         d.enabled ? "Enabled" : "Disabled", d.luminance.min_tone_map_luminance,
                         d.luminance.max_tone_map_luminance, d.luminance.max_full_frame_tone_map_luminance,
                         !host.known ? "unknown" : host.enabled ? "on" : "off", host.headroom);
            return d.enabled ? kHdrModeEnabled : kHdrModeDisabled;
        }

        // Screen timeout deferrals: the host window keeps the screen saver off already (SDL's default), so handles
        // only need to be distinct and accepted back.
        struct TimeoutDeferral
        {
            uint32_t magic{0x46445854}; // 'TXDF'
        };

        std::atomic<int64_t>& openDeferrals()
        {
            static std::atomic<int64_t> n{0};
            return n;
        }

        Hresult AME_WINABI displayAcquireTimeoutDeferral(SelfT, TimeoutDeferral** handle)
        {
            if (!handle)
            {
                return kHrInvalidArg;
            }
            *handle = new TimeoutDeferral{};
            AME_LOG_DEBUG("xdisplay", "XDisplayAcquireTimeoutDeferral -> %p (%lld open)", static_cast<void*>(*handle),
                          static_cast<long long>(++openDeferrals()));
            return kHrOk;
        }

        void AME_WINABI display_close_timeout_deferral(SelfT, TimeoutDeferral* handle)
        {
            if (!handle || handle->magic != TimeoutDeferral{}.magic)
            {
                return;
            }
            delete handle;
            AME_LOG_DEBUG("xdisplay", "XDisplayCloseTimeoutDeferralHandle (%lld open)",
                          static_cast<long long>(--openDeferrals()));
        }
    } // namespace

    HdrMode parseHdrMode(const char* value) noexcept
    {
        const std::string_view v = value ? value : "";
        if (v == "auto")
        {
            return HdrMode::automatic;
        }
        if (v == "1" || v == "on")
        {
            return HdrMode::on;
        }
        return HdrMode::off;
    }

    std::optional<HdrLuminance> parseHdrLuminance(std::string_view value) noexcept
    {
        float v[3]{};
        size_t n = 0;
        while (n < 3)
        {
            const size_t comma = value.find(',');
            const std::string_view part = value.substr(0, comma);
            const auto [end, ec] = std::from_chars(part.data(), part.data() + part.size(), v[n]);
            if (ec != std::errc{} || end != part.data() + part.size())
            {
                return std::nullopt;
            }
            ++n;
            if (comma == std::string_view::npos)
            {
                break;
            }
            value.remove_prefix(comma + 1);
        }
        if (n < 2 || (n == 3 && value.find(',') != std::string_view::npos) || !(v[0] >= 0.0f && v[0] < v[1]))
        {
            return std::nullopt;
        }
        const float full_frame = n == 3 ? v[2] : v[1];
        if (!(full_frame > v[0] && full_frame <= v[1]))
        {
            return std::nullopt;
        }
        return HdrLuminance{v[0], v[1], full_frame};
    }

    HdrLuminance hostHdrLuminance(const platform::HostHdrInfo& host) noexcept
    {
        if (!host.enabled || !(host.headroom > 1.0f))
        {
            return kDefaultHdrLuminance;
        }
        const float white = host.sdr_white_level > 1.0f ? host.sdr_white_level * kScrgbWhiteNits
                                                        : kHdrReferenceWhiteNits;
        const float peak = white * host.headroom;
        return HdrLuminance{kDefaultHdrLuminance.min_tone_map_luminance, peak, peak};
    }

    HdrDecision decideHdr(HdrMode mode, const platform::HostHdrInfo& host,
                            const std::optional<HdrLuminance>& luminance_override) noexcept
    {
        HdrDecision d{};
        d.enabled = mode == HdrMode::on || (mode == HdrMode::automatic && host.enabled);
        d.luminance = luminance_override.value_or(hostHdrLuminance(host));
        return d;
    }

    void setTitleHdr(const HdrDecision& decision) noexcept
    {
        std::lock_guard lock(titleHdrMutex());
        titleHdrState() = decision;
    }

    std::optional<HdrDecision> titleHdr() noexcept
    {
        std::lock_guard lock(titleHdrMutex());
        return titleHdrState();
    }

    HleObject* xdisplayHdrRuntimeObject()
    {
        static const auto table = [] {
            auto t = makeVtable<5>();
            t[0x20 / 8] = entryAddr<&display_try_enable_hdr_mode>();
            return t;
        }();
        static HleObject obj{table.data(), "display hdr"};
        return &obj;
    }

    HleObject* xdisplayTimeoutRuntimeObject()
    {
        static const auto table = [] {
            auto t = makeVtable<6>();
            t[0x20 / 8] = entryAddr<&displayAcquireTimeoutDeferral>();
            t[0x28 / 8] = entryAddr<&display_close_timeout_deferral>();
            return t;
        }();
        static HleObject obj{table.data(), "display timeout"};
        return &obj;
    }
} // namespace ame::xbox
