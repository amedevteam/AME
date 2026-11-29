#pragma once

// Present overlays (compile progress, startup logo, notifications and F12 debug HUD); AME_OVERLAY=0 disables automatic overlays.

#include "xbox/d3d12/compile_counts.hpp"
#include "xbox/d3d12/present_color.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ame::xbox::d3d12
{
    bool overlayEnabled(); // AME_OVERLAY != 0
    // Build version shown under the startup logo: the exact git tag at configure time, or "DEV".
    std::string_view runtimeVersion() noexcept;

    // Visibility of the top-left startup logo on PresentX: shown until both the initial shader compilation period has
    // finished and `hold` has elapsed since the first PresentX. Once hidden, it stays hidden on later loading phases.
    // Not thread-safe.
    class StartupLogo
    {
      public:
        using Clock = std::chrono::steady_clock;

        explicit StartupLogo(Clock::duration hold = std::chrono::seconds(5)) : hold_(hold) {}

        // Whether the logo should be drawn on a PresentX at `now`.
        bool update(bool compiling, Clock::time_point now);
        bool finished() const noexcept { return done_; }

      private:
        Clock::duration hold_;
        Clock::time_point first_present_{};
        bool presented_{false};
        bool done_{false};
    };

    // One run of PSO creations, from the first request after the overlay was hidden to the moment it hides again.
    struct CompileBurst
    {
        CompileCounts counts{};
        std::chrono::steady_clock::duration duration{};
    };

    // Turns counter snapshots into the overlay text. The text shows while creations are in flight and for `linger`
    // after the counters last moved; counts restart from zero once it hides, so each loading phase reads as its own
    // n/total. Not thread-safe.
    class CompileOverlay
    {
      public:
        using Clock = std::chrono::steady_clock;

        explicit CompileOverlay(Clock::duration linger = std::chrono::seconds(1)) : linger_(linger) {}

        // The text to show at `now`, or empty when hidden.
        std::string update(const CompileCounts& counts, Clock::time_point now);
        // The burst the latest update() ended, once.
        std::optional<CompileBurst> takeFinishedBurst();

      private:
        Clock::duration linger_;
        CompileCounts base_{};
        CompileCounts last_{};
        Clock::time_point started_{};
        Clock::time_point moved_{};
        bool active_{false};
        std::optional<CompileBurst> finished_{};
    };

    std::string formatCompileProgress(const CompileCounts& burst);
    // Cumulative PSO milestone >= `requested` (boot, then story load), or `requested` once surpassed.
    uint64_t nextPsoMilestone(uint64_t requested) noexcept;

    // Short-lived toast notifications (top-right). Each entry expires `duration` after it is first shown on a frame,
    // so notifications pushed while no frames are presenting still stay visible once presentation resumes. Thread-safe.
    class OverlayNotifications
    {
      public:
        using Clock = std::chrono::steady_clock;

        explicit OverlayNotifications(Clock::duration duration = std::chrono::seconds(4), size_t max_entries = 6)
            : duration_(duration)
            , max_entries_(max_entries)
        {
        }

        void push(std::string message);
        std::string update(Clock::time_point now);
        void clear();

      private:
        struct Entry
        {
            std::string message{};
            std::optional<Clock::time_point> shown_at{};
        };

        std::mutex mutex_{};
        Clock::duration duration_;
        size_t max_entries_;
        std::deque<Entry> entries_{};
    };

    // Process-wide notification queue drawn by PresentX when overlays are enabled.
    void overlayNotify(std::string message);
    OverlayNotifications& overlayNotifications();

    struct DebugOverlayInfo
    {
        std::string_view version{};
        std::string_view console{};
        double fps{0.0};
        double frame_ms{0.0};
        uint64_t frame{0};
        std::string_view master_gpu{};
        uint32_t src_width{0};
        uint32_t src_height{0};
        uint32_t out_width{0};
        uint32_t out_height{0};
        std::string_view target{};
        std::string_view present_mode{};
        std::string_view route{};
        CompileCounts psos{};
        uint64_t graphics_psos{0};
        uint64_t draws{0};
        uint64_t clears{0};
        uint64_t draws_skipped{0};
        uint64_t host_mib{0};
        uint64_t xmem_mib{0};
        std::vector<std::string> controllers{};
    };
    std::string formatDebugOverlay(const DebugOverlayInfo& info);

    enum class OverlayAnchor : uint8_t
    {
        top_left,
        top_right,
        bottom_left,
        bottom_right,
    };

    // The text and box colours as R8G8B8A8 bytes in the target's encoding (sRGB for an SDR swapchain).
    struct TextPalette
    {
        std::array<uint8_t, 4> text{235, 235, 235, 255};
        std::array<uint8_t, 4> box{24, 24, 24, 255};
    };

    // `text` ('\n'-separated lines) in the embedded font on a dark box with a 2-pixel margin, R8G8B8A8 rows
    // (`width` x `height` x 4 bytes). Characters outside printable ASCII show as '?'.
    struct TextBitmap
    {
        uint32_t width{0};
        uint32_t height{0};
        std::vector<uint8_t> rgba{};
    };
    TextBitmap rasterizeText(std::string_view text, const TextPalette& palette = {});

    // The embedded startup logo with `version` centred beneath it on an opaque box (transparent logo pixels take the
    // box colour), encoded for `target`.
    TextBitmap rasterizeStartupLogo(std::string_view version, PresentTarget target = PresentTarget::sdr,
                                    const TextPalette& sdr_palette = {});

    // Draws overlays into an image on `vk`'s device: anchored text boxes and the top-left startup logo.
    class VkTextOverlay
    {
      public:
        explicit VkTextOverlay(VkBackend& vk) : vk_(vk) {}
        ~VkTextOverlay();

        VkTextOverlay(const VkTextOverlay&) = delete;
        VkTextOverlay& operator=(const VkTextOverlay&) = delete;

        // Records the drawing into `cb`. `target` (of `extent`) must be in TRANSFER_DST_OPTIMAL with BLIT_DST support
        // and stays in it. Successive recordings must go to one queue in submission order. False if the resources
        // could not be created or the bitmap does not fit.
        bool record(VkCommandBuffer cb, VkImage target, VkExtent2D extent, std::string_view text,
                    OverlayAnchor anchor = OverlayAnchor::bottom_left, int32_t offset_y = 0,
                    uint32_t* drawn_height = nullptr);
        bool recordLogo(VkCommandBuffer cb, VkImage target, VkExtent2D extent, std::string_view version,
                        PresentTarget color_target = PresentTarget::sdr, uint32_t* drawn_height = nullptr);
        void setPalette(const TextPalette& palette) noexcept { palette_ = palette; }

        static uint32_t scaleFor(VkExtent2D extent) noexcept;
        static uint32_t logoScaleFor(VkExtent2D extent) noexcept;

      private:
        bool create();
        bool blit(VkCommandBuffer cb, VkImage target, const TextBitmap& bmp, int32_t x, int32_t y, uint32_t scale);

        VkBackend& vk_;
        VkImage image_{VK_NULL_HANDLE};
        VkDeviceMemory image_memory_{VK_NULL_HANDLE};
        VkBuffer buffer_{VK_NULL_HANDLE};
        VkDeviceMemory buffer_memory_{VK_NULL_HANDLE};
        TextPalette palette_{};
        bool failed_{false};
    };
} // namespace ame::xbox::d3d12
