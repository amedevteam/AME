#pragma once

// Host window and event loop; launcher only, called on the UI thread.

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace ame::platform
{
    class InputHub;

    struct HostWindowDesc
    {
        std::string title{"ame"};
        int width{1280};
        int height{720};
        bool resizable{true};
        bool fullscreen{false};
    };

    // The window's HDR state as the compositor reports it (SDL_PROP_WINDOW_HDR_*). `headroom` is the brightest
    // displayable level over SDR white (1 when HDR is off); `sdr_white_level` is SDR white in linear sRGB units
    // (80 nits each) where the backend knows it, else 1 (Wayland reports only the ratio).
    struct HostHdrInfo
    {
        bool known{false}; // false until the backend has reported the state once
        bool enabled{false};
        float sdr_white_level{1.0f};
        float headroom{1.0f};
    };

    class HostWindow
    {
      public:
        // Initializes the windowing backend on the calling thread and opens the window. Keyboard, mouse and
        // gamepads are published to `input` (which must outlive the window). Returns null with `error` set when no
        // display is available or the backend fails to start.
        static std::unique_ptr<HostWindow> create(const HostWindowDesc& desc, InputHub& input,
                                                   std::string* error = nullptr);

        virtual ~HostWindow() = default;

        // Handles pending events and waits up to `timeout_ms` for more. Returns false once the user closed the
        // window or quit was requested.
        virtual bool pumpEvents(uint32_t timeout_ms) = 0;

        // Thread-safe: makes the next pumpEvents() return false.
        virtual void requestQuit() noexcept = 0;

        virtual void setFullscreen(bool fullscreen) = 0;
        virtual bool fullscreen() const = 0;
        virtual void setTitle(const std::string& title) = 0;
        virtual std::string title() const = 0;
        // Thread-safe: drawable size in pixels (differs from the window size on scaled displays).
        virtual void drawableSize(int& width, int& height) const = 0;
        // Thread-safe.
        virtual HostHdrInfo hdrInfo() const = 0;
        // Thread-safe: whether the F12 debug overlay is toggled on.
        virtual bool debugOverlay() const noexcept { return false; }
        // Thread-safe: returns true once per F10 screenshot request.
        virtual bool takeScreenshotRequest() noexcept { return false; }
        // Thread-safe: returns true once per F9 press (arms an AME_PRESENT_DUMP ...,snap capture).
        virtual bool takeSnapRequest() noexcept { return false; }

        // Vulkan instance extensions the surface needs (VK_KHR_surface + the platform one). Thread-safe.
        virtual std::vector<std::string> vulkanInstanceExtensions() const = 0;
        // Creates a VkSurfaceKHR for `instance` (a VkInstance). Thread-safe: calls from other threads are run
        // on the UI thread by pumpEvents(). Returns 0 on failure.
        virtual uint64_t createVulkanSurface(void* instance, std::string* error = nullptr) = 0;
        virtual void destroyVulkanSurface(void* instance, uint64_t surface) = 0;

        // Thread-safe: runs `fn` on the UI thread during pumpEvents() and waits for it to finish. Runs it
        // directly when called on the UI thread.
        virtual void runOnUiThread(const std::function<void()>& fn) = 0;
    };
} // namespace ame::platform
