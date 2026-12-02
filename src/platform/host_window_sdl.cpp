#include "platform/host_window.hpp"

#include "common/log.hpp"
#include "platform/host_input.hpp"
#include "platform/host_window_sdl_input.hpp"

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace ame::platform
{
    namespace
    {
        // GameInput rumble lasts until changed; SDL needs a duration, so a held request is re-sent before it lapses.
        constexpr uint32_t kRumbleDurationMs = 10'000;
        constexpr auto kRumbleRefresh = std::chrono::seconds(5);

        uint16_t toMotor(float v) noexcept
        {
            return static_cast<uint16_t>(std::clamp(v, 0.0f, 1.0f) * 65535.0f + 0.5f);
        }

        class SdlWindow final : public HostWindow
        {
          public:
            SdlWindow(SDL_Window* window, InputHub& hub, bool fullscreen, bool vulkan)
                : window_(window)
                , hub_(hub)
                , translator_(hub)
                , ui_thread_(std::this_thread::get_id())
                , fullscreen_(fullscreen)
            {
                if (vulkan)
                {
                    Uint32 count = 0;
                    if (const char* const* names = SDL_Vulkan_GetInstanceExtensions(&count))
                    {
                        vulkan_extensions_.assign(names, names + count);
                    }
                }
                translator_.attachKeyboardMouse();
                updatePixelSize();
                presentPlaceholder();
                updateHdr();
                if (const char* v = std::getenv("AME_DEBUG_OVERLAY"); v && std::string_view(v) == "1")
                {
                    debug_overlay_.store(true, std::memory_order_relaxed);
                }
                updateCursorVisibility();
            }

            ~SdlWindow() override
            {
                SDL_ShowCursor();
                {
                    std::lock_guard lock(tasks_mutex_);
                    closed_ = true;
                }
                runTasks();
                for (auto& [id, pad] : pads_)
                {
                    SDL_CloseGamepad(pad.handle);
                }
                pads_.clear();
                SDL_DestroyWindow(window_);
                SDL_Quit();
            }

            bool pumpEvents(uint32_t timeout_ms) override
            {
                SDL_Event event;
                bool have = SDL_WaitEventTimeout(&event, static_cast<Sint32>(timeout_ms));
                while (have)
                {
                    handle(event);
                    have = SDL_PollEvent(&event);
                }
                runTasks();
                applyRumble();
                return !quit_.load(std::memory_order_acquire);
            }

            void requestQuit() noexcept override
            {
                quit_.store(true, std::memory_order_release);
            }

            void setFullscreen(bool fullscreen) override
            {
                if (SDL_SetWindowFullscreen(window_, fullscreen))
                {
                    fullscreen_ = fullscreen;
                    updateCursorVisibility();
                }
                else
                {
                    AME_LOG_WARN("window", "SDL_SetWindowFullscreen(%d) failed: %s", fullscreen ? 1 : 0,
                                 SDL_GetError());
                }
            }

            bool fullscreen() const override
            {
                return fullscreen_;
            }

            void setTitle(const std::string& title) override
            {
                SDL_SetWindowTitle(window_, title.c_str());
            }

            std::string title() const override
            {
                const char* t = SDL_GetWindowTitle(window_);
                return t ? t : "";
            }

            void drawableSize(int& width, int& height) const override
            {
                width = pixel_width_.load(std::memory_order_relaxed);
                height = pixel_height_.load(std::memory_order_relaxed);
            }

            HostHdrInfo hdrInfo() const override
            {
                std::lock_guard lock(hdr_mutex_);
                return hdr_;
            }

            bool debugOverlay() const noexcept override
            {
                return debug_overlay_.load(std::memory_order_acquire);
            }

            bool takeScreenshotRequest() noexcept override
            {
                return screenshot_requested_.exchange(false, std::memory_order_acq_rel);
            }

            bool takeSnapRequest() noexcept override
            {
                return snap_requested_.exchange(false, std::memory_order_acq_rel);
            }

            std::vector<std::string> vulkanInstanceExtensions() const override
            {
                return vulkan_extensions_;
            }

            uint64_t createVulkanSurface(void* instance, std::string* error) override
            {
                uint64_t result = 0;
                std::string err;
                runOnUiThread([&] {
                    VkSurfaceKHR surface{};
                    if (vulkan_extensions_.empty())
                    {
                        err = "window was created without Vulkan support";
                    }
                    else
                    {
                        // The swapchain owns presentation from here on; the software placeholder must go first.
                        if (placeholder_)
                        {
                            SDL_DestroyWindowSurface(window_);
                            placeholder_ = false;
                        }
                        if (SDL_Vulkan_CreateSurface(window_, static_cast<VkInstance>(instance), nullptr, &surface))
                        {
                            result = reinterpret_cast<uint64_t>(surface);
                        }
                        else
                        {
                            err = SDL_GetError();
                        }
                    }
                });
                if (result == 0 && error)
                {
                    *error = err.empty() ? "window closed" : err;
                }
                return result;
            }

            void destroyVulkanSurface(void* instance, uint64_t surface) override
            {
                if (surface == 0)
                {
                    return;
                }
                runOnUiThread([&] {
                    SDL_Vulkan_DestroySurface(static_cast<VkInstance>(instance),
                                              reinterpret_cast<VkSurfaceKHR>(surface), nullptr);
                });
            }

            void runOnUiThread(const std::function<void()>& fn) override
            {
                if (std::this_thread::get_id() == ui_thread_)
                {
                    fn();
                    return;
                }
                auto t = std::make_shared<Task>();
                t->fn = fn;
                std::unique_lock lock(tasks_mutex_);
                if (closed_)
                {
                    return;
                }
                tasks_.push_back(t);
                tasks_cv_.wait(lock, [&] { return t->done; });
            }

          private:
            struct Task
            {
                std::function<void()> fn{};
                bool done{false};
            };

            struct OpenPad
            {
                SDL_Gamepad* handle{};
                RumbleState rumble{};
                std::chrono::steady_clock::time_point sent{};
            };

            void handle(const SDL_Event& event)
            {
                switch (event.type)
                {
                case SDL_EVENT_QUIT:
                case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                    quit_.store(true, std::memory_order_release);
                    return;
                case SDL_EVENT_WINDOW_FOCUS_GAINED:
                    focused_ = true;
                    updateCursorVisibility();
                    return;
                case SDL_EVENT_WINDOW_FOCUS_LOST:
                    focused_ = false;
                    updateCursorVisibility();
                    translator_.onFocusLost();
                    return;
                case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
                    updatePixelSize();
                    presentPlaceholder();
                    return;
                case SDL_EVENT_WINDOW_EXPOSED:
                    presentPlaceholder();
                    return;
                case SDL_EVENT_WINDOW_HDR_STATE_CHANGED:
                    updateHdr();
                    return;
                case SDL_EVENT_WINDOW_ENTER_FULLSCREEN:
                    fullscreen_ = true;
                    updateCursorVisibility();
                    return;
                case SDL_EVENT_WINDOW_LEAVE_FULLSCREEN:
                    fullscreen_ = false;
                    updateCursorVisibility();
                    return;
                case SDL_EVENT_KEY_DOWN:
                    if (event.key.scancode == SDL_SCANCODE_F9)
                    {
                        if (!event.key.repeat)
                        {
                            snap_requested_.store(true, std::memory_order_release);
                        }
                        return;
                    }
                    if (event.key.scancode == SDL_SCANCODE_F10)
                    {
                        if (!event.key.repeat)
                        {
                            screenshot_requested_.store(true, std::memory_order_release);
                        }
                        return;
                    }
                    if (event.key.scancode == SDL_SCANCODE_F11)
                    {
                        if (!event.key.repeat)
                        {
                            setFullscreen(!fullscreen_);
                        }
                        return;
                    }
                    if (event.key.scancode == SDL_SCANCODE_F12)
                    {
                        if (!event.key.repeat)
                        {
                            const bool on = !debug_overlay_.load(std::memory_order_relaxed);
                            debug_overlay_.store(on, std::memory_order_release);
                            AME_LOG_DEBUG("window", "Debug overlay %s", on ? "enabled" : "disabled");
                        }
                        return;
                    }
                    if (!event.key.repeat && event.key.scancode == SDL_SCANCODE_RETURN &&
                        (event.key.mod & SDL_KMOD_ALT) != 0)
                    {
                        setFullscreen(!fullscreen_);
                        return;
                    }
                    break;
                case SDL_EVENT_KEY_UP:
                    if (event.key.scancode == SDL_SCANCODE_F10 || event.key.scancode == SDL_SCANCODE_F11 ||
                        event.key.scancode == SDL_SCANCODE_F12)
                    {
                        return;
                    }
                    break;
                case SDL_EVENT_GAMEPAD_ADDED:
                    openGamepad(event.gdevice.which);
                    return;
                case SDL_EVENT_GAMEPAD_REMOVED:
                    closeGamepad(event.gdevice.which);
                    return;
                default:
                    break;
                }
                translator_.handleEvent(event);
            }

            void openGamepad(SDL_JoystickID which)
            {
                if (pads_.contains(which))
                {
                    return;
                }
                SDL_Gamepad* pad = SDL_OpenGamepad(which);
                if (!pad)
                {
                    AME_LOG_WARN("window", "SDL_OpenGamepad(%u) failed: %s", static_cast<unsigned>(which),
                                 SDL_GetError());
                    return;
                }
                const SDL_PropertiesID props = SDL_GetGamepadProperties(pad);
                const bool rumble = SDL_GetBooleanProperty(props, SDL_PROP_GAMEPAD_CAP_RUMBLE_BOOLEAN, false);
                const bool trigger_rumble =
                    SDL_GetBooleanProperty(props, SDL_PROP_GAMEPAD_CAP_TRIGGER_RUMBLE_BOOLEAN, false);
                const char* name = SDL_GetGamepadName(pad);
                const uint16_t vendor = SDL_GetGamepadVendor(pad);
                const uint16_t product = SDL_GetGamepadProduct(pad);
                FaceButtonMap face = kFacePositional;
                const char* layout = std::getenv("AME_GAMEPAD_BUTTONS");
                const bool by_label = layout && std::string_view(layout) == "label";
                if (by_label)
                {
                    face = faceButtonsByLabel({SDL_GetGamepadButtonLabel(pad, SDL_GAMEPAD_BUTTON_SOUTH),
                                                  SDL_GetGamepadButtonLabel(pad, SDL_GAMEPAD_BUTTON_EAST),
                                                  SDL_GetGamepadButtonLabel(pad, SDL_GAMEPAD_BUTTON_WEST),
                                                  SDL_GetGamepadButtonLabel(pad, SDL_GAMEPAD_BUTTON_NORTH)});
                }
                pads_.emplace(which, OpenPad{pad, {}, {}});
                translator_.onGamepadAdded(which, name ? name : "Gamepad", vendor, product, rumble, trigger_rumble,
                                             face);
                AME_LOG_INFO("window", "gamepad %s (%04X:%04X) -> device %u", name ? name : "?", vendor, product,
                             translator_.gamepadDevice(which));
            }

            void closeGamepad(SDL_JoystickID which)
            {
                auto it = pads_.find(which);
                if (it == pads_.end())
                {
                    return;
                }
                AME_LOG_INFO("window", "Gamepad disconnected: GameInput device %u", translator_.gamepadDevice(which));
                translator_.onGamepadRemoved(which);
                SDL_CloseGamepad(it->second.handle);
                pads_.erase(it);
            }

            void applyRumble()
            {
                const auto now = std::chrono::steady_clock::now();
                for (const auto& [device, state] : hub_.takeRumbleRequests())
                {
                    for (auto& [which, pad] : pads_)
                    {
                        if (translator_.gamepadDevice(which) == device)
                        {
                            pad.rumble = state;
                            sendRumble(pad, now);
                        }
                    }
                }
                for (auto& [which, pad] : pads_)
                {
                    if (pad.rumble != RumbleState{} && now - pad.sent >= kRumbleRefresh)
                    {
                        sendRumble(pad, now);
                    }
                }
            }

            static void sendRumble(OpenPad& pad, std::chrono::steady_clock::time_point now)
            {
                pad.sent = now;
                SDL_RumbleGamepad(pad.handle, toMotor(pad.rumble.low_frequency), toMotor(pad.rumble.high_frequency),
                                  kRumbleDurationMs);
                SDL_RumbleGamepadTriggers(pad.handle, toMotor(pad.rumble.left_trigger),
                                          toMotor(pad.rumble.right_trigger), kRumbleDurationMs);
            }

            // Until a Vulkan surface exists nothing presents to the window, and Wayland does not map a window
            // without a buffer, so fill it with black through SDL's software framebuffer.
            // drawableSize() is read from guest threads (the swapchain), so the size is cached here.
            void updatePixelSize()
            {
                int w = 0;
                int h = 0;
                SDL_GetWindowSizeInPixels(window_, &w, &h);
                pixel_width_.store(w, std::memory_order_relaxed);
                pixel_height_.store(h, std::memory_order_relaxed);
            }

            // SDL sends SDL_EVENT_WINDOW_HDR_STATE_CHANGED once the compositor has described the window's output
            // (on Wayland after the first buffer is shown), so the state starts out unknown.
            void updateHdr()
            {
                const SDL_PropertiesID props = SDL_GetWindowProperties(window_);
                HostHdrInfo info{};
                info.enabled = SDL_GetBooleanProperty(props, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN, false);
                info.sdr_white_level = SDL_GetFloatProperty(props, SDL_PROP_WINDOW_SDR_WHITE_LEVEL_FLOAT, 1.0f);
                info.headroom = SDL_GetFloatProperty(props, SDL_PROP_WINDOW_HDR_HEADROOM_FLOAT, 1.0f);
                std::lock_guard lock(hdr_mutex_);
                info.known = hdr_.known || SDL_HasProperty(props, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN);
                if (info.known && (info.enabled != hdr_.enabled || info.headroom != hdr_.headroom || !hdr_.known))
                {
                    AME_LOG_INFO("window", "HDR %s (SDR white level %.2f, headroom %.2f)",
                                 info.enabled ? "enabled" : "disabled", info.sdr_white_level, info.headroom);
                }
                hdr_ = info;
            }

            void presentPlaceholder()
            {
                if (!placeholder_)
                {
                    return;
                }
                SDL_Surface* surface = SDL_GetWindowSurface(window_);
                if (!surface)
                {
                    AME_LOG_WARN("window", "No placeholder framebuffer (%s); the window may stay unmapped",
                                 SDL_GetError());
                    placeholder_ = false;
                    return;
                }
                SDL_FillSurfaceRect(surface, nullptr, SDL_MapSurfaceRGB(surface, 0, 0, 0));
                SDL_UpdateWindowSurface(window_);
            }

            void runTasks()
            {
                std::deque<std::shared_ptr<Task>> pending;
                {
                    std::lock_guard lock(tasks_mutex_);
                    pending.swap(tasks_);
                }
                if (pending.empty())
                {
                    return;
                }
                for (auto& t : pending)
                {
                    t->fn();
                }
                {
                    std::lock_guard lock(tasks_mutex_);
                    for (auto& t : pending)
                    {
                        t->done = true;
                    }
                }
                tasks_cv_.notify_all();
            }

            void updateCursorVisibility()
            {
                if (fullscreen_ && focused_)
                {
                    SDL_HideCursor();
                }
                else
                {
                    SDL_ShowCursor();
                }
            }

            SDL_Window* window_;
            InputHub& hub_;
            SdlInputTranslator translator_;
            std::thread::id ui_thread_;
            bool fullscreen_;
            bool focused_{true};
            std::atomic<bool> quit_{false};
            std::atomic<bool> debug_overlay_{false};
            std::atomic<bool> screenshot_requested_{false};
            std::atomic<bool> snap_requested_{false};
            std::vector<std::string> vulkan_extensions_{};
            std::unordered_map<SDL_JoystickID, OpenPad> pads_{};

            std::mutex tasks_mutex_{};
            std::condition_variable tasks_cv_{};
            std::deque<std::shared_ptr<Task>> tasks_{};
            bool closed_{false};
            bool placeholder_{true};
            std::atomic<int> pixel_width_{0};
            std::atomic<int> pixel_height_{0};
            mutable std::mutex hdr_mutex_{};
            HostHdrInfo hdr_{};
        };
    } // namespace

    std::unique_ptr<HostWindow> HostWindow::create(const HostWindowDesc& desc, InputHub& input,
                                                     std::string* error)
    {
        auto fail = [&](const char* what) -> std::unique_ptr<HostWindow> {
            if (error)
            {
                *error = std::string(what) + ": " + SDL_GetError();
            }
            return nullptr;
        };

        SDL_SetHint(SDL_HINT_APP_NAME, "ame");
        // Console titles keep reading the pad while the window is in the background.
        SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
        if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD))
        {
            auto result = fail("SDL_Init(VIDEO|GAMEPAD)");
            SDL_Quit();
            return result;
        }

        SDL_WindowFlags flags = SDL_WINDOW_HIGH_PIXEL_DENSITY;
        if (desc.resizable)
        {
            flags |= SDL_WINDOW_RESIZABLE;
        }
        if (desc.fullscreen)
        {
            flags |= SDL_WINDOW_FULLSCREEN;
        }
        bool vulkan = true;
        SDL_Window* window = SDL_CreateWindow(desc.title.c_str(), desc.width, desc.height, flags | SDL_WINDOW_VULKAN);
        if (!window)
        {
            // No Vulkan loader/ICD: keep the window (input still works) without surface support.
            AME_LOG_WARN("window", "Vulkan window creation failed (%s); retrying without Vulkan", SDL_GetError());
            vulkan = false;
            window = SDL_CreateWindow(desc.title.c_str(), desc.width, desc.height, flags);
        }
        if (!window)
        {
            auto result = fail("SDL_CreateWindow");
            SDL_Quit();
            return result;
        }
        AME_LOG_INFO("window", "Opened %dx%d window on SDL video driver '%s'", desc.width, desc.height,
                     SDL_GetCurrentVideoDriver());
        return std::make_unique<SdlWindow>(window, input, desc.fullscreen, vulkan);
    }
} // namespace ame::platform
