// user32.dll subset behind ext-ms-win-rtcore-ntuser-*: one full-screen window, no input.

#include "xbox/hle_com.hpp"
#include "xbox/hle_modules.hpp"

#include "nt/nt_structs.hpp"

#include <cctype>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>

namespace ame::xbox
{
    namespace
    {
        using WndProc = int64_t(AME_WINABI*)(uint64_t hwnd, uint32_t msg, uint64_t wparam, int64_t lparam);

        constexpr uint32_t kWmCreate = 0x0001;
        constexpr uint32_t kWmShowWindow = 0x0018;
        constexpr uint32_t kWmNcCreate = 0x0081;
        constexpr uint32_t kPmRemove = 0x0001;
        constexpr uint32_t kSwHide = 0;
        constexpr int32_t kErrorClassAlreadyExists = 1410;
        constexpr uint64_t kFirstAtom = 0xC000;
        constexpr uint64_t kFirstHwnd = 0x10010;
        constexpr uint64_t kHwndStride = 0x10;

        struct WindowClass
        {
            std::string name{};
            uint64_t wnd_proc{};
            uint64_t instance{};
        };

        struct Window
        {
            uint64_t wnd_proc{};
            bool visible{};
        };

        struct WindowManager
        {
            std::mutex mutex;
            std::unordered_map<uint64_t, WindowClass> classes; // by atom
            std::unordered_map<uint64_t, Window> windows;       // by HWND
            std::deque<nt::Msg64> posted;
            uint64_t next_atom{kFirstAtom};
            uint64_t next_hwnd{kFirstHwnd};
            uint64_t main_window{0};
        };

        WindowManager& wm()
        {
            static WindowManager m;
            return m;
        }

        std::string lower(std::string_view s)
        {
            std::string out(s);
            for (char& c : out)
            {
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            return out;
        }

        bool isIntAtom(uint64_t name) noexcept
        {
            return name != 0 && name < 0x10000;
        }

        // Atom of a registered class named by string or MAKEINTATOM, or 0. Caller holds the lock.
        uint64_t findClassLocked(WindowManager& m, uint64_t name)
        {
            if (isIntAtom(name))
            {
                return m.classes.contains(name) ? name : 0;
            }
            const std::string key = lower(reinterpret_cast<const char*>(name));
            for (const auto& [atom, cls] : m.classes)
            {
                if (cls.name == key)
                {
                    return atom;
                }
            }
            return 0;
        }

        uint64_t windowProcOf(uint64_t hwnd)
        {
            auto& m = wm();
            std::lock_guard lock(m.mutex);
            auto it = m.windows.find(hwnd);
            return it != m.windows.end() ? it->second.wnd_proc : 0;
        }

        int64_t send(uint64_t proc, uint64_t hwnd, uint32_t msg, uint64_t wparam, int64_t lparam)
        {
            return callGuest(reinterpret_cast<WndProc>(proc), hwnd, msg, wparam, lparam);
        }

        uint16_t AME_WINABI hleRegisterClassExA(const nt::Wndclassexa64* wc)
        {
            if (!wc || wc->cb_size != sizeof(nt::Wndclassexa64) || !wc->wnd_proc || wc->class_name == 0 ||
                isIntAtom(wc->class_name))
            {
                return 0;
            }
            auto& m = wm();
            std::lock_guard lock(m.mutex);
            if (findClassLocked(m, wc->class_name) != 0)
            {
                AME_LOG_WARN("user32", "RegisterClassExA: class '%s' already exists (error %d)",
                             reinterpret_cast<const char*>(wc->class_name), kErrorClassAlreadyExists);
                return 0;
            }
            const uint64_t atom = m.next_atom++;
            m.classes[atom] = WindowClass{lower(reinterpret_cast<const char*>(wc->class_name)), wc->wnd_proc,
                                           wc->instance};
            return static_cast<uint16_t>(atom);
        }

        uint64_t AME_WINABI hle_create_window_ex_a(uint32_t ex_style, uint64_t class_name, const char* window_name,
                                                   uint32_t style, int32_t x, int32_t y, int32_t width, int32_t height,
                                                   uint64_t parent, uint64_t menu, uint64_t instance, uint64_t param)
        {
            uint64_t proc = 0;
            uint64_t hwnd = 0;
            {
                auto& m = wm();
                std::lock_guard lock(m.mutex);
                const uint64_t atom = findClassLocked(m, class_name);
                if (atom == 0)
                {
                    AME_LOG_WARN("user32", "CreateWindowExA: unknown window class");
                    return 0;
                }
                proc = m.classes[atom].wnd_proc;
                hwnd = m.next_hwnd;
                m.next_hwnd += kHwndStride;
                m.windows[hwnd] = Window{proc, false};
                if (parent == 0 && m.main_window == 0)
                {
                    m.main_window = hwnd;
                }
            }
            AME_LOG_INFO("user32", "CreateWindowExA('%s', %dx%d) -> 0x%llX", window_name ? window_name : "", width,
                         height, static_cast<unsigned long long>(hwnd));

            nt::Createstructa64 cs{
                .create_params = param,
                .instance = instance,
                .menu = menu,
                .parent = parent,
                .cy = height,
                .cx = width,
                .y = y,
                .x = x,
                .style = static_cast<int32_t>(style),
                .name = reinterpret_cast<uint64_t>(window_name),
                .class_name = class_name,
                .ex_style = ex_style,
            };
            const auto lparam = static_cast<int64_t>(reinterpret_cast<uint64_t>(&cs));
            if (send(proc, hwnd, kWmNcCreate, 0, lparam) == 0 || send(proc, hwnd, kWmCreate, 0, lparam) == -1)
            {
                auto& m = wm();
                std::lock_guard lock(m.mutex);
                m.windows.erase(hwnd);
                if (m.main_window == hwnd)
                {
                    m.main_window = 0;
                }
                return 0;
            }
            return hwnd;
        }

        int64_t AME_WINABI hle_def_window_proc_a(uint64_t /*hwnd*/, uint32_t msg, uint64_t /*wparam*/,
                                                 int64_t /*lparam*/)
        {
            return msg == kWmNcCreate ? 1 : 0;
        }

        int32_t AME_WINABI hle_show_window(uint64_t hwnd, int32_t cmd)
        {
            bool was_visible = false;
            uint64_t proc = 0;
            const bool show = cmd != static_cast<int32_t>(kSwHide);
            {
                auto& m = wm();
                std::lock_guard lock(m.mutex);
                auto it = m.windows.find(hwnd);
                if (it == m.windows.end())
                {
                    return 0;
                }
                was_visible = it->second.visible;
                it->second.visible = show;
                proc = it->second.wnd_proc;
            }
            if (was_visible != show)
            {
                send(proc, hwnd, kWmShowWindow, show ? 1 : 0, 0);
            }
            return was_visible ? 1 : 0;
        }

        int32_t AME_WINABI hle_post_message_a(uint64_t hwnd, uint32_t msg, uint64_t wparam, int64_t lparam)
        {
            auto& m = wm();
            std::lock_guard lock(m.mutex);
            if (hwnd != 0 && !m.windows.contains(hwnd))
            {
                return 0;
            }
            m.posted.push_back(nt::Msg64{.hwnd = hwnd,
                                         .message = msg,
                                         .wparam = wparam,
                                         .lparam = static_cast<uint64_t>(lparam),
                                         .time = 0,
                                         .pt = {}});
            return 1;
        }

        int32_t AME_WINABI hle_peek_message_a(nt::Msg64* out, uint64_t hwnd, uint32_t filter_min, uint32_t filter_max,
                                              uint32_t remove)
        {
            if (!out)
            {
                return 0;
            }
            auto& m = wm();
            std::lock_guard lock(m.mutex);
            for (auto it = m.posted.begin(); it != m.posted.end(); ++it)
            {
                const bool hwnd_ok = hwnd == 0 || it->hwnd == hwnd;
                const bool range_ok =
                    (filter_min == 0 && filter_max == 0) || (it->message >= filter_min && it->message <= filter_max);
                if (hwnd_ok && range_ok)
                {
                    *out = *it;
                    if (remove & kPmRemove)
                    {
                        m.posted.erase(it);
                    }
                    return 1;
                }
            }
            return 0;
        }

        int32_t AME_WINABI hle_translate_message(const nt::Msg64* /*msg*/)
        {
            // No keyboard input is ever queued, so there is nothing to translate into WM_CHAR.
            return 0;
        }

        int64_t AME_WINABI hle_dispatch_message_a(const nt::Msg64* msg)
        {
            if (!msg || msg->hwnd == 0)
            {
                return 0;
            }
            const uint64_t proc = windowProcOf(msg->hwnd);
            return proc ? send(proc, msg->hwnd, msg->message, msg->wparam, static_cast<int64_t>(msg->lparam)) : 0;
        }
    } // namespace

    uint64_t user32MainWindow() noexcept
    {
        auto& m = wm();
        std::lock_guard lock(m.mutex);
        return m.main_window;
    }

    void registerUser32Exports(HleRegistry& reg)
    {
        constexpr std::string_view kDll = "user32.dll";
        reg.registerExport(kDll, "RegisterClassExA", entryAddr<&hleRegisterClassExA>());
        reg.registerExport(kDll, "CreateWindowExA", entryAddr<&hle_create_window_ex_a>());
        reg.registerExport(kDll, "DefWindowProcA", entryAddr<&hle_def_window_proc_a>());
        reg.registerExport(kDll, "ShowWindow", entryAddr<&hle_show_window>());
        reg.registerExport(kDll, "PostMessageA", entryAddr<&hle_post_message_a>());
        reg.registerExport(kDll, "PeekMessageA", entryAddr<&hle_peek_message_a>());
        reg.registerExport(kDll, "TranslateMessage", entryAddr<&hle_translate_message>());
        reg.registerExport(kDll, "DispatchMessageA", entryAddr<&hle_dispatch_message_a>());
    }
} // namespace ame::xbox
