// GameInput.dll backed by the host input hub (HleEnvironment::input).

#include "xbox/gameinput.hpp"

#include "xbox/hle_com.hpp"
#include "xbox/hle_modules.hpp"
#include "nt/guest_clock.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ame::xbox
{
    namespace gi
    {
        namespace
        {
            struct KeyRow
            {
                uint8_t usage;
                KeyMapping map;
            };

            // USB HID keyboard page -> set-1 scan code / VK_* / US code point.
            constexpr KeyRow kKeyRows[] = {
                {0x04, {0x1E, 'A', 'a'}}, {0x05, {0x30, 'B', 'b'}}, {0x06, {0x2E, 'C', 'c'}},
                {0x07, {0x20, 'D', 'd'}}, {0x08, {0x12, 'E', 'e'}}, {0x09, {0x21, 'F', 'f'}},
                {0x0A, {0x22, 'G', 'g'}}, {0x0B, {0x23, 'H', 'h'}}, {0x0C, {0x17, 'I', 'i'}},
                {0x0D, {0x24, 'J', 'j'}}, {0x0E, {0x25, 'K', 'k'}}, {0x0F, {0x26, 'L', 'l'}},
                {0x10, {0x32, 'M', 'm'}}, {0x11, {0x31, 'N', 'n'}}, {0x12, {0x18, 'O', 'o'}},
                {0x13, {0x19, 'P', 'p'}}, {0x14, {0x10, 'Q', 'q'}}, {0x15, {0x13, 'R', 'r'}},
                {0x16, {0x1F, 'S', 's'}}, {0x17, {0x14, 'T', 't'}}, {0x18, {0x16, 'U', 'u'}},
                {0x19, {0x2F, 'V', 'v'}}, {0x1A, {0x11, 'W', 'w'}}, {0x1B, {0x2D, 'X', 'x'}},
                {0x1C, {0x15, 'Y', 'y'}}, {0x1D, {0x2C, 'Z', 'z'}},
                {0x1E, {0x02, '1', '1'}}, {0x1F, {0x03, '2', '2'}}, {0x20, {0x04, '3', '3'}},
                {0x21, {0x05, '4', '4'}}, {0x22, {0x06, '5', '5'}}, {0x23, {0x07, '6', '6'}},
                {0x24, {0x08, '7', '7'}}, {0x25, {0x09, '8', '8'}}, {0x26, {0x0A, '9', '9'}},
                {0x27, {0x0B, '0', '0'}},
                {0x28, {0x1C, 0x0D, '\r'}},  // Enter / VK_RETURN
                {0x29, {0x01, 0x1B, 0x1B}},  // Escape
                {0x2A, {0x0E, 0x08, 0x08}},  // Backspace
                {0x2B, {0x0F, 0x09, '\t'}},  // Tab
                {0x2C, {0x39, 0x20, ' '}},   // Space
                {0x2D, {0x0C, 0xBD, '-'}},   // VK_OEM_MINUS
                {0x2E, {0x0D, 0xBB, '='}},   // VK_OEM_PLUS
                {0x2F, {0x1A, 0xDB, '['}},   // VK_OEM_4
                {0x30, {0x1B, 0xDD, ']'}},   // VK_OEM_6
                {0x31, {0x2B, 0xDC, '\\'}},  // VK_OEM_5
                {0x32, {0x2B, 0xDC, '\\'}},  // ISO '#' shares the position
                {0x33, {0x27, 0xBA, ';'}},   // VK_OEM_1
                {0x34, {0x28, 0xDE, '\''}},  // VK_OEM_7
                {0x35, {0x29, 0xC0, '`'}},   // VK_OEM_3
                {0x36, {0x33, 0xBC, ','}},   // VK_OEM_COMMA
                {0x37, {0x34, 0xBE, '.'}},   // VK_OEM_PERIOD
                {0x38, {0x35, 0xBF, '/'}},   // VK_OEM_2
                {0x39, {0x3A, 0x14, 0}},     // VK_CAPITAL
                {0x3A, {0x3B, 0x70, 0}}, {0x3B, {0x3C, 0x71, 0}}, {0x3C, {0x3D, 0x72, 0}}, // F1-F3
                {0x3D, {0x3E, 0x73, 0}}, {0x3E, {0x3F, 0x74, 0}}, {0x3F, {0x40, 0x75, 0}}, // F4-F6
                {0x40, {0x41, 0x76, 0}}, {0x41, {0x42, 0x77, 0}}, {0x42, {0x43, 0x78, 0}}, // F7-F9
                {0x43, {0x44, 0x79, 0}}, {0x44, {0x57, 0x7A, 0}}, {0x45, {0x58, 0x7B, 0}}, // F10-F12
                {0x46, {0xE037, 0x2C, 0}},   // PrintScreen / VK_SNAPSHOT
                {0x47, {0x46, 0x91, 0}},     // VK_SCROLL
                {0x48, {0xE11D, 0x13, 0}},   // Pause (E1 1D 45)
                {0x49, {0xE052, 0x2D, 0}},   // VK_INSERT
                {0x4A, {0xE047, 0x24, 0}},   // VK_HOME
                {0x4B, {0xE049, 0x21, 0}},   // VK_PRIOR
                {0x4C, {0xE053, 0x2E, 0}},   // VK_DELETE
                {0x4D, {0xE04F, 0x23, 0}},   // VK_END
                {0x4E, {0xE051, 0x22, 0}},   // VK_NEXT
                {0x4F, {0xE04D, 0x27, 0}},   // VK_RIGHT
                {0x50, {0xE04B, 0x25, 0}},   // VK_LEFT
                {0x51, {0xE050, 0x28, 0}},   // VK_DOWN
                {0x52, {0xE048, 0x26, 0}},   // VK_UP
                {0x53, {0x45, 0x90, 0}},     // VK_NUMLOCK
                {0x54, {0xE035, 0x6F, '/'}}, // VK_DIVIDE
                {0x55, {0x37, 0x6A, '*'}},   // VK_MULTIPLY
                {0x56, {0x4A, 0x6D, '-'}},   // VK_SUBTRACT
                {0x57, {0x4E, 0x6B, '+'}},   // VK_ADD
                {0x58, {0xE01C, 0x0D, '\r'}}, // keypad Enter
                {0x59, {0x4F, 0x61, '1'}}, {0x5A, {0x50, 0x62, '2'}}, {0x5B, {0x51, 0x63, '3'}}, // VK_NUMPAD1-3
                {0x5C, {0x4B, 0x64, '4'}}, {0x5D, {0x4C, 0x65, '5'}}, {0x5E, {0x4D, 0x66, '6'}},
                {0x5F, {0x47, 0x67, '7'}}, {0x60, {0x48, 0x68, '8'}}, {0x61, {0x49, 0x69, '9'}},
                {0x62, {0x52, 0x60, '0'}},   // VK_NUMPAD0
                {0x63, {0x53, 0x6E, '.'}},   // VK_DECIMAL
                {0x64, {0x56, 0xE2, '\\'}},  // ISO '\' / VK_OEM_102
                {0x65, {0xE05D, 0x5D, 0}},   // VK_APPS
                {0x68, {0x64, 0x7C, 0}}, {0x69, {0x65, 0x7D, 0}}, {0x6A, {0x66, 0x7E, 0}}, // F13-F15
                {0x6B, {0x67, 0x7F, 0}}, {0x6C, {0x68, 0x80, 0}}, {0x6D, {0x69, 0x81, 0}}, // F16-F18
                {0x6E, {0x6A, 0x82, 0}}, {0x6F, {0x6B, 0x83, 0}}, {0x70, {0x6C, 0x84, 0}}, // F19-F21
                {0x71, {0x6D, 0x85, 0}}, {0x72, {0x6E, 0x86, 0}}, {0x73, {0x76, 0x87, 0}}, // F22-F24
                {0xE0, {0x1D, 0xA2, 0}},     // VK_LCONTROL
                {0xE1, {0x2A, 0xA0, 0}},     // VK_LSHIFT
                {0xE2, {0x38, 0xA4, 0}},     // VK_LMENU
                {0xE3, {0xE05B, 0x5B, 0}},   // VK_LWIN
                {0xE4, {0xE01D, 0xA3, 0}},   // VK_RCONTROL
                // GameInput reports right shift as E0 36 (GTA 6's key table special-cases 0xE036).
                {0xE5, {0xE036, 0xA1, 0}},   // VK_RSHIFT
                {0xE6, {0xE038, 0xA5, 0}},   // VK_RMENU
                {0xE7, {0xE05C, 0x5C, 0}},   // VK_RWIN
            };
        } // namespace

        KeyMapping mapHidUsage(uint32_t usage) noexcept
        {
            for (const auto& row : kKeyRows)
            {
                if (row.usage == usage)
                {
                    return row.map;
                }
            }
            return {};
        }

        uint32_t toGameinputKind(platform::InputDeviceKind kind) noexcept
        {
            switch (kind)
            {
            case platform::InputDeviceKind::keyboard: return kKindKeyboard;
            case platform::InputDeviceKind::mouse: return kKindMouse;
            case platform::InputDeviceKind::gamepad: return kKindGamepad;
            }
            return kKindUnknown;
        }

        platform::InputKindMask toHostKinds(uint32_t gameinput_kinds) noexcept
        {
            platform::InputKindMask mask = 0;
            if (gameinput_kinds & kKindKeyboard)
            {
                mask |= platform::inputKindBit(platform::InputDeviceKind::keyboard);
            }
            if (gameinput_kinds & kKindMouse)
            {
                mask |= platform::inputKindBit(platform::InputDeviceKind::mouse);
            }
            if (gameinput_kinds & kKindGamepad)
            {
                mask |= platform::inputKindBit(platform::InputDeviceKind::gamepad);
            }
            return mask;
        }

        GamepadState toGamepadState(const platform::GamepadState& s) noexcept
        {
            struct BitPair
            {
                uint32_t host;
                uint32_t gi;
            };
            static constexpr BitPair kButtons[] = {
                {platform::gamepad_menu, kGamepadMenu},
                {platform::gamepad_view, kGamepadView},
                {platform::gamepad_a, kGamepadA},
                {platform::gamepad_b, kGamepadB},
                {platform::gamepad_x, kGamepadX},
                {platform::gamepad_y, kGamepadY},
                {platform::gamepad_dpad_up, kGamepadDPadUp},
                {platform::gamepad_dpad_down, kGamepadDPadDown},
                {platform::gamepad_dpad_left, kGamepadDPadLeft},
                {platform::gamepad_dpad_right, kGamepadDPadRight},
                {platform::gamepad_left_shoulder, kGamepadLeftShoulder},
                {platform::gamepad_right_shoulder, kGamepadRightShoulder},
                {platform::gamepad_left_stick, kGamepadLeftThumbstick},
                {platform::gamepad_right_stick, kGamepadRightThumbstick},
            };
            // The guide button is not part of GameInputGamepadButtons (the system owns it).
            GamepadState out{};
            for (const auto& b : kButtons)
            {
                if (s.buttons & b.host)
                {
                    out.buttons |= b.gi;
                }
            }
            out.left_trigger = s.left_trigger;
            out.right_trigger = s.right_trigger;
            out.left_thumbstick_x = s.left_x;
            out.left_thumbstick_y = s.left_y;
            out.right_thumbstick_x = s.right_x;
            out.right_thumbstick_y = s.right_y;
            return out;
        }

        MouseState toMouseState(const platform::MouseState& s) noexcept
        {
            MouseState out{};
            if (s.buttons & platform::mouse_left) out.buttons |= kMouseLeftButton;
            if (s.buttons & platform::mouse_right) out.buttons |= kMouseRightButton;
            if (s.buttons & platform::mouse_middle) out.buttons |= kMouseMiddleButton;
            if (s.buttons & platform::mouse_x1) out.buttons |= kMouseButton4;
            if (s.buttons & platform::mouse_x2) out.buttons |= kMouseButton5;
            out.position_x = s.position_x;
            out.position_y = s.position_y;
            out.wheel_x = s.wheel_x;
            out.wheel_y = s.wheel_y;
            return out;
        }

        uint32_t keyCount(const platform::KeyboardState& s) noexcept
        {
            uint32_t n = 0;
            for (size_t usage = 0; usage < s.pressed.size(); ++usage)
            {
                if (s.pressed.test(usage) && mapHidUsage(static_cast<uint32_t>(usage)).scan_code != 0)
                {
                    ++n;
                }
            }
            return n;
        }

        uint32_t toKeyStates(const platform::KeyboardState& s, KeyState* out, uint32_t capacity) noexcept
        {
            uint32_t n = 0;
            for (size_t usage = 0; usage < s.pressed.size() && n < capacity; ++usage)
            {
                if (!s.pressed.test(usage))
                {
                    continue;
                }
                const KeyMapping m = mapHidUsage(static_cast<uint32_t>(usage));
                if (m.scan_code == 0)
                {
                    continue;
                }
                out[n++] = KeyState{m.scan_code, static_cast<uint8_t>(m.code_point), m.virtual_key, false};
            }
            return n;
        }
    } // namespace gi

    namespace
    {
        using SelfT = HleObject*;

        constexpr Hresult kHrDeviceDisconnected = static_cast<Hresult>(0x838A0001);
        constexpr Hresult kHrDeviceNotFound = static_cast<Hresult>(0x838A0002);
        constexpr Hresult kHrReadingNotFound = static_cast<Hresult>(0x838A0003);
        constexpr Hresult kHrReferenceReadingTooOld = static_cast<Hresult>(0x838A0004);

        constexpr Guid kIidUnknown = {0x00000000, 0x0000, 0x0000, {0xC0, 0, 0, 0, 0, 0, 0, 0x46}};
        constexpr Guid kIidGameInputReading = {0x2156947A, 0xE1FA, 0x4DE0, {0xA3, 0x0B, 0xD8, 0x12, 0x93, 0x1D, 0xBD, 0x8D}};
        constexpr Guid kIidGameInputDevice = {0x31DD86FB, 0x4C1B, 0x408A, {0x86, 0x8F, 0x43, 0x9B, 0x3C, 0xD4, 0x71, 0x25}};

        using DeviceCallbackFn = void(AME_WINABI*)(uint64_t token, void* context, void* device, uint64_t timestamp,
                                                     uint32_t current_status, uint32_t previous_status);

        void logStubOnce(std::atomic<bool>& logged, const char* what)
        {
            if (!logged.exchange(true))
            {
                AME_LOG_WARN("gameinput", "%s is not implemented", what);
            }
        }

        // IGameInputDevice. Device objects live for the whole process, like the console's, and are re-bound to
        // the host device when the same controller reconnects (same vendor/product/name).
        struct GiDevice
        {
            HleObject com{};
            std::atomic<uint32_t> host_id{};
            platform::InputDeviceKind kind{};
            gi::DeviceInfo info{};
            gi::KeyboardInfo keyboard{};
            gi::MouseInfo mouse{};
            gi::GamepadInfo gamepad{};
            gi::GiString display_name{};
            std::string name{};
        };

        // IGameInputReading: an immutable copy of one hub snapshot, reference counted like the real one.
        struct GiReading
        {
            HleObject com{};
            std::atomic<uint32_t> refs{1};
            GiDevice* device{};
            platform::InputSnapshot snap{};
        };

        struct DeviceCallback
        {
            uint64_t token{};
            GiDevice* device_filter{};
            uint32_t kind_filter{};
            uint32_t status_filter{};
            void* context{};
            DeviceCallbackFn fn{};
            bool stopped{false};
            // The thread running this callback right now, if any. The dispatcher and a blocking enumeration on the
            // registering thread can run different callbacks at once, so this is per callback.
            std::thread::id invoking{};
            // Status last reported per device; a callback fires when the masked status changes.
            std::unordered_map<GiDevice*, uint32_t> reported{};
        };

        struct GameinputState
        {
            std::mutex mutex{};
            std::vector<std::unique_ptr<GiDevice>> devices{};

            std::mutex callback_mutex{};
            std::condition_variable callback_cv{};
            std::vector<std::shared_ptr<DeviceCallback>> callbacks{};
            // Callbacks in their blocking enumeration: not dispatched yet, but Stop/Unregister reach them.
            std::vector<std::shared_ptr<DeviceCallback>> enumerating{};
            bool dispatcher_running{false};
            bool shutting_down{false};
            bool rescan{false};
        };

        GameinputState& state()
        {
            static GameinputState s;
            return s;
        }

        std::atomic<uint64_t>& nextToken()
        {
            static std::atomic<uint64_t> token{1};
            return token;
        }

        platform::InputHub* hub() noexcept
        {
            return environment().input;
        }

        const uint64_t* deviceVtable();
        const uint64_t* readingVtable();

        uint32_t deviceStatus(const GiDevice& d)
        {
            auto* h = hub();
            const auto desc = h ? h->device(d.host_id.load(std::memory_order_acquire)) : std::nullopt;
            if (!desc || !desc->connected)
            {
                return gi::kDeviceNoStatus;
            }
            uint32_t status = gi::kDeviceConnected | gi::kDeviceInputEnabled;
            if (desc->has_rumble)
            {
                status |= gi::kDeviceOutputEnabled;
            }
            return status;
        }

        void fillDevice(GiDevice& d, const platform::InputDeviceDesc& desc)
        {
            d.com = HleObject{deviceVtable(), "IGameInputDevice"};
            d.kind = desc.kind;
            d.name = desc.name;
            d.display_name = gi::GiString{static_cast<uint32_t>(d.name.size()), static_cast<uint32_t>(d.name.size()),
                                           d.name.c_str()};

            gi::DeviceInfo& info = d.info;
            info.info_size = sizeof(gi::DeviceInfo);
            info.vendor_id = desc.vendor_id;
            info.product_id = desc.product_id;
            info.hardware_version = gi::Version{1, 0, 0, 0};
            info.firmware_version = gi::Version{1, 0, 0, 0};
            // A stable per-object id: tag, kind and object index, so FindDeviceFromId round-trips.
            const char tag[4] = {'A', 'M', 'E', 'G'};
            std::memcpy(info.device_id.value, tag, sizeof(tag));
            info.device_id.value[4] = static_cast<uint8_t>(desc.kind);
            std::memcpy(info.device_id.value + 8, &desc.vendor_id, sizeof(desc.vendor_id));
            std::memcpy(info.device_id.value + 10, &desc.product_id, sizeof(desc.product_id));
            const uint64_t object_index = state().devices.size();
            std::memcpy(info.device_id.value + 16, &object_index, sizeof(object_index));
            info.device_root_id = info.device_id;
            info.supported_input = gi::toGameinputKind(desc.kind);
            info.display_name = &d.display_name;

            switch (desc.kind)
            {
            case platform::InputDeviceKind::keyboard:
                info.device_family = gi::kFamilyHid;
                info.usage_info = gi::Usage{0x01, 0x06};
                d.keyboard = gi::KeyboardInfo{gi::kAnsiKeyboard, 0x00000409, 104, 12, 6, 0, 0, nullptr};
                info.keyboard = &d.keyboard;
                break;
            case platform::InputDeviceKind::mouse:
                info.device_family = gi::kFamilyHid;
                info.usage_info = gi::Usage{0x01, 0x02};
                d.mouse = gi::MouseInfo{gi::kMouseLeftButton | gi::kMouseRightButton | gi::kMouseMiddleButton |
                                             gi::kMouseButton4 | gi::kMouseButton5,
                                         1000, 800, true, true};
                info.mouse = &d.mouse;
                break;
            case platform::InputDeviceKind::gamepad:
                info.device_family = gi::kFamilyXboxOne;
                info.usage_info = gi::Usage{0x01, 0x05};
                if (desc.has_rumble)
                {
                    info.supported_rumble_motors = gi::kRumbleLowFrequency | gi::kRumbleHighFrequency;
                }
                if (desc.has_trigger_rumble)
                {
                    info.supported_rumble_motors |= gi::kRumbleLeftTrigger | gi::kRumbleRightTrigger;
                }
                d.gamepad = gi::GamepadInfo{gi::kLabelXboxMenu,         gi::kLabelXboxView,
                                             gi::kLabelXboxA,            gi::kLabelXboxB,
                                             gi::kLabelXboxX,            gi::kLabelXboxY,
                                             gi::kLabelXboxDPadUp,       gi::kLabelXboxDPadDown,
                                             gi::kLabelXboxDPadLeft,     gi::kLabelXboxDPadRight,
                                             gi::kLabelXboxLeftShoulder, gi::kLabelXboxRightShoulder,
                                             gi::kLabelXboxLeftStickButton, gi::kLabelXboxRightStickButton};
                info.gamepad = &d.gamepad;
                break;
            }
        }

        // Caller holds state().mutex.
        GiDevice* deviceForHostLocked(const platform::InputDeviceDesc& desc)
        {
            auto& st = state();
            for (auto& d : st.devices)
            {
                if (d->host_id.load(std::memory_order_relaxed) == desc.id)
                {
                    return d.get();
                }
            }
            if (!desc.connected)
            {
                return nullptr;
            }
            for (auto& d : st.devices)
            {
                if (d->kind == desc.kind && d->name == desc.name && d->info.vendor_id == desc.vendor_id &&
                    d->info.product_id == desc.product_id && deviceStatus(*d) == gi::kDeviceNoStatus)
                {
                    d->host_id.store(desc.id, std::memory_order_release);
                    return d.get();
                }
            }
            auto d = std::make_unique<GiDevice>();
            fillDevice(*d, desc);
            d->host_id.store(desc.id, std::memory_order_release);
            st.devices.push_back(std::move(d));
            return st.devices.back().get();
        }

        GiDevice* deviceForHost(uint32_t host_id)
        {
            auto* h = hub();
            const auto desc = h ? h->device(host_id) : std::nullopt;
            if (!desc)
            {
                return nullptr;
            }
            std::lock_guard lock(state().mutex);
            return deviceForHostLocked(*desc);
        }

        // Every device object for a currently connected host device, created on first sight.
        std::vector<GiDevice*> connectedDevices()
        {
            std::vector<GiDevice*> out;
            auto* h = hub();
            if (!h)
            {
                return out;
            }
            const auto descs = h->devices();
            std::lock_guard lock(state().mutex);
            for (const auto& desc : descs)
            {
                if (desc.connected)
                {
                    if (auto* d = deviceForHostLocked(desc))
                    {
                        out.push_back(d);
                    }
                }
            }
            return out;
        }

        std::vector<GiDevice*> allDevices()
        {
            connectedDevices();
            std::lock_guard lock(state().mutex);
            std::vector<GiDevice*> out;
            for (auto& d : state().devices)
            {
                out.push_back(d.get());
            }
            return out;
        }

        // Guest pointers are only trusted once they are found in the device list.
        GiDevice* asDevice(void* p)
        {
            if (!p)
            {
                return nullptr;
            }
            std::lock_guard lock(state().mutex);
            for (auto& d : state().devices)
            {
                if (static_cast<void*>(d.get()) == p)
                {
                    return d.get();
                }
            }
            return nullptr;
        }

        GiReading* asReading(void* p)
        {
            auto* r = static_cast<GiReading*>(p);
            return r && r->com.vtable == readingVtable() ? r : nullptr;
        }

        Hresult handOutReading(const std::optional<platform::InputSnapshot>& snap, void** out)
        {
            if (!snap)
            {
                return kHrReadingNotFound;
            }
            auto* r = new GiReading{};
            r->com = HleObject{readingVtable(), "IGameInputReading"};
            r->device = deviceForHost(snap->device);
            r->snap = *snap;
            *out = r;
            return kHrOk;
        }

        // Resolves the optional device filter: 0 = any device. False with `hr` set when the filter is unusable.
        bool resolveDeviceFilter(void* device, uint32_t& host_id, Hresult& hr)
        {
            host_id = 0;
            if (!device)
            {
                return true;
            }
            auto* d = asDevice(device);
            if (!d)
            {
                hr = kHrInvalidArg;
                return false;
            }
            if (deviceStatus(*d) == gi::kDeviceNoStatus)
            {
                hr = kHrDeviceDisconnected;
                return false;
            }
            host_id = d->host_id.load(std::memory_order_acquire);
            return true;
        }

        Hresult AME_WINABI reading_query_interface(SelfT self, const Guid* iid, void** out);

        uint32_t AME_WINABI reading_add_ref(SelfT self)
        {
            return reinterpret_cast<GiReading*>(self)->refs.fetch_add(1, std::memory_order_relaxed) + 1;
        }

        uint32_t AME_WINABI reading_release(SelfT self)
        {
            auto* r = reinterpret_cast<GiReading*>(self);
            const uint32_t left = r->refs.fetch_sub(1, std::memory_order_acq_rel) - 1;
            if (left == 0)
            {
                delete r;
            }
            return left;
        }

        Hresult AME_WINABI reading_query_interface(SelfT self, const Guid* iid, void** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            if (iid && (*iid == kIidUnknown || *iid == kIidGameInputReading))
            {
                reading_add_ref(self);
                *out = self;
                return kHrOk;
            }
            *out = nullptr;
            return kHrNoInterface;
        }

        const GiReading& reading(SelfT self)
        {
            return *reinterpret_cast<const GiReading*>(self);
        }

        uint32_t AME_WINABI reading_get_input_kind(SelfT self)
        {
            return gi::toGameinputKind(reading(self).snap.kind);
        }

        uint64_t AME_WINABI reading_get_sequence_number(SelfT self, uint32_t kind)
        {
            const auto& r = reading(self);
            return (kind & gi::toGameinputKind(r.snap.kind)) ? r.snap.sequence : 0;
        }

        // Input timestamps as the title sees them: in guest time, which stands still while the runtime pauses it,
        // so they stay comparable with its QueryPerformanceCounter. A reading taken before a pause ends up shifted
        // by the whole pause; history is only half a second.
        uint64_t guestInputUs(uint64_t host_us)
        {
            const auto lag_us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(nt::guestTimeLag()).count());
            return host_us - std::min(host_us, lag_us);
        }

        uint64_t AME_WINABI reading_get_timestamp(SelfT self)
        {
            return guestInputUs(reading(self).snap.timestamp_us);
        }

        void AME_WINABI reading_get_device(SelfT self, void** device)
        {
            if (device)
            {
                *device = reading(self).device;
            }
        }

        bool AME_WINABI reading_get_raw_report(SelfT, void** report)
        {
            if (report)
            {
                *report = nullptr;
            }
            return false;
        }

        uint32_t AME_WINABI reading_zero_count(SelfT)
        {
            return 0;
        }

        uint32_t AME_WINABI reading_zero_array(SelfT, uint32_t, void*)
        {
            return 0;
        }

        uint32_t AME_WINABI reading_get_key_count(SelfT self)
        {
            const auto& r = reading(self);
            return r.snap.kind == platform::InputDeviceKind::keyboard ? gi::keyCount(r.snap.keyboard) : 0;
        }

        uint32_t AME_WINABI reading_get_key_state(SelfT self, uint32_t count, gi::KeyState* states)
        {
            const auto& r = reading(self);
            if (!states || r.snap.kind != platform::InputDeviceKind::keyboard)
            {
                return 0;
            }
            return gi::toKeyStates(r.snap.keyboard, states, count);
        }

        bool AME_WINABI reading_get_mouse_state(SelfT self, gi::MouseState* state)
        {
            const auto& r = reading(self);
            if (!state || r.snap.kind != platform::InputDeviceKind::mouse)
            {
                return false;
            }
            *state = gi::toMouseState(r.snap.mouse);
            return true;
        }

        bool AME_WINABI reading_get_gamepad_state(SelfT self, gi::GamepadState* state)
        {
            const auto& r = reading(self);
            if (!state || r.snap.kind != platform::InputDeviceKind::gamepad)
            {
                return false;
            }
            *state = gi::toGamepadState(r.snap.gamepad);
            AME_HLE_TRACE("IGameInputReading::GetGamepadState", r.snap.device, state->buttons,
                          "IGameInputReading::GetGamepadState(device %u) buttons 0x%X", r.snap.device,
                          state->buttons);
            return true;
        }

        // Motion, arcade stick, flight stick, racing wheel, UI navigation: no host device reports them.
        bool AME_WINABI readingNoState(SelfT, void*)
        {
            return false;
        }

        const uint64_t* readingVtable()
        {
            // IGameInputReading method order (GameInput.h).
            static const auto table = [] {
                auto t = makeVtable<25>();
                t[0] = entryAddr<&reading_query_interface>();
                t[1] = entryAddr<&reading_add_ref>();
                t[2] = entryAddr<&reading_release>();
                t[3] = entryAddr<&reading_get_input_kind>();
                t[4] = entryAddr<&reading_get_sequence_number>();
                t[5] = entryAddr<&reading_get_timestamp>();
                t[6] = entryAddr<&reading_get_device>();
                t[7] = entryAddr<&reading_get_raw_report>();
                t[8] = entryAddr<&reading_zero_count>();  // GetControllerAxisCount
                t[9] = entryAddr<&reading_zero_array>();  // GetControllerAxisState
                t[10] = entryAddr<&reading_zero_count>(); // GetControllerButtonCount
                t[11] = entryAddr<&reading_zero_array>(); // GetControllerButtonState
                t[12] = entryAddr<&reading_zero_count>(); // GetControllerSwitchCount
                t[13] = entryAddr<&reading_zero_array>(); // GetControllerSwitchState
                t[14] = entryAddr<&reading_get_key_count>();
                t[15] = entryAddr<&reading_get_key_state>();
                t[16] = entryAddr<&reading_get_mouse_state>();
                t[17] = entryAddr<&reading_zero_count>(); // GetTouchCount
                t[18] = entryAddr<&reading_zero_array>(); // GetTouchState
                t[19] = entryAddr<&readingNoState>();   // GetMotionState
                t[20] = entryAddr<&readingNoState>();   // GetArcadeStickState
                t[21] = entryAddr<&readingNoState>();   // GetFlightStickState
                t[22] = entryAddr<&reading_get_gamepad_state>();
                t[23] = entryAddr<&readingNoState>();   // GetRacingWheelState
                t[24] = entryAddr<&readingNoState>();   // GetUiNavigationState
                return t;
            }();
            return table.data();
        }

        GiDevice& device(SelfT self)
        {
            return *reinterpret_cast<GiDevice*>(self);
        }

        Hresult AME_WINABI device_query_interface(SelfT self, const Guid* iid, void** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            if (iid && (*iid == kIidUnknown || *iid == kIidGameInputDevice))
            {
                *out = self;
                return kHrOk;
            }
            *out = nullptr;
            return kHrNoInterface;
        }

        const gi::DeviceInfo* AME_WINABI device_get_device_info(SelfT self)
        {
            return &device(self).info;
        }

        uint32_t AME_WINABI device_get_device_status(SelfT self)
        {
            return deviceStatus(device(self));
        }

        void AME_WINABI device_get_battery_state(SelfT, gi::BatteryState* state)
        {
            if (state)
            {
                *state = gi::BatteryState{0.0f, 0.0f, 0.0f, 0.0f, gi::kBatteryUnknown};
            }
        }

        // The devices expose no force feedback or haptic motors (counts are 0), so every motor index is invalid.
        Hresult AME_WINABI device_create_force_feedback_effect(SelfT, uint32_t, const void*, void** effect)
        {
            if (effect)
            {
                *effect = nullptr;
            }
            return kHrInvalidArg;
        }

        bool AME_WINABI device_is_force_feedback_motor_powered_on(SelfT, uint32_t)
        {
            return false;
        }

        void AME_WINABI device_set_force_feedback_motor_gain(SelfT, uint32_t, float) {}

        Hresult AME_WINABI device_set_haptic_motor_state(SelfT, uint32_t, const void*)
        {
            return kHrInvalidArg;
        }

        void AME_WINABI device_set_rumble_state(SelfT self, const gi::RumbleParams* params)
        {
            auto& d = device(self);
            auto* h = hub();
            if (!h || d.kind != platform::InputDeviceKind::gamepad)
            {
                return;
            }
            platform::RumbleState rumble{};
            if (params)
            {
                rumble = platform::RumbleState{params->low_frequency, params->high_frequency, params->left_trigger,
                                                params->right_trigger};
            }
            h->requestRumble(d.host_id.load(std::memory_order_acquire), rumble);
        }

        void AME_WINABI device_set_input_synchronization_state(SelfT, bool) {}

        void AME_WINABI device_noop(SelfT) {}

        Hresult AME_WINABI device_raw_report_unsupported(SelfT, uint64_t, uint64_t, void** report)
        {
            static std::atomic<bool> logged{false};
            logStubOnce(logged, "IGameInputDevice raw device reports");
            if (report)
            {
                *report = nullptr;
            }
            return kHrNotImpl;
        }

        Hresult AME_WINABI device_raw_feature_unsupported(SelfT, void*)
        {
            static std::atomic<bool> logged{false};
            logStubOnce(logged, "IGameInputDevice::SetRawDeviceFeature/SendRawDeviceOutput");
            return kHrNotImpl;
        }

        Hresult AME_WINABI device_send_raw_output_with_response(SelfT, void*, void** response)
        {
            static std::atomic<bool> logged{false};
            logStubOnce(logged, "IGameInputDevice::SendRawDeviceOutputWithResponse");
            if (response)
            {
                *response = nullptr;
            }
            return kHrNotImpl;
        }

        Hresult AME_WINABI device_execute_raw_io_control(SelfT, uint32_t, size_t, const void*, size_t, void*,
                                                         size_t* output_size)
        {
            static std::atomic<bool> logged{false};
            logStubOnce(logged, "IGameInputDevice::ExecuteRawDeviceIoControl");
            if (output_size)
            {
                *output_size = 0;
            }
            return kHrNotImpl;
        }

        bool AME_WINABI device_acquire_exclusive_raw_access(SelfT, uint64_t)
        {
            return false;
        }

        const uint64_t* deviceVtable()
        {
            // IGameInputDevice method order (GameInput.h).
            static const auto table = [] {
                auto t = makeVtable<22>();
                t[0] = entryAddr<&device_query_interface>();
                t[3] = entryAddr<&device_get_device_info>();
                t[4] = entryAddr<&device_get_device_status>();
                t[5] = entryAddr<&device_get_battery_state>();
                t[6] = entryAddr<&device_create_force_feedback_effect>();
                t[7] = entryAddr<&device_is_force_feedback_motor_powered_on>();
                t[8] = entryAddr<&device_set_force_feedback_motor_gain>();
                t[9] = entryAddr<&device_set_haptic_motor_state>();
                t[10] = entryAddr<&device_set_rumble_state>();
                t[11] = entryAddr<&device_set_input_synchronization_state>();
                t[12] = entryAddr<&device_noop>(); // SendInputSynchronizationHint
                t[13] = entryAddr<&device_noop>(); // PowerOff
                t[14] = entryAddr<&device_raw_report_unsupported>(); // CreateRawDeviceReport(id, kind, out)
                t[15] = entryAddr<&device_raw_report_unsupported>(); // GetRawDeviceFeature(id, out)
                t[16] = entryAddr<&device_raw_feature_unsupported>(); // SetRawDeviceFeature
                t[17] = entryAddr<&device_raw_feature_unsupported>(); // SendRawDeviceOutput
                t[18] = entryAddr<&device_send_raw_output_with_response>();
                t[19] = entryAddr<&device_execute_raw_io_control>();
                t[20] = entryAddr<&device_acquire_exclusive_raw_access>();
                t[21] = entryAddr<&device_noop>(); // ReleaseExclusiveRawDeviceAccess
                return t;
            }();
            return table.data();
        }

        bool callbackWants(const DeviceCallback& cb, const GiDevice& d)
        {
            if (cb.device_filter && cb.device_filter != &d)
            {
                return false;
            }
            return (cb.kind_filter == gi::kKindUnknown) || (d.info.supported_input & cb.kind_filter) != 0;
        }

        // Invokes `cb` for every device whose filtered status differs from what it last reported. Called on the
        // dispatcher thread, or on the registering thread for blocking enumeration.
        void deliverDeviceChanges(const std::shared_ptr<DeviceCallback>& cb, const std::vector<GiDevice*>& devices)
        {
            auto& st = state();
            for (GiDevice* d : devices)
            {
                const uint32_t status = deviceStatus(*d);
                uint32_t previous = 0;
                {
                    std::lock_guard lock(st.callback_mutex);
                    if (cb->stopped)
                    {
                        return;
                    }
                    if (!callbackWants(*cb, *d))
                    {
                        continue;
                    }
                    auto [it, inserted] = cb->reported.try_emplace(d, gi::kDeviceNoStatus);
                    previous = it->second;
                    if (((previous ^ status) & cb->status_filter) == 0)
                    {
                        it->second = status;
                        continue;
                    }
                    it->second = status;
                    cb->invoking = std::this_thread::get_id();
                }
                AME_LOG_DEBUG("gameinput", "Device callback %llu: %s (kind 0x%X) status 0x%X -> 0x%X",
                              static_cast<unsigned long long>(cb->token), d->name.c_str(), d->info.supported_input,
                              previous, status);
                callGuest(cb->fn, cb->token, cb->context, static_cast<void*>(d),
                          guestInputUs(platform::inputTimestampUs()), status, previous);
                {
                    std::lock_guard lock(st.callback_mutex);
                    cb->invoking = {};
                }
                st.callback_cv.notify_all();
            }
        }

        uint64_t AME_WINABI dispatcher_main(void*)
        {
            auto& st = state();
            uint64_t generation = ~0ull;
            for (;;)
            {
                std::vector<std::shared_ptr<DeviceCallback>> callbacks;
                {
                    std::lock_guard lock(st.callback_mutex);
                    if (st.shutting_down)
                    {
                        break;
                    }
                    st.rescan = false;
                    callbacks = st.callbacks;
                }
                auto* h = hub();
                const uint64_t seen = h ? h->deviceGeneration() : 0;
                if (seen != generation || !callbacks.empty())
                {
                    const auto devices = allDevices();
                    for (const auto& cb : callbacks)
                    {
                        deliverDeviceChanges(cb, devices);
                    }
                    generation = seen;
                }
                {
                    std::lock_guard lock(st.callback_mutex);
                    if (st.shutting_down)
                    {
                        break;
                    }
                    if (st.rescan)
                    {
                        continue;
                    }
                }
                if (h)
                {
                    h->waitDeviceChange(generation, std::chrono::milliseconds(250));
                }
                else
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(250));
                }
            }
            {
                std::lock_guard lock(st.callback_mutex);
                st.dispatcher_running = false;
            }
            st.callback_cv.notify_all();
            return 0;
        }

        // Caller holds callback_mutex.
        void ensureDispatcherLocked()
        {
            auto& st = state();
            if (st.dispatcher_running || st.shutting_down)
            {
                return;
            }
            st.dispatcher_running = true;
            const auto& starter = environment().start_guest_thread;
            bool started = false;
            if (starter)
            {
                started = starter(entryFn<&dispatcher_main>(), nullptr);
            }
            else
            {
                std::thread(entryFn<&dispatcher_main>(), nullptr).detach();
                started = true;
            }
            if (!started)
            {
                st.dispatcher_running = false;
                AME_LOG_ERROR("gameinput", "Failed to start the device callback thread");
            }
        }

        void wakeDispatcher()
        {
            {
                std::lock_guard lock(state().callback_mutex);
                state().rescan = true;
            }
            if (auto* h = hub())
            {
                h->wakeWaiters();
            }
        }

        uint64_t AME_WINABI gi_get_current_timestamp(SelfT)
        {
            return guestInputUs(platform::inputTimestampUs());
        }

        Hresult AME_WINABI gi_get_current_reading(SelfT, uint32_t kind, void* device, void** reading)
        {
            if (!reading)
            {
                return kHrPointer;
            }
            *reading = nullptr;
            auto* h = hub();
            uint32_t host_id = 0;
            Hresult hr = kHrOk;
            if (!resolveDeviceFilter(device, host_id, hr))
            {
                return hr;
            }
            if (!h)
            {
                return kHrReadingNotFound;
            }
            hr = handOutReading(h->current(gi::toHostKinds(kind), host_id), reading);
            AME_HLE_TRACE("IGameInput::GetCurrentReading", (static_cast<uint64_t>(kind) << 32) ^ host_id,
                          static_cast<uint32_t>(hr), "IGameInput::GetCurrentReading(kind 0x%X, device %p) -> 0x%08X",
                          kind, device, static_cast<uint32_t>(hr));
            return hr;
        }

        Hresult stepReading(void* reference, uint32_t kind, void* device, void** reading, bool forward)
        {
            if (!reading)
            {
                return kHrPointer;
            }
            *reading = nullptr;
            const auto* ref = asReading(reference);
            if (!ref)
            {
                return kHrInvalidArg;
            }
            uint32_t host_id = 0;
            Hresult hr = kHrOk;
            if (!resolveDeviceFilter(device, host_id, hr))
            {
                return hr;
            }
            auto* h = hub();
            if (!h)
            {
                return kHrReadingNotFound;
            }
            if (!h->inHistory(ref->snap.device, ref->snap.sequence))
            {
                return kHrReferenceReadingTooOld;
            }
            const auto kinds = gi::toHostKinds(kind);
            hr = handOutReading(forward ? h->next(ref->snap.sequence, kinds, host_id)
                                          : h->previous(ref->snap.sequence, kinds, host_id),
                                  reading);
            AME_HLE_TRACE(forward ? "IGameInput::GetNextReading" : "IGameInput::GetPreviousReading",
                          (static_cast<uint64_t>(kind) << 32) ^ host_id, static_cast<uint32_t>(hr),
                          "IGameInput::Get%sReading(kind 0x%X, device %p) -> 0x%08X", forward ? "Next" : "Previous",
                          kind, device, static_cast<uint32_t>(hr));
            return hr;
        }

        Hresult AME_WINABI gi_get_next_reading(SelfT, void* reference, uint32_t kind, void* device, void** reading)
        {
            return stepReading(reference, kind, device, reading, true);
        }

        Hresult AME_WINABI gi_get_previous_reading(SelfT, void* reference, uint32_t kind, void* device,
                                                   void** reading)
        {
            return stepReading(reference, kind, device, reading, false);
        }

        // GetTemporalReading, FindDeviceFromObject, FindDeviceFromPlatformHandle and EnableOemDeviceSupport were
        // never implemented in GameInput v0 and return E_NOTIMPL (igameinput_gettemporalreading.md etc.).
        Hresult AME_WINABI gi_get_temporal_reading(SelfT, uint64_t /*timestamp*/, void* /*device*/, void** reading)
        {
            if (reading)
            {
                *reading = nullptr;
            }
            return kHrNotImpl;
        }

        Hresult handOutToken(uint64_t* token)
        {
            if (token)
            {
                *token = nextToken().fetch_add(1);
            }
            return kHrOk;
        }

        Hresult AME_WINABI gi_register_reading_callback(SelfT, void*, uint32_t, float, void*, void*, uint64_t* token)
        {
            static std::atomic<bool> logged{false};
            logStubOnce(logged, "IGameInput::RegisterReadingCallback (callbacks never fire)");
            return handOutToken(token);
        }

        Hresult AME_WINABI gi_register_device_callback(SelfT, void* device, uint32_t kind, uint32_t status_filter,
                                                       uint32_t enumeration, void* context, void* callback,
                                                       uint64_t* token)
        {
            if (token)
            {
                *token = 0;
            }
            if (!callback || enumeration > gi::kBlockingEnumeration)
            {
                return kHrInvalidArg;
            }
            GiDevice* filter = nullptr;
            if (device && !(filter = asDevice(device)))
            {
                return kHrInvalidArg;
            }
            auto cb = std::make_shared<DeviceCallback>();
            cb->token = nextToken().fetch_add(1);
            AME_LOG_DEBUG("gameinput",
                          "IGameInput::RegisterDeviceCallback(device %p, kind 0x%X, status 0x%X, enumeration %u) -> "
                          "token %llu",
                          device, kind, status_filter, enumeration, static_cast<unsigned long long>(cb->token));
            cb->device_filter = filter;
            cb->kind_filter = kind;
            cb->status_filter = status_filter;
            cb->context = context;
            cb->fn = reinterpret_cast<DeviceCallbackFn>(callback);

            const auto devices = allDevices();
            if (enumeration == gi::kNoEnumeration)
            {
                for (GiDevice* d : devices)
                {
                    cb->reported[d] = deviceStatus(*d);
                }
            }
            auto& st = state();
            if (enumeration == gi::kBlockingEnumeration)
            {
                {
                    std::lock_guard lock(st.callback_mutex);
                    st.enumerating.push_back(cb);
                }
                deliverDeviceChanges(cb, devices);
            }

            {
                std::lock_guard lock(st.callback_mutex);
                std::erase(st.enumerating, cb);
                // A callback can stop or unregister itself from its blocking enumeration (it is handed its token).
                if (!cb->stopped)
                {
                    st.callbacks.push_back(cb);
                }
                // Hot-plug only happens through the hub; without one there is nothing to watch.
                if (hub())
                {
                    ensureDispatcherLocked();
                }
            }
            if (enumeration == gi::kAsyncEnumeration)
            {
                wakeDispatcher();
            }
            if (token)
            {
                *token = cb->token;
            }
            return kHrOk;
        }

        Hresult AME_WINABI gi_register_simple_callback(SelfT, void*, void*, void*, uint64_t* token)
        {
            static std::atomic<bool> logged{false};
            logStubOnce(logged, "IGameInput::RegisterGuideButtonCallback/RegisterKeyboardLayoutCallback");
            return handOutToken(token);
        }

        // Caller holds callback_mutex. Marks the token's callback stopped and returns it.
        std::shared_ptr<DeviceCallback> stopCallbackLocked(GameinputState& st, uint64_t token)
        {
            for (const auto* list : {&st.callbacks, &st.enumerating})
            {
                for (const auto& cb : *list)
                {
                    if (cb->token == token)
                    {
                        cb->stopped = true;
                        return cb;
                    }
                }
            }
            return nullptr;
        }

        void AME_WINABI gi_stop_callback(SelfT, uint64_t token)
        {
            auto& st = state();
            std::lock_guard lock(st.callback_mutex);
            (void)stopCallbackLocked(st, token);
        }

        bool AME_WINABI gi_unregister_callback(SelfT, uint64_t token, uint64_t timeout_us)
        {
            auto& st = state();
            std::unique_lock lock(st.callback_mutex);
            const auto cb = stopCallbackLocked(st, token);
            std::erase_if(st.callbacks, [&](const auto& c) { return c->token == token; });
            // Wait for an in-flight invocation unless we are inside it (a callback unregistering itself).
            if (!cb || cb->invoking == std::thread::id{} || cb->invoking == std::this_thread::get_id())
            {
                return true;
            }
            auto done = [&] { return cb->invoking == std::thread::id{}; };
            if (timeout_us == ~0ull)
            {
                st.callback_cv.wait(lock, done);
                return true;
            }
            return st.callback_cv.wait_for(lock, std::chrono::microseconds(timeout_us), done);
        }

        Hresult AME_WINABI gi_create_dispatcher(SelfT, void** dispatcher)
        {
            static std::atomic<bool> logged{false};
            logStubOnce(logged, "IGameInput::CreateDispatcher");
            if (dispatcher)
            {
                *dispatcher = nullptr;
            }
            return kHrNotImpl;
        }

        Hresult AME_WINABI gi_create_aggregate_device(SelfT, uint32_t, void** device)
        {
            static std::atomic<bool> logged{false};
            logStubOnce(logged, "IGameInput::CreateAggregateDevice");
            if (device)
            {
                *device = nullptr;
            }
            return kHrNotImpl;
        }

        Hresult AME_WINABI gi_find_device_from_id(SelfT, const gi::AppLocalDeviceId* id, void** device)
        {
            if (!device)
            {
                return kHrPointer;
            }
            *device = nullptr;
            if (!id)
            {
                return kHrInvalidArg;
            }
            Hresult hr = kHrDeviceNotFound;
            for (GiDevice* d : connectedDevices())
            {
                if (std::memcmp(d->info.device_id.value, id->value, sizeof(id->value)) == 0)
                {
                    *device = d;
                    hr = kHrOk;
                    break;
                }
            }
            AME_HLE_TRACE("IGameInput::FindDeviceFromId", 0, static_cast<uint32_t>(hr),
                          "IGameInput::FindDeviceFromId -> 0x%08X (%p)", static_cast<uint32_t>(hr), *device);
            return hr;
        }

        Hresult AME_WINABI gi_find_device_not_impl(SelfT, const void*, void** device)
        {
            if (device)
            {
                *device = nullptr;
            }
            return kHrNotImpl;
        }

        // PnP strings have no meaning for host devices.
        Hresult AME_WINABI gi_find_device_not_found(SelfT, const void*, void** device)
        {
            if (device)
            {
                *device = nullptr;
            }
            return kHrDeviceNotFound;
        }

        Hresult AME_WINABI gi_enable_oem_device_support(SelfT, uint16_t, uint16_t, uint8_t, uint8_t)
        {
            return kHrNotImpl;
        }

        void AME_WINABI gi_set_focus_policy(SelfT, uint32_t) {}

        HleObject* gameInput()
        {
            // IGameInput method order (GameInput.h).
            static const auto table = [] {
                auto t = makeVtable<22>();
                t[3] = entryAddr<&gi_get_current_timestamp>();
                t[4] = entryAddr<&gi_get_current_reading>();
                t[5] = entryAddr<&gi_get_next_reading>();
                t[6] = entryAddr<&gi_get_previous_reading>();
                t[7] = entryAddr<&gi_get_temporal_reading>();
                t[8] = entryAddr<&gi_register_reading_callback>();
                t[9] = entryAddr<&gi_register_device_callback>();
                t[10] = entryAddr<&gi_register_simple_callback>(); // RegisterGuideButtonCallback
                t[11] = entryAddr<&gi_register_simple_callback>(); // RegisterKeyboardLayoutCallback
                t[12] = entryAddr<&gi_stop_callback>();
                t[13] = entryAddr<&gi_unregister_callback>();
                t[14] = entryAddr<&gi_create_dispatcher>();
                t[15] = entryAddr<&gi_create_aggregate_device>();
                t[16] = entryAddr<&gi_find_device_from_id>();
                t[17] = entryAddr<&gi_find_device_not_impl>(); // FindDeviceFromObject
                t[18] = entryAddr<&gi_find_device_not_impl>(); // FindDeviceFromPlatformHandle
                t[19] = entryAddr<&gi_find_device_not_found>(); // FindDeviceFromPlatformString
                t[20] = entryAddr<&gi_enable_oem_device_support>();
                t[21] = entryAddr<&gi_set_focus_policy>();
                return t;
            }();
            static HleObject obj{table.data(), "IGameInput"};
            return &obj;
        }

        Hresult AME_WINABI hle_gameinput_create(void** out)
        {
            if (!out)
            {
                return kHrPointer;
            }
            *out = gameInput();
            AME_LOG_DEBUG("gameinput", "GameInputCreate -> %p", *out);
            return kHrOk;
        }
    } // namespace

    void gameinputShutdown() noexcept
    {
        auto& st = state();
        std::unique_lock lock(st.callback_mutex);
        st.shutting_down = true;
        st.callbacks.clear();
        if (!st.dispatcher_running)
        {
            return;
        }
        lock.unlock();
        if (auto* h = hub())
        {
            h->wakeWaiters();
        }
        lock.lock();
        if (!st.callback_cv.wait_for(lock, std::chrono::seconds(2), [&] { return !st.dispatcher_running; }))
        {
            AME_LOG_WARN("gameinput", "Device callback thread did not stop within 2 s");
        }
    }

    void registerGameinputExports(HleRegistry& reg)
    {
        // GTA 6 imports GameInputCreate by ordinal 1.
        reg.registerExport("GameInput.dll", "GameInputCreate", entryAddr<&hle_gameinput_create>(), 1);
    }
} // namespace ame::xbox
