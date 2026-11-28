#pragma once

// Host input state shared between the UI thread and guest threads.

#include <array>
#include <bitset>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace ame::platform
{
    enum class InputDeviceKind : uint8_t
    {
        keyboard = 0,
        mouse = 1,
        gamepad = 2,
    };

    // Bit per InputDeviceKind, used to filter readings and devices.
    using InputKindMask = uint32_t;

    constexpr InputKindMask inputKindBit(InputDeviceKind kind) noexcept
    {
        return 1u << static_cast<uint32_t>(kind);
    }

    // Standard (Xbox-layout) gamepad buttons.
    enum GamepadButton : uint32_t
    {
        gamepad_a = 1u << 0,
        gamepad_b = 1u << 1,
        gamepad_x = 1u << 2,
        gamepad_y = 1u << 3,
        gamepad_view = 1u << 4, // back / select
        gamepad_menu = 1u << 5, // start
        gamepad_guide = 1u << 6,
        gamepad_left_shoulder = 1u << 7,
        gamepad_right_shoulder = 1u << 8,
        gamepad_left_stick = 1u << 9,
        gamepad_right_stick = 1u << 10,
        gamepad_dpad_up = 1u << 11,
        gamepad_dpad_down = 1u << 12,
        gamepad_dpad_left = 1u << 13,
        gamepad_dpad_right = 1u << 14,
    };

    struct GamepadState
    {
        uint32_t buttons{};     // GamepadButton bits
        float left_trigger{};   // 0..1
        float right_trigger{};  // 0..1
        float left_x{};         // -1..1, +right
        float left_y{};         // -1..1, +up
        float right_x{};
        float right_y{};

        friend bool operator==(const GamepadState&, const GamepadState&) = default;
    };

    // Pressed keys as USB HID keyboard usages (page 0x07), which is also SDL's scancode numbering.
    struct KeyboardState
    {
        std::bitset<256> pressed{};

        friend bool operator==(const KeyboardState&, const KeyboardState&) = default;
    };

    enum MouseButton : uint32_t
    {
        mouse_left = 1u << 0,
        mouse_right = 1u << 1,
        mouse_middle = 1u << 2,
        mouse_x1 = 1u << 3,
        mouse_x2 = 1u << 4,
    };

    struct MouseState
    {
        uint32_t buttons{}; // MouseButton bits
        int64_t position_x{}; // accumulated relative motion, in mouse counts
        int64_t position_y{};
        int64_t wheel_x{};    // accumulated wheel, WHEEL_DELTA (120) per detent
        int64_t wheel_y{};

        friend bool operator==(const MouseState&, const MouseState&) = default;
    };

    struct InputDeviceDesc
    {
        uint32_t id{}; // assigned by InputHub::connect
        InputDeviceKind kind{};
        std::string name{};
        uint16_t vendor_id{};
        uint16_t product_id{};
        bool has_rumble{};
        bool has_trigger_rumble{};
        bool connected{};
    };

    // One timestamped state of one device. Sequence numbers are hub-wide and strictly increasing, so they order
    // readings across devices.
    struct InputSnapshot
    {
        uint64_t sequence{};
        uint64_t timestamp_us{};
        uint32_t device{};
        InputDeviceKind kind{};
        GamepadState gamepad{};
        KeyboardState keyboard{};
        MouseState mouse{};
    };

    struct RumbleState
    {
        float low_frequency{};
        float high_frequency{};
        float left_trigger{};
        float right_trigger{};

        friend bool operator==(const RumbleState&, const RumbleState&) = default;
    };

    // Microseconds on the monotonic clock every input timestamp uses (GameInput's GetCurrentTimestamp included).
    uint64_t inputTimestampUs() noexcept;

    class InputHub
    {
      public:
        // Readings older than this (relative to the newest one of the same device) are dropped, as GameInput's
        // history keeps about half a second per device. The newest reading of a device is always kept.
        static constexpr uint64_t kHistoryWindowUs = 500'000;
        static constexpr size_t kMaxHistoryPerDevice = 256;

        InputHub() = default;
        InputHub(const InputHub&) = delete;
        InputHub& operator=(const InputHub&) = delete;

        // Producer side (UI thread).
        uint32_t connect(InputDeviceDesc desc);
        void disconnect(uint32_t device);
        void push(uint32_t device, const GamepadState& state);
        void push(uint32_t device, const KeyboardState& state);
        void push(uint32_t device, const MouseState& state);
        // Rumble the title asked for since the last call, one entry per device whose request changed.
        std::vector<std::pair<uint32_t, RumbleState>> takeRumbleRequests();

        // Consumer side (any thread).
        std::vector<InputDeviceDesc> devices() const;
        std::optional<InputDeviceDesc> device(uint32_t id) const;
        // Bumped on every connect/disconnect.
        uint64_t deviceGeneration() const;
        // Blocks until deviceGeneration() != `seen`, the hub is woken, or the timeout expires.
        uint64_t waitDeviceChange(uint64_t seen, std::chrono::milliseconds timeout) const;
        void wakeWaiters();

        // `device` = 0 means any device of a kind in `kinds`.
        std::optional<InputSnapshot> current(InputKindMask kinds, uint32_t device = 0) const;
        std::optional<InputSnapshot> next(uint64_t after_sequence, InputKindMask kinds, uint32_t device = 0) const;
        std::optional<InputSnapshot> previous(uint64_t before_sequence, InputKindMask kinds,
                                               uint32_t device = 0) const;
        // True while `sequence` of `device` is still in the history (GAMEINPUT_E_REFERENCE_READING_TOO_OLD).
        bool inHistory(uint32_t device, uint64_t sequence) const;

        void requestRumble(uint32_t device, const RumbleState& state);

        // Called with every accepted reading and its device, under the hub's lock (InputScriptRecorder).
        using Observer = std::function<void(const InputSnapshot&, const InputDeviceDesc&)>;
        void setObserver(Observer fn);

      private:
        struct DeviceEntry
        {
            InputDeviceDesc desc{};
            std::deque<InputSnapshot> history{};
        };

        void pushLocked(uint32_t device, InputSnapshot snap);
        DeviceEntry* findLocked(uint32_t id);
        const DeviceEntry* findLocked(uint32_t id) const;
        bool matches(const DeviceEntry& d, InputKindMask kinds, uint32_t device) const noexcept;

        mutable std::mutex mutex_{};
        mutable std::condition_variable device_cv_{};
        std::vector<DeviceEntry> devices_{};
        uint32_t next_device_id_{1};
        uint64_t next_sequence_{1};
        uint64_t generation_{0};
        uint64_t wake_count_{0};
        std::vector<std::pair<uint32_t, RumbleState>> rumble_requests_{};
        Observer observer_{};
    };
} // namespace ame::platform
