#pragma once

// GameInput structures as the guest sees them, plus the host-input to GameInput state mapping.

#include "platform/host_input.hpp"

#include <cstddef>
#include <cstdint>

namespace ame::xbox::gi
{
    // GameInputKind
    constexpr uint32_t kKindUnknown = 0x00000000;
    constexpr uint32_t kKindRawDeviceReport = 0x00000001;
    constexpr uint32_t kKindControllerAxis = 0x00000002;
    constexpr uint32_t kKindControllerButton = 0x00000004;
    constexpr uint32_t kKindControllerSwitch = 0x00000008;
    constexpr uint32_t kKindController = 0x0000000E;
    constexpr uint32_t kKindKeyboard = 0x00000010;
    constexpr uint32_t kKindMouse = 0x00000020;
    constexpr uint32_t kKindTouch = 0x00000100;
    constexpr uint32_t kKindMotion = 0x00001000;
    constexpr uint32_t kKindArcadeStick = 0x00010000;
    constexpr uint32_t kKindFlightStick = 0x00020000;
    constexpr uint32_t kKindGamepad = 0x00040000;
    constexpr uint32_t kKindRacingWheel = 0x00080000;
    constexpr uint32_t kKindUiNavigation = 0x01000000;

    // GameInputEnumerationKind
    constexpr uint32_t kNoEnumeration = 0;
    constexpr uint32_t kAsyncEnumeration = 1;
    constexpr uint32_t kBlockingEnumeration = 2;

    // GameInputDeviceStatus
    constexpr uint32_t kDeviceNoStatus = 0x00000000;
    constexpr uint32_t kDeviceConnected = 0x00000001;
    constexpr uint32_t kDeviceInputEnabled = 0x00000002;
    constexpr uint32_t kDeviceOutputEnabled = 0x00000004;
    constexpr uint32_t kDeviceAnyStatus = 0x00FFFFFF;

    // GameInputGamepadButtons
    constexpr uint32_t kGamepadMenu = 0x00000001;
    constexpr uint32_t kGamepadView = 0x00000002;
    constexpr uint32_t kGamepadA = 0x00000004;
    constexpr uint32_t kGamepadB = 0x00000008;
    constexpr uint32_t kGamepadX = 0x00000010;
    constexpr uint32_t kGamepadY = 0x00000020;
    constexpr uint32_t kGamepadDPadUp = 0x00000040;
    constexpr uint32_t kGamepadDPadDown = 0x00000080;
    constexpr uint32_t kGamepadDPadLeft = 0x00000100;
    constexpr uint32_t kGamepadDPadRight = 0x00000200;
    constexpr uint32_t kGamepadLeftShoulder = 0x00000400;
    constexpr uint32_t kGamepadRightShoulder = 0x00000800;
    constexpr uint32_t kGamepadLeftThumbstick = 0x00001000;
    constexpr uint32_t kGamepadRightThumbstick = 0x00002000;

    // GameInputMouseButtons
    constexpr uint32_t kMouseLeftButton = 0x00000001;
    constexpr uint32_t kMouseRightButton = 0x00000002;
    constexpr uint32_t kMouseMiddleButton = 0x00000004;
    constexpr uint32_t kMouseButton4 = 0x00000008;
    constexpr uint32_t kMouseButton5 = 0x00000010;

    // GameInputRumbleMotors
    constexpr uint32_t kRumbleLowFrequency = 0x00000001;
    constexpr uint32_t kRumbleHighFrequency = 0x00000002;
    constexpr uint32_t kRumbleLeftTrigger = 0x00000004;
    constexpr uint32_t kRumbleRightTrigger = 0x00000008;

    // GameInputDeviceFamily
    constexpr int32_t kFamilyVirtual = -1;
    constexpr int32_t kFamilyXboxOne = 1;
    constexpr int32_t kFamilyHid = 3;

    // GameInputLabel values used for the standard gamepad layout.
    constexpr int32_t kLabelXboxMenu = 4;
    constexpr int32_t kLabelXboxView = 5;
    constexpr int32_t kLabelXboxA = 7;
    constexpr int32_t kLabelXboxB = 8;
    constexpr int32_t kLabelXboxX = 9;
    constexpr int32_t kLabelXboxY = 10;
    constexpr int32_t kLabelXboxDPadUp = 11;
    constexpr int32_t kLabelXboxDPadDown = 12;
    constexpr int32_t kLabelXboxDPadLeft = 13;
    constexpr int32_t kLabelXboxDPadRight = 14;
    constexpr int32_t kLabelXboxLeftShoulder = 15;
    constexpr int32_t kLabelXboxLeftStickButton = 17;
    constexpr int32_t kLabelXboxRightShoulder = 18;
    constexpr int32_t kLabelXboxRightStickButton = 20;

    // GameInputBatteryStatus
    constexpr int32_t kBatteryUnknown = -1;

    // GameInputKeyboardKind
    constexpr int32_t kAnsiKeyboard = 0;

    struct AppLocalDeviceId // APP_LOCAL_DEVICE_ID
    {
        uint8_t value[32];
    };
    static_assert(sizeof(AppLocalDeviceId) == 32);

    struct KeyState // GameInputKeyState
    {
        uint32_t scan_code;
        uint32_t code_point;
        uint8_t virtual_key;
        bool is_dead_key;
    };
    static_assert(sizeof(KeyState) == 12 && offsetof(KeyState, virtual_key) == 8);

    struct MouseState // GameInputMouseState
    {
        uint32_t buttons;
        int64_t position_x;
        int64_t position_y;
        int64_t wheel_x;
        int64_t wheel_y;
    };
    static_assert(sizeof(MouseState) == 40 && offsetof(MouseState, position_x) == 8);

    struct TouchState // GameInputTouchState
    {
        uint64_t touch_id;
        uint32_t sensor_index;
        float position_x;
        float position_y;
        float pressure;
        float proximity;
        float contact_rect_top;
        float contact_rect_left;
        float contact_rect_right;
        float contact_rect_bottom;
    };
    static_assert(sizeof(TouchState) == 48);

    struct MotionState // GameInputMotionState
    {
        float acceleration_x;
        float acceleration_y;
        float acceleration_z;
        float angular_velocity_x;
        float angular_velocity_y;
        float angular_velocity_z;
        float magnetic_field_x;
        float magnetic_field_y;
        float magnetic_field_z;
        float orientation_w;
        float orientation_x;
        float orientation_y;
        float orientation_z;
        int32_t accelerometer_accuracy;
        int32_t gyroscope_accuracy;
        int32_t magnetometer_accuracy;
        int32_t orientation_accuracy;
    };
    static_assert(sizeof(MotionState) == 68);

    struct ArcadeStickState // GameInputArcadeStickState
    {
        uint32_t buttons;
    };
    static_assert(sizeof(ArcadeStickState) == 4);

    struct FlightStickState // GameInputFlightStickState
    {
        uint32_t buttons;
        int32_t hat_switch;
        float roll;
        float pitch;
        float yaw;
        float throttle;
    };
    static_assert(sizeof(FlightStickState) == 24);

    struct GamepadState // GameInputGamepadState
    {
        uint32_t buttons;
        float left_trigger;
        float right_trigger;
        float left_thumbstick_x;
        float left_thumbstick_y;
        float right_thumbstick_x;
        float right_thumbstick_y;
    };
    static_assert(sizeof(GamepadState) == 28 && offsetof(GamepadState, left_thumbstick_x) == 12);

    struct RacingWheelState // GameInputRacingWheelState
    {
        uint32_t buttons;
        int32_t pattern_shifter_gear;
        float wheel;
        float throttle;
        float brake;
        float clutch;
        float handbrake;
    };
    static_assert(sizeof(RacingWheelState) == 28);

    struct UiNavigationState // GameInputUiNavigationState
    {
        uint32_t buttons;
    };
    static_assert(sizeof(UiNavigationState) == 4);

    struct BatteryState // GameInputBatteryState
    {
        float charge_rate;
        float max_charge_rate;
        float remaining_capacity;
        float full_charge_capacity;
        int32_t status;
    };
    static_assert(sizeof(BatteryState) == 20);

    struct GiString // GameInputString
    {
        uint32_t size_in_bytes;
        uint32_t code_point_count;
        const char* data;
    };
    static_assert(sizeof(GiString) == 16 && offsetof(GiString, data) == 8);

    struct Usage // GameInputUsage
    {
        uint16_t page;
        uint16_t id;
    };
    static_assert(sizeof(Usage) == 4);

    struct Version // GameInputVersion
    {
        uint16_t major;
        uint16_t minor;
        uint16_t build;
        uint16_t revision;
    };
    static_assert(sizeof(Version) == 8);

    struct KeyboardInfo // GameInputKeyboardInfo
    {
        int32_t kind;
        uint32_t layout;
        uint32_t key_count;
        uint32_t function_key_count;
        uint32_t max_simultaneous_keys;
        uint32_t platform_type;
        uint32_t platform_subtype;
        const GiString* native_language;
    };
    static_assert(sizeof(KeyboardInfo) == 40 && offsetof(KeyboardInfo, native_language) == 32);

    struct MouseInfo // GameInputMouseInfo
    {
        uint32_t supported_buttons;
        uint32_t sample_rate;
        uint32_t sensor_dpi;
        bool has_wheel_x;
        bool has_wheel_y;
    };
    static_assert(sizeof(MouseInfo) == 16);

    struct GamepadInfo // GameInputGamepadInfo: one GameInputLabel per button
    {
        int32_t menu_button_label;
        int32_t view_button_label;
        int32_t a_button_label;
        int32_t b_button_label;
        int32_t x_button_label;
        int32_t y_button_label;
        int32_t dpad_up_label;
        int32_t dpad_down_label;
        int32_t dpad_left_label;
        int32_t dpad_right_label;
        int32_t left_shoulder_button_label;
        int32_t right_shoulder_button_label;
        int32_t left_thumbstick_button_label;
        int32_t right_thumbstick_button_label;
    };
    static_assert(sizeof(GamepadInfo) == 56);

    // GameInputDeviceInfo. Info blocks for capabilities the HLE never reports (raw reports, controller
    // axes/buttons/switches, touch, motion, arcade/flight stick, racing wheel, UI navigation, force feedback,
    // haptics, device strings, HID descriptor) stay null, so they are untyped here.
    struct DeviceInfo
    {
        uint32_t info_size;
        uint16_t vendor_id;
        uint16_t product_id;
        uint16_t revision_number;
        uint8_t interface_number;
        uint8_t collection_number;
        Usage usage_info;
        Version hardware_version;
        Version firmware_version;
        AppLocalDeviceId device_id;
        AppLocalDeviceId device_root_id;
        int32_t device_family;
        uint32_t capabilities;
        uint32_t supported_input;       // GameInputKind
        uint32_t supported_rumble_motors;
        uint32_t input_report_count;
        uint32_t output_report_count;
        uint32_t feature_report_count;
        uint32_t controller_axis_count;
        uint32_t controller_button_count;
        uint32_t controller_switch_count;
        uint32_t touch_point_count;
        uint32_t touch_sensor_count;
        uint32_t force_feedback_motor_count;
        uint32_t haptic_feedback_motor_count;
        uint32_t device_string_count;
        uint32_t device_descriptor_size;
        const void* input_report_info;
        const void* output_report_info;
        const void* feature_report_info;
        const void* controller_axis_info;
        const void* controller_button_info;
        const void* controller_switch_info;
        const KeyboardInfo* keyboard;
        const MouseInfo* mouse;
        const void* touch_sensor_info;
        const void* motion_info;
        const void* arcade_stick_info;
        const void* flight_stick_info;
        const GamepadInfo* gamepad;
        const void* racing_wheel_info;
        const void* ui_navigation_info;
        const void* force_feedback_motor_info;
        const void* haptic_feedback_motor_info;
        const GiString* display_name;
        const GiString* device_strings;
        const void* device_descriptor_data;
    };
    static_assert(offsetof(DeviceInfo, usage_info) == 12);
    static_assert(offsetof(DeviceInfo, device_id) == 32); // read by GTA 6 right after GetDeviceInfo
    static_assert(offsetof(DeviceInfo, device_family) == 96);
    static_assert(offsetof(DeviceInfo, supported_input) == 104);
    static_assert(offsetof(DeviceInfo, device_descriptor_size) == 156);
    static_assert(offsetof(DeviceInfo, keyboard) == 208);
    static_assert(offsetof(DeviceInfo, gamepad) == 256);
    static_assert(offsetof(DeviceInfo, display_name) == 296);
    static_assert(sizeof(DeviceInfo) == 320);

    struct RumbleParams // GameInputRumbleParams
    {
        float low_frequency;
        float high_frequency;
        float left_trigger;
        float right_trigger;
    };
    static_assert(sizeof(RumbleParams) == 16);

    // A host key as GameInput reports it: set-1 scan code (0xE0xx for extended keys), US-layout virtual key and
    // the unshifted US code point (0 for non-printing keys).
    struct KeyMapping
    {
        uint16_t scan_code;
        uint8_t virtual_key;
        char code_point;
    };

    // Mapping for a USB HID keyboard usage, or all zero when GameInput has no equivalent.
    KeyMapping mapHidUsage(uint32_t usage) noexcept;

    uint32_t toGameinputKind(platform::InputDeviceKind kind) noexcept;
    // Host device kinds whose readings match a GameInputKind filter.
    platform::InputKindMask toHostKinds(uint32_t gameinput_kinds) noexcept;

    GamepadState toGamepadState(const platform::GamepadState& state) noexcept;
    MouseState toMouseState(const platform::MouseState& state) noexcept;
    // Number of pressed keys GameInput can report.
    uint32_t keyCount(const platform::KeyboardState& state) noexcept;
    // Writes up to `capacity` pressed keys in HID usage order and returns how many were written.
    uint32_t toKeyStates(const platform::KeyboardState& state, KeyState* out, uint32_t capacity) noexcept;
} // namespace ame::xbox::gi
