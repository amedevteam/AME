#pragma once

// SDL3 event -> InputHub translation, internal to the SDL backend.

#include "platform/host_input.hpp"

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_gamepad.h>

#include <array>
#include <string>
#include <unordered_map>

namespace ame::platform
{
    // Which Xbox button each SDL face button (south, east, west, north) reports as.
    using FaceButtonMap = std::array<uint32_t, 4>;

    // By position, as an Xbox pad is laid out: south is A whatever the pad prints on it. This is the default, so
    // prompts like "(A)" mean the same physical button on every pad.
    constexpr FaceButtonMap kFacePositional{gamepad_a, gamepad_b, gamepad_x, gamepad_y};

    // AME_GAMEPAD_BUTTONS=label: by the printed label instead, so a Nintendo pad's east button (labelled A) is A.
    // `labels` are the SDL labels of the south, east, west and north buttons; unknown labels keep the position.
    FaceButtonMap faceButtonsByLabel(const std::array<SDL_GamepadButtonLabel, 4>& labels) noexcept;

    class SdlInputTranslator
    {
      public:
        explicit SdlInputTranslator(InputHub& hub);

        // Registers the system keyboard and mouse (SDL reports one aggregate of each to the window).
        void attachKeyboardMouse();
        void onGamepadAdded(SDL_JoystickID which, const std::string& name, uint16_t vendor, uint16_t product,
                              bool has_rumble, bool has_trigger_rumble,
                              const FaceButtonMap& face = kFacePositional);
        void onGamepadRemoved(SDL_JoystickID which);
        // Window focus loss releases every key and button so nothing stays stuck down.
        void onFocusLost();

        // Translates keyboard, mouse and gamepad state events. Device add/remove events need SDL calls
        // (SDL_OpenGamepad) and are handled by the window, which then calls onGamepadAdded/removed.
        void handleEvent(const SDL_Event& event);

        // Hub device id for an SDL joystick, or 0.
        uint32_t gamepadDevice(SDL_JoystickID which) const;

        static float normalizeStick(int16_t value) noexcept;
        static float normalizeTrigger(int16_t value) noexcept;

      private:
        struct Pad
        {
            uint32_t device{};
            GamepadState state{};
            FaceButtonMap face{kFacePositional};
        };

        void updateGamepadAxis(const SDL_GamepadAxisEvent& e);
        void updateGamepadButton(const SDL_GamepadButtonEvent& e);

        InputHub& hub_;
        uint32_t keyboard_device_{};
        uint32_t mouse_device_{};
        KeyboardState keyboard_{};
        MouseState mouse_{};
        // Sub-count motion and fractional wheel steps carried to the next event.
        float mouse_rem_x_{};
        float mouse_rem_y_{};
        float wheel_rem_x_{};
        float wheel_rem_y_{};
        std::unordered_map<SDL_JoystickID, Pad> pads_{};
    };
} // namespace ame::platform
