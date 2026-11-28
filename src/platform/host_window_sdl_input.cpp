#include "platform/host_window_sdl_input.hpp"

#include <SDL3/SDL_gamepad.h>
#include <SDL3/SDL_mouse.h>

#include <algorithm>
#include <cmath>

namespace ame::platform
{
    namespace
    {
        constexpr float kWheelDelta = 120.0f; // Windows WHEEL_DELTA per detent

        uint32_t gamepadButtonBit(uint8_t button, const FaceButtonMap& face) noexcept
        {
            switch (button)
            {
            case SDL_GAMEPAD_BUTTON_SOUTH: return face[0];
            case SDL_GAMEPAD_BUTTON_EAST: return face[1];
            case SDL_GAMEPAD_BUTTON_WEST: return face[2];
            case SDL_GAMEPAD_BUTTON_NORTH: return face[3];
            case SDL_GAMEPAD_BUTTON_BACK: return gamepad_view;
            case SDL_GAMEPAD_BUTTON_START: return gamepad_menu;
            case SDL_GAMEPAD_BUTTON_GUIDE: return gamepad_guide;
            case SDL_GAMEPAD_BUTTON_LEFT_SHOULDER: return gamepad_left_shoulder;
            case SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER: return gamepad_right_shoulder;
            case SDL_GAMEPAD_BUTTON_LEFT_STICK: return gamepad_left_stick;
            case SDL_GAMEPAD_BUTTON_RIGHT_STICK: return gamepad_right_stick;
            case SDL_GAMEPAD_BUTTON_DPAD_UP: return gamepad_dpad_up;
            case SDL_GAMEPAD_BUTTON_DPAD_DOWN: return gamepad_dpad_down;
            case SDL_GAMEPAD_BUTTON_DPAD_LEFT: return gamepad_dpad_left;
            case SDL_GAMEPAD_BUTTON_DPAD_RIGHT: return gamepad_dpad_right;
            default: return 0;
            }
        }

        uint32_t mouseButtonBit(uint8_t button) noexcept
        {
            switch (button)
            {
            case SDL_BUTTON_LEFT: return mouse_left;
            case SDL_BUTTON_RIGHT: return mouse_right;
            case SDL_BUTTON_MIDDLE: return mouse_middle;
            case SDL_BUTTON_X1: return mouse_x1;
            case SDL_BUTTON_X2: return mouse_x2;
            default: return 0;
            }
        }

        // Moves the whole part of `rem + delta` out as an integer and keeps the fraction.
        int64_t takeWhole(float& rem, float delta) noexcept
        {
            rem += delta;
            const float whole = std::trunc(rem);
            rem -= whole;
            return static_cast<int64_t>(whole);
        }
    } // namespace

    FaceButtonMap faceButtonsByLabel(const std::array<SDL_GamepadButtonLabel, 4>& labels) noexcept
    {
        FaceButtonMap out = kFacePositional;
        for (size_t i = 0; i < labels.size(); ++i)
        {
            switch (labels[i])
            {
            case SDL_GAMEPAD_BUTTON_LABEL_A:
            case SDL_GAMEPAD_BUTTON_LABEL_CROSS: out[i] = gamepad_a; break;
            case SDL_GAMEPAD_BUTTON_LABEL_B:
            case SDL_GAMEPAD_BUTTON_LABEL_CIRCLE: out[i] = gamepad_b; break;
            case SDL_GAMEPAD_BUTTON_LABEL_X:
            case SDL_GAMEPAD_BUTTON_LABEL_SQUARE: out[i] = gamepad_x; break;
            case SDL_GAMEPAD_BUTTON_LABEL_Y:
            case SDL_GAMEPAD_BUTTON_LABEL_TRIANGLE: out[i] = gamepad_y; break;
            default: break;
            }
        }
        return out;
    }

    SdlInputTranslator::SdlInputTranslator(InputHub& hub)
        : hub_(hub)
    {
    }

    void SdlInputTranslator::attachKeyboardMouse()
    {
        if (keyboard_device_ == 0)
        {
            keyboard_device_ = hub_.connect({.kind = InputDeviceKind::keyboard, .name = "Keyboard"});
            hub_.push(keyboard_device_, keyboard_);
        }
        if (mouse_device_ == 0)
        {
            mouse_device_ = hub_.connect({.kind = InputDeviceKind::mouse, .name = "Mouse"});
            hub_.push(mouse_device_, mouse_);
        }
    }

    void SdlInputTranslator::onGamepadAdded(SDL_JoystickID which, const std::string& name, uint16_t vendor,
                                                uint16_t product, bool has_rumble, bool has_trigger_rumble,
                                                const FaceButtonMap& face)
    {
        if (pads_.contains(which))
        {
            return;
        }
        InputDeviceDesc desc{};
        desc.kind = InputDeviceKind::gamepad;
        desc.name = name;
        desc.vendor_id = vendor;
        desc.product_id = product;
        desc.has_rumble = has_rumble;
        desc.has_trigger_rumble = has_trigger_rumble;
        Pad p{};
        p.face = face;
        p.device = hub_.connect(std::move(desc));
        // GameInput has a reading for a gamepad as soon as it is connected.
        hub_.push(p.device, p.state);
        pads_.emplace(which, p);
    }

    void SdlInputTranslator::onGamepadRemoved(SDL_JoystickID which)
    {
        auto it = pads_.find(which);
        if (it == pads_.end())
        {
            return;
        }
        hub_.disconnect(it->second.device);
        pads_.erase(it);
    }

    void SdlInputTranslator::onFocusLost()
    {
        if (keyboard_device_ != 0 && keyboard_.pressed.any())
        {
            keyboard_.pressed.reset();
            hub_.push(keyboard_device_, keyboard_);
        }
        if (mouse_device_ != 0 && mouse_.buttons != 0)
        {
            mouse_.buttons = 0;
            hub_.push(mouse_device_, mouse_);
        }
    }

    uint32_t SdlInputTranslator::gamepadDevice(SDL_JoystickID which) const
    {
        auto it = pads_.find(which);
        return it == pads_.end() ? 0 : it->second.device;
    }

    float SdlInputTranslator::normalizeStick(int16_t value) noexcept
    {
        return std::clamp(static_cast<float>(value) / 32767.0f, -1.0f, 1.0f);
    }

    float SdlInputTranslator::normalizeTrigger(int16_t value) noexcept
    {
        return std::clamp(static_cast<float>(value) / 32767.0f, 0.0f, 1.0f);
    }

    void SdlInputTranslator::updateGamepadAxis(const SDL_GamepadAxisEvent& e)
    {
        auto it = pads_.find(e.which);
        if (it == pads_.end())
        {
            return;
        }
        GamepadState next = it->second.state;
        switch (e.axis)
        {
        case SDL_GAMEPAD_AXIS_LEFTX: next.left_x = normalizeStick(e.value); break;
        // SDL's Y axes grow downwards, GameInput's upwards.
        case SDL_GAMEPAD_AXIS_LEFTY: next.left_y = -normalizeStick(e.value); break;
        case SDL_GAMEPAD_AXIS_RIGHTX: next.right_x = normalizeStick(e.value); break;
        case SDL_GAMEPAD_AXIS_RIGHTY: next.right_y = -normalizeStick(e.value); break;
        case SDL_GAMEPAD_AXIS_LEFT_TRIGGER: next.left_trigger = normalizeTrigger(e.value); break;
        case SDL_GAMEPAD_AXIS_RIGHT_TRIGGER: next.right_trigger = normalizeTrigger(e.value); break;
        default: return;
        }
        if (next != it->second.state)
        {
            it->second.state = next;
            hub_.push(it->second.device, next);
        }
    }

    void SdlInputTranslator::updateGamepadButton(const SDL_GamepadButtonEvent& e)
    {
        auto it = pads_.find(e.which);
        const uint32_t bit = it == pads_.end() ? 0 : gamepadButtonBit(e.button, it->second.face);
        if (bit == 0)
        {
            return;
        }
        GamepadState next = it->second.state;
        next.buttons = e.down ? (next.buttons | bit) : (next.buttons & ~bit);
        if (next != it->second.state)
        {
            it->second.state = next;
            hub_.push(it->second.device, next);
        }
    }

    void SdlInputTranslator::handleEvent(const SDL_Event& event)
    {
        switch (event.type)
        {
        case SDL_EVENT_KEY_DOWN:
        case SDL_EVENT_KEY_UP:
        {
            const auto code = static_cast<size_t>(event.key.scancode);
            if (keyboard_device_ == 0 || event.key.repeat || code == 0 || code >= keyboard_.pressed.size() ||
                keyboard_.pressed.test(code) == event.key.down)
            {
                return;
            }
            keyboard_.pressed.set(code, event.key.down);
            hub_.push(keyboard_device_, keyboard_);
            return;
        }
        case SDL_EVENT_MOUSE_MOTION:
        {
            if (mouse_device_ == 0)
            {
                return;
            }
            const int64_t dx = takeWhole(mouse_rem_x_, event.motion.xrel);
            const int64_t dy = takeWhole(mouse_rem_y_, event.motion.yrel);
            if (dx == 0 && dy == 0)
            {
                return;
            }
            mouse_.position_x += dx;
            mouse_.position_y += dy;
            hub_.push(mouse_device_, mouse_);
            return;
        }
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
        case SDL_EVENT_MOUSE_BUTTON_UP:
        {
            const uint32_t bit = mouseButtonBit(event.button.button);
            if (mouse_device_ == 0 || bit == 0)
            {
                return;
            }
            const uint32_t buttons = event.button.down ? (mouse_.buttons | bit) : (mouse_.buttons & ~bit);
            if (buttons != mouse_.buttons)
            {
                mouse_.buttons = buttons;
                hub_.push(mouse_device_, mouse_);
            }
            return;
        }
        case SDL_EVENT_MOUSE_WHEEL:
        {
            if (mouse_device_ == 0)
            {
                return;
            }
            const float sign = event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? -1.0f : 1.0f;
            const int64_t wx = takeWhole(wheel_rem_x_, event.wheel.x * sign * kWheelDelta);
            const int64_t wy = takeWhole(wheel_rem_y_, event.wheel.y * sign * kWheelDelta);
            if (wx == 0 && wy == 0)
            {
                return;
            }
            mouse_.wheel_x += wx;
            mouse_.wheel_y += wy;
            hub_.push(mouse_device_, mouse_);
            return;
        }
        case SDL_EVENT_GAMEPAD_AXIS_MOTION: updateGamepadAxis(event.gaxis); return;
        case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
        case SDL_EVENT_GAMEPAD_BUTTON_UP: updateGamepadButton(event.gbutton); return;
        default: return;
        }
    }
} // namespace ame::platform
