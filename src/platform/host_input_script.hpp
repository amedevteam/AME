#pragma once

// Scripted input for unattended title runs (AME_INPUT_SCRIPT=<file>).
// One command per line, '#' starts a comment:
//   <time>[+<interval>x<count>] <command> [args]
// Commands: press <button> [ms], down/up <button>, key <key> [ms], down-key/up-key <key>,
//           stick <left|right> <x> <y>, trigger <left|right> <0..1>.
// AME_INPUT_RECORD=<file> writes input in the same format.

#include "platform/host_input.hpp"

#include <condition_variable>
#include <cstdint>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace ame::platform
{
    enum class ScriptAction : uint8_t
    {
        button_down,
        button_up,
        key_down,
        key_up,
        stick_left,
        stick_right,
        trigger_left,
        trigger_right,
    };

    struct ScriptEvent
    {
        uint64_t time_us{};
        ScriptAction action{};
        uint32_t code{}; // GamepadButton bit or HID keyboard usage
        float x{};
        float y{};
    };

    // Expands repeats and presses into a list of primitive events sorted by time. On a malformed line returns
    // false with `error` naming it.
    bool parseInputScript(std::string_view text, std::vector<ScriptEvent>& out, std::string& error);

    // Applies one event to the virtual devices' states. Returns true when the gamepad changed (false: keyboard).
    bool applyScriptEvent(const ScriptEvent& e, GamepadState& pad, KeyboardState& keys) noexcept;

    class InputScriptPlayer
    {
      public:
        InputScriptPlayer(InputHub& hub, std::vector<ScriptEvent> events);
        ~InputScriptPlayer();
        InputScriptPlayer(const InputScriptPlayer&) = delete;
        InputScriptPlayer& operator=(const InputScriptPlayer&) = delete;

        // Reads AME_INPUT_SCRIPT and starts playing it; null when unset or unreadable (logged).
        static std::unique_ptr<InputScriptPlayer> fromEnvironment(InputHub& hub);

      private:
        void run();

        InputHub& hub_;
        std::vector<ScriptEvent> events_{};
        std::mutex mutex_{};
        std::condition_variable cv_{};
        bool stop_{false};
        std::thread thread_{};
    };

    // Formats one device's reading as script lines: button and key edges, and sticks or triggers that moved by a
    // step from their last written value or returned to rest. `recorded` is the state the lines so far replay to
    // (all zero at connect) and is updated. Lines end in '\n'.
    std::string formatScriptChanges(double seconds, InputSnapshot& recorded, const InputSnapshot& current);

    class InputScriptRecorder
    {
      public:
        InputScriptRecorder(InputHub& hub, std::ofstream file);
        ~InputScriptRecorder();
        InputScriptRecorder(const InputScriptRecorder&) = delete;
        InputScriptRecorder& operator=(const InputScriptRecorder&) = delete;

        // Reads AME_INPUT_RECORD and starts recording; null when unset or the file cannot be created (logged).
        static std::unique_ptr<InputScriptRecorder> fromEnvironment(InputHub& hub);

      private:
        void observe(const InputSnapshot& snap, const InputDeviceDesc& desc);

        InputHub& hub_;
        std::ofstream file_{};
        std::chrono::steady_clock::time_point start_{};
        std::vector<InputSnapshot> last_{}; // per device id
    };
} // namespace ame::platform
