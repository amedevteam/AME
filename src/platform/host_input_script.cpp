#include "platform/host_input_script.hpp"

#include "common/config.hpp"
#include "common/log.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace ame::platform
{
    namespace
    {
        struct NamedCode
        {
            std::string_view name;
            uint32_t code;
        };

        constexpr NamedCode kButtons[] = {
            {"a", gamepad_a},
            {"b", gamepad_b},
            {"x", gamepad_x},
            {"y", gamepad_y},
            {"view", gamepad_view},
            {"menu", gamepad_menu},
            {"guide", gamepad_guide},
            {"lb", gamepad_left_shoulder},
            {"rb", gamepad_right_shoulder},
            {"ls", gamepad_left_stick},
            {"rs", gamepad_right_stick},
            {"up", gamepad_dpad_up},
            {"down", gamepad_dpad_down},
            {"left", gamepad_dpad_left},
            {"right", gamepad_dpad_right},
        };

        // USB HID keyboard usages (page 0x07).
        constexpr NamedCode kKeys[] = {
            {"enter", 0x28}, {"escape", 0x29}, {"backspace", 0x2A}, {"tab", 0x2B}, {"space", 0x2C},
            {"right", 0x4F}, {"left", 0x50},   {"down", 0x51},      {"up", 0x52},
        };

        uint32_t findCode(const NamedCode* table, size_t count, std::string_view name)
        {
            for (size_t i = 0; i < count; ++i)
            {
                if (table[i].name == name)
                {
                    return table[i].code;
                }
            }
            return 0;
        }

        uint32_t keyUsage(std::string_view name)
        {
            if (name.size() == 1 && name[0] >= 'a' && name[0] <= 'z')
            {
                return 0x04 + static_cast<uint32_t>(name[0] - 'a');
            }
            if (name.size() == 1 && name[0] >= '1' && name[0] <= '9')
            {
                return 0x1E + static_cast<uint32_t>(name[0] - '1');
            }
            if (name == "0")
            {
                return 0x27;
            }
            if (name.size() >= 2 && name[0] == 'f')
            {
                uint32_t n = 0;
                const auto [p, ec] = std::from_chars(name.data() + 1, name.data() + name.size(), n);
                if (ec == std::errc{} && p == name.data() + name.size() && n >= 1 && n <= 12)
                {
                    return 0x3A + (n - 1);
                }
            }
            return findCode(kKeys, std::size(kKeys), name);
        }

        // The script name of a HID usage (keyUsage's inverse); empty when the script syntax has none.
        std::string keyName(uint32_t usage)
        {
            if (usage >= 0x04 && usage <= 0x1D)
            {
                return std::string(1, static_cast<char>('a' + (usage - 0x04)));
            }
            if (usage >= 0x1E && usage <= 0x26)
            {
                return std::string(1, static_cast<char>('1' + (usage - 0x1E)));
            }
            if (usage == 0x27)
            {
                return "0";
            }
            if (usage >= 0x3A && usage <= 0x45)
            {
                return "f" + std::to_string(usage - 0x3A + 1);
            }
            for (const auto& k : kKeys)
            {
                if (k.code == usage)
                {
                    return std::string(k.name);
                }
            }
            return {};
        }

        bool parseDouble(std::string_view s, double& out)
        {
            // std::from_chars for floating point is not available everywhere; strtod needs a terminated copy.
            const std::string copy(s);
            char* end = nullptr;
            out = std::strtod(copy.c_str(), &end);
            return !copy.empty() && end == copy.c_str() + copy.size();
        }

        uint64_t toUs(double seconds)
        {
            return static_cast<uint64_t>(seconds * 1e6 + 0.5);
        }

        std::vector<std::string_view> split(std::string_view line)
        {
            std::vector<std::string_view> words;
            size_t i = 0;
            while (i < line.size())
            {
                while (i < line.size() && (line[i] == ' ' || line[i] == '\t' || line[i] == '\r'))
                {
                    ++i;
                }
                const size_t start = i;
                while (i < line.size() && line[i] != ' ' && line[i] != '\t' && line[i] != '\r')
                {
                    ++i;
                }
                if (i > start)
                {
                    words.push_back(line.substr(start, i - start));
                }
            }
            return words;
        }

        // Parses one command at `t` (seconds) into `out`.
        bool parseCommand(const std::vector<std::string_view>& w, double t, std::vector<ScriptEvent>& out)
        {
            const std::string_view cmd = w[1];
            const size_t argc = w.size() - 2;
            const uint64_t at = toUs(t);
            double hold_ms = 100.0;
            if (cmd == "press" || cmd == "down" || cmd == "up")
            {
                if (argc < 1 || argc > (cmd == "press" ? 2u : 1u))
                {
                    return false;
                }
                const uint32_t button = findCode(kButtons, std::size(kButtons), w[2]);
                if (button == 0 || (argc == 2 && (!parseDouble(w[3], hold_ms) || hold_ms < 0)))
                {
                    return false;
                }
                if (cmd != "up")
                {
                    out.push_back({at, ScriptAction::button_down, button});
                }
                if (cmd != "down")
                {
                    out.push_back({cmd == "up" ? at : at + toUs(hold_ms / 1000.0), ScriptAction::button_up, button});
                }
                return true;
            }
            if (cmd == "key" || cmd == "down-key" || cmd == "up-key")
            {
                if (argc < 1 || argc > (cmd == "key" ? 2u : 1u))
                {
                    return false;
                }
                const uint32_t usage = keyUsage(w[2]);
                if (usage == 0 || (argc == 2 && (!parseDouble(w[3], hold_ms) || hold_ms < 0)))
                {
                    return false;
                }
                if (cmd != "up-key")
                {
                    out.push_back({at, ScriptAction::key_down, usage});
                }
                if (cmd != "down-key")
                {
                    out.push_back({cmd == "up-key" ? at : at + toUs(hold_ms / 1000.0), ScriptAction::key_up, usage});
                }
                return true;
            }
            if (cmd == "stick" && argc == 3 && (w[2] == "left" || w[2] == "right"))
            {
                double x = 0;
                double y = 0;
                if (!parseDouble(w[3], x) || !parseDouble(w[4], y))
                {
                    return false;
                }
                out.push_back({at, w[2] == "left" ? ScriptAction::stick_left : ScriptAction::stick_right, 0,
                               static_cast<float>(std::clamp(x, -1.0, 1.0)),
                               static_cast<float>(std::clamp(y, -1.0, 1.0))});
                return true;
            }
            if (cmd == "trigger" && argc == 2 && (w[2] == "left" || w[2] == "right"))
            {
                double v = 0;
                if (!parseDouble(w[3], v))
                {
                    return false;
                }
                out.push_back({at, w[2] == "left" ? ScriptAction::trigger_left : ScriptAction::trigger_right, 0,
                               static_cast<float>(std::clamp(v, 0.0, 1.0))});
                return true;
            }
            return false;
        }

        // "<time>[+<interval>x<count>]"
        bool parseTime(std::string_view s, double& start, double& interval, uint32_t& count)
        {
            interval = 0;
            count = 1;
            const size_t plus = s.find('+');
            if (plus == std::string_view::npos)
            {
                return parseDouble(s, start) && start >= 0;
            }
            const std::string_view rep = s.substr(plus + 1);
            const size_t x = rep.find('x');
            if (x == std::string_view::npos || !parseDouble(s.substr(0, plus), start) || start < 0 ||
                !parseDouble(rep.substr(0, x), interval) || interval < 0)
            {
                return false;
            }
            const std::string_view n = rep.substr(x + 1);
            const auto [p, ec] = std::from_chars(n.data(), n.data() + n.size(), count);
            return ec == std::errc{} && p == n.data() + n.size() && count >= 1;
        }
    } // namespace

    bool parseInputScript(std::string_view text, std::vector<ScriptEvent>& out, std::string& error)
    {
        out.clear();
        size_t line_no = 0;
        while (!text.empty())
        {
            const size_t nl = text.find('\n');
            std::string_view line = text.substr(0, nl);
            text = nl == std::string_view::npos ? std::string_view{} : text.substr(nl + 1);
            ++line_no;
            if (const size_t hash = line.find('#'); hash != std::string_view::npos)
            {
                line = line.substr(0, hash);
            }
            const auto words = split(line);
            if (words.empty())
            {
                continue;
            }
            double start = 0;
            double interval = 0;
            uint32_t count = 1;
            bool ok = words.size() >= 2 && parseTime(words[0], start, interval, count);
            for (uint32_t i = 0; ok && i < count; ++i)
            {
                ok = parseCommand(words, start + interval * i, out);
            }
            if (!ok)
            {
                error = "line " + std::to_string(line_no) + ": cannot parse '" + std::string(line) + "'";
                out.clear();
                return false;
            }
        }
        std::stable_sort(out.begin(), out.end(),
                         [](const ScriptEvent& a, const ScriptEvent& b) { return a.time_us < b.time_us; });
        return true;
    }

    bool applyScriptEvent(const ScriptEvent& e, GamepadState& pad, KeyboardState& keys) noexcept
    {
        switch (e.action)
        {
        case ScriptAction::button_down: pad.buttons |= e.code; return true;
        case ScriptAction::button_up: pad.buttons &= ~e.code; return true;
        case ScriptAction::key_down: keys.pressed.set(e.code); return false;
        case ScriptAction::key_up: keys.pressed.reset(e.code); return false;
        case ScriptAction::stick_left:
            pad.left_x = e.x;
            pad.left_y = e.y;
            return true;
        case ScriptAction::stick_right:
            pad.right_x = e.x;
            pad.right_y = e.y;
            return true;
        case ScriptAction::trigger_left: pad.left_trigger = e.x; return true;
        case ScriptAction::trigger_right: pad.right_trigger = e.x; return true;
        }
        return false;
    }

    InputScriptPlayer::InputScriptPlayer(InputHub& hub, std::vector<ScriptEvent> events)
        : hub_(hub), events_(std::move(events))
    {
        thread_ = std::thread([this] { run(); });
    }

    InputScriptPlayer::~InputScriptPlayer()
    {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }

    std::unique_ptr<InputScriptPlayer> InputScriptPlayer::fromEnvironment(InputHub& hub)
    {
        const std::string& path = ame::config().platform.input_script;
        if (path.empty())
        {
            return nullptr;
        }
        std::ifstream file(path, std::ios::binary);
        if (!file)
        {
            AME_LOG_ERROR("input", "AME_INPUT_SCRIPT: cannot open %s", path.c_str());
            return nullptr;
        }
        std::stringstream text;
        text << file.rdbuf();
        std::vector<ScriptEvent> events;
        std::string error;
        if (!parseInputScript(text.str(), events, error))
        {
            AME_LOG_ERROR("input", "AME_INPUT_SCRIPT %s: %s", path.c_str(), error.c_str());
            return nullptr;
        }
        AME_LOG_INFO("input", "Playing input script %s (%zu events)", path.c_str(), events.size());
        return std::make_unique<InputScriptPlayer>(hub, std::move(events));
    }

    void InputScriptPlayer::run()
    {
        const uint32_t pad_device = hub_.connect({.kind = InputDeviceKind::gamepad, .name = "Scripted gamepad"});
        const uint32_t key_device = hub_.connect({.kind = InputDeviceKind::keyboard, .name = "Scripted keyboard"});
        GamepadState pad{};
        KeyboardState keys{};
        hub_.push(pad_device, pad);
        hub_.push(key_device, keys);
        const auto start = std::chrono::steady_clock::now();
        std::unique_lock lock(mutex_);
        for (const ScriptEvent& e : events_)
        {
            if (cv_.wait_until(lock, start + std::chrono::microseconds(e.time_us), [this] { return stop_; }))
            {
                return;
            }
            if (applyScriptEvent(e, pad, keys))
            {
                hub_.push(pad_device, pad);
                AME_LOG_INFO("input", "script t=%.2fs: gamepad buttons 0x%X", e.time_us / 1e6, pad.buttons);
            }
            else
            {
                hub_.push(key_device, keys);
                AME_LOG_INFO("input", "script t=%.2fs: key usage 0x%X %s", e.time_us / 1e6, e.code,
                             keys.pressed.test(e.code) ? "down" : "up");
            }
        }
    }

    std::string formatScriptChanges(double seconds, InputSnapshot& recorded, const InputSnapshot& current)
    {
        char t[32];
        std::snprintf(t, sizeof(t), "%.3f", seconds);
        std::string out;
        auto line = [&](const std::string& rest) { out += std::string(t) + " " + rest + "\n"; };
        if (current.kind == InputDeviceKind::gamepad)
        {
            GamepadState& a = recorded.gamepad;
            const GamepadState& b = current.gamepad;
            for (const auto& btn : kButtons)
            {
                if ((a.buttons ^ b.buttons) & btn.code)
                {
                    line(std::string((b.buttons & btn.code) ? "down " : "up ") + std::string(btn.name));
                }
            }
            // Analog values are written when they move by a step or return to rest, which keeps a held stick to a
            // few lines.
            constexpr float kStep = 0.1f;
            auto moved = [&](float x0, float x1) {
                return std::abs(x1 - x0) >= kStep || (x1 == 0.0f && x0 != 0.0f);
            };
            char v[64];
            if (moved(a.left_x, b.left_x) || moved(a.left_y, b.left_y))
            {
                std::snprintf(v, sizeof(v), "stick left %.2f %.2f", b.left_x, b.left_y);
                line(v);
                a.left_x = b.left_x;
                a.left_y = b.left_y;
            }
            if (moved(a.right_x, b.right_x) || moved(a.right_y, b.right_y))
            {
                std::snprintf(v, sizeof(v), "stick right %.2f %.2f", b.right_x, b.right_y);
                line(v);
                a.right_x = b.right_x;
                a.right_y = b.right_y;
            }
            if (moved(a.left_trigger, b.left_trigger))
            {
                std::snprintf(v, sizeof(v), "trigger left %.2f", b.left_trigger);
                line(v);
                a.left_trigger = b.left_trigger;
            }
            if (moved(a.right_trigger, b.right_trigger))
            {
                std::snprintf(v, sizeof(v), "trigger right %.2f", b.right_trigger);
                line(v);
                a.right_trigger = b.right_trigger;
            }
            a.buttons = b.buttons;
        }
        else if (current.kind == InputDeviceKind::keyboard)
        {
            const auto changed = recorded.keyboard.pressed ^ current.keyboard.pressed;
            for (uint32_t usage = 0; usage < changed.size(); ++usage)
            {
                if (!changed.test(usage))
                {
                    continue;
                }
                const std::string name = keyName(usage);
                if (name.empty())
                {
                    out += "# " + std::string(t) + " key usage " + std::to_string(usage) + " has no script name\n";
                    continue;
                }
                line(std::string(current.keyboard.pressed.test(usage) ? "down-key " : "up-key ") + name);
            }
            recorded.keyboard = current.keyboard;
        }
        return out;
    }

    InputScriptRecorder::InputScriptRecorder(InputHub& hub, std::ofstream file)
        : hub_(hub), file_(std::move(file)), start_(std::chrono::steady_clock::now())
    {
        hub_.setObserver([this](const InputSnapshot& snap, const InputDeviceDesc& desc) { observe(snap, desc); });
    }

    InputScriptRecorder::~InputScriptRecorder()
    {
        hub_.setObserver({});
    }

    std::unique_ptr<InputScriptRecorder> InputScriptRecorder::fromEnvironment(InputHub& hub)
    {
        const std::string& path = ame::config().platform.input_record;
        if (path.empty())
        {
            return nullptr;
        }
        std::ofstream file(path, std::ios::binary | std::ios::trunc);
        if (!file)
        {
            AME_LOG_ERROR("input", "AME_INPUT_RECORD: cannot create %s", path.c_str());
            return nullptr;
        }
        AME_LOG_INFO("input", "Recording window input to %s", path.c_str());
        file << "# recorded by AME_INPUT_RECORD; replay with AME_INPUT_SCRIPT\n";
        return std::make_unique<InputScriptRecorder>(hub, std::move(file));
    }

    void InputScriptRecorder::observe(const InputSnapshot& snap, const InputDeviceDesc& desc)
    {
        // The script player's own devices replay input; recording them again would duplicate it.
        if (desc.name.starts_with("Scripted ") ||
            (snap.kind != InputDeviceKind::gamepad && snap.kind != InputDeviceKind::keyboard))
        {
            return;
        }
        if (last_.size() <= snap.device)
        {
            last_.resize(size_t{snap.device} + 1);
        }
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start_).count();
        const std::string lines = formatScriptChanges(seconds, last_[snap.device], snap);
        if (!lines.empty())
        {
            file_ << lines;
            file_.flush();
        }
    }
} // namespace ame::platform
