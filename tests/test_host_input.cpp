// Host input without a display: InputHub snapshots, SDL event translation from synthetic events, and the
// host state -> GameInput mapping.

#include "platform/host_input.hpp"
#include "platform/host_input_script.hpp"
#include "xbox/gameinput.hpp"

#if AME_HAS_SDL3
#include "platform/host_window_sdl_input.hpp"
#endif

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace
{
    int g_failures = 0;

#define CHECK(expr)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(expr))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #expr);                       \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

    using namespace ame;
    using platform::InputDeviceKind;
    using platform::inputKindBit;

    constexpr platform::InputKindMask kAllKinds = 0x7;

    bool near(float a, float b)
    {
        return std::fabs(a - b) < 1e-4f;
    }

    void testHubReadings()
    {
        platform::InputHub hub;
        const uint32_t pad = hub.connect({.kind = InputDeviceKind::gamepad, .name = "Pad"});
        const uint32_t kb = hub.connect({.kind = InputDeviceKind::keyboard, .name = "Keyboard"});
        CHECK(pad != 0 && kb != 0 && pad != kb);
        CHECK(hub.devices().size() == 2);
        CHECK(!hub.current(kAllKinds));

        platform::GamepadState s{};
        s.buttons = platform::gamepad_a;
        hub.push(pad, s);
        platform::KeyboardState k{};
        k.pressed.set(0x04);
        hub.push(kb, k);
        s.buttons |= platform::gamepad_b;
        hub.push(pad, s);

        const auto newest = hub.current(kAllKinds);
        CHECK(newest && newest->device == pad && newest->gamepad.buttons == (platform::gamepad_a | platform::gamepad_b));
        const auto kb_now = hub.current(inputKindBit(InputDeviceKind::keyboard));
        CHECK(kb_now && kb_now->device == kb && kb_now->keyboard.pressed.test(0x04));
        CHECK(!hub.current(inputKindBit(InputDeviceKind::mouse)));

        // Sequences order readings across devices; device filters restrict the walk.
        const auto first_pad = hub.previous(newest->sequence, kAllKinds, pad);
        CHECK(first_pad && first_pad->gamepad.buttons == platform::gamepad_a);
        const auto between = hub.previous(newest->sequence, kAllKinds);
        CHECK(between && between->device == kb);
        const auto after_first = hub.next(first_pad->sequence, kAllKinds);
        CHECK(after_first && after_first->sequence == between->sequence);
        CHECK(!hub.next(newest->sequence, kAllKinds));
        CHECK(!hub.previous(first_pad->sequence, kAllKinds, pad));
        CHECK(newest->timestamp_us >= first_pad->timestamp_us);
        CHECK(hub.inHistory(pad, first_pad->sequence));

        hub.disconnect(pad);
        CHECK(!hub.current(inputKindBit(InputDeviceKind::gamepad)));
        CHECK(!hub.inHistory(pad, newest->sequence));
        const auto desc = hub.device(pad);
        CHECK(desc && !desc->connected);
        hub.push(pad, s); // ignored while disconnected
        CHECK(!hub.current(inputKindBit(InputDeviceKind::gamepad)));
    }

    void testHubHistoryTrim()
    {
        platform::InputHub hub;
        const uint32_t pad = hub.connect({.kind = InputDeviceKind::gamepad});
        platform::GamepadState s{};
        uint64_t first_seq = 0;
        for (size_t i = 0; i < platform::InputHub::kMaxHistoryPerDevice + 10; ++i)
        {
            s.left_x = static_cast<float>(i) / 1000.0f;
            hub.push(pad, s);
            if (i == 0)
            {
                first_seq = hub.current(kAllKinds)->sequence;
            }
        }
        CHECK(!hub.inHistory(pad, first_seq));
        size_t count = 0;
        for (auto r = hub.current(kAllKinds); r; r = hub.previous(r->sequence, kAllKinds))
        {
            ++count;
        }
        CHECK(count == platform::InputHub::kMaxHistoryPerDevice);
    }

    void testHubRumbleAndWait()
    {
        platform::InputHub hub;
        const uint32_t pad = hub.connect({.kind = InputDeviceKind::gamepad, .has_rumble = true});
        hub.requestRumble(pad, {0.5f, 0.25f, 0.0f, 0.0f});
        hub.requestRumble(pad, {1.0f, 0.0f, 0.0f, 0.0f});
        auto requests = hub.takeRumbleRequests();
        CHECK(requests.size() == 1 && requests[0].first == pad && near(requests[0].second.low_frequency, 1.0f));
        CHECK(hub.takeRumbleRequests().empty());

        const uint64_t gen = hub.deviceGeneration();
        std::thread producer([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            hub.connect({.kind = InputDeviceKind::gamepad, .name = "Hot-plugged"});
        });
        const auto start = std::chrono::steady_clock::now();
        const uint64_t seen = hub.waitDeviceChange(gen, std::chrono::seconds(5));
        CHECK(seen != gen);
        CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(4));
        producer.join();
    }

    // One UI-thread producer, several reader threads: every reader must see strictly increasing sequences and
    // internally consistent states (all axes written from the same counter).
    void testHubConcurrency()
    {
        platform::InputHub hub;
        const uint32_t pad = hub.connect({.kind = InputDeviceKind::gamepad});
        constexpr int kPushes = 20000;
        std::atomic<bool> done{false};
        std::atomic<int> bad{0};
        std::thread producer([&] {
            for (int i = 1; i <= kPushes; ++i)
            {
                platform::GamepadState s{};
                s.buttons = static_cast<uint32_t>(i);
                s.left_x = static_cast<float>(i);
                s.right_y = static_cast<float>(i);
                hub.push(pad, s);
            }
            done.store(true);
        });
        std::thread readers[3];
        for (auto& t : readers)
        {
            t = std::thread([&] {
                uint64_t last = 0;
                while (!done.load())
                {
                    const auto r = hub.current(kAllKinds, pad);
                    if (!r)
                    {
                        continue;
                    }
                    if (r->sequence < last || r->gamepad.left_x != static_cast<float>(r->gamepad.buttons) ||
                        r->gamepad.right_y != r->gamepad.left_x)
                    {
                        bad.fetch_add(1);
                    }
                    last = r->sequence;
                    if (auto p = hub.previous(r->sequence, kAllKinds, pad); p && p->sequence >= r->sequence)
                    {
                        bad.fetch_add(1);
                    }
                }
            });
        }
        producer.join();
        for (auto& t : readers)
        {
            t.join();
        }
        CHECK(bad.load() == 0);
        const auto last = hub.current(kAllKinds);
        CHECK(last && last->gamepad.buttons == static_cast<uint32_t>(kPushes));
    }

#if AME_HAS_SDL3
    SDL_Event axisEvent(SDL_JoystickID which, SDL_GamepadAxis axis, int16_t value)
    {
        SDL_Event e{};
        e.type = SDL_EVENT_GAMEPAD_AXIS_MOTION;
        e.gaxis.which = which;
        e.gaxis.axis = static_cast<uint8_t>(axis);
        e.gaxis.value = value;
        return e;
    }

    SDL_Event buttonEvent(SDL_JoystickID which, SDL_GamepadButton button, bool down)
    {
        SDL_Event e{};
        e.type = down ? SDL_EVENT_GAMEPAD_BUTTON_DOWN : SDL_EVENT_GAMEPAD_BUTTON_UP;
        e.gbutton.which = which;
        e.gbutton.button = static_cast<uint8_t>(button);
        e.gbutton.down = down;
        return e;
    }

    SDL_Event keyEvent(SDL_Scancode code, bool down, bool repeat = false)
    {
        SDL_Event e{};
        e.type = down ? SDL_EVENT_KEY_DOWN : SDL_EVENT_KEY_UP;
        e.key.scancode = code;
        e.key.down = down;
        e.key.repeat = repeat;
        return e;
    }

    void testSdlTranslation()
    {
        platform::InputHub hub;
        platform::SdlInputTranslator tr(hub);
        tr.attachKeyboardMouse();
        constexpr SDL_JoystickID kPad = 42;
        tr.onGamepadAdded(kPad, "Synthetic Pad", 0x045E, 0x0B12, true, false);
        const uint32_t pad = tr.gamepadDevice(kPad);
        CHECK(pad != 0);
        const auto desc = hub.device(pad);
        CHECK(desc && desc->kind == InputDeviceKind::gamepad && desc->vendor_id == 0x045E && desc->has_rumble);
        // A neutral reading exists as soon as the pad is connected.
        auto r = hub.current(inputKindBit(InputDeviceKind::gamepad));
        CHECK(r && r->gamepad == platform::GamepadState{});

        tr.handleEvent(axisEvent(kPad, SDL_GAMEPAD_AXIS_LEFTY, -32768)); // pushed fully up
        tr.handleEvent(axisEvent(kPad, SDL_GAMEPAD_AXIS_RIGHTX, 16384));
        tr.handleEvent(axisEvent(kPad, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER, 32767));
        tr.handleEvent(buttonEvent(kPad, SDL_GAMEPAD_BUTTON_SOUTH, true));
        tr.handleEvent(buttonEvent(kPad, SDL_GAMEPAD_BUTTON_START, true));
        tr.handleEvent(buttonEvent(kPad, SDL_GAMEPAD_BUTTON_START, false));
        tr.handleEvent(buttonEvent(kPad, SDL_GAMEPAD_BUTTON_DPAD_LEFT, true));
        tr.handleEvent(buttonEvent(99, SDL_GAMEPAD_BUTTON_NORTH, true)); // unknown pad: ignored
        r = hub.current(inputKindBit(InputDeviceKind::gamepad));
        CHECK(r && near(r->gamepad.left_y, 1.0f) && near(r->gamepad.right_x, 16384.0f / 32767.0f));
        CHECK(r && near(r->gamepad.right_trigger, 1.0f) && near(r->gamepad.left_trigger, 0.0f));
        CHECK(r && r->gamepad.buttons == (platform::gamepad_a | platform::gamepad_dpad_left));

        const auto gi_pad = xbox::gi::toGamepadState(r->gamepad);
        CHECK(gi_pad.buttons == (xbox::gi::kGamepadA | xbox::gi::kGamepadDPadLeft));
        CHECK(near(gi_pad.left_thumbstick_y, 1.0f) && near(gi_pad.right_trigger, 1.0f));

        // Keyboard: repeats and redundant transitions do not create readings.
        tr.handleEvent(keyEvent(SDL_SCANCODE_W, true));
        const auto after_w = hub.current(inputKindBit(InputDeviceKind::keyboard));
        tr.handleEvent(keyEvent(SDL_SCANCODE_W, true, true));
        tr.handleEvent(keyEvent(SDL_SCANCODE_RSHIFT, true));
        auto kr = hub.current(inputKindBit(InputDeviceKind::keyboard));
        CHECK(after_w && kr && kr->sequence > after_w->sequence);
        CHECK(kr && hub.previous(kr->sequence, inputKindBit(InputDeviceKind::keyboard))->sequence ==
                        after_w->sequence);
        CHECK(kr && kr->keyboard.pressed.test(SDL_SCANCODE_W) && kr->keyboard.pressed.test(SDL_SCANCODE_RSHIFT));
        xbox::gi::KeyState keys[4]{};
        CHECK(xbox::gi::keyCount(kr->keyboard) == 2);
        CHECK(xbox::gi::toKeyStates(kr->keyboard, keys, 4) == 2);
        CHECK(keys[0].scan_code == 0x11 && keys[0].virtual_key == 'W' && keys[0].code_point == 'w');
        CHECK(keys[1].scan_code == 0xE036 && keys[1].virtual_key == 0xA1);
        CHECK(xbox::gi::toKeyStates(kr->keyboard, keys, 1) == 1);

        // Mouse: fractional motion accumulates, wheel is reported in WHEEL_DELTA units.
        SDL_Event m{};
        m.type = SDL_EVENT_MOUSE_MOTION;
        m.motion.xrel = 1.5f;
        m.motion.yrel = -2.0f;
        tr.handleEvent(m);
        tr.handleEvent(m);
        SDL_Event w{};
        w.type = SDL_EVENT_MOUSE_WHEEL;
        w.wheel.y = 1.0f;
        w.wheel.direction = SDL_MOUSEWHEEL_NORMAL;
        tr.handleEvent(w);
        SDL_Event b{};
        b.type = SDL_EVENT_MOUSE_BUTTON_DOWN;
        b.button.button = SDL_BUTTON_RIGHT;
        b.button.down = true;
        tr.handleEvent(b);
        auto mr = hub.current(inputKindBit(InputDeviceKind::mouse));
        CHECK(mr && mr->mouse.position_x == 3 && mr->mouse.position_y == -4 && mr->mouse.wheel_y == 120);
        const auto gi_mouse = xbox::gi::toMouseState(mr->mouse);
        CHECK(gi_mouse.buttons == xbox::gi::kMouseRightButton && gi_mouse.position_x == 3);

        // Losing focus releases everything that is held.
        tr.onFocusLost();
        kr = hub.current(inputKindBit(InputDeviceKind::keyboard));
        mr = hub.current(inputKindBit(InputDeviceKind::mouse));
        CHECK(kr && kr->keyboard.pressed.none() && mr && mr->mouse.buttons == 0);

        tr.onGamepadRemoved(kPad);
        CHECK(tr.gamepadDevice(kPad) == 0);
        CHECK(!hub.current(inputKindBit(InputDeviceKind::gamepad)));
    }

    void testSdlFaceButtons()
    {
        // A Nintendo layout (labels B, A, Y, X on south, east, west, north) by label swaps both pairs.
        const auto by_label = platform::faceButtonsByLabel(
            {SDL_GAMEPAD_BUTTON_LABEL_B, SDL_GAMEPAD_BUTTON_LABEL_A, SDL_GAMEPAD_BUTTON_LABEL_Y,
             SDL_GAMEPAD_BUTTON_LABEL_X});
        CHECK((by_label == platform::FaceButtonMap{platform::gamepad_b, platform::gamepad_a, platform::gamepad_y,
                                                     platform::gamepad_x}));
        CHECK(platform::faceButtonsByLabel({SDL_GAMEPAD_BUTTON_LABEL_CROSS, SDL_GAMEPAD_BUTTON_LABEL_CIRCLE,
                                               SDL_GAMEPAD_BUTTON_LABEL_SQUARE, SDL_GAMEPAD_BUTTON_LABEL_TRIANGLE}) ==
              platform::kFacePositional);
        CHECK(platform::faceButtonsByLabel({SDL_GAMEPAD_BUTTON_LABEL_UNKNOWN, SDL_GAMEPAD_BUTTON_LABEL_UNKNOWN,
                                               SDL_GAMEPAD_BUTTON_LABEL_UNKNOWN, SDL_GAMEPAD_BUTTON_LABEL_UNKNOWN}) ==
              platform::kFacePositional);

        platform::InputHub hub;
        platform::SdlInputTranslator tr(hub);
        constexpr SDL_JoystickID kPositional = 1;
        constexpr SDL_JoystickID kLabelled = 2;
        tr.onGamepadAdded(kPositional, "Pro Controller", 0x057E, 0x2009, true, false);
        tr.onGamepadAdded(kLabelled, "Pro Controller", 0x057E, 0x2009, true, false, by_label);
        tr.handleEvent(buttonEvent(kPositional, SDL_GAMEPAD_BUTTON_SOUTH, true));
        tr.handleEvent(buttonEvent(kLabelled, SDL_GAMEPAD_BUTTON_SOUTH, true));
        const auto pos = hub.current(inputKindBit(InputDeviceKind::gamepad), tr.gamepadDevice(kPositional));
        const auto lab = hub.current(inputKindBit(InputDeviceKind::gamepad), tr.gamepadDevice(kLabelled));
        CHECK(pos && pos->gamepad.buttons == platform::gamepad_a);
        CHECK(lab && lab->gamepad.buttons == platform::gamepad_b);
    }
#endif

    void testInputScript()
    {
        using platform::ScriptAction;
        std::vector<platform::ScriptEvent> ev;
        std::string err;
        const char* text = "# comment\n"
                           "2.5 press a 200\n"
                           "\n"
                           "1+0.5x3 key enter   # repeated\n"
                           "4 stick left -0.5 2\n"
                           "5 down lb\n"
                           "6 up lb\n"
                           "7 trigger right 0.25\n"
                           "8 down-key f11\n";
        CHECK(platform::parseInputScript(text, ev, err));
        CHECK(ev.size() == 13);
        for (size_t i = 1; i < ev.size(); ++i)
        {
            CHECK(ev[i - 1].time_us <= ev[i].time_us);
        }
        CHECK(ev[0].time_us == 1'000'000 && ev[0].action == ScriptAction::key_down && ev[0].code == 0x28);
        CHECK(ev[1].time_us == 1'100'000 && ev[1].action == ScriptAction::key_up);
        CHECK(ev[4].time_us == 2'000'000 && ev[4].action == ScriptAction::key_down);
        CHECK(ev[6].time_us == 2'500'000 && ev[6].action == ScriptAction::button_down &&
              ev[6].code == platform::gamepad_a);
        CHECK(ev[7].time_us == 2'700'000 && ev[7].action == ScriptAction::button_up);
        CHECK(ev[8].action == ScriptAction::stick_left && near(ev[8].x, -0.5f) && near(ev[8].y, 1.0f));
        CHECK(ev[12].action == ScriptAction::key_down && ev[12].code == 0x44);

        platform::GamepadState pad{};
        platform::KeyboardState keys{};
        CHECK(platform::applyScriptEvent(ev[6], pad, keys) && pad.buttons == platform::gamepad_a);
        CHECK(!platform::applyScriptEvent(ev[0], pad, keys) && keys.pressed.test(0x28));

        for (const char* bad : {"press a", "1 press z", "1 jump", "x press a", "1+2 press a", "1+1x0 press a",
                                "1 stick up 0 0", "1 key nokey", "1 press a b c"})
        {
            CHECK(!platform::parseInputScript(bad, ev, err) && !err.empty() && ev.empty());
        }

        // Playback feeds a virtual gamepad and keyboard through the hub.
        platform::InputHub hub;
        CHECK(platform::parseInputScript("0 press a 20\n0.01 key space 1\n", ev, err));
        {
            platform::InputScriptPlayer player(hub, ev);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            const auto r = hub.current(inputKindBit(InputDeviceKind::gamepad));
            CHECK(r && r->gamepad.buttons == platform::gamepad_a);
            std::this_thread::sleep_for(std::chrono::milliseconds(60));
        }
        const auto devices = hub.devices();
        CHECK(devices.size() == 2);
        const auto r = hub.current(inputKindBit(InputDeviceKind::gamepad));
        CHECK(r && r->gamepad.buttons == 0);
        const auto k = hub.current(inputKindBit(InputDeviceKind::keyboard));
        CHECK(k && k->keyboard.pressed.none() && hub.previous(k->sequence, inputKindBit(InputDeviceKind::keyboard)));

        // Destroying a player with events still pending returns promptly.
        CHECK(platform::parseInputScript("100 press a\n", ev, err));
        const auto start = std::chrono::steady_clock::now();
        {
            platform::InputScriptPlayer player(hub, ev);
        }
        CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
    }

    void testInputRecord()
    {
        // Recorded lines parse back into the same edges; small analog moves are folded into the next step.
        platform::InputSnapshot recorded{};
        platform::InputSnapshot cur{};
        cur.kind = InputDeviceKind::gamepad;
        cur.gamepad.buttons = platform::gamepad_a | platform::gamepad_dpad_down;
        std::string text = platform::formatScriptChanges(1.5, recorded, cur);
        cur.gamepad.left_x = 0.05f;
        CHECK(platform::formatScriptChanges(1.6, recorded, cur).empty());
        cur.gamepad.left_x = 0.5f;
        cur.gamepad.buttons = platform::gamepad_dpad_down;
        text += platform::formatScriptChanges(1.7, recorded, cur);
        cur.gamepad.left_x = 0.0f;
        text += platform::formatScriptChanges(1.8, recorded, cur);
        platform::InputSnapshot keys{};
        keys.kind = InputDeviceKind::keyboard;
        keys.keyboard.pressed.set(0x28);
        keys.keyboard.pressed.set(0x04);
        platform::InputSnapshot key_rec{};
        text += platform::formatScriptChanges(2.0, key_rec, keys);
        keys.keyboard.pressed.reset(0x28);
        text += platform::formatScriptChanges(2.25, key_rec, keys);

        std::vector<platform::ScriptEvent> ev;
        std::string err;
        CHECK(platform::parseInputScript(text, ev, err));
        platform::GamepadState pad{};
        platform::KeyboardState kb{};
        for (const auto& e : ev)
        {
            platform::applyScriptEvent(e, pad, kb);
        }
        CHECK(pad.buttons == platform::gamepad_dpad_down && pad.left_x == 0.0f);
        CHECK(kb.pressed.test(0x04) && !kb.pressed.test(0x28) && kb.pressed.count() == 1);
        CHECK(ev.size() == 8 && ev[0].time_us == 1'500'000 && ev.back().time_us == 2'250'000);

        // The recorder sees window devices only, not the script player's.
        const std::filesystem::path path =
            std::filesystem::temp_directory_path() / ("ame_input_record_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".txt");
        platform::InputHub hub;
        {
            platform::InputScriptRecorder rec(hub, std::ofstream(path, std::ios::binary | std::ios::trunc));
            const uint32_t pad_dev = hub.connect({.kind = InputDeviceKind::gamepad, .name = "Window gamepad"});
            const uint32_t scripted = hub.connect({.kind = InputDeviceKind::gamepad, .name = "Scripted gamepad"});
            platform::GamepadState s{};
            s.buttons = platform::gamepad_b;
            hub.push(scripted, s);
            hub.push(pad_dev, s);
            s.buttons = 0;
            hub.push(pad_dev, s);
        }
        std::ifstream in(path, std::ios::binary);
        std::stringstream got;
        got << in.rdbuf();
        CHECK(platform::parseInputScript(got.str(), ev, err));
        CHECK(ev.size() == 2 && ev[0].action == platform::ScriptAction::button_down &&
              ev[0].code == platform::gamepad_b && ev[1].action == platform::ScriptAction::button_up);
        std::filesystem::remove(path);
    }

    void testGameinputMapping()
    {
        using xbox::gi::mapHidUsage;
        CHECK(mapHidUsage(0x04).scan_code == 0x1E && mapHidUsage(0x04).virtual_key == 'A');
        CHECK(mapHidUsage(0x27).virtual_key == '0' && mapHidUsage(0x27).scan_code == 0x0B);
        CHECK(mapHidUsage(0x52).scan_code == 0xE048 && mapHidUsage(0x52).virtual_key == 0x26); // Up
        CHECK(mapHidUsage(0x5D).virtual_key == 0x65);                                            // keypad 5
        CHECK(mapHidUsage(0x44).scan_code == 0x57);                                              // F11
        CHECK(mapHidUsage(0x00).scan_code == 0 && mapHidUsage(0x80).scan_code == 0);
        CHECK(xbox::gi::toHostKinds(xbox::gi::kKindGamepad | xbox::gi::kKindMouse) ==
              (inputKindBit(InputDeviceKind::gamepad) | inputKindBit(InputDeviceKind::mouse)));
        CHECK(xbox::gi::toHostKinds(xbox::gi::kKindTouch) == 0);

        platform::GamepadState s{};
        s.buttons = platform::gamepad_guide | platform::gamepad_menu | platform::gamepad_right_stick;
        CHECK(xbox::gi::toGamepadState(s).buttons == (xbox::gi::kGamepadMenu | xbox::gi::kGamepadRightThumbstick));
    }
} // namespace

int main()
{
    testHubReadings();
    testHubHistoryTrim();
    testHubRumbleAndWait();
    testHubConcurrency();
#if AME_HAS_SDL3
    testSdlTranslation();
    testSdlFaceButtons();
#else
    std::printf("[SKIP] SDL translation (built without SDL3)\n");
#endif
    testGameinputMapping();
    testInputScript();
    testInputRecord();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] %d host input checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] input_hub, SDL event translation, GameInput mapping and input scripts\n");
    return 0;
}
