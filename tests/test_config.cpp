// common/config.hpp: settings loaded from an environment, the startup line, the translation key, ConfigOverride, and
// that every AME_* setting is documented in docs/handoff.md.

#include "check.hpp"
#include "common/config.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>

namespace
{
    const char* emptyEnvironment(const char*)
    {
        return nullptr;
    }

    const char* testEnvironment(const char* name)
    {
        static constexpr std::pair<std::string_view, const char*> kVars[] = {
            {"AME_SHADER_SSA", "off"},
            {"AME_SHADER_LOOP_BUDGET", "0x100"},
            {"AME_SHADER_SIMT", "FULL"},
            {"AME_VK_SLAB_MIB", "1000"}, // out of range: default
            {"AME_SHADER_TEXEL_BUFFERS", "1"},
            {"AME_COMPILE_THREADS", "0"},
            {"AME_COMPILE_HOLD", "bogus"}, // default
            {"AME_PRESENT_DEVICE", ""},
            {"AME_SCREENSHOT_DIR", ""}, // empty: default
            {"AME_TRACE_PROGRAMS", "e71051496ceed11a, all,0x10,nonsense"},
            {"AME_PEEK", "+1234:8,abcd,zz"},
            {"AME_RENDERDOC_CAPTURE", "300+2"},
            {"AME_TRACE_DUMP", "scratch/td,2,5,ff"},
            {"AME_WHITE_VALUE", "0.5"},
        };
        for (const auto& [n, v] : kVars)
        {
            if (n == name)
            {
                return v;
            }
        }
        return nullptr;
    }

    void testDefaults()
    {
        const ame::Config c = ame::loadConfig(emptyEnvironment);
        CHECK(ame::nonDefaultSettings(c).empty());
        CHECK(c.shader.ssa && c.shader.loop_budget == (1u << 20) && c.shader.spirv_opt == "0");
        CHECK(!c.vk.texel_buffers.has_value() && !c.present.device.has_value());
        CHECK(c.present.screenshot_dir == "ame-screenshots");
        CHECK(c.debug.trace_programs.empty() && c.debug.renderdoc_capture.first == 0);
        CHECK(!c.isSet("AME_SHADER_SSA"));
        CHECK(ame::configFields().size() == ame::kConfigRows);
    }

    void testLoad()
    {
        const ame::Config c = ame::loadConfig(testEnvironment);
        CHECK(!c.shader.ssa);
        CHECK(c.shader.loop_budget == 256);
        CHECK(c.shader.simt == ame::SimtMode::full);
        CHECK(c.vk.slab_mib == 64);
        CHECK(c.vk.texel_buffers == true);
        CHECK(c.compile.threads == 0u);
        CHECK(!c.compile.max_jobs.has_value());
        CHECK(c.compile.hold == ame::CompileHoldMode::loading);
        CHECK(c.present.device == std::string());
        CHECK(c.present.screenshot_dir == "ame-screenshots");
        CHECK(c.debug.trace_programs.contains(0xe71051496ceed11aull) && c.debug.trace_programs.contains(0x10));
        CHECK(!c.debug.trace_programs.contains(0xe7));
        CHECK(c.debug.trace_programs.has("all") && c.debug.trace_programs.hashes.size() == 2);
        CHECK(c.xbox.peek.peeks.size() == 2);
        CHECK(c.xbox.peek.peeks[0].relative && c.xbox.peek.peeks[0].va == 0x1234 && c.xbox.peek.peeks[0].bytes == 8);
        CHECK(!c.xbox.peek.peeks[1].relative && c.xbox.peek.peeks[1].va == 0xabcd && c.xbox.peek.peeks[1].bytes == 4);
        CHECK(c.debug.renderdoc_capture.first == 300 && c.debug.renderdoc_capture.count == 2);
        CHECK(c.debug.trace_dump.dir == "scratch/td" && c.debug.trace_dump.first == 2 && c.debug.trace_dump.last == 5 &&
              c.debug.trace_dump.clock == 0xff);
        CHECK(c.debug.white_value == 0.5f);
        CHECK(c.isSet("AME_SHADER_SSA") && c.isSet("AME_VK_SLAB_MIB") && !c.isSet("AME_SCREENSHOT_DIR"));

        const std::string changed = ame::nonDefaultSettings(c);
        CHECK(changed.find("AME_SHADER_SSA=0") != std::string::npos);
        CHECK(changed.find("AME_SHADER_SIMT=full") != std::string::npos);
        CHECK(changed.find("AME_PRESENT_DEVICE=") != std::string::npos);
        CHECK(changed.find("AME_VK_SLAB_MIB") == std::string::npos);
        CHECK(changed.find("AME_COMPILE_HOLD") == std::string::npos);
    }

    // The translation key has one line per translation row, and differs exactly when one of them does.
    void testTranslationKey()
    {
        const ame::Config defaults = ame::loadConfig(emptyEnvironment);
        const std::string key = ame::translationSettings(defaults);
        size_t rows = 0;
        for (const ame::ConfigField& f : ame::configFields())
        {
            if ((f.flags & ame::kConfigTranslation) != 0)
            {
                ++rows;
                CHECK(key.find(std::string(f.variable) + "=") != std::string::npos);
            }
        }
        CHECK(rows >= 10 && static_cast<size_t>(std::count(key.begin(), key.end(), '\n')) == rows);
        ame::Config other = defaults;
        other.vk.slab_mib = 128;
        CHECK(ame::translationSettings(other) == key);
        other.shader.ir = true;
        CHECK(ame::translationSettings(other) != key);
    }

    void testOverride()
    {
        const ame::Config* before = &ame::config();
        {
            ame::ConfigOverride o;
            o->shader.ir = !before->shader.ir;
            CHECK(&ame::config() != before && ame::config().shader.ir != before->shader.ir);
            {
                ame::ConfigOverride inner;
                CHECK(ame::config().shader.ir != before->shader.ir); // copies the active config
                inner->shader.ir = before->shader.ir;
                CHECK(ame::config().shader.ir == before->shader.ir);
            }
            CHECK(ame::config().shader.ir != before->shader.ir);
        }
        CHECK(&ame::config() == before);
    }

    // AME_TRACE_DUMP=<dir>,snap[,<frames>]: the dispatch window is the snapshot's frames instead.
    void testTraceDumpSnap()
    {
        auto load = [](const char* (*get)(const char*)) { return ame::loadConfig(get).debug.trace_dump; };
        const ame::TraceDumpSpec two = load([](const char* n) -> const char* {
            return std::string_view(n) == "AME_TRACE_DUMP" ? "scratch/td,snap" : nullptr;
        });
        CHECK(two.snap && two.dir == "scratch/td" && two.frames == 2u && two.clock == 0u);
        const ame::TraceDumpSpec three = load([](const char* n) -> const char* {
            return std::string_view(n) == "AME_TRACE_DUMP" ? "scratch/td,snap,3" : nullptr;
        });
        CHECK(three.snap && three.frames == 3u);
        const ame::TraceDumpSpec bad = load([](const char* n) -> const char* {
            return std::string_view(n) == "AME_TRACE_DUMP" ? "scratch/td,snap,0" : nullptr;
        });
        CHECK(!bad.snap && bad.dir.empty());
        const ame::TraceDumpSpec window = load([](const char* n) -> const char* {
            return std::string_view(n) == "AME_TRACE_DUMP" ? "scratch/td,2,5" : nullptr;
        });
        CHECK(!window.snap && window.first == 2u && window.last == 5u);
    }

    // Every AME_* setting has a meaning and an entry in the handoff's environment variable list.
    void testDocumented()
    {
        std::ifstream f(std::filesystem::path(AME_SOURCE_DIR) / "docs" / "handoff.md");
        std::stringstream ss;
        ss << f.rdbuf();
        const std::string doc = ss.str();
        const size_t begin = doc.find("## Environment variables");
        const size_t end = doc.find("\n## ", begin + 1);
        CHECK(begin != std::string::npos);
        const std::string section = doc.substr(begin, end - begin);
        for (const ame::ConfigField& field : ame::configFields())
        {
            if (!field.variable.starts_with("AME_"))
            {
                continue;
            }
            // "`NAME" not followed by more of a longer name (AME_SHADER_IR must not count AME_SHADER_IR_CS).
            const std::string quoted = "`" + std::string(field.variable);
            bool listed = false;
            for (size_t at = section.find(quoted); at != std::string::npos && !listed; at = section.find(quoted, at + 1))
            {
                const auto next = static_cast<unsigned char>(section[at + quoted.size()]);
                listed = !std::isupper(next) && !std::isdigit(next) && next != '_';
            }
            if (field.doc.empty() || !listed)
            {
                std::fprintf(stderr, "[FAIL] %.*s is not documented in docs/handoff.md's environment variables\n",
                             static_cast<int>(field.variable.size()), field.variable.data());
                ++g_failures;
            }
        }
    }
} // namespace

int main()
{
    testDefaults();
    testLoad();
    testTranslationKey();
    testOverride();
    testTraceDumpSnap();
    testDocumented();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] %d config checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] settings load, startup line, translation key, overrides, trace dump snap and documentation\n");
    return 0;
}
