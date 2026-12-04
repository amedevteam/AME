// common/env.hpp: flag, number, float, choice and list parsing of environment variable values.

#include "check.hpp"
#include "common/env.hpp"

#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>

namespace
{
    namespace env = ame::env;

    void testFlag()
    {
        for (const bool fallback : {false, true})
        {
            CHECK(env::parseFlag("AME_TEST_FLAG", nullptr, fallback) == fallback);
            CHECK(env::parseFlag("AME_TEST_FLAG", "", fallback) == fallback);
            CHECK(env::parseFlag("AME_TEST_FLAG", "  ", fallback) == fallback);
            for (const char* on : {"1", "on", "ON", "true", "True", " 1 ", "\ton"})
            {
                CHECK(env::parseFlag("AME_TEST_FLAG", on, fallback));
            }
            for (const char* off : {"0", "off", "Off", "false", "FALSE", " 0"})
            {
                CHECK(!env::parseFlag("AME_TEST_FLAG", off, fallback));
            }
            // Malformed: neither a prefix match nor any other number counts.
            for (const char* bad : {"2", "10", "01", "yes", "no", "1x", "onn", "-1", "o"})
            {
                CHECK(env::parseFlag("AME_TEST_FLAG", bad, fallback) == fallback);
            }
        }
    }

    void testNumber()
    {
        CHECK(env::parseNumber<uint32_t>("AME_TEST_NUMBER", nullptr, 7) == 7);
        CHECK(env::parseNumber<uint32_t>("AME_TEST_NUMBER", "", 7) == 7);
        CHECK(env::parseNumber<uint32_t>("AME_TEST_NUMBER", "0", 7) == 0);
        CHECK(env::parseNumber<uint32_t>("AME_TEST_NUMBER", "42", 7) == 42);
        CHECK(env::parseNumber<uint32_t>("AME_TEST_NUMBER", " 42 ", 7) == 42);
        CHECK(env::parseNumber<uint32_t>("AME_TEST_NUMBER", "010", 7) == 10); // decimal, not octal
        CHECK(env::parseNumber<uint32_t>("AME_TEST_NUMBER", "0x10", 7) == 16);
        CHECK(env::parseNumber<uint32_t>("AME_TEST_NUMBER", "0XfF", 7) == 255);
        CHECK(env::parseNumber<uint32_t>("AME_TEST_NUMBER", "4294967295", 7) == 4294967295u);
        CHECK(env::parseNumber<uint64_t>("AME_TEST_NUMBER", "18446744073709551615", 7) == UINT64_MAX);
        for (const char* bad : {"-1", "+1", "1.5", "12abc", "abc", "0x", "0xg", "1 2", "4294967296"})
        {
            CHECK(env::parseNumber<uint32_t>("AME_TEST_NUMBER", bad, 7) == 7);
        }
        CHECK(env::parseNumber<uint64_t>("AME_TEST_NUMBER", "18446744073709551616", 7) == 7);
        CHECK(env::parseNumber<uint64_t>("AME_TEST_NUMBER", "0x10000000000000000", 7) == 7);

        // Range, inclusive at both ends.
        CHECK(env::parseNumber<uint32_t>("AME_TEST_RANGE", "1", 64, 1, 256) == 1);
        CHECK(env::parseNumber<uint32_t>("AME_TEST_RANGE", "256", 64, 1, 256) == 256);
        CHECK(env::parseNumber<uint32_t>("AME_TEST_RANGE", "0", 64, 1, 256) == 64);
        CHECK(env::parseNumber<uint32_t>("AME_TEST_RANGE", "257", 64, 1, 256) == 64);
    }

    enum class Mode : uint8_t
    {
        off,
        loading,
        always,
    };

    constexpr env::Choice<Mode> kModes[] = {
        {"loading", Mode::loading}, {"0", Mode::off}, {"off", Mode::off}, {"1", Mode::always}, {"always", Mode::always},
    };

    void testChoice()
    {
        CHECK(env::parseChoice("AME_TEST_CHOICE", nullptr, kModes, Mode::loading) == Mode::loading);
        CHECK(env::parseChoice("AME_TEST_CHOICE", "", kModes, Mode::loading) == Mode::loading);
        CHECK(env::parseChoice("AME_TEST_CHOICE", "0", kModes, Mode::loading) == Mode::off);
        CHECK(env::parseChoice("AME_TEST_CHOICE", "off", kModes, Mode::loading) == Mode::off);
        CHECK(env::parseChoice("AME_TEST_CHOICE", "1", kModes, Mode::loading) == Mode::always);
        CHECK(env::parseChoice("AME_TEST_CHOICE", " Always ", kModes, Mode::loading) == Mode::always);
        CHECK(env::parseChoice("AME_TEST_CHOICE", "loading", kModes, Mode::off) == Mode::loading);
        for (const char* bad : {"bogus", "alway", "alwayss", "00", "2"})
        {
            CHECK(env::parseChoice("AME_TEST_CHOICE", bad, kModes, Mode::loading) == Mode::loading);
            CHECK(env::parseChoice("AME_TEST_CHOICE", bad, kModes, Mode::always) == Mode::always);
        }

        // A fallback no name selects, as for an optional override.
        constexpr env::Choice<std::optional<Mode>> kOverrides[] = {{"off", Mode::off}, {"always", Mode::always}};
        CHECK(env::parseChoice("AME_TEST_OVERRIDE", "always", kOverrides, std::nullopt) == Mode::always);
        CHECK(!env::parseChoice("AME_TEST_OVERRIDE", nullptr, kOverrides, std::nullopt).has_value());
        CHECK(!env::parseChoice("AME_TEST_OVERRIDE", "loading", kOverrides, std::nullopt).has_value());
    }

    void testOptional()
    {
        CHECK(!env::parseOptionalFlag("AME_TEST_FLAG", nullptr).has_value());
        CHECK(!env::parseOptionalFlag("AME_TEST_FLAG", "").has_value());
        CHECK(env::parseOptionalFlag("AME_TEST_FLAG", "on") == true);
        CHECK(env::parseOptionalFlag("AME_TEST_FLAG", "0") == false);
        CHECK(!env::parseOptionalFlag("AME_TEST_FLAG", "maybe").has_value());
        CHECK(!env::parseOptionalNumber<uint32_t>("AME_TEST_NUMBER", nullptr).has_value());
        CHECK(env::parseOptionalNumber<uint32_t>("AME_TEST_NUMBER", "0") == 0u);
        CHECK(env::parseOptionalNumber<uint32_t>("AME_TEST_NUMBER", "0x20") == 32u);
        CHECK(!env::parseOptionalNumber<uint32_t>("AME_TEST_NUMBER", "300", 1, 256).has_value());
    }

    void testFloat()
    {
        CHECK(env::parseFloat("AME_TEST_FLOAT", nullptr, 1.0f) == 1.0f);
        CHECK(env::parseFloat("AME_TEST_FLOAT", "0.5", 1.0f) == 0.5f);
        CHECK(env::parseFloat("AME_TEST_FLOAT", " 2 ", 1.0f) == 2.0f);
        CHECK(env::parseFloat("AME_TEST_FLOAT", "-0.25", 1.0f) == -0.25f);
        for (const char* bad : {"x", "0.5x", "1,5", "0.5 1"})
        {
            CHECK(env::parseFloat("AME_TEST_FLOAT", bad, 1.0f) == 1.0f);
        }
    }

    void testListItems()
    {
        CHECK(env::parseHex("ff") == 255u);
        CHECK(env::parseHex("0xFF") == 255u);
        CHECK(env::parseHex("e71051496ceed11a") == 0xe71051496ceed11aull);
        CHECK(!env::parseHex("").has_value());
        CHECK(!env::parseHex("0x").has_value());
        CHECK(!env::parseHex("12g").has_value());
        CHECK(!env::parseHex("10000000000000000").has_value());

        std::string joined;
        env::forEachItem(" a, b ,,c,", [&](std::string_view item) {
            joined += item;
            joined += '|';
        });
        CHECK(joined == "a|b|c|");
        int calls = 0;
        env::forEachItem("", [&](std::string_view) { ++calls; });
        env::forEachItem(" , ", [&](std::string_view) { ++calls; });
        CHECK(calls == 0);
    }
} // namespace

int main()
{
    testFlag();
    testNumber();
    testChoice();
    testOptional();
    testFloat();
    testListItems();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] %d env checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] environment variable flags, numbers and choices\n");
    return 0;
}
