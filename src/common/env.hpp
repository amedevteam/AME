#pragma once

#include "common/log.hpp"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <string_view>
#include <type_traits>

// Parsers for environment variable values, used by common/config.cpp to load the runtime's settings. Every parser
// treats a null or empty value (after surrounding spaces) as unset, gives the fallback for it, and on a value it does
// not accept logs a warning naming the variable and what it accepts, then gives the fallback. Nothing allocates.
namespace ame::env
{
    // A name a choice variable accepts (ASCII case ignored) and the value it selects. Several names may select one
    // value.
    template <typename T>
    struct Choice
    {
        std::string_view name;
        T value;
    };

    inline std::string_view trim(std::string_view v) noexcept
    {
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t'))
        {
            v.remove_prefix(1);
        }
        while (!v.empty() && (v.back() == ' ' || v.back() == '\t'))
        {
            v.remove_suffix(1);
        }
        return v;
    }

    inline bool equalsIcase(std::string_view a, std::string_view b) noexcept
    {
        if (a.size() != b.size())
        {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i)
        {
            const auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c; };
            if (lower(a[i]) != lower(b[i]))
            {
                return false;
            }
        }
        return true;
    }

    namespace detail
    {
        inline std::optional<uint64_t> parseDigits(std::string_view v, unsigned base) noexcept
        {
            if (v.empty())
            {
                return std::nullopt;
            }
            uint64_t out = 0;
            for (const char c : v)
            {
                unsigned digit = 0;
                if (c >= '0' && c <= '9')
                {
                    digit = static_cast<unsigned>(c - '0');
                }
                else if (base == 16 && c >= 'a' && c <= 'f')
                {
                    digit = static_cast<unsigned>(c - 'a' + 10);
                }
                else if (base == 16 && c >= 'A' && c <= 'F')
                {
                    digit = static_cast<unsigned>(c - 'A' + 10);
                }
                else
                {
                    return std::nullopt;
                }
                if (out > (std::numeric_limits<uint64_t>::max() - digit) / base)
                {
                    return std::nullopt;
                }
                out = out * base + digit;
            }
            return out;
        }

        inline bool hasHexPrefix(std::string_view v) noexcept
        {
            return v.size() > 2 && v[0] == '0' && (v[1] == 'x' || v[1] == 'X');
        }

        inline void warnInvalid(const char* name, std::string_view value, const char* accepted,
                                const char* fallback) noexcept
        {
            AME_LOG_WARN("env", "%s=%.*s is not %s; using %s", name, static_cast<int>(value.size()), value.data(),
                         accepted, fallback);
        }

        inline std::optional<bool> flagValue(std::string_view v) noexcept
        {
            if (v == "1" || equalsIcase(v, "on") || equalsIcase(v, "true"))
            {
                return true;
            }
            if (v == "0" || equalsIcase(v, "off") || equalsIcase(v, "false"))
            {
                return false;
            }
            return std::nullopt;
        }

        constexpr const char* kFlagValues = "1, on, true, 0, off or false";
    } // namespace detail

    // Decimal, or hexadecimal after 0x; no sign. Nothing on overflow or any other character.
    inline std::optional<uint64_t> parseUnsigned(std::string_view v) noexcept
    {
        return detail::hasHexPrefix(v) ? detail::parseDigits(v.substr(2), 16) : detail::parseDigits(v, 10);
    }

    // Hexadecimal with or without 0x (program hashes, guest addresses).
    inline std::optional<uint64_t> parseHex(std::string_view v) noexcept
    {
        return detail::parseDigits(detail::hasHexPrefix(v) ? v.substr(2) : v, 16);
    }

    // Calls f(item) for each comma-separated item of `list`, surrounding spaces removed; empty items are skipped.
    template <typename F>
    void forEachItem(std::string_view list, F&& f)
    {
        while (!list.empty())
        {
            const size_t comma = list.find(',');
            const std::string_view item = trim(list.substr(0, comma));
            if (!item.empty())
            {
                f(item);
            }
            list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
        }
    }

    // A switch: 1, on or true turn it on, 0, off or false off.
    inline bool parseFlag(const char* name, const char* value, bool fallback) noexcept
    {
        const std::string_view v = trim(value ? value : "");
        if (v.empty())
        {
            return fallback;
        }
        if (const std::optional<bool> b = detail::flagValue(v))
        {
            return *b;
        }
        detail::warnInvalid(name, v, detail::kFlagValues, fallback ? "1" : "0");
        return fallback;
    }

    // A switch whose default is decided later: nothing when unset or not accepted.
    inline std::optional<bool> parseOptionalFlag(const char* name, const char* value) noexcept
    {
        const std::string_view v = trim(value ? value : "");
        if (v.empty())
        {
            return std::nullopt;
        }
        const std::optional<bool> b = detail::flagValue(v);
        if (!b)
        {
            detail::warnInvalid(name, v, detail::kFlagValues, "the default");
        }
        return b;
    }

    // An unsigned integer, decimal or 0x hex, in [min, max]; nothing when unset or not accepted.
    template <typename T>
    std::optional<T> parseOptionalNumber(const char* name, const char* value, std::type_identity_t<T> min = 0,
                                         std::type_identity_t<T> max = std::numeric_limits<T>::max(),
                                         const char* fallback_text = "the default") noexcept
    {
        static_assert(std::is_unsigned_v<T>);
        const std::string_view v = trim(value ? value : "");
        if (v.empty())
        {
            return std::nullopt;
        }
        const std::optional<uint64_t> n = parseUnsigned(v);
        if (n && *n >= min && *n <= max)
        {
            return static_cast<T>(*n);
        }
        char accepted[64] = "an unsigned number";
        if (min != 0 || max != std::numeric_limits<T>::max())
        {
            std::snprintf(accepted, sizeof(accepted), "a number from %llu to %llu",
                          static_cast<unsigned long long>(min), static_cast<unsigned long long>(max));
        }
        detail::warnInvalid(name, v, accepted, fallback_text);
        return std::nullopt;
    }

    template <typename T>
    T parseNumber(const char* name, const char* value, T fallback, std::type_identity_t<T> min = 0,
                  std::type_identity_t<T> max = std::numeric_limits<T>::max()) noexcept
    {
        char used[24];
        std::snprintf(used, sizeof(used), "%llu", static_cast<unsigned long long>(fallback));
        return parseOptionalNumber<T>(name, value, min, max, used).value_or(fallback);
    }

    // A decimal floating-point number.
    inline float parseFloat(const char* name, const char* value, float fallback) noexcept
    {
        const std::string_view v = trim(value ? value : "");
        if (v.empty())
        {
            return fallback;
        }
        float out = 0.0f;
        const auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), out);
        if (ec == std::errc{} && end == v.data() + v.size())
        {
            return out;
        }
        char used[32];
        std::snprintf(used, sizeof(used), "%g", static_cast<double>(fallback));
        detail::warnInvalid(name, v, "a number", used);
        return fallback;
    }

    // One of the names in `choices`.
    template <typename T, size_t N>
    T parseChoice(const char* name, const char* value, const Choice<T> (&choices)[N],
                  std::type_identity_t<T> fallback) noexcept
    {
        const std::string_view v = trim(value ? value : "");
        if (v.empty())
        {
            return fallback;
        }
        for (const Choice<T>& c : choices)
        {
            if (equalsIcase(v, c.name))
            {
                return c.value;
            }
        }
        char accepted[256];
        size_t len = 0;
        std::string_view used{};
        for (size_t i = 0; i < N; ++i)
        {
            const char* sep = i == 0 ? "" : i + 1 == N ? " or " : ", ";
            const int n = std::snprintf(accepted + len, sizeof(accepted) - len, "%s%.*s", sep,
                                        static_cast<int>(choices[i].name.size()), choices[i].name.data());
            len = n > 0 ? std::min(sizeof(accepted) - 1, len + static_cast<size_t>(n)) : len;
            if (used.empty() && choices[i].value == fallback)
            {
                used = choices[i].name;
            }
        }
        char used_text[64] = "the default";
        if (!used.empty())
        {
            std::snprintf(used_text, sizeof(used_text), "%.*s", static_cast<int>(used.size()), used.data());
        }
        detail::warnInvalid(name, v, accepted, used_text);
        return fallback;
    }
} // namespace ame::env
