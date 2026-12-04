#include "common/config.hpp"

#include "common/log.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace ame
{
    bool HashList::contains(uint64_t hash) const noexcept
    {
        return std::binary_search(hashes.begin(), hashes.end(), hash);
    }

    bool HashList::has(std::string_view word) const noexcept
    {
        return std::find(words.begin(), words.end(), word) != words.end();
    }

    namespace
    {
        // Readers: `out` holds the default and is replaced by an accepted value.

        void read(const char* name, const char* v, bool& out, env::Flag)
        {
            out = env::parseFlag(name, v, out);
        }

        void read(const char* name, const char* v, std::optional<bool>& out, env::Flag)
        {
            if (const std::optional<bool> b = env::parseOptionalFlag(name, v))
            {
                out = b;
            }
        }

        template <typename T>
        void read(const char* name, const char* v, T& out, env::Range<T> r)
        {
            out = env::parseNumber<T>(name, v, out, r.min, r.max);
        }

        template <typename T>
        void read(const char* name, const char* v, std::optional<T>& out, env::Range<T> r)
        {
            if (const std::optional<T> n = env::parseOptionalNumber<T>(name, v, r.min, r.max))
            {
                out = n;
            }
        }

        template <typename T, size_t N>
        void read(const char* name, const char* v, T& out, const env::Choice<T> (&choices)[N])
        {
            out = env::parseChoice(name, v, choices, out);
        }

        void read(const char*, const char* v, std::string& out, env::Text)
        {
            if (v && *v)
            {
                out = v;
            }
        }

        // Set, even to nothing, is not the same as unset.
        void read(const char*, const char* v, std::optional<std::string>& out, env::Text)
        {
            if (v)
            {
                out = v;
            }
        }

        void read(const char* name, const char* v, float& out, env::Float)
        {
            out = env::parseFloat(name, v, out);
        }

        void read(const char* name, const char* v, HashList& out, env::Hashes spec)
        {
            if (!v || env::trim(v).empty())
            {
                return;
            }
            out.text = v;
            env::forEachItem(out.text, [&](std::string_view item) {
                for (const std::string_view w : spec.words)
                {
                    if (!w.empty() && env::equalsIcase(item, w))
                    {
                        out.words.push_back(w);
                        return;
                    }
                }
                if (const std::optional<uint64_t> h = env::parseHex(item))
                {
                    out.hashes.push_back(*h);
                    return;
                }
                char accepted[96];
                std::snprintf(accepted, sizeof(accepted), "a hex program hash%s%.*s%s%.*s",
                              spec.words[0].empty() ? "" : " or ", static_cast<int>(spec.words[0].size()),
                              spec.words[0].data(), spec.words[1].empty() ? "" : ", ",
                              static_cast<int>(spec.words[1].size()), spec.words[1].data());
                env::detail::warnInvalid(name, item, accepted, "nothing for it");
            });
            std::sort(out.hashes.begin(), out.hashes.end());
        }

        void read(const char* name, const char* v, PeekList& out, env::Custom)
        {
            if (!v || env::trim(v).empty())
            {
                return;
            }
            out.text = v;
            env::forEachItem(out.text, [&](std::string_view item) {
                PeekList::Peek p{};
                std::string_view rest = item;
                if (rest.starts_with('+'))
                {
                    p.relative = true;
                    rest.remove_prefix(1);
                }
                const size_t colon = rest.find(':');
                const std::optional<uint64_t> va = env::parseHex(rest.substr(0, colon));
                std::optional<uint64_t> bytes = 4;
                if (colon != std::string_view::npos)
                {
                    bytes = env::parseUnsigned(rest.substr(colon + 1));
                }
                if (!va || !bytes || *bytes == 0 || *bytes > UINT32_MAX)
                {
                    env::detail::warnInvalid(name, item, "[+]<hex address>[:bytes]", "nothing for it");
                    return;
                }
                p.va = *va;
                p.bytes = static_cast<uint32_t>(*bytes);
                out.peeks.push_back(p);
            });
        }

        void read(const char* name, const char* v, CaptureFrames& out, env::Custom)
        {
            const std::string_view t = env::trim(v ? v : "");
            if (t.empty())
            {
                return;
            }
            const size_t plus = t.find('+');
            const std::optional<uint64_t> first = env::parseUnsigned(t.substr(0, plus));
            const std::optional<uint64_t> count =
                plus == std::string_view::npos ? std::optional<uint64_t>(1) : env::parseUnsigned(t.substr(plus + 1));
            if (!first || *first == 0 || !count || *count == 0)
            {
                env::detail::warnInvalid(name, t, "<PresentX>[+count], both from 1", "no scripted capture");
                return;
            }
            out.text = v;
            out.first = *first;
            out.count = *count;
        }

        void read(const char* name, const char* v, TraceDumpSpec& out, env::Custom)
        {
            const std::string_view t = env::trim(v ? v : "");
            if (t.empty())
            {
                return;
            }
            std::string_view parts[4]{};
            size_t n = 0;
            std::string_view rest = t;
            while (n < 4)
            {
                const size_t comma = rest.find(',');
                parts[n++] = env::trim(rest.substr(0, comma));
                if (comma == std::string_view::npos)
                {
                    rest = {};
                    break;
                }
                rest = rest.substr(comma + 1);
            }
            if (n >= 2 && n <= 3 && parts[1] == "snap" && !parts[0].empty() && rest.empty())
            {
                const std::optional<uint64_t> frames = n == 3 ? env::parseUnsigned(parts[2]) : 2u;
                if (frames && *frames >= 1u && *frames <= 16u)
                {
                    out.text = v;
                    out.dir = std::string(parts[0]);
                    out.snap = true;
                    out.frames = static_cast<uint32_t>(*frames);
                    return;
                }
            }
            const std::optional<uint64_t> first = n >= 3 ? env::parseUnsigned(parts[1]) : std::nullopt;
            const std::optional<uint64_t> last = n >= 3 ? env::parseUnsigned(parts[2]) : std::nullopt;
            const std::optional<uint64_t> clock = n == 4 ? env::parseHex(parts[3]) : std::optional<uint64_t>(0);
            if (parts[0].empty() || !first || !last || *first > UINT32_MAX || *last > UINT32_MAX || !clock ||
                !rest.empty())
            {
                env::detail::warnInvalid(name, t,
                                         "<dir>,<first>,<last>[,<clock program hash>] or <dir>,snap[,<frames 1-16>]",
                                         "no dumps");
                return;
            }
            out.text = v;
            out.dir = std::string(parts[0]);
            out.first = static_cast<uint32_t>(*first);
            out.last = static_cast<uint32_t>(*last);
            out.clock = *clock;
        }

        // Formatters, for the startup line and the translation key.

        std::string format(bool v, env::Flag) { return v ? "1" : "0"; }
        std::string format(const std::optional<bool>& v, env::Flag) { return v ? (*v ? "1" : "0") : ""; }

        template <typename T>
        std::string format(T v, env::Range<T>)
        {
            return std::to_string(v);
        }

        template <typename T>
        std::string format(const std::optional<T>& v, env::Range<T>)
        {
            return v ? std::to_string(*v) : "";
        }

        template <typename T, size_t N>
        std::string format(T v, const env::Choice<T> (&choices)[N])
        {
            for (const env::Choice<T>& c : choices)
            {
                if (c.value == v)
                {
                    return std::string(c.name);
                }
            }
            return "?";
        }

        std::string format(const std::string& v, env::Text) { return v; }
        std::string format(const std::optional<std::string>& v, env::Text) { return v ? *v : ""; }

        std::string format(float v, env::Float)
        {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%g", static_cast<double>(v));
            return buf;
        }

        std::string format(const HashList& v, env::Hashes) { return v.text; }
        std::string format(const PeekList& v, env::Custom) { return v.text; }
        std::string format(const CaptureFrames& v, env::Custom) { return v.text; }
        std::string format(const TraceDumpSpec& v, env::Custom) { return v.text; }

        // Calls f(row, value, default value, spec) for every row, in configFields() order.
        template <typename C, typename F>
        void forEachSetting(C& c, F&& f)
        {
            const std::span<const ConfigField> rows = configFields();
            size_t index = 0;
#define AME_CONFIG_VISIT_FIELD(type, field, var, def, spec, flags, doc)                                                \
    f(rows[index++], group_.field, static_cast<type>(def), spec);
#define AME_CONFIG_VISIT_GROUP(group, rows_macro)                                                                      \
    {                                                                                                                  \
        auto& group_ = c.group;                                                                                        \
        rows_macro(AME_CONFIG_VISIT_FIELD)                                                                             \
    }
            AME_CONFIG_GROUPS(AME_CONFIG_VISIT_GROUP)
#undef AME_CONFIG_VISIT_GROUP
#undef AME_CONFIG_VISIT_FIELD
        }
    } // namespace

    std::span<const ConfigField> configFields() noexcept
    {
        static const std::vector<ConfigField> rows = [] {
            std::vector<ConfigField> out;
            std::string_view group;
#define AME_CONFIG_ROW(type, field, var, def, spec, flags, doc) out.push_back({var, group, #field, flags, doc});
#define AME_CONFIG_ROWS(group_name, rows_macro)                                                                        \
    group = #group_name;                                                                                               \
    rows_macro(AME_CONFIG_ROW)
            AME_CONFIG_GROUPS(AME_CONFIG_ROWS)
#undef AME_CONFIG_ROWS
#undef AME_CONFIG_ROW
            return out;
        }();
        return rows;
    }

    bool Config::isSet(std::string_view variable) const noexcept
    {
        const std::span<const ConfigField> rows = configFields();
        for (size_t i = 0; i < rows.size(); ++i)
        {
            if (rows[i].variable == variable)
            {
                return set_[i];
            }
        }
        return false;
    }

    Config loadConfig(const char* (*get)(const char*))
    {
        Config c{};
        size_t index = 0;
        forEachSetting(c, [&](const ConfigField& row, auto& value, const auto&, const auto& spec) {
            const std::string name(row.variable);
            const char* v = get(name.c_str());
            c.set_[index++] = v != nullptr && *v != '\0';
            read(name.c_str(), v, value, spec);
        });
        return c;
    }

    std::string nonDefaultSettings(const Config& c)
    {
        std::string out;
        forEachSetting(c, [&](const ConfigField& row, const auto& value, const auto& def, const auto& spec) {
            // System variables (HOME and the like) are not the runtime's settings.
            if (!(value == def) && row.variable.starts_with("AME_"))
            {
                out += out.empty() ? "" : " ";
                out += row.variable;
                out += '=';
                out += format(value, spec);
            }
        });
        return out;
    }

    std::string translationSettings(const Config& c)
    {
        std::string out;
        forEachSetting(c, [&](const ConfigField& row, const auto& value, const auto&, const auto& spec) {
            if ((row.flags & kConfigTranslation) != 0)
            {
                out += row.variable;
                out += '=';
                out += format(value, spec);
                out += '\n';
            }
        });
        return out;
    }

    namespace detail
    {
        namespace
        {
            thread_local bool t_loading = false;
        } // namespace

        bool loadingEnvironmentConfig() noexcept
        {
            return t_loading;
        }

        const Config& loadEnvironmentConfig() noexcept
        {
            static const Config loaded = [] {
                t_loading = true;
                Config c = loadConfig([](const char* name) -> const char* { return std::getenv(name); });
                const std::string changed = nonDefaultSettings(c);
                AME_LOG_INFO("config", "settings: %s", changed.empty() ? "all defaults" : changed.c_str());
                t_loading = false;
                return c;
            }();
            const Config* expected = nullptr;
            g_active_config.compare_exchange_strong(expected, &loaded, std::memory_order_acq_rel);
            return loaded;
        }
    } // namespace detail
} // namespace ame
