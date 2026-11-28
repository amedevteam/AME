#pragma once

#include <cstdarg>
#include <cstdio>

namespace ame::log
{
    enum class Level : int
    {
        trace = 0,
        debug = 1,
        info = 2,
        warn = 3,
        error = 4,
    };

    inline Level& minLevel() noexcept
    {
        static Level current = Level::info;
        return current;
    }

    inline void write(Level lvl, const char* tag, const char* fmt, ...) noexcept
    {
        if (static_cast<int>(lvl) < static_cast<int>(minLevel()))
        {
            return;
        }
        static constexpr const char* kNames[] = {"TRC", "DBG", "INF", "WRN", "ERR"};
        std::fprintf(stderr, "[%s][%s] ", kNames[static_cast<int>(lvl)], tag);
        va_list args;
        va_start(args, fmt);
        std::vfprintf(stderr, fmt, args);
        va_end(args);
        std::fputc('\n', stderr);
    }
} // namespace ame::log

#define AME_LOG_TRACE(tag, ...) ::ame::log::write(::ame::log::Level::trace, tag, __VA_ARGS__)
#define AME_LOG_DEBUG(tag, ...) ::ame::log::write(::ame::log::Level::debug, tag, __VA_ARGS__)
#define AME_LOG_INFO(tag, ...) ::ame::log::write(::ame::log::Level::info, tag, __VA_ARGS__)
#define AME_LOG_WARN(tag, ...) ::ame::log::write(::ame::log::Level::warn, tag, __VA_ARGS__)
#define AME_LOG_ERROR(tag, ...) ::ame::log::write(::ame::log::Level::error, tag, __VA_ARGS__)
