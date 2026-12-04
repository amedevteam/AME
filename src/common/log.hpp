#pragma once

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>

// Log lines are formatted on the calling thread and queued; one writer thread drains the queue to stderr with large
// writes, so a line costs no I/O on the hot path (stderr is often a file on a slow FUSE volume). The queue holds at
// most 64 MiB: past that, lines are dropped and counted (a "[WRN][log] dropped ..." line takes their place in the
// output) except ERROR lines, which wait for room. AME_LOG_SYNC=1 writes every line from its thread instead. Fatal
// paths call flushForCrash() before their report; a normal exit (std::exit, return from main) drains the queue.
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

    void vwrite(Level lvl, const char* tag, const char* fmt, va_list args) noexcept;

    inline void write(Level lvl, const char* tag, const char* fmt, ...) noexcept
    {
        if (static_cast<int>(lvl) < static_cast<int>(minLevel()))
        {
            return;
        }
        va_list args;
        va_start(args, fmt);
        vwrite(lvl, tag, fmt, args);
        va_end(args);
    }

    // Returns once every line queued before the call has been written (for _Exit paths of a healthy process).
    void flush() noexcept;

    // For fatal paths (fault and abort handlers, std::terminate, _Exit after a fatal error): writes the queue from the
    // calling thread with write(2) and pre-allocated buffers, without waiting on the writer thread for long or taking
    // a lock it cannot get, and makes every later line a direct write. Async-signal-safe in practice (it takes the
    // queue mutex only with try_lock). Later calls from other threads wait for the first one's flush.
    void flushForCrash() noexcept;

    namespace detail
    {
        // Tests: the queue's byte limit (default 64 MiB) and its counters.
        void setQueueLimit(size_t bytes) noexcept;
        struct QueueCounters
        {
            uint64_t queued_lines{0};
            uint64_t dropped_lines{0};
            uint64_t written_bytes{0};
        };
        QueueCounters queueCounters() noexcept;
    } // namespace detail
} // namespace ame::log

#define AME_LOG_TRACE(tag, ...) ::ame::log::write(::ame::log::Level::trace, tag, __VA_ARGS__)
#define AME_LOG_DEBUG(tag, ...) ::ame::log::write(::ame::log::Level::debug, tag, __VA_ARGS__)
#define AME_LOG_INFO(tag, ...) ::ame::log::write(::ame::log::Level::info, tag, __VA_ARGS__)
#define AME_LOG_WARN(tag, ...) ::ame::log::write(::ame::log::Level::warn, tag, __VA_ARGS__)
#define AME_LOG_ERROR(tag, ...) ::ame::log::write(::ame::log::Level::error, tag, __VA_ARGS__)
