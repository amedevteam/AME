#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>

namespace ame::nt
{
    // Guest time: host steady time less the time the runtime paused it (GuestTimePause). While paused it stands
    // still; a pause ends with guest time continuing from where it stopped, so a title held for minutes behind
    // shader compiles resumes as if no time had passed. Lock-free to read (a seqlock), pauses nest.
    class GuestTimeline
    {
      public:
        using HostNowFn = int64_t (*)() noexcept; // host steady time, ns

        explicit GuestTimeline(HostNowFn host_now) noexcept : host_now_(host_now) {}

        struct Reading
        {
            int64_t host_ns{0};
            int64_t guest_ns{0};
        };
        // Guest time and the host time it was read at. Monotonic across threads.
        Reading read() const noexcept;
        int64_t now() const noexcept { return read().guest_ns; }

        // Nested: guest time stops at the first pause and runs again after the last resume.
        void pause() noexcept;
        void resume() noexcept;
        bool paused() const noexcept { return paused_.load(std::memory_order_acquire); }
        // Pauses that ended (each outermost pause counts once), and their total length in ns.
        uint64_t completedPauses() const noexcept { return completed_.load(std::memory_order_relaxed); }

      private:
        HostNowFn host_now_;
        // Odd while a pause or resume publishes; readers retry when it moved across their read.
        std::atomic<uint64_t> seq_{0};
        std::atomic<int64_t> offset_{0}; // host - guest while running (the time paused so far)
        std::atomic<int64_t> frozen_{0}; // guest time while paused
        std::atomic<bool> paused_{false};
        std::atomic<uint64_t> completed_{0};
        std::mutex mutex_{};
        uint32_t depth_{0};
    };

    // The process's guest timeline: every clock and timeout the title can observe is in this time.
    GuestTimeline& guestTimeline() noexcept;

    // A std::chrono clock over guestTimeline(). Not steady (it stops), so std::condition_variable::wait_until and
    // std::this_thread::sleep_until re-check now() after the host wait and keep waiting across a pause.
    struct GuestClock
    {
        using rep = int64_t;
        using period = std::nano;
        using duration = std::chrono::nanoseconds;
        using time_point = std::chrono::time_point<GuestClock>;
        static constexpr bool is_steady = false;

        static time_point now() noexcept { return time_point(duration(guestTimeline().now())); }
    };

    // How far guest time is behind host steady time (the total paused, including a pause in progress).
    std::chrono::nanoseconds guestTimeLag() noexcept;
    // The FILETIME (100 ns since 1601) the title sees as the current system time: host wall-clock time less the lag.
    int64_t guestSystemTime100ns() noexcept;
    // The guest deadline of an NT timeout (nullopt = infinite, 0 = now, < 0 relative 100 ns, > 0 absolute FILETIME
    // in guest system time).
    std::optional<GuestClock::time_point> guestDeadline(std::optional<int64_t> timeout_100ns) noexcept;

    // Pauses guest time for its lifetime (no-op when `active` is false).
    class GuestTimePause
    {
      public:
        explicit GuestTimePause(bool active = true) noexcept : active_(active)
        {
            if (active_)
            {
                guestTimeline().pause();
            }
        }
        ~GuestTimePause()
        {
            if (active_)
            {
                guestTimeline().resume();
            }
        }
        GuestTimePause(const GuestTimePause&) = delete;
        GuestTimePause& operator=(const GuestTimePause&) = delete;

      private:
        bool active_;
    };
} // namespace ame::nt
