#include "nt/guest_clock.hpp"

#include <limits>

namespace ame::nt
{
    namespace
    {
        constexpr int64_t kWindowsEpochOffset100ns = 116444736000000000LL;

        int64_t hostSteadyNs() noexcept
        {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        }
    } // namespace

    GuestTimeline::Reading GuestTimeline::read() const noexcept
    {
        for (;;)
        {
            const uint64_t s1 = seq_.load(std::memory_order_acquire);
            if ((s1 & 1) != 0)
            {
                __builtin_ia32_pause();
                continue;
            }
            const int64_t host = host_now_();
            // The host clock read (rdtsc) must not move past the re-check below: a pause that read its host time
            // before ours would otherwise go unnoticed, and we would return more than its frozen time.
            __builtin_ia32_lfence();
            const bool paused = paused_.load(std::memory_order_relaxed);
            const int64_t guest =
                paused ? frozen_.load(std::memory_order_relaxed) : host - offset_.load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (seq_.load(std::memory_order_relaxed) == s1)
            {
                return Reading{host, guest};
            }
        }
    }

    void GuestTimeline::pause() noexcept
    {
        std::lock_guard lock(mutex_);
        if (depth_++ != 0)
        {
            return;
        }
        // Publish "in progress" before reading the host clock: a reader whose host time is later than ours then
        // sees the sequence move and retries.
        seq_.fetch_add(1, std::memory_order_acq_rel);
        const int64_t host = host_now_();
        frozen_.store(host - offset_.load(std::memory_order_relaxed), std::memory_order_relaxed);
        paused_.store(true, std::memory_order_relaxed);
        seq_.fetch_add(1, std::memory_order_release);
    }

    void GuestTimeline::resume() noexcept
    {
        std::lock_guard lock(mutex_);
        if (depth_ == 0 || --depth_ != 0)
        {
            return;
        }
        seq_.fetch_add(1, std::memory_order_acq_rel);
        const int64_t host = host_now_();
        // Guest time continues from the frozen value: the pause's whole length joins the offset.
        offset_.store(host - frozen_.load(std::memory_order_relaxed), std::memory_order_relaxed);
        paused_.store(false, std::memory_order_relaxed);
        seq_.fetch_add(1, std::memory_order_release);
        completed_.fetch_add(1, std::memory_order_relaxed);
    }

    GuestTimeline& guestTimeline() noexcept
    {
        static GuestTimeline t{&hostSteadyNs};
        return t;
    }

    std::chrono::nanoseconds guestTimeLag() noexcept
    {
        const GuestTimeline::Reading r = guestTimeline().read();
        return std::chrono::nanoseconds(r.host_ns - r.guest_ns);
    }

    int64_t guestSystemTime100ns() noexcept
    {
        const int64_t lag_100ns = guestTimeLag().count() / 100;
        const int64_t wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::system_clock::now().time_since_epoch())
                                    .count();
        return wall_ns / 100 + kWindowsEpochOffset100ns - lag_100ns;
    }

    std::optional<GuestClock::time_point> guestDeadline(std::optional<int64_t> timeout_100ns) noexcept
    {
        if (!timeout_100ns)
        {
            return std::nullopt;
        }
        const int64_t t = *timeout_100ns;
        const GuestClock::time_point now = GuestClock::now();
        if (t == 0)
        {
            return now;
        }
        uint64_t ticks = 0;
        if (t < 0)
        {
            ticks = static_cast<uint64_t>(-(t + 1)) + 1;
        }
        else
        {
            const int64_t cur = guestSystemTime100ns();
            if (t <= cur)
            {
                return now;
            }
            ticks = static_cast<uint64_t>(t - cur);
        }
        // Sleep(INFINITE) arrives as a relative INT64_MIN: clamp instead of overflowing.
        const uint64_t room = static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - now.time_since_epoch().count());
        if (ticks > room / 100)
        {
            return GuestClock::time_point::max();
        }
        return now + std::chrono::nanoseconds(static_cast<int64_t>(ticks * 100));
    }
} // namespace ame::nt
