#include "nt/title_quirks.hpp"
#include "common/log.hpp"
#include "common/pe_image.hpp"
#include "nt/runtime.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <thread>
#include <utility>

namespace ame::nt
{
    namespace
    {
        constexpr std::array kTitleQuirks{
            // game_scarlett_master.exe. Its watchdog (RVA 0x2215EA0, sub_142215A60) loops QueryPerformanceCounter,
            // Sleep(1000), QueryPerformanceCounter. A Sleep over 2 s re-arms the 30-tick countdown and heartbeat at
            // qword_1471B6338; otherwise an unchanged heartbeat counts a tick, and after 30 it calls qword_1471B6348
            // and writes to address 0 (game+0x2215C35).
            TitleQuirks{
                .name = "game_scarlett_master.exe",
                .time_date_stamp = 0x6AF783D4,
                .size_of_image = 0x0B06D000,
                .check_sum = 0x072AA97F,
                .watchdog_thread_start_rva = 0x2215EA0,
                .watchdog_routine_rva = 0x2215A60,
                .watchdog_hold_slice_ms = 5000,
            },
        };
    } // namespace

    const TitleQuirks* findTitleQuirks(const pe::Image& img) noexcept
    {
        for (const auto& q : kTitleQuirks)
        {
            if (q.time_date_stamp == img.time_date_stamp && q.size_of_image == img.size_of_image &&
                q.check_sum == img.check_sum)
            {
                return &q;
            }
        }
        return nullptr;
    }

    namespace watchdog_hold
    {
        namespace
        {
            constexpr auto kGrace = std::chrono::seconds(5);
            constexpr auto kPollInterval = std::chrono::milliseconds(100);
            constexpr auto kLogInterval = std::chrono::seconds(10);
            constexpr auto kHeldLogInterval = std::chrono::seconds(30);

            struct State
            {
                const TitleQuirks* quirks{nullptr};
                uint64_t image_base{0};
                Mode held_mode{Mode::normal};
                WorkProbe probe{};
                std::atomic<bool> armed{false};
                std::atomic<uint64_t> tid{0};

                // Watchdog thread only.
                Policy hold_policy{kGrace};
                std::optional<Clock::time_point> held_since{};
                std::optional<Clock::time_point> last_log{};
                uint64_t held_calls{0};
            };

            State& global()
            {
                static State s;
                return s;
            }

            bool wantsHold(State& s, Clock::time_point now, WorkCounts* counts)
            {
                const WorkCounts c = s.probe ? s.probe() : WorkCounts{};
                if (counts)
                {
                    *counts = c;
                }
                return s.hold_policy.shouldHold(c, now) || s.held_mode == Mode::off;
            }

            double secondsBetween(Clock::time_point a, Clock::time_point b)
            {
                return std::chrono::duration<double>(b - a).count();
            }
        } // namespace

        Mode modeFromEnv() noexcept
        {
            const char* v = std::getenv("AME_WATCHDOG");
            if (!v || std::strcmp(v, "hold") == 0)
            {
                return Mode::hold;
            }
            if (std::strcmp(v, "off") == 0)
            {
                return Mode::off;
            }
            if (std::strcmp(v, "normal") != 0)
            {
                AME_LOG_WARN("nt", "AME_WATCHDOG=%s is not hold, off or normal; using hold", v);
                return Mode::hold;
            }
            return Mode::normal;
        }

        const char* modeName(Mode m) noexcept
        {
            switch (m)
            {
            case Mode::normal:
                return "normal";
            case Mode::hold:
                return "hold";
            case Mode::off:
                return "off";
            }
            return "?";
        }

        bool Policy::shouldHold(const WorkCounts& counts, Clock::time_point now) noexcept
        {
            if (counts.requested > counts.finished || counts.finished != finished_)
            {
                busy_ = now;
                finished_ = counts.finished;
            }
            return busy_ && now - *busy_ < grace_;
        }

        bool isWatchdogStart(const TitleQuirks& q, uint64_t image_base, uint64_t start_routine,
                               uint64_t start_argument) noexcept
        {
            if (q.watchdog_thread_start_rva == 0 || start_argument == 0 ||
                start_routine != image_base + q.watchdog_thread_start_rva)
            {
                return false;
            }
            uint64_t routine = 0;
            std::memcpy(&routine, reinterpret_cast<const void*>(start_argument), sizeof(routine));
            return routine == image_base + q.watchdog_routine_rva;
        }

        void arm(const TitleQuirks& q, uint64_t image_base, Mode m, WorkProbe probe)
        {
            if (q.watchdog_thread_start_rva == 0)
            {
                return;
            }
            if (m == Mode::normal)
            {
                AME_LOG_INFO("nt", "%.*s: watchdog quirk not armed (AME_WATCHDOG=normal)",
                             static_cast<int>(q.name.size()), q.name.data());
                return;
            }
            State& s = global();
            s.quirks = &q;
            s.image_base = image_base;
            s.held_mode = m;
            s.probe = std::move(probe);
            s.armed.store(true, std::memory_order_release);
            AME_LOG_INFO("nt", "%.*s: watchdog quirk armed (%s), routine +0x%" PRIX32,
                         static_cast<int>(q.name.size()), q.name.data(), modeName(m), q.watchdog_routine_rva);
        }

        void onThreadCreated(uint64_t start_routine, uint64_t start_argument, uint64_t tid) noexcept
        {
            State& s = global();
            if (!s.armed.load(std::memory_order_acquire) ||
                !isWatchdogStart(*s.quirks, s.image_base, start_routine, start_argument))
            {
                return;
            }
            s.tid.store(tid, std::memory_order_release);
            AME_LOG_INFO("nt", "watchdog thread is tid %" PRIu64, tid);
        }

        bool delay(WindowsRuntime& rt, uint64_t tid, Clock::time_point deadline)
        {
            State& s = global();
            if (tid == 0 || s.tid.load(std::memory_order_acquire) != tid)
            {
                return false;
            }

            const auto start = Clock::now();
            WorkCounts counts{};
            if (!wantsHold(s, start, &counts))
            {
                if (s.held_since)
                {
                    AME_LOG_INFO("nt", "watchdog released after %.1f s (%" PRIu64 " held waits)",
                                 secondsBetween(*s.held_since, start), s.held_calls);
                    s.held_since.reset();
                }
                std::this_thread::sleep_until(deadline);
                return true;
            }

            const bool new_hold = !s.held_since;
            if (new_hold)
            {
                s.held_since = start;
                s.held_calls = 0;
            }
            if (!s.last_log || start - *s.last_log >= (new_hold ? kLogInterval : kHeldLogInterval))
            {
                s.last_log = start;
                AME_LOG_INFO("nt", "watchdog hold: %" PRIu64 " PSO creations in flight, %.0f s",
                             counts.requested - std::min(counts.requested, counts.finished),
                             secondsBetween(*s.held_since, start));
            }
            ++s.held_calls;

            // Each held wait returns after at most one slice, which the watchdog reads as a suspend and re-arms
            // its countdown, so its stop flag is still polled during long holds.
            const auto limit = std::max(deadline, start + std::chrono::milliseconds(s.quirks->watchdog_hold_slice_ms));
            for (auto now = start; now < limit && !rt.isTerminated(); now = Clock::now())
            {
                if (now >= deadline && !wantsHold(s, now, nullptr))
                {
                    break;
                }
                std::this_thread::sleep_until(std::min(limit, now + kPollInterval));
            }
            return true;
        }
    } // namespace watchdog_hold
} // namespace ame::nt
