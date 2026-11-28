// Title quirks: quirk lookup by PE identity, watchdog hold policy over fake PSO counters, the watchdog thread
// match, and NtDelayExecution held and plain waits.

#include "common/pe_image.hpp"
#include "nt/runtime.hpp"
#include "nt/title_quirks.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>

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

    namespace wd = ame::nt::watchdog_hold;
    using wd::Clock;
    using std::chrono::milliseconds;
    using std::chrono::seconds;

    void testLookup()
    {
        ame::pe::Image img{};
        img.time_date_stamp = 0x6AF783D4;
        img.size_of_image = 0x0B06D000;
        img.check_sum = 0x072AA97F;
        const ame::nt::TitleQuirks* q = ame::nt::findTitleQuirks(img);
        CHECK(q != nullptr);
        CHECK(q && q->watchdog_routine_rva == 0x2215A60 && q->watchdog_thread_start_rva == 0x2215EA0);
        CHECK(q && q->watchdog_hold_slice_ms > 2000);

        img.check_sum ^= 1;
        CHECK(ame::nt::findTitleQuirks(img) == nullptr);
    }

    void testPolicy()
    {
        const auto t0 = Clock::time_point{} + seconds(1000);
        wd::Policy p{seconds(5)};

        CHECK(!p.shouldHold({0, 0}, t0));
        CHECK(p.shouldHold({3, 1}, t0)); // in flight
        CHECK(p.shouldHold({3, 1}, t0 + seconds(60)));
        CHECK(p.shouldHold({3, 3}, t0 + seconds(61))); // all done: grace from the last busy check
        CHECK(p.shouldHold({3, 3}, t0 + seconds(65)));
        CHECK(!p.shouldHold({3, 3}, t0 + seconds(66)));
        CHECK(!p.shouldHold({3, 3}, t0 + seconds(600)));

        // Creations that started and finished between two checks still count as activity.
        CHECK(p.shouldHold({10, 10}, t0 + seconds(700)));
        CHECK(!p.shouldHold({10, 10}, t0 + seconds(706)));

        // Nothing new: a hang with no compiles is never held.
        for (int i = 0; i < 60; ++i)
        {
            CHECK(!p.shouldHold({10, 10}, t0 + seconds(800 + i)));
        }
    }

    const ame::nt::TitleQuirks kQuirk{
        .name = "test.exe",
        .watchdog_thread_start_rva = 0x1000,
        .watchdog_routine_rva = 0x2000,
        .watchdog_hold_slice_ms = 300,
    };
    constexpr uint64_t kBase = 0x140000000;

    void testThreadMatch()
    {
        uint64_t block[3] = {kBase + 0x2000, 0, 0};
        uint64_t other[3] = {kBase + 0x3000, 0, 0};
        const auto arg = reinterpret_cast<uint64_t>(block);
        CHECK(wd::isWatchdogStart(kQuirk, kBase, kBase + 0x1000, arg));
        CHECK(!wd::isWatchdogStart(kQuirk, kBase, kBase + 0x1000, reinterpret_cast<uint64_t>(other)));
        // A different start routine is not dereferenced (its argument need not be a pointer).
        CHECK(!wd::isWatchdogStart(kQuirk, kBase, kBase + 0x1004, 0x1234));
        CHECK(!wd::isWatchdogStart(kQuirk, kBase, kBase + 0x1000, 0));
    }

    void testDelay()
    {
        std::atomic<uint64_t> requested{0};
        std::atomic<uint64_t> finished{0};
        wd::arm(kQuirk, kBase, wd::Mode::hold, [&] {
            return wd::WorkCounts{requested.load(), finished.load()};
        });

        uint64_t block[3] = {kBase + 0x2000, 0, 0};
        wd::onThreadCreated(kBase + 0x1000, reinterpret_cast<uint64_t>(block), 44);
        wd::onThreadCreated(kBase + 0x5000, 0x1234, 48);

        ame::nt::WindowsRuntime rt;
        auto elapsed = [](Clock::time_point since) { return Clock::now() - since; };

        // Other threads sleep themselves.
        auto t = Clock::now();
        CHECK(!wd::delay(rt, 48, t + seconds(10)));
        CHECK(elapsed(t) < milliseconds(50));

        // Idle: the watchdog sleeps exactly its interval.
        t = Clock::now();
        CHECK(wd::delay(rt, 44, t + milliseconds(50)));
        CHECK(elapsed(t) >= milliseconds(50) && elapsed(t) < milliseconds(250));

        // A compile in flight: the 50 ms tick wait lasts the whole 300 ms slice.
        requested = 1;
        t = Clock::now();
        CHECK(wd::delay(rt, 44, t + milliseconds(50)));
        CHECK(elapsed(t) >= milliseconds(300) && elapsed(t) < milliseconds(600));
    }
} // namespace

int main()
{
    testLookup();
    testPolicy();
    testThreadMatch();
    testDelay();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("title_quirks: all checks passed\n");
    return 0;
}
