// d3d12_xs present overlay: PSO compile counters under concurrent creation and overlay show / hide timing.

#include "check.hpp"
#include "xbox/d3d12/overlay.hpp"

#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

namespace
{
    namespace d3d = ame::xbox::d3d12;
    using Clock = std::chrono::steady_clock;
    using std::chrono::milliseconds;

    void testCounters()
    {
        constexpr int kThreads = 8;
        constexpr int kPerThread = 1000;
        const d3d::CompileCounts before = d3d::psoCompileCounts();
        std::atomic<bool> consistent{true};
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t)
        {
            threads.emplace_back([t, &consistent] {
                for (int i = 0; i < kPerThread; ++i)
                {
                    d3d::psoCompileBegin();
                    d3d::psoCompileEnd(t == 0 && i % 10 == 0);
                    const d3d::CompileCounts c = d3d::psoCompileCounts();
                    if (c.finished > c.requested || c.failed > c.finished)
                    {
                        consistent = false;
                    }
                }
            });
        }
        for (auto& t : threads)
        {
            t.join();
        }
        CHECK(consistent);
        const d3d::CompileCounts after = d3d::psoCompileCounts();
        CHECK(after.requested - before.requested == kThreads * kPerThread);
        CHECK(after.finished - before.finished == kThreads * kPerThread);
        CHECK(after.failed - before.failed == kPerThread / 10);
    }

    void testOverlayTiming()
    {
        d3d::CompileOverlay o(milliseconds(1000));
        const Clock::time_point t0{};
        CHECK(o.update({0, 0, 0}, t0).empty());
        CHECK(o.update({10, 0, 0}, t0 + milliseconds(100)) == "Compiling shaders... 0/10");
        // In flight: stays up however long nothing moves.
        CHECK(o.update({10, 4, 1}, t0 + milliseconds(200)) == "Compiling shaders... 4/10 (1 failed)");
        CHECK(!o.update({10, 4, 1}, t0 + milliseconds(5000)).empty());
        CHECK(o.update({12, 12, 1}, t0 + milliseconds(6000)) == "Compiling shaders... 12/12 (1 failed)");
        CHECK(!o.takeFinishedBurst());
        // Lingers for a second after the last change, then hides and reports the burst once.
        CHECK(!o.update({12, 12, 1}, t0 + milliseconds(6900)).empty());
        CHECK(o.update({12, 12, 1}, t0 + milliseconds(7000)).empty());
        const auto burst = o.takeFinishedBurst();
        CHECK(burst && burst->counts.requested == 12 && burst->counts.finished == 12 && burst->counts.failed == 1);
        CHECK(burst && burst->duration == milliseconds(5900));
        CHECK(!o.takeFinishedBurst());
        CHECK(o.update({12, 12, 1}, t0 + milliseconds(9000)).empty());
        // The next loading phase counts from zero.
        CHECK(o.update({15, 13, 1}, t0 + milliseconds(10000)) == "Compiling shaders... 1/3");

        // Startup logo: stays up for the hold duration and through initial compilation, then stays off.
        d3d::StartupLogo logo(milliseconds(5000));
        CHECK(logo.update(false, t0));
        CHECK(logo.update(false, t0 + milliseconds(4999)));
        CHECK(logo.update(true, t0 + milliseconds(5000)));  // still compiling past 5 s
        CHECK(logo.update(true, t0 + milliseconds(12000))); // initial compile still running
        CHECK(!logo.update(false, t0 + milliseconds(12001)));
        CHECK(logo.finished());
        CHECK(!logo.update(true, t0 + milliseconds(20000))); // later loading phase does not re-show it

        d3d::StartupLogo quick(milliseconds(5000));
        CHECK(quick.update(true, t0));
        CHECK(quick.update(false, t0 + milliseconds(1000)));
        CHECK(quick.update(false, t0 + milliseconds(4999)));
        CHECK(!quick.update(false, t0 + milliseconds(5000)));

        // Notifications: expiry starts on first update() call, caps active count, clears cleanly.
        d3d::OverlayNotifications notifs(milliseconds(4000), 3);
        CHECK(notifs.update(t0).empty());
        notifs.push(""); // ignored
        CHECK(notifs.update(t0).empty());
        notifs.push("Controller connected: Pad A");
        // First shown at t0 + 10 s (e.g. after shader compilation); lasts 4 s from then.
        CHECK(notifs.update(t0 + milliseconds(10000)) == "Controller connected: Pad A");
        notifs.push("Controller disconnected: Pad A");
        CHECK(notifs.update(t0 + milliseconds(12000)) ==
              "Controller connected: Pad A\nController disconnected: Pad A");
        // First entry expires at 14 s; second stays until 16 s.
        CHECK(notifs.update(t0 + milliseconds(14000)) == "Controller disconnected: Pad A");
        CHECK(notifs.update(t0 + milliseconds(15999)) == "Controller disconnected: Pad A");
        CHECK(notifs.update(t0 + milliseconds(16000)).empty());
        // Capacity cap drops oldest.
        notifs.push("n1");
        notifs.push("n2");
        notifs.push("n3");
        notifs.push("n4");
        CHECK(notifs.update(t0 + milliseconds(20000)) == "n2\nn3\nn4");
        notifs.clear();
        CHECK(notifs.update(t0 + milliseconds(20001)).empty());
    }

    // Which frames each AME_COMPILE_HOLD mode holds at PresentX.
    void testHoldPolicy()
    {
        using d3d::CompileHoldMode;
        // Loading screens draw 1-30 a frame, world frames thousands.
        constexpr uint64_t kLoadingScreen = 7;
        constexpr uint64_t kWorld = 5000;
        CHECK(d3d::holdsAtPresent(CompileHoldMode::loading, 0)); // before the first frame is processed
        CHECK(d3d::holdsAtPresent(CompileHoldMode::loading, kLoadingScreen));
        CHECK(d3d::holdsAtPresent(CompileHoldMode::loading, d3d::kWorldFrameDraws - 1));
        CHECK(!d3d::holdsAtPresent(CompileHoldMode::loading, d3d::kWorldFrameDraws));
        CHECK(!d3d::holdsAtPresent(CompileHoldMode::loading, kWorld));
        CHECK(!d3d::holdsAtPresent(CompileHoldMode::scene, kLoadingScreen));
        CHECK(d3d::holdsAtPresent(CompileHoldMode::scene, kWorld));
        CHECK(d3d::holdsAtPresent(CompileHoldMode::always, kLoadingScreen));
        CHECK(d3d::holdsAtPresent(CompileHoldMode::always, kWorld));
        CHECK(!d3d::holdsAtPresent(CompileHoldMode::off, kLoadingScreen));
        CHECK(!d3d::holdsAtPresent(CompileHoldMode::off, kWorld));
    }
} // namespace

int main()
{
    testCounters();
    testOverlayTiming();
    testHoldPolicy();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] %d overlay checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] PSO compile counters, overlay timing and the compile hold policy\n");
    return 0;
}
