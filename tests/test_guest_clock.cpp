// Guest time: the pause/resume arithmetic on a fake host clock, monotonic reads across concurrent pauses, the
// process clock and NT timeouts (relative, absolute FILETIME, infinite), and waits whose timeouts a pause shifts.

#include "check.hpp"
#include "nt/guest_clock.hpp"
#include "nt/sync_objects.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace
{
    using ame::nt::GuestClock;
    using ame::nt::GuestTimeline;
    using ame::nt::guestTimeline;
    using std::chrono::milliseconds;
    using Host = std::chrono::steady_clock;

    std::atomic<int64_t> g_fake_host{0};
    int64_t fakeHost() noexcept
    {
        return g_fake_host.load();
    }

    void testArithmetic()
    {
        g_fake_host = 1'000'000;
        GuestTimeline t{&fakeHost};
        CHECK(t.now() == 1'000'000);
        CHECK(!t.paused());

        g_fake_host = 1'000'500;
        t.pause();
        CHECK(t.paused());
        CHECK(t.now() == 1'000'500);
        g_fake_host = 9'000'000;
        CHECK(t.now() == 1'000'500); // frozen

        // Nested: only the outermost resume lets time run again.
        t.pause();
        t.resume();
        CHECK(t.paused());
        CHECK(t.now() == 1'000'500);
        CHECK(t.completedPauses() == 0);

        t.resume();
        CHECK(!t.paused());
        CHECK(t.completedPauses() == 1);
        CHECK(t.now() == 1'000'500); // continues exactly from the frozen value
        g_fake_host = 9'000'700;
        CHECK(t.now() == 1'001'200);
        const GuestTimeline::Reading r = t.read();
        CHECK(r.host_ns - r.guest_ns == 9'000'000 - 1'000'500); // offset by exactly the pause

        // A second pause adds its length to the offset.
        t.pause();
        g_fake_host = 9'500'700;
        t.resume();
        CHECK(t.now() == 1'001'200);
        g_fake_host = 9'500'800;
        CHECK(t.now() == 1'001'300);
        CHECK(t.completedPauses() == 2);

        // An unbalanced resume is ignored.
        t.resume();
        CHECK(!t.paused() && t.now() == 1'001'300);
    }

    // Readers on several threads see guest time never go backwards while another thread pauses and resumes it,
    // and never move while it is paused.
    void testMonotonicStress()
    {
        GuestTimeline t{+[]() noexcept {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(Host::now().time_since_epoch()).count();
        }};
        std::atomic<bool> stop{false};
        std::atomic<int> backwards{0};
        std::atomic<int> moved_while_paused{0};
        std::atomic<uint64_t> reads{0};
        std::vector<std::thread> readers;
        for (int i = 0; i < 6; ++i)
        {
            readers.emplace_back([&] {
                int64_t last = 0;
                uint64_t n = 0;
                while (!stop.load(std::memory_order_relaxed))
                {
                    const int64_t v = t.now();
                    if (v < last)
                    {
                        backwards.fetch_add(1);
                    }
                    last = v;
                    ++n;
                }
                reads.fetch_add(n);
            });
        }
        std::thread checker([&] {
            while (!stop.load(std::memory_order_relaxed))
            {
                // Two reads while a pause holds: the second must equal the first. Only meaningful when no
                // resume happened between them, which the pause count tells.
                const uint64_t before = t.completedPauses();
                if (t.paused())
                {
                    const int64_t a = t.now();
                    const int64_t b = t.now();
                    if (t.paused() && t.completedPauses() == before && a != b)
                    {
                        moved_while_paused.fetch_add(1);
                    }
                }
            }
        });
        for (int i = 0; i < 20000; ++i)
        {
            t.pause();
            if ((i & 7) == 0)
            {
                std::this_thread::yield();
            }
            t.resume();
        }
        stop = true;
        for (auto& r : readers)
        {
            r.join();
        }
        checker.join();
        CHECK(backwards.load() == 0);
        CHECK(moved_while_paused.load() == 0);
        CHECK(t.completedPauses() == 20000);
        CHECK(reads.load() > 0);
        std::printf("guest_clock: %llu monotonic reads across 20000 pauses\n",
                    static_cast<unsigned long long>(reads.load()));
    }

    void testProcessClock()
    {
        const auto lag0 = ame::nt::guestTimeLag();
        const int64_t sys0 = ame::nt::guestSystemTime100ns();
        const auto g0 = GuestClock::now();
        {
            const ame::nt::GuestTimePause pause{};
            std::this_thread::sleep_for(milliseconds(100));
            CHECK(GuestClock::now() - g0 < milliseconds(5));
        }
        const auto lag1 = ame::nt::guestTimeLag();
        CHECK(lag1 - lag0 >= milliseconds(100) && lag1 - lag0 < milliseconds(300));
        // System time as the title sees it moved by only the unpaused part.
        const int64_t sys1 = ame::nt::guestSystemTime100ns();
        CHECK(sys1 - sys0 >= 0 && sys1 - sys0 < 50 * 10'000);
        // An inactive pause does nothing.
        {
            const ame::nt::GuestTimePause none{false};
            CHECK(!guestTimeline().paused());
        }
    }

    void testDeadlines()
    {
        using ame::nt::guestDeadline;
        CHECK(!guestDeadline(std::nullopt));
        const auto now = GuestClock::now();
        const auto zero = *guestDeadline(0);
        CHECK(zero >= now && zero - now < milliseconds(5));
        const auto rel = *guestDeadline(-10 * 10'000); // 10 ms relative
        CHECK(rel - now >= milliseconds(10) && rel - now < milliseconds(15));
        const auto abs = *guestDeadline(ame::nt::guestSystemTime100ns() + 10 * 10'000); // 10 ms ahead, absolute
        CHECK(abs - now >= milliseconds(5) && abs - now < milliseconds(15));
        CHECK(*guestDeadline(ame::nt::guestSystemTime100ns() - 10'000'000) <= GuestClock::now()); // in the past
        CHECK(*guestDeadline(INT64_MIN) == GuestClock::time_point::max());                        // Sleep(INFINITE)
    }

    // Pauses guest time from `at` for `length` on a helper thread.
    std::thread pauseLater(milliseconds at, milliseconds length)
    {
        return std::thread([at, length] {
            std::this_thread::sleep_for(at);
            const ame::nt::GuestTimePause pause{};
            std::this_thread::sleep_for(length);
        });
    }

    void testWaits()
    {
        using namespace ame::nt;
        auto ev = std::make_shared<NtEvent>(EventType::notification, false);

        // A 200 ms timeout with a 300 ms pause inside it times out after about 500 ms.
        {
            std::thread p = pauseLater(milliseconds(50), milliseconds(300));
            const auto t0 = Host::now();
            CHECK(waitForSingleObject(ev, -200 * 10'000) == kStatusTimeout);
            const auto took = Host::now() - t0;
            p.join();
            CHECK(took >= milliseconds(480) && took < milliseconds(900));
        }
        // The same for several objects and an absolute (FILETIME) timeout.
        {
            auto ev2 = std::make_shared<NtEvent>(EventType::synchronization, false);
            std::thread p = pauseLater(milliseconds(50), milliseconds(300));
            const auto t0 = Host::now();
            const int64_t due = guestSystemTime100ns() + 200 * 10'000;
            CHECK(waitForMultipleObjects({ev, ev2}, false, due) == kStatusTimeout);
            const auto took = Host::now() - t0;
            p.join();
            CHECK(took >= milliseconds(480) && took < milliseconds(900));
        }
        // A signal during a pause still ends the wait at once.
        {
            std::thread p = pauseLater(milliseconds(0), milliseconds(400));
            std::this_thread::sleep_for(milliseconds(20));
            std::thread s([&] {
                std::this_thread::sleep_for(milliseconds(50));
                ev->set();
            });
            const auto t0 = Host::now();
            CHECK(waitForSingleObject(ev, -100 * 10'000) == kStatusWait0);
            const auto took = Host::now() - t0;
            s.join();
            p.join();
            CHECK(took < milliseconds(300));
            ev->reset();
        }
        // A wait that starts while paused runs its whole timeout once the pause ends.
        {
            std::thread p = pauseLater(milliseconds(0), milliseconds(300));
            std::this_thread::sleep_for(milliseconds(20));
            const auto t0 = Host::now();
            CHECK(waitForSingleObject(ev, -50 * 10'000) == kStatusTimeout);
            const auto took = Host::now() - t0;
            p.join();
            CHECK(took >= milliseconds(320) && took < milliseconds(700));
        }
        // Sleeps and condition-variable waits on guest deadlines (NtDelayExecution, NtWaitForAlertByThreadId).
        {
            std::thread p = pauseLater(milliseconds(20), milliseconds(200));
            const auto t0 = Host::now();
            std::this_thread::sleep_until(GuestClock::now() + milliseconds(100));
            const auto took = Host::now() - t0;
            p.join();
            CHECK(took >= milliseconds(290) && took < milliseconds(700));
        }
        {
            std::mutex m;
            std::condition_variable cv;
            std::thread p = pauseLater(milliseconds(20), milliseconds(200));
            const auto t0 = Host::now();
            std::unique_lock lock(m);
            const bool woke = cv.wait_until(lock, GuestClock::now() + milliseconds(100), [] { return false; });
            const auto took = Host::now() - t0;
            lock.unlock();
            p.join();
            CHECK(!woke);
            CHECK(took >= milliseconds(290) && took < milliseconds(700));
        }
    }
} // namespace

int main()
{
    testArithmetic();
    testMonotonicStress();
    testProcessClock();
    testDeadlines();
    testWaits();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("guest_clock: all checks passed\n");
    return 0;
}
