// Stress and correctness for the NT sync layer.
//
// Every object scenario runs on the portable backend, the active host backend (/dev/ntsync), and through
// kernelbase.dll -> ntdll.dll -> syscall dispatcher on guest threads. Guest-only scenarios cover thread handles
// and user-mode primitives (critical sections, SRW locks, condition variables, WaitOnAddress, InitOnce).
//
// Usage: test_sync_stress [--iters N] [path/to/ntdll.dll]
//   AME_SYNC_STRESS_ITERS     iteration multiplier (default 1)
//   AME_SYNC_STRESS_TIMEOUT_S per-scenario timeout in seconds (default 60)
//   AME_GAMEOS_NTDLL          ntdll.dll path when none is given
//   AME_SYNC_BACKEND=portable force the portable backend for guest scenarios

#include "common/types.hpp"
#include "nt/ldr.hpp"
#include "nt/nt_types.hpp"
#include "nt/runtime.hpp"
#include "platform/host_sync.hpp"
#include "platform/native_exec.hpp"

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace
{
    int g_failures = 0;

    // Scenario-local check: prints and fails the current scenario (the runner counts the failure).
#define CHECK(expr)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(expr))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #expr);                       \
            return false;                                                                                              \
        }                                                                                                              \
    } while (false)

    // Worker-thread check. Guest threads run with syscall user dispatch armed, so they must not issue
    // host syscalls (stdio included); failures are recorded and reported by the main thread.
    std::atomic<uint32_t> g_worker_errors{0};
    std::atomic<int> g_worker_error_line{0};
    std::atomic<const char*> g_worker_error_expr{nullptr};

    void record_worker_error(int line, const char* expr) noexcept
    {
        if (g_worker_errors.fetch_add(1, std::memory_order_acq_rel) == 0)
        {
            g_worker_error_line.store(line, std::memory_order_release);
            g_worker_error_expr.store(expr, std::memory_order_release);
        }
    }

#define WCHECK(expr)                                                                                                   \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(expr))                                                                                                   \
        {                                                                                                              \
            record_worker_error(__LINE__, #expr);                                                                      \
        }                                                                                                              \
    } while (false)

    constexpr uint32_t kInfinite = 0xFFFFFFFFu;
    constexpr uint32_t kWaitTimeout = 0x102u;
    constexpr uint32_t kWaitAbandoned0 = 0x80u;
    constexpr uint32_t kWaitFailed = 0xFFFFFFFFu;
    constexpr uint32_t kErrorNotOwner = 288u;
    constexpr uint32_t kErrorTooManyPosts = 298u;
    constexpr uint32_t kErrorTimeout = 1460u;
    constexpr uint32_t kJoinTimeoutMs = 30000u;

    using ClockType = std::chrono::steady_clock;

    int64_t elapsedMs(ClockType::time_point since) noexcept
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(ClockType::now() - since).count();
    }

    // Watchdog: fails the process (instead of hanging ctest) when a scenario stalls
    class Watchdog
    {
      public:
        void start(int64_t limit_ms)
        {
            limit_ms_ = limit_ms;
            thread_ = std::thread([this]() { run(); });
        }

        void stop()
        {
            stop_.store(true, std::memory_order_release);
            if (thread_.joinable())
            {
                thread_.join();
            }
        }

        void enter(const char* scenario) noexcept
        {
            started_ms_.store(nowMs(), std::memory_order_release);
            scenario_.store(scenario, std::memory_order_release);
        }

        void leave() noexcept { scenario_.store(nullptr, std::memory_order_release); }

      private:
        static int64_t nowMs() noexcept
        {
            return std::chrono::duration_cast<std::chrono::milliseconds>(ClockType::now().time_since_epoch())
                .count();
        }

        void run()
        {
            while (!stop_.load(std::memory_order_acquire))
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                const char* scenario = scenario_.load(std::memory_order_acquire);
                if (scenario && nowMs() - started_ms_.load(std::memory_order_acquire) > limit_ms_)
                {
                    std::fprintf(stderr,
                                 "[FAIL] watchdog: scenario '%s' stalled for more than %" PRId64
                                 " ms (deadlock or lost wakeup); worker errors=%u\n",
                                 scenario, limit_ms_, g_worker_errors.load());
                    std::fflush(stderr);
                    std::_Exit(2);
                }
            }
        }

        std::thread thread_{};
        std::atomic<bool> stop_{false};
        std::atomic<const char*> scenario_{nullptr};
        std::atomic<int64_t> started_ms_{0};
        int64_t limit_ms_{60000};
    };

    Watchdog g_watchdog;

    // Uniform Win32-style view over a sync implementation
    class SyncApi
    {
      public:
        virtual ~SyncApi() = default;

        virtual const char* name() const noexcept = 0;

        virtual uint64_t createEvent(bool manual_reset, bool initial_state) = 0;
        virtual bool setEvent(uint64_t h) = 0;
        virtual bool resetEvent(uint64_t h) = 0;
        virtual bool pulseEvent(uint64_t h) = 0;
        virtual uint64_t createMutex(bool initial_owner) = 0;
        // false when the caller does not own the mutex.
        virtual bool releaseMutex(uint64_t h) = 0;
        // Returns 0 when the parameters are rejected.
        virtual uint64_t createSemaphore(int32_t initial_count, int32_t max_count) = 0;
        // false when the release would exceed the maximum count.
        virtual bool releaseSemaphore(uint64_t h, int32_t count, int32_t* prev) = 0;
        // WAIT_OBJECT_0 + i, WAIT_ABANDONED_0 + i, WAIT_TIMEOUT or WAIT_FAILED.
        virtual uint32_t wait(uint64_t h, uint32_t timeout_ms) = 0;
        virtual uint32_t waitMultiple(const uint64_t* hs, uint32_t count, bool wait_all, uint32_t timeout_ms) = 0;
        virtual void close(uint64_t h) = 0;

        // Safe to call from worker threads.
        virtual void yield() = 0;
        virtual void sleepMs(uint32_t ms) = 0;

        // Starts `fn` on a new thread; `fn` must outlive it. Returns 0 on failure.
        virtual uint64_t spawn(std::function<uint32_t()>* fn) = 0;
        // Waits for the thread to exit and releases it.
        virtual bool join(uint64_t thread, uint32_t timeout_ms) = 0;
    };

    // Owns a set of worker threads and their bodies for one scenario.
    class Workers
    {
      public:
        explicit Workers(SyncApi& api)
            : api_(api)
        {
        }

        Workers(const Workers&) = delete;
        Workers& operator=(const Workers&) = delete;

        ~Workers() { (void)joinAll(); }

        bool spawn(std::function<uint32_t()> fn)
        {
            fns_.push_back(std::move(fn));
            const uint64_t t = api_.spawn(&fns_.back());
            if (t == 0)
            {
                return false;
            }
            threads_.push_back(t);
            return true;
        }

        bool joinAll(uint32_t timeout_ms = kJoinTimeoutMs)
        {
            bool ok = true;
            for (const uint64_t t : threads_)
            {
                ok = api_.join(t, timeout_ms) && ok;
            }
            threads_.clear();
            return ok;
        }

      private:
        SyncApi& api_;
        std::deque<std::function<uint32_t()>> fns_{};
        std::vector<uint64_t> threads_{};
    };

    // Main-thread helper: polls `pred` until it holds or `timeout_ms` elapses.
    template <typename Pred>
    bool spinUntil(Pred pred, uint32_t timeout_ms = 10000)
    {
        const auto start = ClockType::now();
        while (!pred())
        {
            if (elapsedMs(start) > static_cast<int64_t>(timeout_ms))
            {
                return pred();
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        return true;
    }

    // Host backend implementation (plain std::threads)
    class BackendApi final : public SyncApi
    {
      public:
        BackendApi(ame::platform::SyncBackend& backend, const char* name)
            : backend_(backend),
              name_(name)
        {
        }

        const char* name() const noexcept override { return name_; }

        uint64_t createEvent(bool manual_reset, bool initial_state) override
        {
            return toU64(backend_.createEvent(manual_reset, initial_state));
        }
        bool setEvent(uint64_t h) override { return backend_.eventSet(toSh(h), nullptr) == ok; }
        bool resetEvent(uint64_t h) override { return backend_.eventReset(toSh(h), nullptr) == ok; }
        bool pulseEvent(uint64_t h) override { return backend_.eventPulse(toSh(h), nullptr) == ok; }
        uint64_t createMutex(bool initial_owner) override { return toU64(backend_.createMutex(initial_owner)); }

        bool releaseMutex(uint64_t h) override
        {
            const auto st = backend_.mutexRelease(toSh(h), nullptr);
            WCHECK(st == ok || st == ame::platform::SyncStatus::not_owned);
            return st == ok;
        }

        uint64_t createSemaphore(int32_t initial_count, int32_t max_count) override
        {
            return toU64(backend_.createSemaphore(initial_count, max_count));
        }

        bool releaseSemaphore(uint64_t h, int32_t count, int32_t* prev) override
        {
            const auto st = backend_.semaphoreRelease(toSh(h), count, prev);
            WCHECK(st == ok || st == ame::platform::SyncStatus::limit_exceeded);
            return st == ok;
        }

        uint32_t wait(uint64_t h, uint32_t timeout_ms) override { return waitMultiple(&h, 1, false, timeout_ms); }

        uint32_t waitMultiple(const uint64_t* hs, uint32_t count, bool wait_all, uint32_t timeout_ms) override
        {
            ame::platform::SyncHandle handles[64]{};
            for (uint32_t i = 0; i < count && i < 64; ++i)
            {
                handles[i] = toSh(hs[i]);
            }
            uint32_t index = 0;
            const bool has_timeout = timeout_ms != kInfinite;
            const int64_t timeout_100ns = -static_cast<int64_t>(timeout_ms) * 10000;
            switch (backend_.wait(handles, count, wait_all, has_timeout, has_timeout ? timeout_100ns : 0, index))
            {
            case ame::platform::SyncStatus::ok:
                return wait_all ? 0u : index;
            case ame::platform::SyncStatus::abandoned:
                return kWaitAbandoned0 + (wait_all ? 0u : index);
            case ame::platform::SyncStatus::timeout:
                return kWaitTimeout;
            default:
                return kWaitFailed;
            }
        }

        void close(uint64_t h) override { backend_.close(toSh(h)); }
        void yield() override { std::this_thread::yield(); }
        void sleepMs(uint32_t ms) override { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

        uint64_t spawn(std::function<uint32_t()>* fn) override
        {
            auto* t = new HostThread{};
            t->thread = std::thread([this, t, fn]() {
                (void)(*fn)();
                // Mirrors WindowsRuntime's guest thread exit path.
                backend_.abandonThreadMutexes();
                t->done.store(true, std::memory_order_release);
            });
            return reinterpret_cast<uint64_t>(t);
        }

        bool join(uint64_t thread, uint32_t timeout_ms) override
        {
            auto* t = reinterpret_cast<HostThread*>(thread);
            if (!spinUntil([t]() { return t->done.load(std::memory_order_acquire); }, timeout_ms))
            {
                // Leaks the stuck thread on purpose; the failing scenario is reported by the caller.
                t->thread.detach();
                return false;
            }
            t->thread.join();
            delete t;
            return true;
        }

      private:
        static constexpr auto ok = ame::platform::SyncStatus::ok;

        struct HostThread
        {
            std::thread thread{};
            std::atomic<bool> done{false};
        };

        static ame::platform::SyncHandle toSh(uint64_t h) noexcept
        {
            return static_cast<ame::platform::SyncHandle>(h);
        }
        static uint64_t toU64(ame::platform::SyncHandle h) noexcept { return static_cast<uint64_t>(h); }

        ame::platform::SyncBackend& backend_;
        const char* name_;
    };

    // Guest implementation (real kernelbase.dll on guest threads)
    template <typename Ret, typename... Args>
    Ret callWin64(uint64_t fn_va, Args... args) noexcept
    {
        using FnT = Ret(AME_WINABI*)(Args...);
        auto fn = reinterpret_cast<FnT>(fn_va);
        ame::platform::GuestExecScope scope{};
        return fn(args...);
    }

    uint32_t AME_WINABI guestThreadEntry(void* param) noexcept
    {
        return (*static_cast<std::function<uint32_t()>*>(param))();
    }

    struct KernelbaseFns
    {
        uint64_t create_event{};
        uint64_t set_event{};
        uint64_t reset_event{};
        uint64_t pulse_event{};
        uint64_t create_mutex{};
        uint64_t release_mutex{};
        uint64_t create_semaphore{};
        uint64_t release_semaphore{};
        uint64_t wait_single{};
        uint64_t wait_multiple{};
        uint64_t close_handle{};
        uint64_t create_thread{};
        uint64_t resume_thread{};
        uint64_t get_exit_code_thread{};
        uint64_t get_last_error{};
        uint64_t sleep{};
        uint64_t switch_to_thread{};
        uint64_t acquire_srw_exclusive{};
        uint64_t release_srw_exclusive{};
        uint64_t acquire_srw_shared{};
        uint64_t release_srw_shared{};
        uint64_t sleep_cv_srw{};
        uint64_t sleep_cv_cs{};
        uint64_t wake_cv{};
        uint64_t wake_all_cv{};
        uint64_t wait_on_address{};
        uint64_t wake_by_address_single{};
        uint64_t wake_by_address_all{};
        uint64_t init_once_execute_once{};
        uint64_t cs_init{};
        uint64_t cs_enter{};
        uint64_t cs_leave{};
        uint64_t cs_delete{};
    };

    class GuestApi final : public SyncApi
    {
      public:
        explicit GuestApi(const KernelbaseFns& fns)
            : f(fns)
        {
        }

        const char* name() const noexcept override { return "guest-kernelbase"; }

        uint64_t createEvent(bool manual_reset, bool initial_state) override
        {
            return callWin64<uint64_t>(f.create_event, uint64_t{0}, uint32_t{manual_reset}, uint32_t{initial_state},
                                        uint64_t{0});
        }
        bool setEvent(uint64_t h) override { return callWin64<uint32_t>(f.set_event, h) != 0; }
        bool resetEvent(uint64_t h) override { return callWin64<uint32_t>(f.reset_event, h) != 0; }
        bool pulseEvent(uint64_t h) override { return callWin64<uint32_t>(f.pulse_event, h) != 0; }

        uint64_t createMutex(bool initial_owner) override
        {
            return callWin64<uint64_t>(f.create_mutex, uint64_t{0}, uint32_t{initial_owner}, uint64_t{0});
        }

        bool releaseMutex(uint64_t h) override
        {
            const bool ok = callWin64<uint32_t>(f.release_mutex, h) != 0;
            WCHECK(ok || lastError() == kErrorNotOwner);
            return ok;
        }

        uint64_t createSemaphore(int32_t initial_count, int32_t max_count) override
        {
            return callWin64<uint64_t>(f.create_semaphore, uint64_t{0}, initial_count, max_count, uint64_t{0});
        }

        bool releaseSemaphore(uint64_t h, int32_t count, int32_t* prev) override
        {
            const bool ok = callWin64<uint32_t>(f.release_semaphore, h, count, prev) != 0;
            WCHECK(ok || lastError() == kErrorTooManyPosts);
            return ok;
        }

        uint32_t wait(uint64_t h, uint32_t timeout_ms) override
        {
            return callWin64<uint32_t>(f.wait_single, h, timeout_ms);
        }

        uint32_t waitMultiple(const uint64_t* hs, uint32_t count, bool wait_all, uint32_t timeout_ms) override
        {
            return callWin64<uint32_t>(f.wait_multiple, count, hs, uint32_t{wait_all}, timeout_ms);
        }

        void close(uint64_t h) override { WCHECK(callWin64<uint32_t>(f.close_handle, h) != 0); }
        void yield() override { (void)callWin64<uint32_t>(f.switch_to_thread); }
        void sleepMs(uint32_t ms) override { callWin64<void>(f.sleep, ms); }

        uint64_t spawn(std::function<uint32_t()>* fn) override { return createThread(fn, false); }

        bool join(uint64_t thread, uint32_t timeout_ms) override
        {
            const uint32_t r = wait(thread, timeout_ms);
            close(thread);
            return r == 0;
        }

        uint64_t createThread(std::function<uint32_t()>* fn, bool suspended, uint32_t* tid = nullptr)
        {
            return callWin64<uint64_t>(f.create_thread, uint64_t{0}, uint64_t{0},
                                        reinterpret_cast<uint64_t>(&guestThreadEntry),
                                        reinterpret_cast<uint64_t>(fn), suspended ? 0x4u /*CREATE_SUSPENDED*/ : 0u,
                                        tid);
        }

        uint32_t lastError() { return callWin64<uint32_t>(f.get_last_error); }

        const KernelbaseFns f;
    };

    // Auto-reset event: every SetEvent releases exactly one waiter, none are lost.
    bool scenarioEventAutoHandoff(SyncApi& api, uint32_t iters)
    {
        constexpr uint32_t kWaiters = 4;
        const uint32_t rounds = 200 * iters;
        const uint64_t ev = api.createEvent(false, false);
        CHECK(ev != 0);

        std::atomic<uint32_t> issued{0};
        std::atomic<uint32_t> consumed{0};
        std::atomic<uint32_t> exited{0};
        std::atomic<bool> stop{false};
        Workers ws(api);
        for (uint32_t w = 0; w < kWaiters; ++w)
        {
            CHECK(ws.spawn([&]() -> uint32_t {
                for (;;)
                {
                    WCHECK(api.wait(ev, kInfinite) == 0);
                    if (stop.load(std::memory_order_acquire))
                    {
                        exited.fetch_add(1);
                        return 0;
                    }
                    const uint32_t c = consumed.fetch_add(1) + 1;
                    WCHECK(c <= issued.load());
                }
            }));
        }

        for (uint32_t i = 1; i <= rounds; ++i)
        {
            issued.store(i);
            CHECK(api.setEvent(ev));
            CHECK(spinUntil([&]() { return consumed.load() >= i; }));
            CHECK(consumed.load() == i);
        }
        stop.store(true, std::memory_order_release);
        for (uint32_t w = 1; w <= kWaiters; ++w)
        {
            // One set per waiter, each only after the previous one was consumed (sets do not stack).
            CHECK(api.setEvent(ev));
            CHECK(spinUntil([&]() { return exited.load() >= w; }));
        }
        CHECK(ws.joinAll());
        CHECK(api.wait(ev, 0) == kWaitTimeout);
        api.close(ev);
        return true;
    }

    // Manual-reset event: a set releases every waiter and stays signaled until reset.
    bool scenarioEventManualRounds(SyncApi& api, uint32_t iters)
    {
        constexpr uint32_t kWaiters = 4;
        const uint32_t rounds = 50 * iters;
        const uint64_t gates[2] = {api.createEvent(true, false), api.createEvent(true, false)};
        CHECK(gates[0] != 0 && gates[1] != 0);

        std::atomic<uint32_t> passed{0};
        Workers ws(api);
        for (uint32_t w = 0; w < kWaiters; ++w)
        {
            CHECK(ws.spawn([&]() -> uint32_t {
                for (uint32_t r = 1; r <= rounds; ++r)
                {
                    WCHECK(api.wait(gates[r & 1u], kInfinite) == 0);
                    passed.fetch_add(1);
                }
                return 0;
            }));
        }
        for (uint32_t r = 1; r <= rounds; ++r)
        {
            CHECK(api.setEvent(gates[r & 1u]));
            CHECK(spinUntil([&]() { return passed.load() >= kWaiters * r; }));
            CHECK(passed.load() == kWaiters * r);
            CHECK(api.wait(gates[r & 1u], 0) == 0);
            CHECK(api.resetEvent(gates[r & 1u]));
            CHECK(api.wait(gates[r & 1u], 0) == kWaitTimeout);
        }
        CHECK(ws.joinAll());
        api.close(gates[0]);
        api.close(gates[1]);
        return true;
    }

    // PulseEvent: releases current waiters (one for auto-reset) and never leaves the event signaled.
    bool scenarioEventPulse(SyncApi& api, uint32_t iters)
    {
        constexpr uint32_t kWaiters = 4;
        for (uint32_t it = 0; it < iters; ++it)
        {
            for (const bool manual : {false, true})
            {
                const uint64_t ev = api.createEvent(manual, false);
                CHECK(ev != 0);
                CHECK(api.pulseEvent(ev));
                CHECK(api.wait(ev, 0) == kWaitTimeout);

                std::atomic<uint32_t> waiting{0};
                std::atomic<uint32_t> woke{0};
                std::atomic<uint32_t> pulses{0};
                Workers ws(api);
                for (uint32_t w = 0; w < kWaiters; ++w)
                {
                    CHECK(ws.spawn([&]() -> uint32_t {
                        waiting.fetch_add(1);
                        WCHECK(api.wait(ev, kInfinite) == 0);
                        const uint32_t n = woke.fetch_add(1) + 1;
                        // Auto-reset: each pulse releases at most one waiter.
                        WCHECK(manual || n <= pulses.load());
                        return 0;
                    }));
                }
                CHECK(spinUntil([&]() { return waiting.load() == kWaiters; }));
                // A waiter that has not blocked yet when a pulse fires misses it, so keep pulsing.
                for (uint32_t tries = 0; woke.load() < kWaiters && tries < 2000; ++tries)
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    pulses.fetch_add(1);
                    CHECK(api.pulseEvent(ev));
                }
                CHECK(spinUntil([&]() { return woke.load() == kWaiters; }));
                CHECK(ws.joinAll());
                CHECK(api.wait(ev, 0) == kWaitTimeout);
                api.close(ev);
            }
        }
        return true;
    }

    // Mutex ownership and recursion; releases from a non-owner fail.
    bool scenarioMutexBasic(SyncApi& api, uint32_t iters)
    {
        for (uint32_t it = 0; it < iters; ++it)
        {
            const uint64_t m = api.createMutex(true);
            CHECK(m != 0);
            CHECK(api.wait(m, 0) == 0);
            CHECK(api.wait(m, 0) == 0);
            CHECK(api.releaseMutex(m));
            CHECK(api.releaseMutex(m));
            CHECK(api.releaseMutex(m));
            CHECK(!api.releaseMutex(m));

            CHECK(api.wait(m, 0) == 0);
            std::atomic<bool> checked{false};
            {
                Workers ws(api);
                CHECK(ws.spawn([&]() -> uint32_t {
                    WCHECK(!api.releaseMutex(m));
                    WCHECK(api.wait(m, 0) == kWaitTimeout);
                    WCHECK(api.wait(m, 20) == kWaitTimeout);
                    checked.store(true);
                    return 0;
                }));
                CHECK(ws.joinAll());
            }
            CHECK(checked.load());
            CHECK(api.releaseMutex(m));
            CHECK(!api.releaseMutex(m));
            api.close(m);
        }
        return true;
    }

    // Mutual exclusion under contention, including recursive acquisition inside the section.
    bool scenarioMutexContention(SyncApi& api, uint32_t iters)
    {
        constexpr uint32_t kThreads = 4;
        const uint32_t loops = 300 * iters;
        const uint64_t m = api.createMutex(false);
        CHECK(m != 0);

        std::atomic<bool> in_section{false};
        uint64_t counter = 0;
        {
            Workers ws(api);
            for (uint32_t t = 0; t < kThreads; ++t)
            {
                CHECK(ws.spawn([&]() -> uint32_t {
                    for (uint32_t i = 0; i < loops; ++i)
                    {
                        WCHECK(api.wait(m, kInfinite) == 0);
                        WCHECK(api.wait(m, 0) == 0);
                        WCHECK(!in_section.exchange(true));
                        ++counter;
                        in_section.store(false);
                        WCHECK(api.releaseMutex(m));
                        WCHECK(api.releaseMutex(m));
                    }
                    return 0;
                }));
            }
            CHECK(ws.joinAll());
        }
        CHECK(counter == uint64_t{kThreads} * loops);
        CHECK(api.wait(m, 0) == 0);
        CHECK(api.releaseMutex(m));
        api.close(m);
        return true;
    }

    // A mutex still owned when its thread exits is abandoned: the next acquirer gets WAIT_ABANDONED.
    bool scenarioMutexAbandoned(SyncApi& api, uint32_t iters)
    {
        for (uint32_t it = 0; it < 5 * iters; ++it)
        {
            const uint64_t m = api.createMutex(false);
            const uint64_t ev = api.createEvent(false, false);
            const uint64_t sem = api.createSemaphore(1, 1);
            CHECK(m != 0 && ev != 0 && sem != 0);

            auto abandon_by_worker = [&]() -> bool {
                Workers ws(api);
                CHECK(ws.spawn([&]() -> uint32_t {
                    WCHECK(api.wait(m, kInfinite) == 0);
                    WCHECK(api.wait(m, 0) == 0); // recursion count 2 is abandoned as a whole
                    return 0x55;
                }));
                CHECK(ws.joinAll());
                return true;
            };

            // Acquired after the owner exited.
            CHECK(abandon_by_worker());
            CHECK(api.wait(m, 1000) == kWaitAbandoned0);
            CHECK(api.releaseMutex(m));
            CHECK(!api.releaseMutex(m));
            CHECK(api.wait(m, 0) == 0); // abandonment is reported once
            CHECK(api.releaseMutex(m));

            // A waiter already blocked when the owner exits.
            {
                std::atomic<bool> held{false};
                Workers ws(api);
                CHECK(ws.spawn([&]() -> uint32_t {
                    WCHECK(api.wait(m, kInfinite) == 0);
                    held.store(true);
                    api.sleepMs(10);
                    return 0;
                }));
                CHECK(spinUntil([&]() { return held.load(); }));
                CHECK(api.wait(m, 10000) == kWaitAbandoned0);
                CHECK(api.releaseMutex(m));
                CHECK(ws.joinAll());
            }

            // WaitAny reports the abandoned index; WaitAll reports abandonment too.
            CHECK(abandon_by_worker());
            const uint64_t any_set[2] = {ev, m};
            CHECK(api.waitMultiple(any_set, 2, false, 1000) == kWaitAbandoned0 + 1);
            CHECK(api.releaseMutex(m));

            CHECK(abandon_by_worker());
            const uint64_t all_set[2] = {sem, m};
            const uint32_t all_result = api.waitMultiple(all_set, 2, true, 1000);
            CHECK(all_result >= kWaitAbandoned0 && all_result < kWaitAbandoned0 + 2);
            CHECK(api.wait(sem, 0) == kWaitTimeout); // consumed by the WaitAll
            CHECK(api.releaseSemaphore(sem, 1, nullptr));
            CHECK(api.releaseMutex(m));

            api.close(sem);
            api.close(ev);
            api.close(m);
        }
        return true;
    }

    // Semaphore limits: previous counts, max enforcement, invalid parameters.
    bool scenarioSemaphoreBasic(SyncApi& api, uint32_t iters)
    {
        for (uint32_t it = 0; it < iters; ++it)
        {
            CHECK(api.createSemaphore(6, 5) == 0);
            CHECK(api.createSemaphore(0, 0) == 0);
            const uint64_t s = api.createSemaphore(0, 5);
            CHECK(s != 0);
            CHECK(api.wait(s, 0) == kWaitTimeout);
            int32_t prev = -1;
            CHECK(api.releaseSemaphore(s, 3, &prev));
            CHECK(prev == 0);
            CHECK(!api.releaseSemaphore(s, 3, &prev));
            CHECK(api.releaseSemaphore(s, 2, &prev));
            CHECK(prev == 3);
            CHECK(!api.releaseSemaphore(s, 1, &prev));
            for (int i = 0; i < 5; ++i)
            {
                CHECK(api.wait(s, 0) == 0);
            }
            CHECK(api.wait(s, 0) == kWaitTimeout);
            api.close(s);
        }
        return true;
    }

    // N blocked waiters, M released: exactly M wake.
    bool scenarioSemaphoreWaitersExact(SyncApi& api, uint32_t iters)
    {
        constexpr uint32_t kWaiters = 8;
        constexpr uint32_t kFirstBatch = 3;
        for (uint32_t it = 0; it < 3 * iters; ++it)
        {
            const uint64_t s = api.createSemaphore(0, kWaiters);
            CHECK(s != 0);
            std::atomic<uint32_t> waiting{0};
            std::atomic<uint32_t> woke{0};
            std::atomic<uint32_t> released{0};
            Workers ws(api);
            for (uint32_t w = 0; w < kWaiters; ++w)
            {
                CHECK(ws.spawn([&]() -> uint32_t {
                    waiting.fetch_add(1);
                    WCHECK(api.wait(s, kInfinite) == 0);
                    WCHECK(woke.fetch_add(1) + 1 <= released.load());
                    return 0;
                }));
            }
            CHECK(spinUntil([&]() { return waiting.load() == kWaiters; }));
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            released.store(kFirstBatch);
            int32_t prev = -1;
            CHECK(api.releaseSemaphore(s, kFirstBatch, &prev));
            CHECK(prev == 0);
            CHECK(spinUntil([&]() { return woke.load() >= kFirstBatch; }));
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            CHECK(woke.load() == kFirstBatch);
            released.store(kWaiters);
            CHECK(api.releaseSemaphore(s, kWaiters - kFirstBatch, &prev));
            CHECK(spinUntil([&]() { return woke.load() == kWaiters; }));
            CHECK(ws.joinAll());
            CHECK(api.wait(s, 0) == kWaitTimeout);
            api.close(s);
        }
        return true;
    }

    // Producers/consumers: the count never exceeds the maximum and acquisitions match releases.
    bool scenarioSemaphoreProducerConsumer(SyncApi& api, uint32_t iters)
    {
        constexpr int32_t kMax = 4;
        constexpr uint32_t kProducers = 2;
        constexpr uint32_t kConsumers = 2;
        const uint32_t per_producer = 500 * iters;
        const uint32_t total = kProducers * per_producer;
        const uint64_t s = api.createSemaphore(0, kMax);
        CHECK(s != 0);

        std::atomic<uint32_t> produced{0};
        std::atomic<uint32_t> consumed{0};
        {
            Workers ws(api);
            for (uint32_t p = 0; p < kProducers; ++p)
            {
                CHECK(ws.spawn([&]() -> uint32_t {
                    for (uint32_t i = 0; i < per_producer; ++i)
                    {
                        int32_t prev = -1;
                        // Counted before the release so consumers can never observe more than this.
                        produced.fetch_add(1);
                        while (!api.releaseSemaphore(s, 1, &prev))
                        {
                            produced.fetch_sub(1);
                            api.yield();
                            produced.fetch_add(1);
                        }
                        WCHECK(prev >= 0 && prev + 1 <= kMax);
                    }
                    return 0;
                }));
            }
            for (uint32_t c = 0; c < kConsumers; ++c)
            {
                CHECK(ws.spawn([&]() -> uint32_t {
                    while (consumed.load() < total)
                    {
                        const uint32_t r = api.wait(s, 20);
                        WCHECK(r == 0 || r == kWaitTimeout);
                        if (r == 0)
                        {
                            WCHECK(consumed.fetch_add(1) + 1 <= produced.load());
                        }
                    }
                    return 0;
                }));
            }
            CHECK(ws.joinAll());
        }
        CHECK(produced.load() == total);
        CHECK(consumed.load() == total);
        CHECK(api.wait(s, 0) == kWaitTimeout);
        api.close(s);
        return true;
    }

    // WaitAny returns the lowest signaled index and consumes only that object.
    bool scenarioWaitAnyLowest(SyncApi& api, uint32_t iters)
    {
        for (uint32_t it = 0; it < 50 * iters; ++it)
        {
            uint64_t ev[4]{};
            for (auto& e : ev)
            {
                e = api.createEvent(false, false);
                CHECK(e != 0);
            }
            CHECK(api.setEvent(ev[1]));
            CHECK(api.setEvent(ev[3]));
            CHECK(api.waitMultiple(ev, 4, false, 0) == 1);
            CHECK(api.waitMultiple(ev, 4, false, 0) == 3);
            CHECK(api.waitMultiple(ev, 4, false, 0) == kWaitTimeout);

            const uint64_t s = api.createSemaphore(2, 2);
            CHECK(s != 0);
            const uint64_t mixed[3] = {ev[0], ev[1], s};
            CHECK(api.setEvent(ev[1]));
            CHECK(api.waitMultiple(mixed, 3, false, 0) == 1);
            CHECK(api.waitMultiple(mixed, 3, false, 0) == 2);
            CHECK(api.waitMultiple(mixed, 3, false, 0) == 2);
            CHECK(api.waitMultiple(mixed, 3, false, 0) == kWaitTimeout);
            CHECK(api.setEvent(ev[0]));
            CHECK(api.setEvent(ev[1]));
            CHECK(api.waitMultiple(mixed, 3, false, 0) == 0);
            CHECK(api.waitMultiple(mixed, 3, false, 0) == 1);

            // A signaled manual-reset event at index 0 shadows (and does not consume) later objects.
            const uint64_t man = api.createEvent(true, true);
            CHECK(man != 0);
            CHECK(api.releaseSemaphore(s, 1, nullptr));
            const uint64_t shadow[2] = {man, s};
            CHECK(api.waitMultiple(shadow, 2, false, 0) == 0);
            CHECK(api.waitMultiple(shadow, 2, false, 0) == 0);
            CHECK(api.wait(s, 0) == 0);
            CHECK(api.wait(s, 0) == kWaitTimeout);

            api.close(man);
            api.close(s);
            for (const auto e : ev)
            {
                api.close(e);
            }
        }
        return true;
    }

    // WaitAll never partially consumes: an unavailable member leaves the others untouched.
    bool scenarioWaitAllAtomic(SyncApi& api, uint32_t iters)
    {
        for (uint32_t it = 0; it < 5 * iters; ++it)
        {
            const uint64_t m = api.createMutex(false);
            const uint64_t s = api.createSemaphore(1, 1);
            const uint64_t ev = api.createEvent(false, true);
            const uint64_t release_holder = api.createEvent(false, false);
            CHECK(m != 0 && s != 0 && ev != 0 && release_holder != 0);

            std::atomic<bool> held{false};
            Workers ws(api);
            CHECK(ws.spawn([&]() -> uint32_t {
                WCHECK(api.wait(m, kInfinite) == 0);
                held.store(true);
                WCHECK(api.wait(release_holder, kInfinite) == 0);
                WCHECK(api.releaseMutex(m));
                return 0;
            }));
            CHECK(spinUntil([&]() { return held.load(); }));

            const uint64_t set[3] = {m, s, ev};
            CHECK(api.waitMultiple(set, 3, true, 0) == kWaitTimeout);
            CHECK(api.waitMultiple(set, 3, true, 15) == kWaitTimeout);
            CHECK(api.wait(ev, 0) == 0); // still signaled after the failed WaitAll
            CHECK(api.setEvent(ev));
            CHECK(api.wait(s, 0) == 0);
            CHECK(api.releaseSemaphore(s, 1, nullptr));

            // Blocked WaitAll completes once the holder releases the mutex.
            CHECK(api.setEvent(release_holder));
            CHECK(api.waitMultiple(set, 3, true, 10000) == 0);
            CHECK(ws.joinAll());
            CHECK(api.wait(ev, 0) == kWaitTimeout);
            CHECK(api.wait(s, 0) == kWaitTimeout);
            CHECK(api.releaseMutex(m));
            CHECK(!api.releaseMutex(m));

            const uint64_t dup[2] = {ev, ev};
            CHECK(api.waitMultiple(dup, 2, true, 0) == kWaitFailed);

            api.close(release_holder);
            api.close(ev);
            api.close(s);
            api.close(m);
        }
        return true;
    }

    // WaitAll over mutex + semaphore + auto-reset event as a lock, raced by a WaitAny nibbler.
    bool scenarioWaitAllContention(SyncApi& api, uint32_t iters)
    {
        constexpr uint32_t kThreads = 4;
        const uint32_t loops = 200 * iters;
        const uint64_t m = api.createMutex(false);
        const uint64_t s = api.createSemaphore(1, 1);
        const uint64_t ev = api.createEvent(false, true);
        CHECK(m != 0 && s != 0 && ev != 0);
        const uint64_t set[3] = {m, s, ev};

        std::atomic<bool> in_section{false};
        std::atomic<uint32_t> finished{0};
        uint64_t counter = 0;
        {
            Workers ws(api);
            for (uint32_t t = 0; t < kThreads; ++t)
            {
                CHECK(ws.spawn([&]() -> uint32_t {
                    for (uint32_t i = 0; i < loops; ++i)
                    {
                        WCHECK(api.waitMultiple(set, 3, true, kInfinite) == 0);
                        WCHECK(!in_section.exchange(true));
                        ++counter;
                        in_section.store(false);
                        WCHECK(api.setEvent(ev));
                        WCHECK(api.releaseSemaphore(s, 1, nullptr));
                        WCHECK(api.releaseMutex(m));
                    }
                    finished.fetch_add(1);
                    return 0;
                }));
            }
            CHECK(ws.spawn([&]() -> uint32_t {
                while (finished.load() < kThreads)
                {
                    if (api.waitMultiple(&s, 1, false, 0) == 0)
                    {
                        WCHECK(api.releaseSemaphore(s, 1, nullptr));
                    }
                    api.yield();
                }
                return 0;
            }));
            CHECK(ws.joinAll());
        }
        CHECK(counter == uint64_t{kThreads} * loops);
        CHECK(api.waitMultiple(set, 3, true, 0) == 0);
        CHECK(api.releaseMutex(m));
        api.close(ev);
        api.close(s);
        api.close(m);
        return true;
    }

    // Timeouts: 0 polls, small timeouts expire on time, INFINITE waits for the signal.
    bool scenarioTimeouts(SyncApi& api, uint32_t iters)
    {
        for (uint32_t it = 0; it < iters; ++it)
        {
            const uint64_t ev = api.createEvent(true, false);
            const uint64_t ev2 = api.createEvent(false, false);
            const uint64_t s = api.createSemaphore(0, 1);
            CHECK(ev != 0 && ev2 != 0 && s != 0);

            auto t0 = ClockType::now();
            CHECK(api.wait(ev, 0) == kWaitTimeout);
            CHECK(elapsedMs(t0) < 500);

            t0 = ClockType::now();
            CHECK(api.wait(ev, 30) == kWaitTimeout);
            int64_t took = elapsedMs(t0);
            CHECK(took >= 29 && took < 5000);

            const uint64_t set[3] = {ev, ev2, s};
            t0 = ClockType::now();
            CHECK(api.waitMultiple(set, 3, false, 20) == kWaitTimeout);
            took = elapsedMs(t0);
            CHECK(took >= 19 && took < 5000);
            t0 = ClockType::now();
            CHECK(api.waitMultiple(set, 3, true, 20) == kWaitTimeout);
            took = elapsedMs(t0);
            CHECK(took >= 19 && took < 5000);

            Workers ws(api);
            CHECK(ws.spawn([&]() -> uint32_t {
                api.sleepMs(20);
                WCHECK(api.setEvent(ev));
                return 0;
            }));
            t0 = ClockType::now();
            CHECK(api.wait(ev, kInfinite) == 0);
            CHECK(elapsedMs(t0) >= 15);
            CHECK(ws.joinAll());

            api.close(s);
            api.close(ev2);
            api.close(ev);
        }
        return true;
    }

    GuestApi* g_guest = nullptr;
    uint64_t g_peb_va = 0;

    // PEB->WaitOnAddressHashTable (PEB+0x3A0, 128 list heads) belongs to ntdll; with no waits in
    // flight every bucket must be empty.
    constexpr size_t kPebWaitOnAddressHashTableOffset = 0x3A0;
    constexpr uint32_t kWaitOnAddressBuckets = 128;

    bool waitOnAddressBucketsIdle()
    {
        bool idle = true;
        for (uint32_t b = 0; b < kWaitOnAddressBuckets; ++b)
        {
            uint64_t head = 0;
            std::memcpy(&head, reinterpret_cast<const uint8_t*>(g_peb_va) + kPebWaitOnAddressHashTableOffset + b * 8,
                        sizeof(head));
            if (head != 0)
            {
                std::fprintf(stderr, "[INFO] PEB WaitOnAddress bucket %u is not empty: 0x%016" PRIX64 "\n", b, head);
                idle = false;
            }
        }
        return idle;
    }

    // Many short-lived threads: thread handles signal at exit, exit codes, WaitAll over 64 handles.
    bool scenarioThreadHandles(SyncApi&, uint32_t iters)
    {
        GuestApi& g = *g_guest;
        constexpr uint32_t kBatch = 64;
        for (uint32_t b = 0; b < 2 * iters; ++b)
        {
            std::deque<std::function<uint32_t()>> fns;
            uint64_t handles[kBatch]{};
            std::atomic<uint32_t> ran{0};
            for (uint32_t i = 0; i < kBatch; ++i)
            {
                fns.emplace_back([&ran, i]() -> uint32_t {
                    ran.fetch_add(1);
                    return 0x1000u + i;
                });
                // Every fourth thread starts suspended and is resumed below.
                handles[i] = g.createThread(&fns.back(), (i % 4) == 0);
                CHECK(handles[i] != 0);
            }
            for (uint32_t i = 0; i < kBatch; i += 4)
            {
                uint32_t code = 0;
                CHECK(callWin64<uint32_t>(g.f.get_exit_code_thread, handles[i], &code) != 0);
                CHECK(code == 259u /*STILL_ACTIVE*/);
                CHECK(callWin64<uint32_t>(g.f.resume_thread, handles[i]) == 1u);
            }
            CHECK(g.waitMultiple(handles, kBatch, true, 10000) == 0);
            CHECK(ran.load() == kBatch);
            CHECK(g.waitMultiple(handles, kBatch, false, 0) == 0); // thread objects stay signaled
            for (uint32_t i = 0; i < kBatch; ++i)
            {
                CHECK(g.wait(handles[i], 0) == 0);
                uint32_t code = 0;
                CHECK(callWin64<uint32_t>(g.f.get_exit_code_thread, handles[i], &code) != 0);
                CHECK(code == 0x1000u + i);
                g.close(handles[i]);
            }
        }
        return true;
    }

    // The test_ntdll_live multi-threading stage (4 CS-contending workers, one created suspended,
    // WaitAll on the thread handles), repeated.
    bool scenarioThreadCsWaitall(SyncApi&, uint32_t iters)
    {
        GuestApi& g = *g_guest;
        constexpr uint32_t kWorkers = 4;
        constexpr uint32_t kIncrements = 2000;
        for (uint32_t round = 0; round < 10 * iters; ++round)
        {
            ame::nt::RtlCriticalSection64 cs{};
            CHECK(callWin64<ame::nt::Ntstatus>(g.f.cs_init, &cs) == ame::nt::kStatusSuccess);
            uint32_t counter = 0;
            std::atomic<bool> in_section{false};
            std::deque<std::function<uint32_t()>> fns;
            uint64_t handles[kWorkers]{};
            for (uint32_t i = 0; i < kWorkers; ++i)
            {
                fns.emplace_back([&, i]() -> uint32_t {
                    for (uint32_t n = 0; n < kIncrements; ++n)
                    {
                        (void)callWin64<ame::nt::Ntstatus>(g.f.cs_enter, &cs);
                        WCHECK(!in_section.exchange(true));
                        ++counter;
                        in_section.store(false);
                        (void)callWin64<ame::nt::Ntstatus>(g.f.cs_leave, &cs);
                    }
                    return 0x7000u + i;
                });
                handles[i] = g.createThread(&fns.back(), i == 0);
                CHECK(handles[i] != 0);
            }
            CHECK(callWin64<uint32_t>(g.f.resume_thread, handles[0]) == 1u);
            const uint32_t r = g.waitMultiple(handles, kWorkers, true, 10000);
            if (r != 0)
            {
                std::fprintf(stderr, "[INFO] round %u: WaitAll(threads) returned 0x%X, counter=%u\n", round, r,
                             counter);
            }
            CHECK(r == 0);
            CHECK(counter == kWorkers * kIncrements);
            for (uint32_t i = 0; i < kWorkers; ++i)
            {
                uint32_t code = 0;
                CHECK(callWin64<uint32_t>(g.f.get_exit_code_thread, handles[i], &code) != 0);
                CHECK(code == 0x7000u + i);
                g.close(handles[i]);
            }
            CHECK(cs.recursion_count == 0);
            CHECK(callWin64<ame::nt::Ntstatus>(g.f.cs_delete, &cs) == ame::nt::kStatusSuccess);
        }
        return true;
    }

    // ntdll's WaitOnAddress machinery (behind contended critical sections, SRW locks and condition
    // variables) hashes the wait address into PEB->WaitOnAddressHashTable[128] ((addr >> 5) & 0x7F).
    // Contend a critical section whose LockCount lands in every bucket so each PEB slot is exercised.
    bool scenarioCsEveryHashBucket(SyncApi& api, uint32_t iters)
    {
        GuestApi& g = *g_guest;
        constexpr uint32_t kBuckets = kWaitOnAddressBuckets;
        constexpr uint32_t kThreads = 3;
        CHECK(waitOnAddressBucketsIdle());
        const uint32_t increments = 300 * iters;
        constexpr size_t kLockCountOffset = offsetof(ame::nt::RtlCriticalSection64, lock_count);
        static_assert(kLockCountOffset == 8);

        alignas(4096) static uint8_t arena[0x1000 + kBuckets * 32];
        for (uint32_t bucket = 0; bucket < kBuckets; ++bucket)
        {
            // arena is page aligned and the hash only uses address bits 5..11.
            const uintptr_t lock_addr = reinterpret_cast<uintptr_t>(arena) + 0x1000 + uintptr_t{bucket} * 32;
            auto* cs = reinterpret_cast<ame::nt::RtlCriticalSection64*>(lock_addr - kLockCountOffset);
            CHECK(((reinterpret_cast<uintptr_t>(&cs->lock_count) >> 5) & 0x7F) == bucket);
            *cs = ame::nt::RtlCriticalSection64{};
            CHECK(callWin64<ame::nt::Ntstatus>(g.f.cs_init, cs) == ame::nt::kStatusSuccess);

            uint32_t counter = 0;
            std::atomic<uint32_t> started{0};
            {
                // Hold the section while the workers arrive so they really block in
                // RtlpWaitOnCriticalSection instead of winning the spin phase.
                (void)callWin64<ame::nt::Ntstatus>(g.f.cs_enter, cs);
                Workers ws(api);
                for (uint32_t t = 0; t < kThreads; ++t)
                {
                    CHECK(ws.spawn([&]() -> uint32_t {
                        started.fetch_add(1);
                        for (uint32_t n = 0; n < increments; ++n)
                        {
                            (void)callWin64<ame::nt::Ntstatus>(g.f.cs_enter, cs);
                            ++counter;
                            (void)callWin64<ame::nt::Ntstatus>(g.f.cs_leave, cs);
                        }
                        return 0;
                    }));
                }
                CHECK(spinUntil([&]() { return started.load() == kThreads; }));
                std::this_thread::sleep_for(std::chrono::microseconds(500));
                (void)callWin64<ame::nt::Ntstatus>(g.f.cs_leave, cs);
                if (!ws.joinAll(5000))
                {
                    std::fprintf(stderr, "[INFO] critical section in WaitOnAddress bucket %u deadlocked\n", bucket);
                    return false;
                }
            }
            CHECK(counter == kThreads * increments);
            CHECK(callWin64<ame::nt::Ntstatus>(g.f.cs_delete, cs) == ame::nt::kStatusSuccess);
        }
        CHECK(waitOnAddressBucketsIdle());
        return true;
    }

    // SRW lock: writers are exclusive against everyone, readers only against writers.
    bool scenarioSrwLock(SyncApi& api, uint32_t iters)
    {
        GuestApi& g = *g_guest;
        constexpr uint32_t kWriters = 2;
        constexpr uint32_t kReaders = 4;
        const uint32_t loops = 2000 * iters;
        uint64_t lock = 0; // SRWLOCK_INIT
        std::atomic<uint32_t> writers{0};
        std::atomic<uint32_t> readers{0};
        std::atomic<uint32_t> max_readers{0};
        uint64_t data = 0;
        {
            Workers ws(api);
            for (uint32_t w = 0; w < kWriters; ++w)
            {
                CHECK(ws.spawn([&]() -> uint32_t {
                    for (uint32_t i = 0; i < loops; ++i)
                    {
                        callWin64<void>(g.f.acquire_srw_exclusive, &lock);
                        WCHECK(writers.fetch_add(1) == 0);
                        WCHECK(readers.load() == 0);
                        ++data;
                        writers.fetch_sub(1);
                        callWin64<void>(g.f.release_srw_exclusive, &lock);
                    }
                    return 0;
                }));
            }
            for (uint32_t r = 0; r < kReaders; ++r)
            {
                CHECK(ws.spawn([&]() -> uint32_t {
                    for (uint32_t i = 0; i < loops; ++i)
                    {
                        callWin64<void>(g.f.acquire_srw_shared, &lock);
                        const uint32_t now = readers.fetch_add(1) + 1;
                        uint32_t seen = max_readers.load();
                        while (now > seen && !max_readers.compare_exchange_weak(seen, now))
                        {
                        }
                        WCHECK(writers.load() == 0);
                        readers.fetch_sub(1);
                        callWin64<void>(g.f.release_srw_shared, &lock);
                    }
                    return 0;
                }));
            }
            CHECK(ws.joinAll());
        }
        CHECK(data == uint64_t{kWriters} * loops);
        CHECK(lock == 0);
        return true;
    }

    // Bounded queue on a condition variable (SRW or critical section flavour), plus timed sleeps.
    bool runCondvarQueue(SyncApi& api, uint32_t iters, bool use_cs)
    {
        GuestApi& g = *g_guest;
        constexpr uint32_t kProducers = 2;
        constexpr uint32_t kConsumers = 2;
        constexpr uint32_t kCapacity = 4;
        const uint32_t per_producer = 500 * iters;

        uint64_t srw = 0;
        ame::nt::RtlCriticalSection64 cs{};
        if (use_cs)
        {
            CHECK(callWin64<ame::nt::Ntstatus>(g.f.cs_init, &cs) == ame::nt::kStatusSuccess);
        }
        uint64_t not_empty = 0; // CONDITION_VARIABLE_INIT
        uint64_t not_full = 0;
        uint64_t queue[kCapacity]{};
        uint32_t head = 0;
        uint32_t size = 0;
        bool done = false;
        uint64_t sum = 0;
        uint32_t popped = 0;

        auto lock = [&]() {
            if (use_cs)
            {
                (void)callWin64<ame::nt::Ntstatus>(g.f.cs_enter, &cs);
            }
            else
            {
                callWin64<void>(g.f.acquire_srw_exclusive, &srw);
            }
        };
        auto unlock = [&]() {
            if (use_cs)
            {
                (void)callWin64<ame::nt::Ntstatus>(g.f.cs_leave, &cs);
            }
            else
            {
                callWin64<void>(g.f.release_srw_exclusive, &srw);
            }
        };
        auto sleep_cv = [&](uint64_t* cv, uint32_t ms) -> bool {
            return use_cs ? callWin64<uint32_t>(g.f.sleep_cv_cs, cv, &cs, ms) != 0
                          : callWin64<uint32_t>(g.f.sleep_cv_srw, cv, &srw, ms, uint32_t{0}) != 0;
        };

        // Timed sleep with nobody signaling returns FALSE / ERROR_TIMEOUT and reacquires the lock.
        lock();
        const auto t0 = ClockType::now();
        const bool woke = sleep_cv(&not_empty, 10);
        const uint32_t err = g.lastError();
        unlock();
        CHECK(!woke && err == kErrorTimeout);
        CHECK(elapsedMs(t0) >= 9);

        {
            Workers producers(api);
            Workers consumers(api);
            for (uint32_t c = 0; c < kConsumers; ++c)
            {
                CHECK(consumers.spawn([&]() -> uint32_t {
                    for (;;)
                    {
                        lock();
                        while (size == 0 && !done)
                        {
                            WCHECK(sleep_cv(&not_empty, kInfinite));
                        }
                        if (size == 0 && done)
                        {
                            unlock();
                            return 0;
                        }
                        sum += queue[head];
                        head = (head + 1) % kCapacity;
                        --size;
                        ++popped;
                        callWin64<void>(g.f.wake_cv, &not_full);
                        unlock();
                    }
                }));
            }
            for (uint32_t p = 0; p < kProducers; ++p)
            {
                CHECK(producers.spawn([&, p]() -> uint32_t {
                    for (uint32_t i = 0; i < per_producer; ++i)
                    {
                        lock();
                        while (size == kCapacity)
                        {
                            WCHECK(sleep_cv(&not_full, kInfinite));
                        }
                        WCHECK(size < kCapacity);
                        queue[(head + size) % kCapacity] = uint64_t{p} * per_producer + i + 1;
                        ++size;
                        callWin64<void>(g.f.wake_cv, &not_empty);
                        unlock();
                    }
                    return 0;
                }));
            }
            CHECK(producers.joinAll());
            lock();
            done = true;
            callWin64<void>(g.f.wake_all_cv, &not_empty);
            unlock();
            CHECK(consumers.joinAll());
        }

        const uint64_t n = uint64_t{kProducers} * per_producer;
        CHECK(popped == n);
        CHECK(sum == n * (n + 1) / 2);
        if (use_cs)
        {
            CHECK(callWin64<ame::nt::Ntstatus>(g.f.cs_delete, &cs) == ame::nt::kStatusSuccess);
        }
        return true;
    }

    bool scenarioCondvarSrw(SyncApi& api, uint32_t iters)
    {
        return runCondvarQueue(api, iters, false);
    }

    bool scenarioCondvarCs(SyncApi& api, uint32_t iters)
    {
        return runCondvarQueue(api, iters, true);
    }

    // WaitOnAddress / WakeByAddressSingle ping-pong, WakeByAddressAll gate, and timeouts.
    bool scenarioWaitOnAddress(SyncApi& api, uint32_t iters)
    {
        GuestApi& g = *g_guest;
        const uint32_t exchanges = 1000 * iters;
        std::atomic<uint32_t> turn{0};
        static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t));

        auto wait_while_equals = [&](std::atomic<uint32_t>& value, uint32_t undesired) {
            while (value.load() == undesired)
            {
                WCHECK(callWin64<uint32_t>(g.f.wait_on_address, &value, &undesired, uint64_t{4}, kInfinite) != 0);
            }
        };
        {
            Workers ws(api);
            for (uint32_t side = 0; side < 2; ++side)
            {
                CHECK(ws.spawn([&, side]() -> uint32_t {
                    for (uint32_t i = 0; i < exchanges; ++i)
                    {
                        wait_while_equals(turn, 1u - side); // wait for our turn (turn == side)
                        WCHECK(turn.load() == side);
                        turn.store(1u - side);
                        callWin64<void>(g.f.wake_by_address_single, &turn);
                    }
                    return 0;
                }));
            }
            CHECK(ws.joinAll());
        }

        constexpr uint32_t kGateWaiters = 4;
        std::atomic<uint32_t> gate{0};
        std::atomic<uint32_t> waiting{0};
        std::atomic<uint32_t> passed{0};
        {
            Workers ws(api);
            for (uint32_t w = 0; w < kGateWaiters; ++w)
            {
                CHECK(ws.spawn([&]() -> uint32_t {
                    waiting.fetch_add(1);
                    wait_while_equals(gate, 0u);
                    passed.fetch_add(1);
                    return 0;
                }));
            }
            CHECK(spinUntil([&]() { return waiting.load() == kGateWaiters; }));
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            gate.store(1);
            callWin64<void>(g.f.wake_by_address_all, &gate);
            CHECK(ws.joinAll());
        }
        CHECK(passed.load() == kGateWaiters);

        uint32_t value = 7;
        uint32_t compare = 7;
        const auto t0 = ClockType::now();
        CHECK(callWin64<uint32_t>(g.f.wait_on_address, &value, &compare, uint64_t{4}, uint32_t{10}) == 0);
        CHECK(g.lastError() == kErrorTimeout);
        CHECK(elapsedMs(t0) >= 9);
        compare = 8; // value differs: returns immediately
        CHECK(callWin64<uint32_t>(g.f.wait_on_address, &value, &compare, uint64_t{4}, kInfinite) != 0);
        return true;
    }

    uint32_t AME_WINABI initOnceCallback(void* /*init_once*/, void* parameter, void** context) noexcept
    {
        static_cast<std::atomic<uint32_t>*>(parameter)->fetch_add(1);
        *context = reinterpret_cast<void*>(uintptr_t{0x1230});
        return 1;
    }

    // InitOnceExecuteOnce from many threads at once: the callback runs exactly once.
    bool scenarioInitOnce(SyncApi& api, uint32_t iters)
    {
        GuestApi& g = *g_guest;
        constexpr uint32_t kThreads = 8;
        for (uint32_t round = 0; round < 20 * iters; ++round)
        {
            uint64_t once = 0; // INIT_ONCE_STATIC_INIT
            std::atomic<uint32_t> calls{0};
            const uint64_t start = api.createEvent(true, false);
            CHECK(start != 0);
            {
                Workers ws(api);
                for (uint32_t t = 0; t < kThreads; ++t)
                {
                    CHECK(ws.spawn([&]() -> uint32_t {
                        WCHECK(api.wait(start, kInfinite) == 0);
                        void* ctx = nullptr;
                        WCHECK(callWin64<uint32_t>(g.f.init_once_execute_once, &once,
                                                    reinterpret_cast<uint64_t>(&initOnceCallback), &calls,
                                                    &ctx) != 0);
                        WCHECK(ctx == reinterpret_cast<void*>(uintptr_t{0x1230}));
                        return 0;
                    }));
                }
                CHECK(api.setEvent(start));
                CHECK(ws.joinAll());
            }
            CHECK(calls.load() == 1);
            api.close(start);
        }
        return true;
    }

    using ScenarioFn = bool (*)(SyncApi&, uint32_t);

    struct Scenario
    {
        const char* name;
        ScenarioFn fn;
    };

    constexpr Scenario kObjectScenarios[] = {
        {"event_auto_handoff", &scenarioEventAutoHandoff},
        {"event_manual_rounds", &scenarioEventManualRounds},
        {"event_pulse", &scenarioEventPulse},
        {"mutex_basic", &scenarioMutexBasic},
        {"mutex_contention", &scenarioMutexContention},
        {"mutex_abandoned", &scenarioMutexAbandoned},
        {"semaphore_basic", &scenarioSemaphoreBasic},
        {"semaphore_waiters_exact", &scenarioSemaphoreWaitersExact},
        {"semaphore_producer_consumer", &scenarioSemaphoreProducerConsumer},
        {"wait_any_lowest", &scenarioWaitAnyLowest},
        {"wait_all_atomic", &scenarioWaitAllAtomic},
        {"wait_all_contention", &scenarioWaitAllContention},
        {"timeouts", &scenarioTimeouts},
    };

    constexpr Scenario kGuestScenarios[] = {
        {"thread_handles", &scenarioThreadHandles},
        {"thread_cs_waitall", &scenarioThreadCsWaitall},
        {"cs_every_hash_bucket", &scenarioCsEveryHashBucket},
        {"srw_lock", &scenarioSrwLock},
        {"condvar_srw", &scenarioCondvarSrw},
        {"condvar_cs", &scenarioCondvarCs},
        {"wait_on_address", &scenarioWaitOnAddress},
        {"init_once", &scenarioInitOnce},
    };

    void runScenario(SyncApi& api, const Scenario& sc, uint32_t iters)
    {
        const std::string label = std::string(api.name()) + "/" + sc.name;
        g_worker_errors.store(0);
        g_worker_error_expr.store(nullptr);
        g_watchdog.enter(label.c_str());
        const auto t0 = ClockType::now();
        bool ok = sc.fn(api, iters);
        const int64_t took = elapsedMs(t0);
        g_watchdog.leave();
        if (const uint32_t errors = g_worker_errors.load(); errors != 0)
        {
            const char* expr = g_worker_error_expr.load();
            std::fprintf(stderr, "[FAIL] %s:%d: worker check failed (%u time(s)): %s\n", __FILE__,
                         g_worker_error_line.load(), errors, expr ? expr : "?");
            ok = false;
        }
        if (ok)
        {
            std::printf("[PASS] %s (%" PRId64 " ms)\n", label.c_str(), took);
        }
        else
        {
            std::fprintf(stderr, "[FAIL] %s\n", label.c_str());
            ++g_failures;
        }
    }

    uint64_t resolve(ame::nt::WindowsRuntime& rt, const ame::nt::MappedModule& mod, const char* name)
    {
        const uint64_t va = rt.loader().resolveExport(mod, name);
        if (va == 0)
        {
            std::fprintf(stderr, "[FAIL] unresolved export %s\n", name);
            ++g_failures;
        }
        return va;
    }

    // Boots the real GameOS ntdll (LdrInitializeThunk) + kernelbase and runs the guest scenarios.
    void runGuestSuite(const std::filesystem::path& ntdll_path, uint32_t iters)
    {
#ifndef AME_SEH_WIN64_EXE
        (void)ntdll_path;
        (void)iters;
        std::printf("[SKIP] guest scenarios need the seh_win64.exe fixture (llvm-dlltool + lld-link)\n");
#else
        std::error_code ec;
        const std::filesystem::path image_path(AME_SEH_WIN64_EXE);
        if (!std::filesystem::is_regular_file(image_path, ec))
        {
            std::printf("[SKIP] process image fixture %s missing\n", image_path.string().c_str());
            return;
        }

        std::filesystem::path volume_root = ntdll_path.parent_path();
        if (volume_root.filename() == "System32" || volume_root.filename() == "system32")
        {
            volume_root = volume_root.parent_path();
            if (volume_root.filename() == "Windows" || volume_root.filename() == "windows")
            {
                volume_root = volume_root.parent_path();
            }
        }

        // Heap-allocated and never destroyed on failure paths: a stuck guest thread would hang the
        // runtime's join-on-shutdown.
        auto* rt = new ame::nt::WindowsRuntime();
        if (!rt->initialize())
        {
            std::fprintf(stderr, "[FAIL] windows_runtime::initialize failed\n");
            ++g_failures;
            return;
        }
        rt->filesystem().mountDrive('C', volume_root);
        rt->loader().setSysroot(volume_root);
        rt->filesystem().mountPath("C:\\Windows\\System32", ntdll_path.parent_path());

        ame::nt::LdrTable::ProcessLaunchParams params{};
        params.image_path = "C:\\" + image_path.filename().string();
        params.command_line = params.image_path;
        params.current_directory = "C:\\";
        params.dll_path = "C:\\;C:\\Windows\\System32";
        rt->ldr().configureProcessParameters(params);

        std::string err;
        auto* ntdll = rt->loadNtdll(ntdll_path, &err);
        auto* image = ntdll ? rt->loader().loadModule(image_path, {}, &err) : nullptr;
        if (!ntdll || !image)
        {
            std::fprintf(stderr, "[FAIL] loading ntdll / process image failed: %s\n", err.c_str());
            ++g_failures;
            return;
        }
        rt->peb().image_base_address = image->base_va;
        if (!rt->bootstrapNtdll(image->base_va))
        {
            std::fprintf(stderr, "[FAIL] ntdll!LdrInitializeThunk bootstrap failed\n");
            ++g_failures;
            return;
        }
        auto* kb = rt->loader().loadModule(ntdll_path.parent_path() / "kernelbase.dll", {}, &err);
        if (!kb)
        {
            std::fprintf(stderr, "[FAIL] load_module(kernelbase.dll) failed: %s\n", err.c_str());
            ++g_failures;
            return;
        }

        const int failures_before = g_failures;
        KernelbaseFns f{};
        f.create_event = resolve(*rt, *kb, "CreateEventW");
        f.set_event = resolve(*rt, *kb, "SetEvent");
        f.reset_event = resolve(*rt, *kb, "ResetEvent");
        f.pulse_event = resolve(*rt, *kb, "PulseEvent");
        f.create_mutex = resolve(*rt, *kb, "CreateMutexW");
        f.release_mutex = resolve(*rt, *kb, "ReleaseMutex");
        f.create_semaphore = resolve(*rt, *kb, "CreateSemaphoreW");
        f.release_semaphore = resolve(*rt, *kb, "ReleaseSemaphore");
        f.wait_single = resolve(*rt, *kb, "WaitForSingleObject");
        f.wait_multiple = resolve(*rt, *kb, "WaitForMultipleObjects");
        f.close_handle = resolve(*rt, *kb, "CloseHandle");
        f.create_thread = resolve(*rt, *kb, "CreateThread");
        f.resume_thread = resolve(*rt, *kb, "ResumeThread");
        f.get_exit_code_thread = resolve(*rt, *kb, "GetExitCodeThread");
        f.get_last_error = resolve(*rt, *kb, "GetLastError");
        f.sleep = resolve(*rt, *kb, "Sleep");
        f.switch_to_thread = resolve(*rt, *kb, "SwitchToThread");
        f.acquire_srw_exclusive = resolve(*rt, *kb, "AcquireSRWLockExclusive");
        f.release_srw_exclusive = resolve(*rt, *kb, "ReleaseSRWLockExclusive");
        f.acquire_srw_shared = resolve(*rt, *kb, "AcquireSRWLockShared");
        f.release_srw_shared = resolve(*rt, *kb, "ReleaseSRWLockShared");
        f.sleep_cv_srw = resolve(*rt, *kb, "SleepConditionVariableSRW");
        f.sleep_cv_cs = resolve(*rt, *kb, "SleepConditionVariableCS");
        f.wake_cv = resolve(*rt, *kb, "WakeConditionVariable");
        f.wake_all_cv = resolve(*rt, *kb, "WakeAllConditionVariable");
        f.wait_on_address = resolve(*rt, *kb, "WaitOnAddress");
        f.wake_by_address_single = resolve(*rt, *kb, "WakeByAddressSingle");
        f.wake_by_address_all = resolve(*rt, *kb, "WakeByAddressAll");
        f.init_once_execute_once = resolve(*rt, *kb, "InitOnceExecuteOnce");
        f.cs_init = resolve(*rt, *ntdll, "RtlInitializeCriticalSection");
        f.cs_enter = resolve(*rt, *ntdll, "RtlEnterCriticalSection");
        f.cs_leave = resolve(*rt, *ntdll, "RtlLeaveCriticalSection");
        f.cs_delete = resolve(*rt, *ntdll, "RtlDeleteCriticalSection");
        if (g_failures != failures_before)
        {
            return;
        }

        std::printf("[INFO] guest scenarios on host backend %s\n",
                    ame::platform::syncBackendName(ame::platform::hostSync().kind()));
        GuestApi api(f);
        g_guest = &api;
        g_peb_va = reinterpret_cast<uint64_t>(&rt->peb());
        for (const auto& sc : kObjectScenarios)
        {
            runScenario(api, sc, iters);
        }
        for (const auto& sc : kGuestScenarios)
        {
            runScenario(api, sc, iters);
        }
        g_guest = nullptr;

        if (g_failures == 0)
        {
            delete rt;
        }
#endif
    }

    uint32_t parseU32(const char* s, uint32_t fallback) noexcept
    {
        if (!s || s[0] == '\0')
        {
            return fallback;
        }
        char* end = nullptr;
        const unsigned long v = std::strtoul(s, &end, 10);
        return (end && *end == '\0' && v > 0 && v <= 1000000ul) ? static_cast<uint32_t>(v) : fallback;
    }
} // namespace

int main(int argc, char** argv)
{
    std::setvbuf(stdout, nullptr, _IONBF, 0);

    uint32_t iters = parseU32(std::getenv("AME_SYNC_STRESS_ITERS"), 1);
    const char* ntdll_arg = nullptr;
    for (int i = 1; i < argc; ++i)
    {
        if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc)
        {
            iters = parseU32(argv[++i], iters);
        }
        else if (argv[i][0] != '\0')
        {
            ntdll_arg = argv[i];
        }
    }
    const uint32_t timeout_s = parseU32(std::getenv("AME_SYNC_STRESS_TIMEOUT_S"), 60);

    std::printf("[INFO] test_sync_stress: iters=%u watchdog=%us\n", iters, timeout_s);
    g_watchdog.start(int64_t{timeout_s} * 1000);
    const auto t0 = ClockType::now();

    // Host backends directly, on plain host threads.
    BackendApi portable(ame::platform::portableSyncBackend(), "portable");
    for (const auto& sc : kObjectScenarios)
    {
        runScenario(portable, sc, iters);
    }
    auto& host = ame::platform::hostSync();
    if (host.kind() != ame::platform::SyncBackendKind::portable)
    {
        BackendApi native(host, ame::platform::syncBackendName(host.kind()));
        for (const auto& sc : kObjectScenarios)
        {
            runScenario(native, sc, iters);
        }
    }

    // Real kernelbase/ntdll paths on guest threads.
    const char* env_path = std::getenv("AME_GAMEOS_NTDLL");
    const char* chosen = ntdll_arg ? ntdll_arg : ((env_path && env_path[0] != '\0') ? env_path : nullptr);
    std::error_code ec;
    if (!ame::platform::nativeExecAvailable())
    {
        std::printf("[SKIP] guest scenarios require native syscall dispatch\n");
    }
    else if (!chosen)
    {
        std::printf("[SKIP] guest scenarios: pass <path/to/ntdll.dll> or set AME_GAMEOS_NTDLL\n");
    }
    else if (!std::filesystem::is_regular_file(chosen, ec) || !std::ifstream(chosen, std::ios::binary).good())
    {
        std::printf("[SKIP] guest scenarios: ntdll.dll not accessible at %s\n", chosen);
    }
    else
    {
        runGuestSuite(std::filesystem::path(chosen), iters);
    }

    const int64_t total_ms = elapsedMs(t0);
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] test_sync_stress failed with %d failure(s) after %" PRId64 " ms\n", g_failures,
                     total_ms);
        std::fflush(stderr);
        // Skip static destructors and runtime teardown: failed scenarios may have left stuck threads.
        std::_Exit(1);
    }
    g_watchdog.stop();
    std::printf("[PASS] All sync stress scenarios passed (iters=%u, %" PRId64 " ms)\n", iters, total_ms);
    return 0;
}
