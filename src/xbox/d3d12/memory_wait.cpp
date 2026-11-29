#include "xbox/d3d12/memory_wait.hpp"

#include "common/log.hpp"
#include "platform/host_vm.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <tuple>
#include <vector>

namespace ame::xbox::d3d12
{
    namespace
    {
        using Clock = std::chrono::steady_clock;

        const char* funcName(uint32_t func) noexcept
        {
            static const char* const names[] = {"none", "never", "<", "==", "<=", ">", "!=", ">=", "always"};
            return func < std::size(names) ? names[func] : "?";
        }

        std::chrono::milliseconds timeoutFromEnv()
        {
            if (const char* v = std::getenv("AME_GPU_WAIT_TIMEOUT_MS"); v && *v)
            {
                return std::chrono::milliseconds(std::max(1L, std::strtol(v, nullptr, 10)));
            }
            return std::chrono::milliseconds(2000);
        }

        bool readWord(const MemoryWait& w, uint64_t& value) noexcept
        {
            value = 0;
            return platform::vmRead(w.va, &value, w.bytes == 4 ? 4 : 8);
        }

        struct PendingWrite
        {
            VkQueueState* queue;
            uint64_t submission;
            uint64_t value;
            uint32_t bytes;
            bool gpu_write;
        };

        struct ParkedGate
        {
            VkBackend* vk;
            void* d3d_queue_key;
            VkQueueState* vk_queue;
            MemoryWait wait;
            uint64_t not_before; // same-queue pending submission that writes the word (0 = none)
            Clock::time_point since;
            UnparkFn unpark;
        };

        class Waiter
        {
          public:
            WaitResolution resolve(VkBackend& vk, VkQueueState& q, const MemoryWait& w)
            {
                std::lock_guard lock(mutex_);
                noteWait(q, w);
                if (const auto now = Clock::now(); now - reported_at_ > std::chrono::seconds(10))
                {
                    reported_at_ = now;
                    report();
                }
                if (!enabled_)
                {
                    ++passed_;
                    return {WaitResolution::Action::pass};
                }

                // 1. Stream order on the same queue: if this queue has a pending write to w.va, evaluate against it
                // rather than stale guest memory.
                if (auto it = writes_.find(w.va); it != writes_.end())
                {
                    pruneCompletedLocked(vk, it->second);
                    const PendingWrite* latest_same = nullptr;
                    for (const PendingWrite& pw : it->second)
                    {
                        if (pw.queue == &q)
                        {
                            latest_same = &pw;
                        }
                    }
                    if (latest_same)
                    {
                        if (latest_same->gpu_write && latest_same->bytes >= w.bytes &&
                            memoryWaitPasses(w.func, latest_same->value, w.reference, w.mask))
                        {
                            ++passed_;
                            return {WaitResolution::Action::pass};
                        }
                        return {WaitResolution::Action::park, VK_NULL_HANDLE, 0, latest_same->submission};
                    }
                }

                // 2. If guest memory already satisfies the wait, pass immediately (avoids cross-queue ping-pong W2).
                if (memoryWaitPassesNow(w))
                {
                    ++passed_;
                    return {WaitResolution::Action::pass};
                }

                // 3. Turn a wait on an already-submitted GPU write from another queue into a pure GPU timeline wait.
                if (auto gpu = findSatisfyingSubmittedGpuWriteLocked(vk, w))
                {
                    ++gpu_waits_;
                    return {WaitResolution::Action::gpu_wait, gpu->first, gpu->second, 0};
                }

                // 4. Unknown producer (shader/CPU write, or producer not submitted yet): park this D3D queue on CPU.
                return {WaitResolution::Action::park};
            }

            void park(VkBackend& vk, void* d3d_queue_key, VkQueueState& vk_queue, const MemoryWait& w,
                      uint64_t not_before, UnparkFn unpark)
            {
                std::lock_guard lock(mutex_);
                if (!started_)
                {
                    std::thread([this] { run(); }).detach();
                    started_ = true;
                }
                parked_[d3d_queue_key].push_back({&vk, d3d_queue_key, &vk_queue, w, not_before, Clock::now(),
                                                  std::move(unpark)});
                ++held_;
                cv_.notify_one();
            }

            void noteWrite(VkQueueState& q, uint64_t va, uint64_t value, uint32_t bytes, bool gpu_write)
            {
                std::lock_guard lock(mutex_);
                if (writes_.size() >= 4096 && !writes_.contains(va))
                {
                    writes_.clear();
                }
                auto& list = writes_[va];
                // submit_mutex is held from the translation to the submit, so the write lands in the next submission.
                const uint64_t sub = q.last_submitted.load(std::memory_order_relaxed) + 1;
                list.push_back({&q, sub, value, bytes, gpu_write});
                while (list.size() > 16)
                {
                    list.pop_front();
                }
                if (references_.contains(va) && logged_writes_.size() < 32 && logged_writes_.emplace(va, q.index).second)
                {
                    AME_LOG_INFO("d3d12_xs", "memory wait source: queue %u (family %u) writes %llu to 0x%llX", q.index,
                                 q.family, static_cast<unsigned long long>(value), static_cast<unsigned long long>(va));
                }
            }

            void notify()
            {
                std::lock_guard lock(mutex_);
                if (!parked_.empty())
                {
                    cv_.notify_one();
                }
            }

          private:
            static void pruneCompletedLocked(VkBackend& vk, std::deque<PendingWrite>& list)
            {
                std::erase_if(list, [&](const PendingWrite& pw) {
                    uint64_t done = 0;
                    vkGetSemaphoreCounterValue(vk.device(), pw.queue->progress, &done);
                    return done >= pw.submission;
                });
            }

            std::optional<std::pair<VkSemaphore, uint64_t>> findSatisfyingSubmittedGpuWriteLocked(VkBackend& vk,
                                                                                                  const MemoryWait& w)
            {
                auto it = writes_.find(w.va);
                if (it == writes_.end())
                {
                    return std::nullopt;
                }
                pruneCompletedLocked(vk, it->second);
                // Inspect each producer queue from latest submitted write backwards: require the latest submitted
                // write on that queue to still satisfy `w` (never match a value already overwritten by a later
                // submission on the same queue), and pick the earliest submission in its contiguous passing suffix.
                for (auto rit = it->second.rbegin(); rit != it->second.rend(); ++rit)
                {
                    const PendingWrite& latest = *rit;
                    if (!latest.gpu_write || latest.bytes < w.bytes)
                    {
                        continue;
                    }
                    const uint64_t submitted = latest.queue->last_submitted.load(std::memory_order_acquire);
                    if (latest.submission > submitted)
                    {
                        continue;
                    }
                    // Skip if an even newer submitted write on the same queue already superseded `latest`.
                    bool superseded = false;
                    for (auto newer = it->second.rbegin(); newer != rit; ++newer)
                    {
                        if (newer->queue == latest.queue && newer->submission <= submitted)
                        {
                            superseded = true;
                            break;
                        }
                    }
                    if (superseded || !memoryWaitPasses(w.func, latest.value, w.reference, w.mask))
                    {
                        continue;
                    }
                    uint64_t target_sub = latest.submission;
                    for (auto prev = std::next(rit); prev != it->second.rend(); ++prev)
                    {
                        if (prev->queue != latest.queue)
                        {
                            continue;
                        }
                        if (!prev->gpu_write || prev->bytes < w.bytes ||
                            !memoryWaitPasses(w.func, prev->value, w.reference, w.mask))
                        {
                            break;
                        }
                        target_sub = prev->submission;
                    }
                    return std::pair<VkSemaphore, uint64_t>{latest.queue->progress, target_sub};
                }
                return std::nullopt;
            }

            void noteWait(VkQueueState& q, const MemoryWait& w)
            {
                ++waits_;
                if (auto [it, fresh] = references_.try_emplace(w.va, w.reference); !fresh && it->second != w.reference)
                {
                    if (++logged_references_ <= 16)
                    {
                        AME_LOG_INFO("d3d12_xs", "memory wait: queue %u now waits for [0x%llX] %s %llu (was %llu)",
                                     q.index, static_cast<unsigned long long>(w.va), funcName(w.func),
                                     static_cast<unsigned long long>(w.reference),
                                     static_cast<unsigned long long>(it->second));
                    }
                    it->second = w.reference;
                }
                if (logged_waits_.size() < 32 && logged_waits_.emplace(w.va, q.index, w.func).second)
                {
                    uint64_t now = 0;
                    const bool readable = readWord(w, now);
                    AME_LOG_INFO("d3d12_xs",
                                 "memory wait: queue %u (family %u) waits for [0x%llX]%s & 0x%llX %s %llu; now %s%llu",
                                 q.index, q.family, static_cast<unsigned long long>(w.va), w.bytes == 4 ? ".32" : "",
                                 static_cast<unsigned long long>(w.mask), funcName(w.func),
                                 static_cast<unsigned long long>(w.reference), readable ? "" : "(unreadable) ",
                                 static_cast<unsigned long long>(now));
                }
            }

            void run()
            {
                const auto timeout = timeoutFromEnv();
                const auto max_hold = std::max(timeout * 3, std::chrono::milliseconds(6000));
                auto idle = std::chrono::microseconds(20);
                uint64_t progress = 0;
                Clock::time_point progress_at = Clock::now();
                Clock::time_point checked_at{};
                std::unique_lock lock(mutex_);
                for (;;)
                {
                    cv_.wait(lock, [&] { return !parked_.empty(); });
                    const auto now = Clock::now();
                    VkBackend* any_vk = parked_.begin()->second.front().vk;
                    if (now - checked_at > std::chrono::milliseconds(10))
                    {
                        checked_at = now;
                        if (const uint64_t p = any_vk->workCounter(); p != progress)
                        {
                            progress = p;
                            progress_at = now;
                        }
                    }
                    struct Ready
                    {
                        UnparkFn unpark;
                        std::optional<std::pair<VkSemaphore, uint64_t>> gpu_wait;
                    };
                    std::vector<Ready> released;
                    for (auto it = parked_.begin(); it != parked_.end();)
                    {
                        auto& fifo = it->second;
                        while (!fifo.empty())
                        {
                            ParkedGate& h = fifo.front();
                            bool pass = h.vk->deviceLost();
                            std::optional<std::pair<VkSemaphore, uint64_t>> gpu_wait;
                            if (!pass && h.not_before != 0)
                            {
                                uint64_t done = 0;
                                vkGetSemaphoreCounterValue(h.vk->device(), h.vk_queue->progress, &done);
                                if (done >= h.not_before)
                                {
                                    h.not_before = 0;
                                }
                            }
                            if (!pass && h.not_before == 0)
                            {
                                if (memoryWaitPassesNow(h.wait))
                                {
                                    pass = true;
                                }
                                else if (auto gw = findSatisfyingSubmittedGpuWriteLocked(*h.vk, h.wait))
                                {
                                    gpu_wait = gw;
                                    pass = true;
                                    ++gpu_waits_;
                                }
                            }
                            if (!pass && (now - std::max(h.since, progress_at) > timeout || now - h.since > max_hold))
                            {
                                timedOut(h);
                                pass = true;
                            }
                            if (!pass)
                            {
                                break;
                            }
                            held_time_ += now - h.since;
                            released.push_back({std::move(h.unpark), gpu_wait});
                            fifo.pop_front();
                        }
                        it = fifo.empty() ? parked_.erase(it) : std::next(it);
                    }
                    lock.unlock();
                    for (auto& r : released)
                    {
                        if (r.unpark)
                        {
                            r.unpark(r.gpu_wait);
                        }
                    }
                    lock.lock();
                    if (released.empty())
                    {
                        // Wake early if a producer submits a write via notify().
                        cv_.wait_for(lock, idle);
                        idle = std::min(idle * 2, std::chrono::microseconds(500));
                    }
                    else
                    {
                        idle = std::chrono::microseconds(20);
                    }
                }
            }

            void timedOut(const ParkedGate& h)
            {
                if (++timeouts_ <= 8)
                {
                    uint64_t now = 0;
                    const bool readable = readWord(h.wait, now);
                    AME_LOG_WARN("d3d12_xs",
                                 "memory wait timed out: queue %u waited %.1f s for [0x%llX] %s %llu; "
                                 "the word is %s%llu. Releasing it",
                                 h.vk_queue->index, std::chrono::duration<double>(Clock::now() - h.since).count(),
                                 static_cast<unsigned long long>(h.wait.va), funcName(h.wait.func),
                                 static_cast<unsigned long long>(h.wait.reference), readable ? "" : "(unreadable) ",
                                 static_cast<unsigned long long>(now));
                }
            }

            void report()
            {
                if (waits_ == reported_waits_)
                {
                    return;
                }
                reported_waits_ = waits_;
                const double held_ms = std::chrono::duration<double, std::milli>(held_time_).count();
                AME_LOG_INFO("d3d12_xs",
                             "memory waits: %llu (%llu passed when recorded, %llu gpu-chained, %llu parked, %.2f ms "
                             "average, %llu timed out)",
                             static_cast<unsigned long long>(waits_), static_cast<unsigned long long>(passed_),
                             static_cast<unsigned long long>(gpu_waits_), static_cast<unsigned long long>(held_),
                             held_ ? held_ms / static_cast<double>(held_) : 0.0,
                             static_cast<unsigned long long>(timeouts_));
            }

            bool enabled_{[] {
                const char* v = std::getenv("AME_GPU_WAIT");
                return !(v && v[0] == '0');
            }()};
            std::mutex mutex_{};
            std::condition_variable cv_{};
            std::map<void*, std::deque<ParkedGate>> parked_{};
            std::map<uint64_t, std::deque<PendingWrite>> writes_{};
            std::map<uint64_t, uint64_t> references_{};
            std::set<std::tuple<uint64_t, uint32_t, uint32_t>> logged_waits_{};
            std::set<std::pair<uint64_t, uint32_t>> logged_writes_{};
            uint64_t waits_{0};
            uint64_t passed_{0};
            uint64_t gpu_waits_{0};
            uint64_t held_{0};
            uint64_t timeouts_{0};
            uint64_t reported_waits_{0};
            uint32_t logged_references_{0};
            Clock::duration held_time_{};
            Clock::time_point reported_at_{Clock::now()};
            bool started_{false};
        };

        Waiter& waiter()
        {
            static Waiter* w = new Waiter();
            return *w;
        }
    } // namespace

    bool memoryWaitPasses(uint32_t func, uint64_t value, uint64_t reference, uint64_t mask) noexcept
    {
        const uint64_t v = value & mask;
        const uint64_t r = reference & mask;
        switch (func)
        {
        case 1: return false;
        case 2: return v < r;
        case 3: return v == r;
        case 4: return v <= r;
        case 5: return v > r;
        case 6: return v != r;
        case 7: return v >= r;
        default: return true;
        }
    }

    bool memoryWaitPassesNow(const MemoryWait& w) noexcept
    {
        uint64_t value = 0;
        return readWord(w, value) && memoryWaitPasses(w.func, value, w.reference, w.mask);
    }

    WaitResolution resolveMemoryWait(VkBackend& vk, VkQueueState& queue, const MemoryWait& w)
    {
        return waiter().resolve(vk, queue, w);
    }

    void parkMemoryWait(VkBackend& vk, void* d3d_queue_key, VkQueueState& vk_queue, const MemoryWait& w,
                        uint64_t same_queue_not_before, UnparkFn unpark)
    {
        waiter().park(vk, d3d_queue_key, vk_queue, w, same_queue_not_before, std::move(unpark));
    }

    void noteValueWrite(VkQueueState& queue, uint64_t va, uint64_t value, uint32_t bytes, bool gpu_write)
    {
        waiter().noteWrite(queue, va, value, bytes, gpu_write);
    }

    void notifyMemoryWaiters()
    {
        waiter().notify();
    }
} // namespace ame::xbox::d3d12
