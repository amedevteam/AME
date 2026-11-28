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

        struct Hold
        {
            VkBackend* vk;
            VkQueueState* queue;
            uint64_t value; // of queue->hold
            MemoryWait wait;
            uint64_t not_before; // this queue's submission that writes the word (0 = none)
            Clock::time_point since;
        };

        struct PendingWrite
        {
            VkQueueState* queue;
            uint64_t submission;
        };

        class Waiter
        {
          public:
            uint64_t add(VkBackend& vk, VkQueueState& q, const MemoryWait& w)
            {
                std::lock_guard lock(mutex_);
                noteWait(q, w);
                if (const auto now = Clock::now(); now - reported_at_ > std::chrono::seconds(10))
                {
                    reported_at_ = now;
                    report();
                }
                uint64_t not_before = 0;
                if (auto it = writes_.find(w.va); it != writes_.end() && it->second.queue == &q)
                {
                    uint64_t done = 0;
                    vkGetSemaphoreCounterValue(vk.device(), q.progress, &done);
                    not_before = it->second.submission > done ? it->second.submission : 0;
                }
                if (!enabled_ || (not_before == 0 && memoryWaitPassesNow(w)))
                {
                    ++passed_;
                    return 0;
                }
                if (!started_)
                {
                    std::thread([this] { run(); }).detach();
                    started_ = true;
                }
                const uint64_t value = ++q.holds;
                holds_[&q].push_back({&vk, &q, value, w, not_before, Clock::now()});
                ++held_;
                cv_.notify_one();
                return value;
            }

            void noteWrite(VkQueueState& q, uint64_t va, uint64_t value)
            {
                std::lock_guard lock(mutex_);
                if (writes_.size() >= 4096 && !writes_.contains(va))
                {
                    writes_.clear();
                }
                // submit_mutex is held from the translation to the submit, so the write lands in the next submission.
                writes_[va] = {&q, q.last_submitted.load() + 1};
                if (references_.contains(va) && logged_writes_.size() < 32 && logged_writes_.emplace(va, q.index).second)
                {
                    AME_LOG_INFO("d3d12_xs", "memory wait source: queue %u (family %u) writes %llu to 0x%llX", q.index,
                                 q.family, static_cast<unsigned long long>(value), static_cast<unsigned long long>(va));
                }
            }

          private:
            void noteWait(VkQueueState& q, const MemoryWait& w)
            {
                ++waits_;
                // A reference that moves (a frame counter) rather than a constant flag.
                if (auto [it, fresh] = references_.try_emplace(w.va, w.reference); !fresh && it->second != w.reference)
                {
                    if (++logged_references_ <= 16)
                    {
                        AME_LOG_INFO("d3d12_xs", "memory wait: queue %u now waits for [0x%llX] %s %llu (was %llu)", q.index,
                                     static_cast<unsigned long long>(w.va), funcName(w.func),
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

            // Tests the oldest hold of each queue (a queue's values are signalled in order) until none can move.
            void run()
            {
                const auto timeout = timeoutFromEnv();
                auto idle = std::chrono::microseconds(20);
                uint64_t progress = 0;
                Clock::time_point progress_at = Clock::now();
                Clock::time_point checked_at{};
                std::unique_lock lock(mutex_);
                for (;;)
                {
                    cv_.wait(lock, [&] { return !holds_.empty(); });
                    const auto now = Clock::now();
                    VkBackend* any_vk = holds_.begin()->second.front().vk;
                    if (now - checked_at > std::chrono::milliseconds(10))
                    {
                        checked_at = now;
                        if (const uint64_t p = any_vk->workCounter(); p != progress)
                        {
                            progress = p;
                            progress_at = now;
                        }
                    }
                    std::vector<Hold> released;
                    for (auto it = holds_.begin(); it != holds_.end();)
                    {
                        auto& fifo = it->second;
                        while (!fifo.empty())
                        {
                            Hold& h = fifo.front();
                            bool pass = h.vk->deviceLost();
                            if (!pass && h.not_before != 0)
                            {
                                uint64_t done = 0;
                                vkGetSemaphoreCounterValue(h.vk->device(), h.queue->progress, &done);
                                if (done >= h.not_before)
                                {
                                    h.not_before = 0;
                                }
                            }
                            if (!pass && h.not_before == 0)
                            {
                                pass = memoryWaitPassesNow(h.wait);
                            }
                            // Nothing submitted or completed for `timeout` while held: nothing will write the word.
                            if (!pass && now - std::max(h.since, progress_at) > timeout)
                            {
                                timedOut(h);
                                pass = true;
                            }
                            if (!pass)
                            {
                                break;
                            }
                            held_time_ += now - h.since;
                            released.push_back(h);
                            fifo.pop_front();
                        }
                        it = fifo.empty() ? holds_.erase(it) : std::next(it);
                    }
                    lock.unlock();
                    for (const Hold& h : released)
                    {
                        VkSemaphoreSignalInfo si{};
                        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
                        si.semaphore = h.queue->hold;
                        si.value = h.value;
                        vkSignalSemaphore(h.vk->device(), &si);
                    }
                    if (released.empty())
                    {
                        // Back off while the GPU works towards the value; a release resets it.
                        std::this_thread::sleep_for(idle);
                        idle = std::min(idle * 2, std::chrono::microseconds(500));
                    }
                    else
                    {
                        idle = std::chrono::microseconds(20);
                    }
                    lock.lock();
                }
            }

            void timedOut(const Hold& h)
            {
                if (++timeouts_ <= 8)
                {
                    uint64_t now = 0;
                    const bool readable = readWord(h.wait, now);
                    AME_LOG_WARN("d3d12_xs",
                                 "memory wait timed out: queue %u waited %.1f s for [0x%llX] %s %llu with no GPU work; "
                                 "the word is %s%llu. Releasing it",
                                 h.queue->index, std::chrono::duration<double>(Clock::now() - h.since).count(),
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
                             "memory waits: %llu (%llu passed when recorded, %llu held, %.2f ms average, %llu timed out)",
                             static_cast<unsigned long long>(waits_), static_cast<unsigned long long>(passed_),
                             static_cast<unsigned long long>(held_), held_ ? held_ms / static_cast<double>(held_) : 0.0,
                             static_cast<unsigned long long>(timeouts_));
            }

            bool enabled_{[] {
                const char* v = std::getenv("AME_GPU_WAIT");
                return !(v && v[0] == '0');
            }()};
            std::mutex mutex_{};
            std::condition_variable cv_{};
            bool started_{false};
            std::map<VkQueueState*, std::deque<Hold>> holds_{};
            std::map<uint64_t, PendingWrite> writes_{};
            std::map<uint64_t, uint64_t> references_{}; // the last reference waited for at each address
            uint32_t logged_references_{0};
            std::set<std::tuple<uint64_t, uint32_t, uint32_t>> logged_waits_{};
            std::set<std::pair<uint64_t, uint32_t>> logged_writes_{};
            uint64_t waits_{0};
            uint64_t passed_{0};
            uint64_t held_{0};
            uint64_t timeouts_{0};
            uint64_t reported_waits_{0};
            Clock::duration held_time_{};
            Clock::time_point reported_at_{Clock::now()};
        };

        Waiter& waiters()
        {
            // Never destroyed: its detached thread waits on the condition variable (see completionsWorker).
            static Waiter* w = new Waiter();
            return *w;
        }
    } // namespace

    bool memoryWaitPasses(uint32_t func, uint64_t value, uint64_t reference, uint64_t mask) noexcept
    {
        value &= mask;
        switch (func)
        {
        case 1: return false;
        case 2: return value < reference;
        case 3: return value == reference;
        case 4: return value <= reference;
        case 5: return value > reference;
        case 6: return value != reference;
        case 7: return value >= reference;
        default: return true;
        }
    }

    bool memoryWaitPassesNow(const MemoryWait& w) noexcept
    {
        uint64_t value = 0;
        return readWord(w, value) && memoryWaitPasses(w.func, value, w.reference, w.mask);
    }

    uint64_t holdQueue(VkBackend& vk, VkQueueState& queue, const MemoryWait& w)
    {
        return waiters().add(vk, queue, w);
    }

    void noteValueWrite(VkQueueState& queue, uint64_t va, uint64_t value)
    {
        waiters().noteWrite(queue, va, value);
    }
} // namespace ame::xbox::d3d12
