#include "xbox/d3d12/memory_wait.hpp"

#include "common/config.hpp"
#include "common/log.hpp"
#include "platform/host_vm.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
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

        const char* queueTypeName(uint32_t type) noexcept
        {
            switch (type)
            {
            case 0: return "DIRECT";
            case 2: return "COMPUTE";
            case 3: return "COPY";
            default: return "OTHER";
            }
        }

        struct TimeoutConfig
        {
            bool release_on_timeout{false};
            std::chrono::milliseconds duration{2000};
        };

        TimeoutConfig timeoutConfigFromEnv()
        {
            if (const uint32_t ms = ame::config().vk.gpu_wait_timeout_ms; ms > 0)
            {
                return {true, std::chrono::milliseconds(ms)};
            }
            return {false, std::chrono::milliseconds(2000)};
        }

        bool readWord(const MemoryWait& w, uint64_t& value) noexcept
        {
            value = 0;
            return platform::vmRead(w.va, &value, w.bytes == 4 ? 4 : 8);
        }

        enum class LedgerState : uint8_t
        {
            snapshotted,
            translated,
            submitted,
        };

        const char* stateName(LedgerState s) noexcept
        {
            switch (s)
            {
            case LedgerState::snapshotted: return "snapshotted";
            case LedgerState::translated: return "translated";
            case LedgerState::submitted: return "submitted";
            }
            return "?";
        }

        struct LedgerEntry
        {
            uint64_t id{0};
            uint64_t vq_id{0};
            VkBackend* vk{nullptr};
            VkSemaphore vq_sem{VK_NULL_HANDLE};
            uint64_t vq_point{0};
            uint64_t value{0};
            uint32_t bytes{8};
            LedgerState state{LedgerState::snapshotted};
            bool gpu_write{true};
        };

        struct ParkedGate
        {
            VkBackend* vk{nullptr};
            uint64_t vq_id{0};
            uint32_t queue_type{0};
            void* d3d_queue_key{nullptr};
            VkQueueState* vk_queue{nullptr};
            MemoryWait wait{};
            uint64_t own_entry_id{0};
            Clock::time_point since{};
            bool dumped{false};
            UnparkFn unpark{};
        };

        class LedgerWaiter
        {
          public:
            bool cutsAfterWrite(uint64_t va, uint64_t writer_vq) noexcept
            {
                std::lock_guard lock(mutex_);
                if (non_monotonic_vas_.contains(va))
                {
                    return true;
                }
                const auto it = waiter_vqs_.find(va);
                if (it == waiter_vqs_.end() || it->second == writer_vq)
                {
                    return false;
                }
                ++waited_write_cuts_;
                return true;
            }

            uint64_t waitedWriteCuts() noexcept
            {
                std::lock_guard lock(mutex_);
                return waited_write_cuts_;
            }

            uint64_t addSnapshotted(uint64_t vq_id, uint64_t va, uint64_t value, uint32_t bytes)
            {
                std::lock_guard lock(mutex_);
                sweepIfLargeLocked();
                const uint64_t id = ++next_entry_id_;
                writes_[va].push_back({
                    .id = id,
                    .vq_id = vq_id,
                    .value = value,
                    .bytes = bytes,
                    .state = LedgerState::snapshotted,
                    .gpu_write = true,
                });
                return id;
            }

            void markTranslated(uint64_t entry_id, uint64_t va, bool gpu_write)
            {
                std::lock_guard lock(mutex_);
                auto it = writes_.find(va);
                if (it == writes_.end())
                {
                    return;
                }
                for (LedgerEntry& e : it->second)
                {
                    if (e.id == entry_id)
                    {
                        e.state = LedgerState::translated;
                        e.gpu_write = gpu_write;
                        return;
                    }
                }
            }

            void promoteSubmitted(VkBackend& vk, std::span<const std::pair<uint64_t, uint64_t>> entry_vas,
                                  VkSemaphore vq_sem, uint64_t vq_point)
            {
                if (entry_vas.empty())
                {
                    return;
                }
                {
                    std::lock_guard lock(mutex_);
                    last_vk_ = &vk;
                    for (const auto& [entry_id, va] : entry_vas)
                    {
                        auto it = writes_.find(va);
                        if (it == writes_.end())
                        {
                            continue;
                        }
                        for (LedgerEntry& e : it->second)
                        {
                            if (e.id == entry_id)
                            {
                                e.vk = &vk;
                                e.vq_sem = vq_sem;
                                e.vq_point = vq_point;
                                e.state = LedgerState::submitted;
                                if (references_.contains(va) && logged_writes_.size() < 32 &&
                                    logged_writes_.emplace(va, static_cast<uint32_t>(e.vq_id)).second)
                                {
                                    AME_LOG_INFO("d3d12_xs",
                                                 "memory wait source: vq %llu writes %llu to 0x%llX (point %llu)",
                                                 static_cast<unsigned long long>(e.vq_id),
                                                 static_cast<unsigned long long>(e.value),
                                                 static_cast<unsigned long long>(va),
                                                 static_cast<unsigned long long>(vq_point));
                                }
                                break;
                            }
                        }
                    }
                }
                notify();
            }

            void markCpuLanded(uint64_t entry_id, uint64_t va)
            {
                {
                    std::lock_guard lock(mutex_);
                    if (auto it = writes_.find(va); it != writes_.end())
                    {
                        std::erase_if(it->second, [&](const LedgerEntry& e) { return e.id == entry_id; });
                        if (it->second.empty())
                        {
                            writes_.erase(it);
                        }
                    }
                }
                notify();
            }

            WaitResolution resolve(VkBackend& vk, uint64_t vq_id, VkQueueState& vk_queue, const MemoryWait& w)
            {
                std::lock_guard lock(mutex_);
                last_vk_ = &vk;
                ensureCompletionMonitorStartedLocked();
                noteWaitLocked(vq_id, vk_queue, w);
                if (const auto now = Clock::now(); now - reported_at_ > std::chrono::seconds(10))
                {
                    reported_at_ = now;
                    reportLocked();
                }
                if (!enabled_)
                {
                    ++passed_;
                    return {.action = WaitResolution::Action::pass, .memory_passed = true};
                }

                // Non-monotonic compares (<, ==, <=, !=) require producer segments to cut right after writing `w.va`.
                if (w.func == 2 || w.func == 3 || w.func == 4 || w.func == 6)
                {
                    non_monotonic_vas_.insert(w.va);
                }
                // Producers on other VQs cut right after writing `w.va` too (cutsAfterWrite).
                if (const auto [it, fresh] = waiter_vqs_.try_emplace(w.va, vq_id); !fresh && it->second != vq_id)
                {
                    it->second = kManyVqs;
                }

                // Rule 1: Same-VQ earlier `translated` or `submitted` write (stream order).
                if (auto it = writes_.find(w.va); it != writes_.end())
                {
                    pruneCompletedListLocked(it->second);
                    const LedgerEntry* latest_own = nullptr;
                    for (const LedgerEntry& e : it->second)
                    {
                        if (e.vq_id == vq_id && e.state != LedgerState::snapshotted)
                        {
                            latest_own = &e;
                        }
                    }
                    if (latest_own)
                    {
                        if (latest_own->gpu_write && latest_own->bytes >= w.bytes &&
                            memoryWaitPasses(w.func, latest_own->value, w.reference, w.mask))
                        {
                            ++passed_;
                            return {WaitResolution::Action::pass};
                        }
                        return {WaitResolution::Action::park, VK_NULL_HANDLE, 0, latest_own->id};
                    }
                    if (it->second.empty())
                    {
                        writes_.erase(it);
                    }
                }

                // Rule 2: Guest memory already passes and there is no earlier pending write on this VQ. Memory a
                // producer point this VQ already waits on is about to overwrite is judged by that write instead.
                if (passesForLocked(vq_id, w))
                {
                    ++passed_;
                    return {.action = WaitResolution::Action::pass, .memory_passed = true};
                }

                // Rule 3: Producer known and already `submitted` on another VQ.
                if (auto gpu = findSatisfyingSubmittedGpuWriteLocked(vq_id, w))
                {
                    // On a shared VkQueue (Rule 5), resolve cross-queue waits on the CPU via WAIT_ANY before submitting
                    // so a waiting queue never head-of-line blocks its co-tenant on the shared VkQueue.
                    if (!vk_queue.isShared())
                    {
                        ++gpu_waits_;
                        noteGpuWaitLocked(vk, vq_id, *gpu);
                        return {WaitResolution::Action::gpu_wait, gpu->first, gpu->second, 0};
                    }
                }

                // Rule 4 (known `snapshotted` producer) & Rule 5 (unknown CPU-gate / shader producer, or shared-VkQueue
                // CPU wait): park this VQ on CPU.
                return {WaitResolution::Action::park};
            }

            void park(VkBackend& vk, uint64_t vq_id, uint32_t queue_type, void* d3d_queue_key, VkQueueState& vk_queue,
                      const MemoryWait& w, uint64_t own_entry_id, UnparkFn unpark)
            {
                std::lock_guard lock(mutex_);
                last_vk_ = &vk;
                ensureStartedLocked();
                parked_[d3d_queue_key].push_back({
                    .vk = &vk,
                    .vq_id = vq_id,
                    .queue_type = queue_type,
                    .d3d_queue_key = d3d_queue_key,
                    .vk_queue = &vk_queue,
                    .wait = w,
                    .own_entry_id = own_entry_id,
                    .since = Clock::now(),
                    .dumped = false,
                    .unpark = std::move(unpark),
                });
                ++held_;
                ++wake_epoch_;
                cv_.notify_all();
                monitor_cv_.notify_all();
            }

            void notify()
            {
                std::lock_guard lock(mutex_);
                ++wake_epoch_;
                cv_.notify_all();
                monitor_cv_.notify_all();
            }

            void waitCondition(VkBackend& vk, const MemoryWait& w)
            {
                {
                    std::lock_guard lock(mutex_);
                    last_vk_ = &vk;
                    ensureCompletionMonitorStartedLocked();
                    ++sync_waiters_;
                    monitor_cv_.notify_all();
                }
                struct Guard
                {
                    LedgerWaiter* self;
                    ~Guard()
                    {
                        std::lock_guard lock(self->mutex_);
                        --self->sync_waiters_;
                    }
                } guard{this};

                std::unique_lock lock(mutex_);
                for (;;)
                {
                    if (vk.deviceLost() || memoryWaitPassesNow(w))
                    {
                        return;
                    }
                    const uint64_t epoch = wake_epoch_;
                    cv_.wait_for(lock, std::chrono::microseconds(250),
                                 [&] { return wake_epoch_ != epoch || vk.deviceLost(); });
                }
            }

            void waitAnyOrNotify(VkBackend* vk, uint64_t max_wait_us)
            {
                std::unique_lock lock(mutex_);
                if (vk)
                {
                    last_vk_ = vk;
                    ensureCompletionMonitorStartedLocked();
                    ++sync_waiters_;
                    monitor_cv_.notify_all();
                }
                const uint64_t epoch = wake_epoch_;
                cv_.wait_for(lock, std::chrono::microseconds(max_wait_us), [&] { return wake_epoch_ != epoch; });
                if (vk)
                {
                    --sync_waiters_;
                }
            }

            std::chrono::nanoseconds heldTime()
            {
                std::lock_guard lock(mutex_);
                return held_time_;
            }

          private:
            void ensureStartedLocked()
            {
                if (!started_)
                {
                    started_ = true;
                    std::thread([this] { runParkLoop(); }).detach();
                }
                ensureCompletionMonitorStartedLocked();
            }

            void ensureCompletionMonitorStartedLocked()
            {
                if (!monitor_started_)
                {
                    monitor_started_ = true;
                    std::thread([this] { runCompletionMonitor(); }).detach();
                }
            }

            static bool entryCompleted(const LedgerEntry& e) noexcept
            {
                if (e.state != LedgerState::submitted || !e.gpu_write || !e.vk || e.vq_sem == VK_NULL_HANDLE)
                {
                    return false;
                }
                if (e.vk->deviceLost())
                {
                    return true;
                }
                uint64_t done = 0;
                return vkGetSemaphoreCounterValue(e.vk->device(), e.vq_sem, &done) == VK_SUCCESS && done >= e.vq_point;
            }

            static void pruneCompletedListLocked(std::deque<LedgerEntry>& list)
            {
                std::erase_if(list, [](const LedgerEntry& e) { return entryCompleted(e); });
            }

            void sweepIfLargeLocked()
            {
                if (writes_.size() < 4096)
                {
                    return;
                }
                // Non-lossy sweep: only prune completed `submitted` GPU writes; never drop snapshotted/translated/in-flight entries.
                for (auto it = writes_.begin(); it != writes_.end();)
                {
                    pruneCompletedListLocked(it->second);
                    it = it->second.empty() ? writes_.erase(it) : std::next(it);
                }
            }

            bool entryStillPendingLocked(uint64_t va, uint64_t entry_id)
            {
                auto it = writes_.find(va);
                if (it == writes_.end())
                {
                    return false;
                }
                pruneCompletedListLocked(it->second);
                for (const LedgerEntry& e : it->second)
                {
                    if (e.id == entry_id)
                    {
                        return true;
                    }
                }
                if (it->second.empty())
                {
                    writes_.erase(it);
                }
                return false;
            }

            std::optional<std::pair<VkSemaphore, uint64_t>> findSatisfyingSubmittedGpuWriteLocked(uint64_t consumer_vq,
                                                                                                  const MemoryWait& w)
            {
                auto it = writes_.find(w.va);
                if (it == writes_.end())
                {
                    return std::nullopt;
                }
                pruneCompletedListLocked(it->second);
                for (auto rit = it->second.rbegin(); rit != it->second.rend(); ++rit)
                {
                    const LedgerEntry& latest = *rit;
                    if (latest.vq_id == consumer_vq || latest.state != LedgerState::submitted || !latest.gpu_write ||
                        latest.bytes < w.bytes || latest.vq_sem == VK_NULL_HANDLE)
                    {
                        continue;
                    }
                    bool superseded = false;
                    for (auto newer = it->second.rbegin(); newer != rit; ++newer)
                    {
                        if (newer->vq_id == latest.vq_id && newer->state == LedgerState::submitted)
                        {
                            superseded = true;
                            break;
                        }
                    }
                    if (superseded || !memoryWaitPasses(w.func, latest.value, w.reference, w.mask))
                    {
                        continue;
                    }
                    uint64_t target_pt = latest.vq_point;
                    for (auto prev = std::next(rit); prev != it->second.rend(); ++prev)
                    {
                        if (prev->vq_id != latest.vq_id || prev->state != LedgerState::submitted)
                        {
                            continue;
                        }
                        if (!prev->gpu_write || prev->bytes < w.bytes ||
                            !memoryWaitPasses(w.func, prev->value, w.reference, w.mask))
                        {
                            break;
                        }
                        target_pt = prev->vq_point;
                    }
                    return std::pair<VkSemaphore, uint64_t>{latest.vq_sem, target_pt};
                }
                return std::nullopt;
            }

            // A GPU wait handed to `vq_id`: its later work runs after `(sem, point)` is reached.
            void noteGpuWaitLocked(VkBackend& vk, uint64_t vq_id, const std::pair<VkSemaphore, uint64_t>& gpu)
            {
                GatePoint& g = gated_[vq_id][gpu.first];
                g.vk = &vk;
                g.point = std::max(g.point, gpu.second);
            }

            // The value `w.va` holds when `vq_id`'s next work runs, if a pending write on another VQ decides it: the
            // newest `submitted` write at a producer point `vq_id` already waits on. Guest memory may still hold an
            // older value there, which an EQUAL / NOT_EQUAL / LESS compare can pass on although the console's
            // in-order command processor would only evaluate the wait after that write landed (for example a
            // TopOfPipe reset of a flag, made in the same producer segment as the word `vq_id` waited on before).
            std::optional<uint64_t> gatedValueLocked(uint64_t vq_id, const MemoryWait& w)
            {
                auto gates = gated_.find(vq_id);
                if (gates == gated_.end())
                {
                    return std::nullopt;
                }
                std::erase_if(gates->second, [](const auto& kv) {
                    uint64_t done = 0;
                    return kv.second.vk->deviceLost() ||
                           (vkGetSemaphoreCounterValue(kv.second.vk->device(), kv.first, &done) == VK_SUCCESS &&
                            done >= kv.second.point);
                });
                if (gates->second.empty())
                {
                    gated_.erase(gates);
                    return std::nullopt;
                }
                auto it = writes_.find(w.va);
                if (it == writes_.end())
                {
                    return std::nullopt;
                }
                pruneCompletedListLocked(it->second);
                for (auto rit = it->second.rbegin(); rit != it->second.rend(); ++rit)
                {
                    const LedgerEntry& e = *rit;
                    if (e.vq_id == vq_id || e.state != LedgerState::submitted || !e.gpu_write ||
                        e.vq_sem == VK_NULL_HANDLE)
                    {
                        continue;
                    }
                    const auto gate = gates->second.find(e.vq_sem);
                    if (gate == gates->second.end() || gate->second.point < e.vq_point)
                    {
                        continue;
                    }
                    if (e.bytes < w.bytes)
                    {
                        return std::nullopt;
                    }
                    return e.value;
                }
                return std::nullopt;
            }

            bool passesForLocked(uint64_t vq_id, const MemoryWait& w)
            {
                if (const auto gated = gatedValueLocked(vq_id, w))
                {
                    return memoryWaitPasses(w.func, *gated, w.reference, w.mask);
                }
                return memoryWaitPassesNow(w);
            }

            void noteWaitLocked(uint64_t vq_id, VkQueueState& q, const MemoryWait& w)
            {
                ++waits_;
                if (auto [it, fresh] = references_.try_emplace(w.va, w.reference); !fresh && it->second != w.reference)
                {
                    if (++logged_references_ <= 16)
                    {
                        AME_LOG_INFO("d3d12_xs", "memory wait: vq %llu now waits for [0x%llX] %s %llu (was %llu)",
                                     static_cast<unsigned long long>(vq_id), static_cast<unsigned long long>(w.va),
                                     funcName(w.func), static_cast<unsigned long long>(w.reference),
                                     static_cast<unsigned long long>(it->second));
                    }
                    it->second = w.reference;
                }
                if (logged_waits_.size() < 32 &&
                    logged_waits_.emplace(w.va, static_cast<uint32_t>(vq_id), w.func).second)
                {
                    uint64_t now = 0;
                    const bool readable = readWord(w, now);
                    AME_LOG_INFO(
                        "d3d12_xs",
                        "memory wait: vq %llu (VkQueue %u family %u) waits for [0x%llX]%s & 0x%llX %s %llu; now %s%llu",
                        static_cast<unsigned long long>(vq_id), q.index, q.family,
                        static_cast<unsigned long long>(w.va), w.bytes == 4 ? ".32" : "",
                        static_cast<unsigned long long>(w.mask), funcName(w.func),
                        static_cast<unsigned long long>(w.reference), readable ? "" : "(unreadable) ",
                        static_cast<unsigned long long>(now));
                }
            }

            // Dedicated completion monitor: uses VK_SEMAPHORE_WAIT_ANY_BIT on active VkQueue progress timelines so
            // parked VQs, shared-VkQueue Rule 5 waits, fence waiters, and idle-queue retirements (R8) wake immediately
            // when any GPU submission completes.
            void runCompletionMonitor()
            {
                std::unique_lock lock(mutex_);
                for (;;)
                {
                    monitor_cv_.wait(lock, [&] { return last_vk_ != nullptr && (!parked_.empty() || sync_waiters_ > 0); });
                    VkBackend* vk = last_vk_;
                    lock.unlock();

                    auto pending = vk->pendingQueueNextValues();
                    if (!pending.empty())
                    {
                        std::vector<VkSemaphore> sems;
                        std::vector<uint64_t> vals;
                        sems.reserve(pending.size());
                        vals.reserve(pending.size());
                        for (const auto& [s, v] : pending)
                        {
                            sems.push_back(s);
                            vals.push_back(v);
                        }
                        VkSemaphoreWaitInfo wi{};
                        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
                        wi.flags = VK_SEMAPHORE_WAIT_ANY_BIT;
                        wi.semaphoreCount = static_cast<uint32_t>(sems.size());
                        wi.pSemaphores = sems.data();
                        wi.pValues = vals.data();
                        vkWaitSemaphores(vk->device(), &wi, 5'000'000ull); // 5 ms slice
                        vk->reapCompletedQueues();
                        lock.lock();
                        ++wake_epoch_;
                        cv_.notify_all();
                    }
                    else
                    {
                        vk->reapCompletedQueues();
                        lock.lock();
                        monitor_cv_.wait_for(lock, std::chrono::milliseconds(2));
                    }
                }
            }

            void runParkLoop()
            {
                const TimeoutConfig cfg = timeoutConfigFromEnv();
                auto idle = std::chrono::microseconds(25);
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
                    bool need_graph_dump = false;
                    for (auto it = parked_.begin(); it != parked_.end();)
                    {
                        auto& fifo = it->second;
                        while (!fifo.empty())
                        {
                            ParkedGate& h = fifo.front();
                            bool pass = h.vk->deviceLost();
                            std::optional<std::pair<VkSemaphore, uint64_t>> gpu_wait;
                            if (!pass && h.own_entry_id != 0)
                            {
                                if (!entryStillPendingLocked(h.wait.va, h.own_entry_id))
                                {
                                    h.own_entry_id = 0;
                                }
                            }
                            if (!pass && h.own_entry_id == 0)
                            {
                                if (passesForLocked(h.vq_id, h.wait))
                                {
                                    pass = true;
                                }
                                else if (!h.vk_queue->isShared())
                                {
                                    if (auto gw = findSatisfyingSubmittedGpuWriteLocked(h.vq_id, h.wait))
                                    {
                                        gpu_wait = gw;
                                        pass = true;
                                        ++gpu_waits_;
                                        noteGpuWaitLocked(*h.vk, h.vq_id, *gw);
                                    }
                                }
                            }
                            const auto stalled_for = now - std::max(h.since, progress_at);
                            if (!pass)
                            {
                                if (cfg.release_on_timeout && stalled_for > cfg.duration)
                                {
                                    timedOutLocked(h, now);
                                    pass = true;
                                }
                                else if (!cfg.release_on_timeout && !h.dumped && stalled_for > cfg.duration)
                                {
                                    h.dumped = true;
                                    need_graph_dump = true;
                                }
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
                    if (need_graph_dump)
                    {
                        dumpWaitForGraphLocked(now);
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
                        const uint64_t epoch = wake_epoch_;
                        cv_.wait_for(lock, idle, [&] { return wake_epoch_ != epoch; });
                        idle = std::min(idle * 2, std::chrono::microseconds(250));
                    }
                    else
                    {
                        idle = std::chrono::microseconds(25);
                    }
                }
            }

            void dumpWaitForGraphLocked(Clock::time_point now)
            {
                if (++watchdog_dumps_ > 8)
                {
                    return;
                }
                AME_LOG_WARN("d3d12_xs", "=== GPU wait-for graph watchdog (%zu parked D3D12 queue(s)) ===",
                             parked_.size());
                for (const auto& [key, fifo] : parked_)
                {
                    if (fifo.empty())
                    {
                        continue;
                    }
                    const ParkedGate& h = fifo.front();
                    uint64_t cur = 0;
                    const bool readable = readWord(h.wait, cur);
                    const double secs = std::chrono::duration<double>(now - h.since).count();
                    std::string ledger_desc;
                    if (auto wit = writes_.find(h.wait.va); wit != writes_.end() && !wit->second.empty())
                    {
                        for (const LedgerEntry& e : wit->second)
                        {
                            uint64_t done = 0;
                            if (e.vk && e.vq_sem != VK_NULL_HANDLE)
                            {
                                vkGetSemaphoreCounterValue(e.vk->device(), e.vq_sem, &done);
                            }
                            char buf[128];
                            std::snprintf(buf, sizeof(buf), " [vq %llu %s val=%llu pt=%llu done=%llu%s]",
                                          static_cast<unsigned long long>(e.vq_id), stateName(e.state),
                                          static_cast<unsigned long long>(e.value),
                                          static_cast<unsigned long long>(e.vq_point),
                                          static_cast<unsigned long long>(done), e.gpu_write ? "" : " cpu-bop");
                            ledger_desc += buf;
                        }
                    }
                    else
                    {
                        ledger_desc = " (no ledger writes — CPU gate or shader producer)";
                    }
                    AME_LOG_WARN("d3d12_xs",
                                 "  vq %llu (%s, VkQueue %u%s, depth %zu) parked %.1f s on [0x%llX]%s & 0x%llX %s "
                                 "%llu; word=%s%llu own_id=%llu; ledger:%s",
                                 static_cast<unsigned long long>(h.vq_id), queueTypeName(h.queue_type),
                                 h.vk_queue->index, h.vk_queue->isShared() ? " shared" : "", fifo.size(), secs,
                                 static_cast<unsigned long long>(h.wait.va), h.wait.bytes == 4 ? ".32" : "",
                                 static_cast<unsigned long long>(h.wait.mask), funcName(h.wait.func),
                                 static_cast<unsigned long long>(h.wait.reference), readable ? "" : "(unreadable) ",
                                 static_cast<unsigned long long>(cur), static_cast<unsigned long long>(h.own_entry_id),
                                 ledger_desc.c_str());
                }
            }

            void timedOutLocked(const ParkedGate& h, Clock::time_point now)
            {
                if (++timeouts_ <= 8)
                {
                    uint64_t cur = 0;
                    const bool readable = readWord(h.wait, cur);
                    AME_LOG_WARN("d3d12_xs",
                                 "memory wait timed out: vq %llu (VkQueue %u) waited %.1f s for [0x%llX] %s %llu; "
                                 "the word is %s%llu. Releasing it (AME_GPU_WAIT_TIMEOUT_MS)",
                                 static_cast<unsigned long long>(h.vq_id), h.vk_queue->index,
                                 std::chrono::duration<double>(now - h.since).count(),
                                 static_cast<unsigned long long>(h.wait.va), funcName(h.wait.func),
                                 static_cast<unsigned long long>(h.wait.reference), readable ? "" : "(unreadable) ",
                                 static_cast<unsigned long long>(cur));
                }
            }

            void reportLocked()
            {
                if (waits_ == reported_waits_)
                {
                    return;
                }
                reported_waits_ = waits_;
                const double held_ms = std::chrono::duration<double, std::milli>(held_time_).count();
                AME_LOG_INFO("d3d12_xs",
                             "memory waits: %llu (%llu passed, %llu gpu-chained, %llu parked, %.2f ms avg, %llu "
                             "watchdog dumps, %llu timed out); %llu cuts after writes other queues wait on",
                             static_cast<unsigned long long>(waits_), static_cast<unsigned long long>(passed_),
                             static_cast<unsigned long long>(gpu_waits_), static_cast<unsigned long long>(held_),
                             held_ ? held_ms / static_cast<double>(held_) : 0.0,
                             static_cast<unsigned long long>(watchdog_dumps_),
                             static_cast<unsigned long long>(timeouts_),
                             static_cast<unsigned long long>(waited_write_cuts_));
            }

            bool enabled_{ame::config().vk.gpu_wait};
            std::mutex mutex_{};
            std::condition_variable cv_{};
            std::condition_variable monitor_cv_{};
            VkBackend* last_vk_{nullptr};
            uint64_t wake_epoch_{0};
            uint64_t next_entry_id_{0};
            uint32_t sync_waiters_{0};
            std::map<void*, std::deque<ParkedGate>> parked_{};
            std::map<uint64_t, std::deque<LedgerEntry>> writes_{};
            struct GatePoint
            {
                VkBackend* vk{nullptr};
                uint64_t point{0};
            };
            // Per consumer VQ: producer timeline points it was handed GPU waits on that have not completed yet.
            std::map<uint64_t, std::map<VkSemaphore, GatePoint>> gated_{};
            std::unordered_set<uint64_t> non_monotonic_vas_{};
            // The VQ that has waited on each address, or kManyVqs once several have.
            static constexpr uint64_t kManyVqs = ~uint64_t{0};
            std::unordered_map<uint64_t, uint64_t> waiter_vqs_{};
            uint64_t waited_write_cuts_{0};
            std::map<uint64_t, uint64_t> references_{};
            std::set<std::tuple<uint64_t, uint32_t, uint32_t>> logged_waits_{};
            std::set<std::pair<uint64_t, uint32_t>> logged_writes_{};
            uint64_t waits_{0};
            uint64_t passed_{0};
            uint64_t gpu_waits_{0};
            uint64_t held_{0};
            uint64_t timeouts_{0};
            uint64_t watchdog_dumps_{0};
            uint64_t reported_waits_{0};
            uint32_t logged_references_{0};
            Clock::duration held_time_{};
            Clock::time_point reported_at_{Clock::now()};
            bool started_{false};
            bool monitor_started_{false};
        };

        LedgerWaiter& waiter()
        {
            static LedgerWaiter* w = new LedgerWaiter();
            return *w;
        }
    } // namespace

    uint64_t allocateVirtualQueueId() noexcept
    {
        static std::atomic<uint64_t> next{0};
        return next.fetch_add(1, std::memory_order_relaxed) + 1;
    }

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

    bool cutsAfterWrite(uint64_t va, uint64_t writer_vq) noexcept
    {
        return waiter().cutsAfterWrite(va, writer_vq);
    }

    uint64_t memoryWaitCutsAfterWrites() noexcept
    {
        return waiter().waitedWriteCuts();
    }

    uint64_t noteSnapshottedWrite(uint64_t vq_id, uint64_t va, uint64_t value, uint32_t bytes)
    {
        return waiter().addSnapshotted(vq_id, va, value, bytes);
    }

    void noteTranslatedWrite(uint64_t entry_id, uint64_t va, bool gpu_write)
    {
        waiter().markTranslated(entry_id, va, gpu_write);
    }

    void promoteWritesToSubmitted(VkBackend& vk, std::span<const std::pair<uint64_t, uint64_t>> entry_vas,
                                  VkSemaphore vq_sem, uint64_t vq_point)
    {
        waiter().promoteSubmitted(vk, entry_vas, vq_sem, vq_point);
    }

    void noteCpuWriteLanded(uint64_t entry_id, uint64_t va)
    {
        waiter().markCpuLanded(entry_id, va);
    }

    WaitResolution resolveMemoryWait(VkBackend& vk, uint64_t vq_id, VkQueueState& vk_queue, const MemoryWait& w)
    {
        return waiter().resolve(vk, vq_id, vk_queue, w);
    }

    void parkMemoryWait(VkBackend& vk, uint64_t vq_id, uint32_t queue_type, void* d3d_queue_key,
                        VkQueueState& vk_queue, const MemoryWait& w, uint64_t own_entry_id, UnparkFn unpark)
    {
        waiter().park(vk, vq_id, queue_type, d3d_queue_key, vk_queue, w, own_entry_id, std::move(unpark));
    }

    void notifyMemoryWaiters()
    {
        waiter().notify();
    }

    std::chrono::nanoseconds memoryWaitHeldTime()
    {
        return waiter().heldTime();
    }

    void waitForMemoryCondition(VkBackend& vk, const MemoryWait& w)
    {
        waiter().waitCondition(vk, w);
    }

    void waitAnyCompletionOrNotify(VkBackend* vk, uint64_t max_wait_us)
    {
        waiter().waitAnyOrNotify(vk, max_wait_us);
    }
} // namespace ame::xbox::d3d12
