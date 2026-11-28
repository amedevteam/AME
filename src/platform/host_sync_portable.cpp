#include "platform/host_sync.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace ame::platform
{
    namespace
    {
        constexpr int64_t kWindowsEpochOffset100ns = 116444736000000000LL;

        int64_t currentWindowsFiletime() noexcept
        {
            const auto now = std::chrono::system_clock::now().time_since_epoch();
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
            return (ns / 100LL) + kWindowsEpochOffset100ns;
        }

        enum class ObjKind : uint8_t
        {
            event = 0,
            mutex,
            semaphore,
        };

        struct PortableObject;

        // One pending wait. Signalers satisfy queued waits on the waiter's behalf (acquiring the
        // objects and dequeuing the block) while holding the backend lock, so a signal can never fall
        // between a waiter's check and its sleep, and WaitAll acquisition is atomic across its objects.
        struct WaitBlock
        {
            std::condition_variable cv{};
            PortableObject* const* objs{};
            uint32_t count{0};
            bool wait_all{false};
            uint32_t tid{0};

            bool satisfied{false};
            bool abandoned{false};
            uint32_t index{0};
        };

        struct PortableObject
        {
            ObjKind kind{};
            std::vector<WaitBlock*> waiters{};

            // Event
            bool manual_reset{false};
            bool signaled{false};

            // Mutex
            uint32_t owner_tid{0};
            uint32_t recursion_count{0};
            bool abandoned{false};

            // Semaphore
            int32_t sem_count{0};
            int32_t sem_max{1};

            bool canAcquire(uint32_t tid) const noexcept
            {
                switch (kind)
                {
                case ObjKind::event:
                    return signaled;
                case ObjKind::mutex:
                    return recursion_count == 0 || owner_tid == tid;
                case ObjKind::semaphore:
                    return sem_count > 0;
                }
                return false;
            }

            // Returns true when the acquisition consumed an abandoned mutex.
            bool acquire(uint32_t tid) noexcept
            {
                switch (kind)
                {
                case ObjKind::event:
                    if (!manual_reset)
                    {
                        signaled = false;
                    }
                    return false;
                case ObjKind::mutex: {
                    owner_tid = tid;
                    ++recursion_count;
                    const bool was_abandoned = abandoned;
                    abandoned = false;
                    return was_abandoned;
                }
                case ObjKind::semaphore:
                    --sem_count;
                    return false;
                }
                return false;
            }
        };

        PortableObject* decode(SyncHandle h) noexcept
        {
            return reinterpret_cast<PortableObject*>(h);
        }

        class PortableBackend final : public SyncBackend
        {
          public:
            SyncBackendKind kind() const noexcept override { return SyncBackendKind::portable; }

            uint32_t currentThreadId() const noexcept override
            {
                static std::atomic<uint32_t> next_tid{1};
                thread_local const uint32_t tid = next_tid.fetch_add(1, std::memory_order_relaxed);
                return tid;
            }

            SyncHandle createEvent(bool manual_reset, bool initial_state) noexcept override
            {
                auto* obj = new PortableObject{};
                obj->kind = ObjKind::event;
                obj->manual_reset = manual_reset;
                obj->signaled = initial_state;
                return reinterpret_cast<SyncHandle>(obj);
            }

            SyncHandle createMutex(bool initial_owner) noexcept override
            {
                auto* obj = new PortableObject{};
                obj->kind = ObjKind::mutex;
                if (initial_owner)
                {
                    obj->owner_tid = currentThreadId();
                    obj->recursion_count = 1;
                }
                std::lock_guard lock(mutex_);
                mutexes_.push_back(obj);
                return reinterpret_cast<SyncHandle>(obj);
            }

            SyncHandle createSemaphore(int32_t initial_count, int32_t max_count) noexcept override
            {
                if (max_count <= 0 || initial_count < 0 || initial_count > max_count)
                {
                    return kInvalidSyncHandle;
                }
                auto* obj = new PortableObject{};
                obj->kind = ObjKind::semaphore;
                obj->sem_count = initial_count;
                obj->sem_max = max_count;
                return reinterpret_cast<SyncHandle>(obj);
            }

            void close(SyncHandle handle) noexcept override
            {
                auto* obj = decode(handle);
                if (!obj)
                {
                    return;
                }
                if (obj->kind == ObjKind::mutex)
                {
                    std::lock_guard lock(mutex_);
                    mutexes_.erase(std::remove(mutexes_.begin(), mutexes_.end(), obj), mutexes_.end());
                }
                delete obj;
            }

            SyncStatus eventSet(SyncHandle handle, bool* prev_signaled) noexcept override
            {
                auto* obj = decode(handle);
                if (!obj || obj->kind != ObjKind::event)
                {
                    return SyncStatus::invalid_param;
                }
                std::lock_guard lock(mutex_);
                const bool prev = obj->signaled;
                obj->signaled = true;
                wakeWaitersLocked(*obj);
                if (prev_signaled)
                {
                    *prev_signaled = prev;
                }
                return SyncStatus::ok;
            }

            SyncStatus eventReset(SyncHandle handle, bool* prev_signaled) noexcept override
            {
                auto* obj = decode(handle);
                if (!obj || obj->kind != ObjKind::event)
                {
                    return SyncStatus::invalid_param;
                }
                std::lock_guard lock(mutex_);
                const bool prev = obj->signaled;
                obj->signaled = false;
                if (prev_signaled)
                {
                    *prev_signaled = prev;
                }
                return SyncStatus::ok;
            }

            SyncStatus eventPulse(SyncHandle handle, bool* prev_signaled) noexcept override
            {
                auto* obj = decode(handle);
                if (!obj || obj->kind != ObjKind::event)
                {
                    return SyncStatus::invalid_param;
                }
                std::lock_guard lock(mutex_);
                const bool prev = obj->signaled;
                // Releases the waiters queued right now (all of them for a manual-reset event, one for
                // auto-reset) and leaves the event unsignaled.
                obj->signaled = true;
                wakeWaitersLocked(*obj);
                obj->signaled = false;
                if (prev_signaled)
                {
                    *prev_signaled = prev;
                }
                return SyncStatus::ok;
            }

            SyncStatus eventRead(SyncHandle handle, bool& signaled) noexcept override
            {
                auto* obj = decode(handle);
                if (!obj || obj->kind != ObjKind::event)
                {
                    return SyncStatus::invalid_param;
                }
                std::lock_guard lock(mutex_);
                signaled = obj->signaled;
                return SyncStatus::ok;
            }

            SyncStatus mutexRelease(SyncHandle handle, int32_t* prev_count) noexcept override
            {
                auto* obj = decode(handle);
                if (!obj || obj->kind != ObjKind::mutex)
                {
                    return SyncStatus::invalid_param;
                }
                const uint32_t tid = currentThreadId();
                std::lock_guard lock(mutex_);
                if (obj->recursion_count == 0 || obj->owner_tid != tid)
                {
                    return SyncStatus::not_owned;
                }
                if (prev_count)
                {
                    *prev_count = 1 - static_cast<int32_t>(obj->recursion_count);
                }
                --obj->recursion_count;
                if (obj->recursion_count == 0)
                {
                    obj->owner_tid = 0;
                    wakeWaitersLocked(*obj);
                }
                return SyncStatus::ok;
            }

            SyncStatus semaphoreRelease(SyncHandle handle, int32_t release_count,
                                          int32_t* prev_count) noexcept override
            {
                auto* obj = decode(handle);
                if (!obj || obj->kind != ObjKind::semaphore || release_count <= 0)
                {
                    return SyncStatus::invalid_param;
                }
                std::lock_guard lock(mutex_);
                const int64_t next = static_cast<int64_t>(obj->sem_count) + static_cast<int64_t>(release_count);
                if (next > static_cast<int64_t>(obj->sem_max))
                {
                    return SyncStatus::limit_exceeded;
                }
                if (prev_count)
                {
                    *prev_count = obj->sem_count;
                }
                obj->sem_count = static_cast<int32_t>(next);
                wakeWaitersLocked(*obj);
                return SyncStatus::ok;
            }

            SyncStatus semaphoreRead(SyncHandle handle, int32_t& count) noexcept override
            {
                auto* obj = decode(handle);
                if (!obj || obj->kind != ObjKind::semaphore)
                {
                    return SyncStatus::invalid_param;
                }
                std::lock_guard lock(mutex_);
                count = obj->sem_count;
                return SyncStatus::ok;
            }

            SyncStatus wait(const SyncHandle* handles, uint32_t count, bool wait_all, bool has_timeout,
                             int64_t timeout_100ns, uint32_t& out_index) noexcept override
            {
                if (!handles || count == 0 || count > 64)
                {
                    return SyncStatus::invalid_param;
                }

                PortableObject* objs[64]{};
                for (uint32_t i = 0; i < count; ++i)
                {
                    objs[i] = decode(handles[i]);
                    if (!objs[i])
                    {
                        return SyncStatus::invalid_param;
                    }
                }
                if (wait_all && count > 1)
                {
                    // NT rejects a WaitAll naming the same object twice.
                    PortableObject* sorted[64]{};
                    std::copy(objs, objs + count, sorted);
                    std::sort(sorted, sorted + count);
                    if (std::adjacent_find(sorted, sorted + count) != sorted + count)
                    {
                        return SyncStatus::invalid_param;
                    }
                }

                const std::optional<int64_t> timeout_opt =
                    has_timeout ? std::optional<int64_t>(timeout_100ns) : std::nullopt;
                const auto deadline = ntTimeoutToDeadline(timeout_opt);

                WaitBlock wb{};
                wb.objs = objs;
                wb.count = count;
                wb.wait_all = wait_all;
                wb.tid = currentThreadId();

                std::unique_lock lock(mutex_);
                if (!trySatisfyLocked(wb))
                {
                    if (has_timeout && timeout_100ns == 0)
                    {
                        return SyncStatus::timeout;
                    }
                    for (uint32_t i = 0; i < count; ++i)
                    {
                        objs[i]->waiters.push_back(&wb);
                    }
                    if (!deadline.has_value())
                    {
                        wb.cv.wait(lock, [&]() { return wb.satisfied; });
                    }
                    else if (!wb.cv.wait_until(lock, *deadline, [&]() { return wb.satisfied; }))
                    {
                        dequeueLocked(wb);
                        return SyncStatus::timeout;
                    }
                }
                out_index = wb.index;
                return wb.abandoned ? SyncStatus::abandoned : SyncStatus::ok;
            }

            void abandonThreadMutexes() noexcept override
            {
                const uint32_t tid = currentThreadId();
                std::lock_guard lock(mutex_);
                for (PortableObject* obj : mutexes_)
                {
                    if (obj->recursion_count != 0 && obj->owner_tid == tid)
                    {
                        obj->owner_tid = 0;
                        obj->recursion_count = 0;
                        obj->abandoned = true;
                        wakeWaitersLocked(*obj);
                    }
                }
            }

          private:
            // Acquires the wait's objects if it can be satisfied right now.
            static bool trySatisfyLocked(WaitBlock& wb) noexcept
            {
                if (wb.wait_all)
                {
                    for (uint32_t i = 0; i < wb.count; ++i)
                    {
                        if (!wb.objs[i]->canAcquire(wb.tid))
                        {
                            return false;
                        }
                    }
                    bool abandoned = false;
                    for (uint32_t i = 0; i < wb.count; ++i)
                    {
                        abandoned |= wb.objs[i]->acquire(wb.tid);
                    }
                    wb.index = 0;
                    wb.abandoned = abandoned;
                    wb.satisfied = true;
                    return true;
                }
                for (uint32_t i = 0; i < wb.count; ++i)
                {
                    if (wb.objs[i]->canAcquire(wb.tid))
                    {
                        wb.abandoned = wb.objs[i]->acquire(wb.tid);
                        wb.index = i;
                        wb.satisfied = true;
                        return true;
                    }
                }
                return false;
            }

            static void dequeueLocked(WaitBlock& wb) noexcept
            {
                for (uint32_t i = 0; i < wb.count; ++i)
                {
                    auto& list = wb.objs[i]->waiters;
                    list.erase(std::remove(list.begin(), list.end(), &wb), list.end());
                }
            }

            // Hands the object to queued waiters in FIFO order until none of them can be satisfied.
            static void wakeWaitersLocked(PortableObject& obj) noexcept
            {
                size_t i = 0;
                while (i < obj.waiters.size())
                {
                    WaitBlock* wb = obj.waiters[i];
                    if (trySatisfyLocked(*wb))
                    {
                        dequeueLocked(*wb);
                        wb->cv.notify_one();
                        // A WaitAll acquisition consumes other objects too, so rescan from the front.
                        i = 0;
                        continue;
                    }
                    ++i;
                }
            }

            // A single backend-wide lock keeps multi-object acquisition atomic without lock ordering.
            std::mutex mutex_{};
            std::vector<PortableObject*> mutexes_{};
        };
    } // namespace

    std::optional<std::chrono::steady_clock::time_point> ntTimeoutToDeadline(
        std::optional<int64_t> timeout_100ns) noexcept
    {
        if (!timeout_100ns.has_value())
        {
            return std::nullopt;
        }
        const int64_t t = *timeout_100ns;
        const auto now = std::chrono::steady_clock::now();
        if (t == 0)
        {
            return now;
        }
        // Clamp so `now + delta` cannot overflow the steady_clock representation.
        const uint64_t max_ticks =
            static_cast<uint64_t>((std::chrono::steady_clock::time_point::max() - now).count()) / 100ULL;
        if (t < 0)
        {
            const uint64_t ticks = static_cast<uint64_t>(-(t + 1)) + 1ULL;
            return now + std::chrono::nanoseconds(static_cast<int64_t>(std::min(ticks, max_ticks) * 100ULL));
        }
        const int64_t cur_ft = currentWindowsFiletime();
        if (t <= cur_ft)
        {
            return now;
        }
        const uint64_t delta_100ns = static_cast<uint64_t>(t - cur_ft);
        return now + std::chrono::nanoseconds(static_cast<int64_t>(std::min(delta_100ns, max_ticks) * 100ULL));
    }

    bool portableSyncBackendForced() noexcept
    {
        const char* value = std::getenv("AME_SYNC_BACKEND");
        return value != nullptr && std::strcmp(value, "portable") == 0;
    }

    SyncBackend& portableSyncBackend() noexcept
    {
        static PortableBackend instance{};
        return instance;
    }
} // namespace ame::platform
