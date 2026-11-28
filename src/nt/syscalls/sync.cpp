#include "nt/syscalls/syscalls_internal.hpp"
#include "nt/sync_objects.hpp"
#include "nt/title_quirks.hpp"

#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ame::nt::syscalls
{
    namespace
    {
        constexpr Ntstatus kStatusAlerted = 0x00000101;

        struct ThreadAlertState
        {
            std::mutex mutex{};
            std::condition_variable cv{};
            bool alerted{false};
        };

        struct AlertKey
        {
            uintptr_t runtime_id{};
            uint64_t tid{};

            bool operator==(const AlertKey&) const noexcept = default;
        };

        struct AlertKeyHash
        {
            size_t operator()(const AlertKey& k) const noexcept
            {
                const size_t h1 = std::hash<uintptr_t>{}(k.runtime_id);
                const size_t h2 = std::hash<uint64_t>{}(k.tid);
                return h1 ^ (h2 + 0x9E3779B97F4A7C15ULL + (h1 << 6) + (h1 >> 2));
            }
        };

        struct AlertRegistry
        {
            std::mutex mutex{};
            std::unordered_map<AlertKey, std::shared_ptr<ThreadAlertState>, AlertKeyHash> states{};
        };

        AlertRegistry& alertStates()
        {
            static AlertRegistry s_registry;
            return s_registry;
        }

        std::shared_ptr<ThreadAlertState> getThreadAlertState(const WindowsRuntime& rt, uint64_t tid)
        {
            auto& registry = alertStates();
            const AlertKey key{reinterpret_cast<uintptr_t>(&rt), tid};
            std::lock_guard lock(registry.mutex);
            auto& slot = registry.states[key];
            if (!slot)
            {
                slot = std::make_shared<ThreadAlertState>();
            }
            return slot;
        }

        Ntstatus alertThreadByThreadId(WindowsRuntime& rt, uint64_t target_tid)
        {
            if (target_tid == 0)
            {
                target_tid = currentGuestTid(rt);
            }
            auto state = getThreadAlertState(rt, target_tid);
            {
                std::lock_guard lock(state->mutex);
                state->alerted = true;
            }
            state->cv.notify_one();
            return kStatusSuccess;
        }

        Ntstatus openNamedSyncObject(WindowsRuntime& rt, platform::SyscallFrame& f, ObjectType expected_type)
        {
            auto* handle_out = reinterpret_cast<uint64_t*>(f.arg(0));
            const auto* oa = reinterpret_cast<const ObjectAttributes*>(f.arg(2));
            if (!handle_out || !oa)
            {
                return kStatusInvalidParameter;
            }
            auto opt_name = readOptionalObjectName(oa);
            if (!opt_name || opt_name->empty())
            {
                return kStatusObjectNameInvalid;
            }
            auto existing = rt.handles().findByName(expected_type, *opt_name);
            if (!existing)
            {
                return kStatusObjectNameNotFound;
            }
            *handle_out = rt.handles().insert(std::move(existing));
            return kStatusSuccess;
        }
    } // namespace

    void releaseThreadAlertState(const WindowsRuntime& rt, uint64_t tid) noexcept
    {
        auto& registry = alertStates();
        std::lock_guard lock(registry.mutex);
        registry.states.erase(AlertKey{reinterpret_cast<uintptr_t>(&rt), tid});
    }

    Ntstatus sysNtCreateEvent(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto* handle_out = reinterpret_cast<uint64_t*>(f.arg(0));
        const auto* oa = reinterpret_cast<const ObjectAttributes*>(f.arg(2));
        const uint32_t raw_type = static_cast<uint32_t>(f.arg(3));
        const bool initial_state = (f.arg(4) & 0xFFu) != 0;

        if (!handle_out || (raw_type != 0 && raw_type != 1))
        {
            return kStatusInvalidParameter;
        }

        std::string name;
        if (auto opt_name = readOptionalObjectName(oa))
        {
            name = std::move(*opt_name);
        }
        if (!name.empty())
        {
            if (auto existing = rt.handles().findByName(ObjectType::event, name))
            {
                *handle_out = rt.handles().insert(std::move(existing));
                return kStatusObjectNameExists;
            }
        }

        auto ev = std::make_shared<NtEvent>(static_cast<EventType>(raw_type), initial_state, std::move(name));
        *handle_out = rt.handles().insert(std::move(ev));
        return kStatusSuccess;
    }

    Ntstatus sysNtOpenEvent(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        return openNamedSyncObject(rt, f, ObjectType::event);
    }

    Ntstatus sysNtSetEvent(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint64_t handle = f.arg(0);
        auto* prev_state = reinterpret_cast<int32_t*>(f.arg(1));
        auto ev = rt.handles().lookupAs<NtEvent>(handle);
        if (!ev)
        {
            return kStatusInvalidHandle;
        }
        const bool prev = ev->set();
        if (prev_state)
        {
            *prev_state = prev ? 1 : 0;
        }
        return kStatusSuccess;
    }

    Ntstatus sysNtSetEventEx(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        // NtSetEventEx(Event, Lock): like NtAlertThreadByThreadIdEx, the lock is only a boost hint.
        auto ev = rt.handles().lookupAs<NtEvent>(f.arg(0));
        if (!ev)
        {
            return kStatusInvalidHandle;
        }
        (void)ev->set();
        return kStatusSuccess;
    }

    Ntstatus sysNtResetEvent(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint64_t handle = f.arg(0);
        auto* prev_state = reinterpret_cast<int32_t*>(f.arg(1));
        auto ev = rt.handles().lookupAs<NtEvent>(handle);
        if (!ev)
        {
            return kStatusInvalidHandle;
        }
        const bool prev = ev->reset();
        if (prev_state)
        {
            *prev_state = prev ? 1 : 0;
        }
        return kStatusSuccess;
    }

    Ntstatus sysNtClearEvent(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint64_t handle = f.arg(0);
        auto ev = rt.handles().lookupAs<NtEvent>(handle);
        if (!ev)
        {
            return kStatusInvalidHandle;
        }
        (void)ev->reset();
        return kStatusSuccess;
    }

    Ntstatus sysNtPulseEvent(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint64_t handle = f.arg(0);
        auto* prev_state = reinterpret_cast<int32_t*>(f.arg(1));
        auto ev = rt.handles().lookupAs<NtEvent>(handle);
        if (!ev)
        {
            return kStatusInvalidHandle;
        }
        const bool prev = ev->pulse();
        if (prev_state)
        {
            *prev_state = prev ? 1 : 0;
        }
        return kStatusSuccess;
    }

    Ntstatus sysNtCreateMutant(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto* handle_out = reinterpret_cast<uint64_t*>(f.arg(0));
        const auto* oa = reinterpret_cast<const ObjectAttributes*>(f.arg(2));
        const bool initial_owner = (f.arg(3) & 0xFFu) != 0;

        if (!handle_out)
        {
            return kStatusInvalidParameter;
        }

        std::string name;
        if (auto opt_name = readOptionalObjectName(oa))
        {
            name = std::move(*opt_name);
        }
        if (!name.empty())
        {
            if (auto existing = rt.handles().findByName(ObjectType::mutant, name))
            {
                *handle_out = rt.handles().insert(std::move(existing));
                return kStatusObjectNameExists;
            }
        }

        auto mut = std::make_shared<NtMutant>(initial_owner, std::move(name));
        *handle_out = rt.handles().insert(std::move(mut));
        return kStatusSuccess;
    }

    Ntstatus sysNtOpenMutant(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        return openNamedSyncObject(rt, f, ObjectType::mutant);
    }

    Ntstatus sysNtReleaseMutant(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint64_t handle = f.arg(0);
        auto* prev_count = reinterpret_cast<int32_t*>(f.arg(1));
        auto mut = rt.handles().lookupAs<NtMutant>(handle);
        if (!mut)
        {
            return kStatusInvalidHandle;
        }
        return mut->release(prev_count);
    }

    Ntstatus sysNtCreateSemaphore(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto* handle_out = reinterpret_cast<uint64_t*>(f.arg(0));
        const auto* oa = reinterpret_cast<const ObjectAttributes*>(f.arg(2));
        const int32_t initial_count = static_cast<int32_t>(f.arg(3));
        const int32_t max_count = static_cast<int32_t>(f.arg(4));

        if (!handle_out || max_count <= 0 || initial_count < 0 || initial_count > max_count)
        {
            return kStatusInvalidParameter;
        }

        std::string name;
        if (auto opt_name = readOptionalObjectName(oa))
        {
            name = std::move(*opt_name);
        }
        if (!name.empty())
        {
            if (auto existing = rt.handles().findByName(ObjectType::semaphore, name))
            {
                *handle_out = rt.handles().insert(std::move(existing));
                return kStatusObjectNameExists;
            }
        }

        auto sem = std::make_shared<NtSemaphore>(initial_count, max_count, std::move(name));
        *handle_out = rt.handles().insert(std::move(sem));
        return kStatusSuccess;
    }

    Ntstatus sysNtOpenSemaphore(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        return openNamedSyncObject(rt, f, ObjectType::semaphore);
    }

    Ntstatus sysNtReleaseSemaphore(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint64_t handle = f.arg(0);
        const int32_t release_count = static_cast<int32_t>(f.arg(1));
        auto* prev_count = reinterpret_cast<int32_t*>(f.arg(2));
        auto sem = rt.handles().lookupAs<NtSemaphore>(handle);
        if (!sem)
        {
            return kStatusInvalidHandle;
        }
        return sem->release(release_count, prev_count);
    }

    Ntstatus sysNtWaitForSingleObject(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint64_t handle = f.arg(0);
        const auto* timeout_ptr = reinterpret_cast<const int64_t*>(f.arg(2));
        auto obj = rt.handles().lookup(handle);
        if (!obj)
        {
            return kStatusInvalidHandle;
        }
        std::optional<int64_t> timeout;
        if (timeout_ptr)
        {
            timeout = *timeout_ptr;
        }
        return waitForSingleObject(obj, timeout);
    }

    Ntstatus sysNtWaitForMultipleObjects(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint32_t count = static_cast<uint32_t>(f.arg(0));
        const auto* handle_array = reinterpret_cast<const uint64_t*>(f.arg(1));
        const uint32_t raw_wait_type = static_cast<uint32_t>(f.arg(2));
        const auto* timeout_ptr = reinterpret_cast<const int64_t*>(f.arg(4));

        if (count == 0 || count > 64 || !handle_array || (raw_wait_type != 0 && raw_wait_type != 1))
        {
            return kStatusInvalidParameter;
        }

        std::vector<std::shared_ptr<NtObject>> objs;
        objs.reserve(count);
        for (uint32_t i = 0; i < count; ++i)
        {
            auto obj = rt.handles().lookup(handle_array[i]);
            if (!obj)
            {
                return kStatusInvalidHandle;
            }
            objs.push_back(std::move(obj));
        }

        std::optional<int64_t> timeout;
        if (timeout_ptr)
        {
            timeout = *timeout_ptr;
        }
        const bool wait_all = (raw_wait_type == static_cast<uint32_t>(WaitType::wait_all));
        return waitForMultipleObjects(objs, wait_all, timeout);
    }

    Ntstatus sysNtWaitForAlertByThreadId(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const auto* timeout_ptr = reinterpret_cast<const int64_t*>(f.arg(1));
        auto state = getThreadAlertState(rt, currentGuestTid(rt));

        std::unique_lock lock(state->mutex);
        if (state->alerted)
        {
            state->alerted = false;
            return kStatusAlerted;
        }

        std::optional<int64_t> timeout;
        if (timeout_ptr)
        {
            timeout = *timeout_ptr;
            if (*timeout_ptr == 0)
            {
                return kStatusTimeout;
            }
        }

        const auto deadline = WaitableObject::computeDeadline(timeout);
        if (deadline)
        {
            if (!state->cv.wait_until(lock, *deadline, [&] { return state->alerted; }))
            {
                return kStatusTimeout;
            }
        }
        else
        {
            state->cv.wait(lock, [&] { return state->alerted; });
        }

        state->alerted = false;
        return kStatusAlerted;
    }

    Ntstatus sysNtAlertThreadByThreadId(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        return alertThreadByThreadId(rt, f.arg(0));
    }

    Ntstatus sysNtAlertThreadByThreadIdEx(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        // arg1 names the lock being handed over (ntdll!RtlpUnWaitCriticalSection passes the
        // RTL_CRITICAL_SECTION). Callers have already released ownership before waking, so the lock
        // only feeds the kernel's priority-boost bookkeeping and the wake is a plain alert.
        return alertThreadByThreadId(rt, f.arg(0));
    }

    Ntstatus sysNtTestAlert(WindowsRuntime&, platform::SyscallFrame&)
    {
        return kStatusSuccess;
    }

    Ntstatus sysNtDelayExecution(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const auto* interval = reinterpret_cast<const int64_t*>(f.arg(1));
        if (!interval)
        {
            return kStatusInvalidParameter;
        }
        if (*interval == 0)
        {
            std::this_thread::yield();
            return kStatusSuccess;
        }
        // Negative = relative, positive = absolute FILETIME; Sleep(INFINITE) arrives as INT64_MIN and
        // clamps to a deadline centuries away.
        const auto deadline = WaitableObject::computeDeadline(*interval);
        if (!watchdog_hold::delay(rt, currentGuestTid(rt), *deadline))
        {
            std::this_thread::sleep_until(*deadline);
        }
        return kStatusSuccess;
    }

    Ntstatus sysNtYieldExecution(WindowsRuntime&, platform::SyscallFrame&)
    {
        std::this_thread::yield();
        return kStatusSuccess;
    }
} // namespace ame::nt::syscalls
