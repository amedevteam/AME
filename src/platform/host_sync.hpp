#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

namespace ame::platform
{
    using SyncHandle = intptr_t;
    constexpr SyncHandle kInvalidSyncHandle = 0;

    enum class SyncBackendKind : uint32_t
    {
        portable = 0,
        linux_ntsync,
        win32_nt,
    };

    constexpr const char* syncBackendName(SyncBackendKind kind) noexcept
    {
        switch (kind)
        {
        case SyncBackendKind::linux_ntsync:
            return "linux-ntsync";
        case SyncBackendKind::win32_nt:
            return "win32-nt";
        case SyncBackendKind::portable:
            return "portable";
        }
        return "unknown";
    }

    enum class SyncStatus : uint32_t
    {
        ok = 0,
        timeout,
        abandoned,
        invalid_param,
        not_owned,
        limit_exceeded,
    };

    class SyncBackend
    {
      public:
        virtual ~SyncBackend() = default;

        virtual SyncBackendKind kind() const noexcept = 0;
        virtual uint32_t currentThreadId() const noexcept = 0;

        virtual SyncHandle createEvent(bool manual_reset, bool initial_state) noexcept = 0;
        virtual SyncHandle createMutex(bool initial_owner) noexcept = 0;
        virtual SyncHandle createSemaphore(int32_t initial_count, int32_t max_count) noexcept = 0;
        virtual void close(SyncHandle handle) noexcept = 0;

        virtual SyncStatus eventSet(SyncHandle handle, bool* prev_signaled) noexcept = 0;
        virtual SyncStatus eventReset(SyncHandle handle, bool* prev_signaled) noexcept = 0;
        virtual SyncStatus eventPulse(SyncHandle handle, bool* prev_signaled) noexcept = 0;
        virtual SyncStatus eventRead(SyncHandle handle, bool& signaled) noexcept = 0;

        // On success, prev_count receives the NT previous count (1 - recursion_count_before_release).
        virtual SyncStatus mutexRelease(SyncHandle handle, int32_t* prev_count) noexcept = 0;

        virtual SyncStatus semaphoreRelease(SyncHandle handle, int32_t release_count,
                                              int32_t* prev_count) noexcept = 0;
        virtual SyncStatus semaphoreRead(SyncHandle handle, int32_t& count) noexcept = 0;

        // Waits on 1..64 sync handles with NT timeout semantics:
        //   has_timeout == false -> infinite wait
        //   timeout_100ns == 0   -> immediate poll
        //   timeout_100ns < 0    -> relative timeout in 100ns ticks
        //   timeout_100ns > 0    -> absolute Windows FILETIME (100ns ticks since 1601-01-01)
        virtual SyncStatus wait(const SyncHandle* handles, uint32_t count, bool wait_all, bool has_timeout,
                                 int64_t timeout_100ns, uint32_t& out_index) noexcept = 0;

        // Abandons every mutex still owned by the calling thread. Must be called on the exiting thread
        // before its thread object is signaled; the next acquirer of each mutex sees SyncStatus::abandoned.
        virtual void abandonThreadMutexes() noexcept = 0;
    };

    // Active host sync backend singleton:
    //   - Windows: direct ntdll.dll NT sync calls
    //   - Linux:   /dev/ntsync kernel ioctls when available, otherwise portable fallback
    // Setting AME_SYNC_BACKEND=portable forces the portable backend on every host.
    SyncBackend& hostSync() noexcept;

    // Portable C++20 fallback backend (mutex + condition_variable).
    SyncBackend& portableSyncBackend() noexcept;

    // True when the AME_SYNC_BACKEND environment variable requests the portable backend.
    bool portableSyncBackendForced() noexcept;

    // Converts an NT timeout (nullopt=infinite, 0=poll, <0=relative 100ns, >0=absolute FILETIME)
    // into a steady_clock deadline.
    std::optional<std::chrono::steady_clock::time_point> ntTimeoutToDeadline(
        std::optional<int64_t> timeout_100ns) noexcept;
} // namespace ame::platform
