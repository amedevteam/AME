#include "platform/host_sync.hpp"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace ame::platform
{
    namespace
    {
        using NtstatusT = LONG;

        constexpr NtstatusT kNtSuccess = 0x00000000L;
        constexpr NtstatusT kNtAbandonedWait0 = 0x00000080L;
        constexpr NtstatusT kNtTimeout = 0x00000102L;
        constexpr NtstatusT kNtMutantNotOwned = static_cast<NtstatusT>(0xC0000046L);
        constexpr NtstatusT kNtSemaphoreLimitExceeded = static_cast<NtstatusT>(0xC0000047L);

        struct EventBasicInformation
        {
            ULONG event_type;
            LONG event_state;
        };

        struct SemaphoreBasicInformation
        {
            LONG current_count;
            LONG maximum_count;
        };

        HANDLE toWinHandle(SyncHandle h) noexcept
        {
            return reinterpret_cast<HANDLE>(h);
        }

        class Win32NtBackend final : public SyncBackend
        {
          public:
            Win32NtBackend() noexcept
            {
                HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
                if (!ntdll)
                {
                    return;
                }
                auto load = [ntdll]<typename Fn>(Fn& dst, const char* name) {
                    dst = reinterpret_cast<Fn>(GetProcAddress(ntdll, name));
                };
                load(create_event_, "NtCreateEvent");
                load(set_event_, "NtSetEvent");
                load(reset_event_, "NtResetEvent");
                load(pulse_event_, "NtPulseEvent");
                load(query_event_, "NtQueryEvent");
                load(create_mutant_, "NtCreateMutant");
                load(release_mutant_, "NtReleaseMutant");
                load(create_semaphore_, "NtCreateSemaphore");
                load(release_semaphore_, "NtReleaseSemaphore");
                load(query_semaphore_, "NtQuerySemaphore");
                load(wait_single_, "NtWaitForSingleObject");
                load(wait_multiple_, "NtWaitForMultipleObjects");
                load(close_, "NtClose");
            }

            SyncBackendKind kind() const noexcept override { return SyncBackendKind::win32_nt; }

            uint32_t currentThreadId() const noexcept override
            {
                return static_cast<uint32_t>(GetCurrentThreadId());
            }

            SyncHandle createEvent(bool manual_reset, bool initial_state) noexcept override
            {
                if (!create_event_)
                {
                    return kInvalidSyncHandle;
                }
                HANDLE h = nullptr;
                const ULONG type = manual_reset ? 0u : 1u;
                const NtstatusT st =
                    create_event_(&h, EVENT_ALL_ACCESS, nullptr, type, initial_state ? TRUE : FALSE);
                return (st == kNtSuccess && h != nullptr) ? reinterpret_cast<SyncHandle>(h) : kInvalidSyncHandle;
            }

            SyncHandle createMutex(bool initial_owner) noexcept override
            {
                if (!create_mutant_)
                {
                    return kInvalidSyncHandle;
                }
                HANDLE h = nullptr;
                const NtstatusT st =
                    create_mutant_(&h, MUTANT_ALL_ACCESS, nullptr, initial_owner ? TRUE : FALSE);
                return (st == kNtSuccess && h != nullptr) ? reinterpret_cast<SyncHandle>(h) : kInvalidSyncHandle;
            }

            SyncHandle createSemaphore(int32_t initial_count, int32_t max_count) noexcept override
            {
                if (!create_semaphore_ || max_count <= 0 || initial_count < 0 || initial_count > max_count)
                {
                    return kInvalidSyncHandle;
                }
                HANDLE h = nullptr;
                const NtstatusT st =
                    create_semaphore_(&h, SEMAPHORE_ALL_ACCESS, nullptr, initial_count, max_count);
                return (st == kNtSuccess && h != nullptr) ? reinterpret_cast<SyncHandle>(h) : kInvalidSyncHandle;
            }

            void close(SyncHandle handle) noexcept override
            {
                if (handle == kInvalidSyncHandle)
                {
                    return;
                }
                if (close_)
                {
                    close_(toWinHandle(handle));
                }
                else
                {
                    CloseHandle(toWinHandle(handle));
                }
            }

            SyncStatus eventSet(SyncHandle handle, bool* prev_signaled) noexcept override
            {
                if (handle == kInvalidSyncHandle || !set_event_)
                {
                    return SyncStatus::invalid_param;
                }
                LONG prev = 0;
                if (set_event_(toWinHandle(handle), &prev) != kNtSuccess)
                {
                    return SyncStatus::invalid_param;
                }
                if (prev_signaled)
                {
                    *prev_signaled = (prev != 0);
                }
                return SyncStatus::ok;
            }

            SyncStatus eventReset(SyncHandle handle, bool* prev_signaled) noexcept override
            {
                if (handle == kInvalidSyncHandle || !reset_event_)
                {
                    return SyncStatus::invalid_param;
                }
                LONG prev = 0;
                if (reset_event_(toWinHandle(handle), &prev) != kNtSuccess)
                {
                    return SyncStatus::invalid_param;
                }
                if (prev_signaled)
                {
                    *prev_signaled = (prev != 0);
                }
                return SyncStatus::ok;
            }

            SyncStatus eventPulse(SyncHandle handle, bool* prev_signaled) noexcept override
            {
                if (handle == kInvalidSyncHandle || !pulse_event_)
                {
                    return SyncStatus::invalid_param;
                }
                LONG prev = 0;
                if (pulse_event_(toWinHandle(handle), &prev) != kNtSuccess)
                {
                    return SyncStatus::invalid_param;
                }
                if (prev_signaled)
                {
                    *prev_signaled = (prev != 0);
                }
                return SyncStatus::ok;
            }

            SyncStatus eventRead(SyncHandle handle, bool& signaled) noexcept override
            {
                if (handle == kInvalidSyncHandle || !query_event_)
                {
                    return SyncStatus::invalid_param;
                }
                EventBasicInformation info{};
                if (query_event_(toWinHandle(handle), 0, &info, sizeof(info), nullptr) != kNtSuccess)
                {
                    return SyncStatus::invalid_param;
                }
                signaled = (info.event_state != 0);
                return SyncStatus::ok;
            }

            SyncStatus mutexRelease(SyncHandle handle, int32_t* prev_count) noexcept override
            {
                if (handle == kInvalidSyncHandle || !release_mutant_)
                {
                    return SyncStatus::invalid_param;
                }
                LONG prev = 0;
                const NtstatusT st = release_mutant_(toWinHandle(handle), &prev);
                if (st == kNtMutantNotOwned)
                {
                    return SyncStatus::not_owned;
                }
                if (st != kNtSuccess)
                {
                    return SyncStatus::invalid_param;
                }
                if (prev_count)
                {
                    *prev_count = static_cast<int32_t>(prev);
                }
                return SyncStatus::ok;
            }

            SyncStatus semaphoreRelease(SyncHandle handle, int32_t release_count,
                                          int32_t* prev_count) noexcept override
            {
                if (handle == kInvalidSyncHandle || release_count <= 0 || !release_semaphore_)
                {
                    return SyncStatus::invalid_param;
                }
                LONG prev = 0;
                const NtstatusT st = release_semaphore_(toWinHandle(handle), release_count, &prev);
                if (st == kNtSemaphoreLimitExceeded)
                {
                    return SyncStatus::limit_exceeded;
                }
                if (st != kNtSuccess)
                {
                    return SyncStatus::invalid_param;
                }
                if (prev_count)
                {
                    *prev_count = static_cast<int32_t>(prev);
                }
                return SyncStatus::ok;
            }

            SyncStatus semaphoreRead(SyncHandle handle, int32_t& count) noexcept override
            {
                if (handle == kInvalidSyncHandle || !query_semaphore_)
                {
                    return SyncStatus::invalid_param;
                }
                SemaphoreBasicInformation info{};
                if (query_semaphore_(toWinHandle(handle), 0, &info, sizeof(info), nullptr) != kNtSuccess)
                {
                    return SyncStatus::invalid_param;
                }
                count = static_cast<int32_t>(info.current_count);
                return SyncStatus::ok;
            }

            SyncStatus wait(const SyncHandle* handles, uint32_t count, bool wait_all, bool has_timeout,
                             int64_t timeout_100ns, uint32_t& out_index) noexcept override
            {
                if (!handles || count == 0 || count > 64)
                {
                    return SyncStatus::invalid_param;
                }

                LARGE_INTEGER timeout_li{};
                timeout_li.QuadPart = timeout_100ns;
                PLARGE_INTEGER timeout_ptr = has_timeout ? &timeout_li : nullptr;

                NtstatusT st = 0;
                if (count == 1 && wait_single_)
                {
                    st = wait_single_(toWinHandle(handles[0]), FALSE, timeout_ptr);
                }
                else if (wait_multiple_)
                {
                    HANDLE win_handles[64]{};
                    for (uint32_t i = 0; i < count; ++i)
                    {
                        win_handles[i] = toWinHandle(handles[i]);
                    }
                    st = wait_multiple_(count, win_handles, wait_all ? 0u : 1u, FALSE, timeout_ptr);
                }
                else
                {
                    return SyncStatus::invalid_param;
                }

                if (st >= kNtSuccess && st < kNtSuccess + static_cast<NtstatusT>(count))
                {
                    out_index = static_cast<uint32_t>(st - kNtSuccess);
                    return SyncStatus::ok;
                }
                if (st >= kNtAbandonedWait0 && st < kNtAbandonedWait0 + static_cast<NtstatusT>(count))
                {
                    out_index = static_cast<uint32_t>(st - kNtAbandonedWait0);
                    return SyncStatus::abandoned;
                }
                if (st == kNtTimeout)
                {
                    return SyncStatus::timeout;
                }
                return SyncStatus::invalid_param;
            }

            // Guest threads are host threads, so the Windows kernel abandons their mutants itself.
            void abandonThreadMutexes() noexcept override {}

          private:
            NtstatusT(NTAPI* create_event_)(PHANDLE, ACCESS_MASK, PVOID, ULONG, BOOLEAN){};
            NtstatusT(NTAPI* set_event_)(HANDLE, PLONG){};
            NtstatusT(NTAPI* reset_event_)(HANDLE, PLONG){};
            NtstatusT(NTAPI* pulse_event_)(HANDLE, PLONG){};
            NtstatusT(NTAPI* query_event_)(HANDLE, ULONG, PVOID, ULONG, PULONG){};
            NtstatusT(NTAPI* create_mutant_)(PHANDLE, ACCESS_MASK, PVOID, BOOLEAN){};
            NtstatusT(NTAPI* release_mutant_)(HANDLE, PLONG){};
            NtstatusT(NTAPI* create_semaphore_)(PHANDLE, ACCESS_MASK, PVOID, LONG, LONG){};
            NtstatusT(NTAPI* release_semaphore_)(HANDLE, LONG, PLONG){};
            NtstatusT(NTAPI* query_semaphore_)(HANDLE, ULONG, PVOID, ULONG, PULONG){};
            NtstatusT(NTAPI* wait_single_)(HANDLE, BOOLEAN, PLARGE_INTEGER){};
            NtstatusT(NTAPI* wait_multiple_)(ULONG, const HANDLE*, ULONG, BOOLEAN, PLARGE_INTEGER){};
            NtstatusT(NTAPI* close_)(HANDLE){};
        };
    } // namespace

    SyncBackend& hostSync() noexcept
    {
        static SyncBackend* const s_backend = []() -> SyncBackend* {
            if (portableSyncBackendForced())
            {
                return &portableSyncBackend();
            }
            static Win32NtBackend instance{};
            return &instance;
        }();
        return *s_backend;
    }
} // namespace ame::platform
