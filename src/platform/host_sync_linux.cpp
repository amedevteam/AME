#include "platform/host_sync.hpp"
#include "common/log.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <ctime>
#include <fcntl.h>
#include <mutex>
#include <vector>
#include <sys/ioctl.h>
#include <unistd.h>

#if __has_include(<linux/ntsync.h>)
#include <linux/ntsync.h>

namespace ame::platform
{
    namespace
    {
        constexpr int64_t kWindowsEpochOffset100ns = 116444736000000000LL;

        SyncHandle encodeFd(int fd) noexcept
        {
            return (fd >= 0) ? (static_cast<SyncHandle>(fd) + 1) : kInvalidSyncHandle;
        }

        int decodeFd(SyncHandle h) noexcept
        {
            return (h > 0) ? static_cast<int>(h - 1) : -1;
        }

        uint64_t timespecToNs(const timespec& ts) noexcept
        {
            return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ULL + static_cast<uint64_t>(ts.tv_nsec);
        }

        void computeNtsyncTimeout(bool has_timeout, int64_t timeout_100ns, uint64_t& out_timeout_ns,
                                    uint32_t& out_flags) noexcept
        {
            out_flags = 0;
            if (!has_timeout)
            {
                out_timeout_ns = ~0ULL;
                return;
            }
            if (timeout_100ns == 0)
            {
                out_timeout_ns = 0;
                return;
            }
            if (timeout_100ns < 0)
            {
                timespec now{};
                ::clock_gettime(CLOCK_MONOTONIC, &now);
                const uint64_t now_ns = timespecToNs(now);
                const uint64_t ticks = static_cast<uint64_t>(-(timeout_100ns + 1)) + 1ULL;
                const uint64_t max_delta = (~0ULL - 1ULL) - now_ns;
                const uint64_t delta_ns = (ticks > max_delta / 100ULL) ? max_delta : (ticks * 100ULL);
                out_timeout_ns = now_ns + delta_ns;
                return;
            }
            out_flags = NTSYNC_WAIT_REALTIME;
            if (timeout_100ns <= kWindowsEpochOffset100ns)
            {
                out_timeout_ns = 0;
                return;
            }
            const uint64_t unix_100ns = static_cast<uint64_t>(timeout_100ns - kWindowsEpochOffset100ns);
            constexpr uint64_t kMaxUnix100ns = (~0ULL - 1ULL) / 100ULL;
            out_timeout_ns = std::min(unix_100ns, kMaxUnix100ns) * 100ULL;
        }

        class NtsyncBackend final : public SyncBackend
        {
          public:
            explicit NtsyncBackend(int dev_fd) noexcept
                : dev_fd_(dev_fd)
            {
            }

            ~NtsyncBackend() override
            {
                if (dev_fd_ >= 0)
                {
                    ::close(dev_fd_);
                }
            }

            SyncBackendKind kind() const noexcept override { return SyncBackendKind::linux_ntsync; }

            uint32_t currentThreadId() const noexcept override
            {
                static std::atomic<uint32_t> next_tid{1};
                thread_local const uint32_t tid = next_tid.fetch_add(1, std::memory_order_relaxed);
                return tid;
            }

            SyncHandle createEvent(bool manual_reset, bool initial_state) noexcept override
            {
                ntsync_event_args args{};
                args.manual = manual_reset ? 1u : 0u;
                args.signaled = initial_state ? 1u : 0u;
                return encodeFd(::ioctl(dev_fd_, NTSYNC_IOC_CREATE_EVENT, &args));
            }

            SyncHandle createMutex(bool initial_owner) noexcept override
            {
                ntsync_mutex_args args{};
                args.owner = initial_owner ? currentThreadId() : 0u;
                args.count = initial_owner ? 1u : 0u;
                const int fd = ::ioctl(dev_fd_, NTSYNC_IOC_CREATE_MUTEX, &args);
                if (fd >= 0)
                {
                    std::lock_guard lock(mutex_fds_lock_);
                    mutex_fds_.push_back(fd);
                }
                return encodeFd(fd);
            }

            SyncHandle createSemaphore(int32_t initial_count, int32_t max_count) noexcept override
            {
                if (max_count <= 0 || initial_count < 0 || initial_count > max_count)
                {
                    return kInvalidSyncHandle;
                }
                ntsync_sem_args args{};
                args.count = static_cast<__u32>(initial_count);
                args.max = static_cast<__u32>(max_count);
                return encodeFd(::ioctl(dev_fd_, NTSYNC_IOC_CREATE_SEM, &args));
            }

            void close(SyncHandle handle) noexcept override
            {
                const int fd = decodeFd(handle);
                if (fd < 0)
                {
                    return;
                }
                // Closed under the registry lock so abandonThreadMutexes never sees a reused fd number.
                std::lock_guard lock(mutex_fds_lock_);
                mutex_fds_.erase(std::remove(mutex_fds_.begin(), mutex_fds_.end(), fd), mutex_fds_.end());
                ::close(fd);
            }

            SyncStatus eventSet(SyncHandle handle, bool* prev_signaled) noexcept override
            {
                const int fd = decodeFd(handle);
                if (fd < 0)
                {
                    return SyncStatus::invalid_param;
                }
                __u32 prev = 0;
                if (::ioctl(fd, NTSYNC_IOC_EVENT_SET, &prev) != 0)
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
                const int fd = decodeFd(handle);
                if (fd < 0)
                {
                    return SyncStatus::invalid_param;
                }
                __u32 prev = 0;
                if (::ioctl(fd, NTSYNC_IOC_EVENT_RESET, &prev) != 0)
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
                const int fd = decodeFd(handle);
                if (fd < 0)
                {
                    return SyncStatus::invalid_param;
                }
                __u32 prev = 0;
                if (::ioctl(fd, NTSYNC_IOC_EVENT_PULSE, &prev) != 0)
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
                const int fd = decodeFd(handle);
                if (fd < 0)
                {
                    return SyncStatus::invalid_param;
                }
                ntsync_event_args args{};
                if (::ioctl(fd, NTSYNC_IOC_EVENT_READ, &args) != 0)
                {
                    return SyncStatus::invalid_param;
                }
                signaled = (args.signaled != 0);
                return SyncStatus::ok;
            }

            SyncStatus mutexRelease(SyncHandle handle, int32_t* prev_count) noexcept override
            {
                const int fd = decodeFd(handle);
                if (fd < 0)
                {
                    return SyncStatus::invalid_param;
                }
                ntsync_mutex_args args{};
                args.owner = currentThreadId();
                args.count = 0;
                if (::ioctl(fd, NTSYNC_IOC_MUTEX_UNLOCK, &args) != 0)
                {
                    return (errno == EPERM) ? SyncStatus::not_owned : SyncStatus::invalid_param;
                }
                if (prev_count)
                {
                    *prev_count = 1 - static_cast<int32_t>(args.count);
                }
                return SyncStatus::ok;
            }

            SyncStatus semaphoreRelease(SyncHandle handle, int32_t release_count,
                                          int32_t* prev_count) noexcept override
            {
                const int fd = decodeFd(handle);
                if (fd < 0 || release_count <= 0)
                {
                    return SyncStatus::invalid_param;
                }
                __u32 count = static_cast<__u32>(release_count);
                if (::ioctl(fd, NTSYNC_IOC_SEM_RELEASE, &count) != 0)
                {
                    return (errno == EOVERFLOW) ? SyncStatus::limit_exceeded : SyncStatus::invalid_param;
                }
                if (prev_count)
                {
                    *prev_count = static_cast<int32_t>(count);
                }
                return SyncStatus::ok;
            }

            SyncStatus semaphoreRead(SyncHandle handle, int32_t& count) noexcept override
            {
                const int fd = decodeFd(handle);
                if (fd < 0)
                {
                    return SyncStatus::invalid_param;
                }
                ntsync_sem_args args{};
                if (::ioctl(fd, NTSYNC_IOC_SEM_READ, &args) != 0)
                {
                    return SyncStatus::invalid_param;
                }
                count = static_cast<int32_t>(args.count);
                return SyncStatus::ok;
            }

            SyncStatus wait(const SyncHandle* handles, uint32_t count, bool wait_all, bool has_timeout,
                             int64_t timeout_100ns, uint32_t& out_index) noexcept override
            {
                if (!handles || count == 0 || count > NTSYNC_MAX_WAIT_COUNT)
                {
                    return SyncStatus::invalid_param;
                }

                __u32 fds[NTSYNC_MAX_WAIT_COUNT]{};
                for (uint32_t i = 0; i < count; ++i)
                {
                    const int fd = decodeFd(handles[i]);
                    if (fd < 0)
                    {
                        return SyncStatus::invalid_param;
                    }
                    fds[i] = static_cast<__u32>(fd);
                }

                uint64_t abs_timeout = 0;
                uint32_t flags = 0;
                computeNtsyncTimeout(has_timeout, timeout_100ns, abs_timeout, flags);

                ntsync_wait_args args{};
                args.timeout = abs_timeout;
                args.objs = reinterpret_cast<uintptr_t>(fds);
                args.count = count;
                args.flags = flags;
                args.owner = currentThreadId();
                args.alert = 0;

                const unsigned long req = wait_all ? NTSYNC_IOC_WAIT_ALL : NTSYNC_IOC_WAIT_ANY;
                while (true)
                {
                    if (::ioctl(dev_fd_, req, &args) == 0)
                    {
                        out_index = args.index;
                        return SyncStatus::ok;
                    }
                    const int err = errno;
                    if (err == EINTR)
                    {
                        continue;
                    }
                    if (err == ETIMEDOUT)
                    {
                        return SyncStatus::timeout;
                    }
                    if (err == EOWNERDEAD)
                    {
                        out_index = args.index;
                        return SyncStatus::abandoned;
                    }
                    return SyncStatus::invalid_param;
                }
            }

            void abandonThreadMutexes() noexcept override
            {
                // ntsync has no thread objects; the owner id is ours, so every mutex this thread still
                // holds has to be killed explicitly. Mutexes held by other owners fail with EPERM.
                __u32 owner = currentThreadId();
                std::lock_guard lock(mutex_fds_lock_);
                for (const int fd : mutex_fds_)
                {
                    (void)::ioctl(fd, NTSYNC_IOC_MUTEX_KILL, &owner);
                }
            }

          private:
            int dev_fd_{-1};
            std::mutex mutex_fds_lock_{};
            std::vector<int> mutex_fds_{};
        };
    } // namespace

    SyncBackend& hostSync() noexcept
    {
        static SyncBackend* const s_backend = []() -> SyncBackend* {
            if (portableSyncBackendForced())
            {
                AME_LOG_INFO("platform", "AME_SYNC_BACKEND=portable; using portable sync backend");
                return &portableSyncBackend();
            }
            const int fd = ::open("/dev/ntsync", O_CLOEXEC | O_RDONLY);
            if (fd >= 0)
            {
                AME_LOG_INFO("platform", "Using Linux /dev/ntsync kernel NT sync backend (fd=%d)", fd);
                static NtsyncBackend ntsync_inst(fd);
                return &ntsync_inst;
            }
            AME_LOG_INFO("platform", "/dev/ntsync unavailable (errno=%d); using portable sync backend", errno);
            return &portableSyncBackend();
        }();
        return *s_backend;
    }
} // namespace ame::platform

#else

namespace ame::platform
{
    sync_backend& host_sync() noexcept
    {
        return portable_sync_backend();
    }
} // namespace ame::platform

#endif
