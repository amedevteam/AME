#include "platform/host_write_tracker.hpp"

#include "common/log.hpp"

#include <fcntl.h>
#include <linux/fs.h>
#include <linux/userfaultfd.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace ame::platform::write_tracker_os
{
    namespace
    {
        constexpr uint64_t kPage = 4096;
        constexpr uint64_t kSoftDirtyBit = 1ull << 55; // pagemap entry (Documentation/admin-guide/mm/pagemap.rst)

        struct LinuxState
        {
            WriteTracking mode{WriteTracking::none};
            int uffd{-1};
            int pagemap{-1};
            int clear_refs{-1};
            bool pagemap_scan{false};
        };

        LinuxState& state()
        {
            static LinuxState st{};
            return st;
        }

        bool pagemapScanWorks(int pagemap)
        {
            static const uint64_t probe = 0;
            pm_scan_arg a{};
            a.size = sizeof(a);
            a.start = reinterpret_cast<uint64_t>(&probe) & ~(kPage - 1);
            a.end = a.start + kPage;
            a.category_mask = PAGE_IS_PRESENT;
            a.return_mask = PAGE_IS_PRESENT;
            return ::ioctl(pagemap, PAGEMAP_SCAN, &a) >= 0;
        }

        // Async mode resolves write faults in the kernel (no fault handler thread) and records them in the page
        // table entry, which PAGEMAP_SCAN reads and re-protects. User-mode-only faults need no privilege.
        int openUffd()
        {
            const int fd = static_cast<int>(::syscall(SYS_userfaultfd, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY));
            if (fd < 0)
            {
                return -1;
            }
            constexpr uint64_t wanted =
                UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_HUGETLBFS_SHMEM | UFFD_FEATURE_WP_UNPOPULATED;
            uffdio_api api{};
            api.api = UFFD_API;
            api.features = wanted;
            if (::ioctl(fd, UFFDIO_API, &api) < 0 || (api.features & wanted) != wanted)
            {
                ::close(fd);
                return -1;
            }
            return fd;
        }

        int openClearRefs()
        {
            const int fd = ::open("/proc/self/clear_refs", O_WRONLY | O_CLOEXEC);
            // Writing 4 fails without CONFIG_MEM_SOFT_DIRTY.
            if (fd >= 0 && ::write(fd, "4", 1) != 1)
            {
                ::close(fd);
                return -1;
            }
            return fd;
        }

        bool scan(uint64_t addr, uint64_t size, uint64_t category, uint64_t flags, std::vector<WriteRange>& runs)
        {
            const LinuxState& st = state();
            std::array<page_region, 64> regions{};
            uint64_t at = addr;
            const uint64_t end = addr + size;
            while (at < end)
            {
                pm_scan_arg a{};
                a.size = sizeof(a);
                a.flags = flags;
                a.start = at;
                a.end = end;
                a.vec = reinterpret_cast<uint64_t>(regions.data());
                a.vec_len = regions.size();
                a.category_mask = category;
                a.return_mask = category;
                const long n = ::ioctl(st.pagemap, PAGEMAP_SCAN, &a);
                if (n < 0)
                {
                    if (errno == EINTR)
                    {
                        continue;
                    }
                    return false;
                }
                for (long i = 0; i < n; ++i)
                {
                    runs.push_back({regions[i].start, regions[i].end - regions[i].start});
                }
                if (a.walk_end <= at)
                {
                    break;
                }
                at = a.walk_end;
            }
            return true;
        }

        // Kernels without PAGEMAP_SCAN: 8 bytes of /proc/self/pagemap per page.
        bool readSoftDirty(uint64_t addr, uint64_t size, std::vector<WriteRange>& runs)
        {
            std::array<uint64_t, 512> entries{};
            for (uint64_t page = addr; page < addr + size;)
            {
                const uint64_t count = std::min<uint64_t>(entries.size(), (addr + size - page) / kPage);
                const ssize_t got = ::pread(state().pagemap, entries.data(), count * 8, static_cast<off_t>(page / kPage * 8));
                if (got != static_cast<ssize_t>(count * 8))
                {
                    return false;
                }
                for (uint64_t i = 0; i < count; ++i, page += kPage)
                {
                    if (!(entries[i] & kSoftDirtyBit))
                    {
                        continue;
                    }
                    if (!runs.empty() && runs.back().addr + runs.back().size == page)
                    {
                        runs.back().size += kPage;
                    }
                    else
                    {
                        runs.push_back({page, kPage});
                    }
                }
            }
            return true;
        }

        bool uffdArm(uint64_t addr, uint64_t size)
        {
            const int fd = state().uffd;
            uffdio_register reg{};
            reg.range = {addr, size};
            reg.mode = UFFDIO_REGISTER_MODE_WP;
            if (::ioctl(fd, UFFDIO_REGISTER, &reg) < 0)
            {
                return false;
            }
            uffdio_writeprotect wp{};
            wp.range = reg.range;
            wp.mode = UFFDIO_WRITEPROTECT_MODE_WP;
            return ::ioctl(fd, UFFDIO_WRITEPROTECT, &wp) == 0;
        }
    } // namespace

    WriteTracking init() noexcept
    {
        LinuxState& st = state();
        const char* env = std::getenv("AME_WRITE_TRACKER");
        const std::string_view want = env ? env : "";
        if (want == "off")
        {
            AME_LOG_INFO("platform", "write tracking off (AME_WRITE_TRACKER)");
            return st.mode;
        }
        st.pagemap = ::open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
        if (st.pagemap < 0)
        {
            AME_LOG_INFO("platform", "write tracking unavailable: /proc/self/pagemap (errno %d)", errno);
            return st.mode;
        }
        st.pagemap_scan = pagemapScanWorks(st.pagemap);
        if (want != "soft-dirty" && st.pagemap_scan && (st.uffd = openUffd()) >= 0)
        {
            st.mode = WriteTracking::uffd_wp;
        }
        else if (want != "uffd" && (st.clear_refs = openClearRefs()) >= 0)
        {
            st.mode = WriteTracking::soft_dirty;
        }
        AME_LOG_INFO("platform", "write tracking: %s%s", writeTrackingName(st.mode),
                     st.mode == WriteTracking::soft_dirty && !st.pagemap_scan ? " (pagemap reads)" : "");
        return st.mode;
    }

    WriteTracking arm(uint64_t addr, uint64_t size) noexcept
    {
        const WriteTracking mode = state().mode;
        if (mode == WriteTracking::uffd_wp && !uffdArm(addr, size))
        {
            return WriteTracking::none;
        }
        return mode;
    }

    // Registrations stay: another watch may share the range, and pages nobody re-arms fault once and stay writable.
    void disarm(uint64_t, uint64_t, WriteTracking) noexcept {}

    bool collect(uint64_t addr, uint64_t size, WriteTracking mode, bool reset, std::vector<WriteRange>& runs,
                 bool rearm_on_fail) noexcept
    {
        if (mode == WriteTracking::soft_dirty)
        {
            return state().pagemap_scan ? scan(addr, size, PAGE_IS_SOFT_DIRTY, 0, runs)
                                        : readSoftDirty(addr, size, runs);
        }
        // PM_SCAN_CHECK_WPASYNC fails on a range that is no longer registered (a new mapping replaced it).
        const uint64_t flags = PM_SCAN_CHECK_WPASYNC | (reset ? PM_SCAN_WP_MATCHING : 0);
        if (scan(addr, size, PAGE_IS_WRITTEN, flags, runs))
        {
            return true;
        }
        if (rearm_on_fail)
        {
            (void)uffdArm(addr, size);
        }
        return false;
    }

    void clearEpoch() noexcept
    {
        if (const int fd = state().clear_refs; fd >= 0)
        {
            (void)::write(fd, "4", 1);
        }
    }

    uint64_t pageSize() noexcept
    {
        return kPage;
    }
} // namespace ame::platform::write_tracker_os
