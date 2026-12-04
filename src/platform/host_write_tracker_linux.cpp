#include "platform/host_write_tracker.hpp"

#include "common/config.hpp"
#include "common/log.hpp"

#include <fcntl.h>
#include <linux/fs.h>
#include <linux/userfaultfd.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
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
                    const uint64_t r_start = regions[i].start;
                    const uint64_t r_size = regions[i].end - regions[i].start;
                    if (!runs.empty() && runs.back().addr + runs.back().size == r_start)
                    {
                        runs.back().size += r_size;
                    }
                    else
                    {
                        runs.push_back({r_start, r_size});
                    }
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
            uffdio_writeprotect wp{};
            wp.range = {addr, size};
            wp.mode = UFFDIO_WRITEPROTECT_MODE_WP;
            // Fast path: the VMA already carries VM_UFFD_WP (e.g. pre-registered via registerRegion). Taking
            // UFFDIO_WRITEPROTECT directly avoids UFFDIO_REGISTER's exclusive mmap_write_lock and VMA splits.
            if (::ioctl(fd, UFFDIO_WRITEPROTECT, &wp) == 0)
            {
                return true;
            }
            uffdio_register reg{};
            reg.range = wp.range;
            reg.mode = UFFDIO_REGISTER_MODE_WP;
            if (::ioctl(fd, UFFDIO_REGISTER, &reg) < 0)
            {
                return false;
            }
            return ::ioctl(fd, UFFDIO_WRITEPROTECT, &wp) == 0;
        }
    } // namespace

    bool registerRegion(uint64_t addr, uint64_t size) noexcept
    {
        const LinuxState& st = state();
        if (st.mode != WriteTracking::uffd_wp || st.uffd < 0 || size == 0 || addr > UINT64_MAX - size)
        {
            return false;
        }
        const uint64_t raw_end = addr + size;
        if (raw_end > UINT64_MAX - (kPage - 1))
        {
            return false;
        }
        const uint64_t begin = addr & ~(kPage - 1);
        const uint64_t end = (raw_end + kPage - 1) & ~(kPage - 1);
        if (end <= begin)
        {
            return false;
        }
        uffdio_register reg{};
        reg.range = {begin, end - begin};
        reg.mode = UFFDIO_REGISTER_MODE_WP;
        for (;;)
        {
            if (::ioctl(st.uffd, UFFDIO_REGISTER, &reg) == 0)
            {
                return true;
            }
            if (errno != EINTR)
            {
                return false;
            }
        }
    }

    void unprotect(uint64_t addr, uint64_t size) noexcept
    {
        const LinuxState& st = state();
        if (st.mode != WriteTracking::uffd_wp || st.uffd < 0 || size == 0 || addr > UINT64_MAX - size)
        {
            return;
        }
        const uint64_t raw_end = addr + size;
        if (raw_end > UINT64_MAX - (kPage - 1))
        {
            return;
        }
        const uint64_t begin = addr & ~(kPage - 1);
        const uint64_t end = (raw_end + kPage - 1) & ~(kPage - 1);
        if (end <= begin)
        {
            return;
        }
        uffdio_writeprotect wp{};
        wp.range = {begin, end - begin};
        wp.mode = 0;
        for (;;)
        {
            if (::ioctl(st.uffd, UFFDIO_WRITEPROTECT, &wp) == 0 || errno != EINTR)
            {
                return;
            }
        }
    }

    bool checkWpAsync(uint64_t addr, uint64_t size) noexcept
    {
        const LinuxState& st = state();
        if (st.mode != WriteTracking::uffd_wp || st.pagemap < 0 || size == 0 || addr > UINT64_MAX - size)
        {
            return false;
        }
        std::array<page_region, 64> regions{};
        uint64_t at = addr;
        const uint64_t end = addr + size;
        while (at < end)
        {
            pm_scan_arg a{};
            a.size = sizeof(a);
            a.flags = PM_SCAN_CHECK_WPASYNC;
            a.start = at;
            a.end = end;
            a.vec = reinterpret_cast<uint64_t>(regions.data());
            a.vec_len = regions.size();
            a.category_mask = PAGE_IS_WRITTEN;
            a.return_mask = PAGE_IS_WRITTEN;
            const long n = ::ioctl(st.pagemap, PAGEMAP_SCAN, &a);
            if (n < 0)
            {
                if (errno == EINTR)
                {
                    continue;
                }
                return false;
            }
            if (a.walk_end <= at)
            {
                break;
            }
            at = a.walk_end;
        }
        return true;
    }

    WriteTracking init() noexcept
    {
        LinuxState& st = state();
        using Want = WriteTrackerMode;
        const Want want = ame::config().platform.write_tracker;
        if (want == Want::off)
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
        if (want != Want::soft_dirty && st.pagemap_scan && (st.uffd = openUffd()) >= 0)
        {
            st.mode = WriteTracking::uffd_wp;
        }
        else if (want != Want::uffd && (st.clear_refs = openClearRefs()) >= 0)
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
                 bool rearm_on_fail, bool* rearmed) noexcept
    {
        if (rearmed)
        {
            *rearmed = true;
        }
        if (mode == WriteTracking::soft_dirty)
        {
            return state().pagemap_scan ? scan(addr, size, PAGE_IS_SOFT_DIRTY, 0, runs)
                                        : readSoftDirty(addr, size, runs);
        }
        // Scan read-only with PM_SCAN_CHECK_WPASYNC first, then re-arm only the returned dirty runs with
        // UFFDIO_WRITEPROTECT. Combining PM_SCAN_CHECK_WPASYNC | PM_SCAN_WP_MATCHING in a single ioctl would
        // write-protect earlier dirty pages and then discard the output vector on -EPERM if a later VMA in the
        // span lost VM_UFFD_WP, silently eating dirty bits before the failing VMA.
        const size_t runs_before = runs.size();
        if (!scan(addr, size, PAGE_IS_WRITTEN, PM_SCAN_CHECK_WPASYNC, runs))
        {
            runs.resize(runs_before);
            if (rearm_on_fail)
            {
                const bool ok = uffdArm(addr, size);
                if (rearmed)
                {
                    *rearmed = ok;
                }
            }
            else if (rearmed)
            {
                *rearmed = false;
            }
            return false;
        }
        if (reset)
        {
            const int fd = state().uffd;
            for (size_t i = runs_before; i < runs.size(); ++i)
            {
                uffdio_writeprotect wp{};
                wp.range = {runs[i].addr, runs[i].size};
                wp.mode = UFFDIO_WRITEPROTECT_MODE_WP;
                int rc = 0;
                do
                {
                    rc = ::ioctl(fd, UFFDIO_WRITEPROTECT, &wp);
                } while (rc < 0 && errno == EINTR);
                if (rc < 0)
                {
                    if (rearm_on_fail)
                    {
                        const bool ok = uffdArm(addr, size);
                        if (rearmed)
                        {
                            *rearmed = ok;
                        }
                    }
                    else if (rearmed)
                    {
                        *rearmed = false;
                    }
                    return false;
                }
            }
        }
        return true;
    }

    bool collectAndProtect(uint64_t addr, uint64_t size, std::vector<WriteRange>& runs) noexcept
    {
        const size_t runs_before = runs.size();
        if (!scan(addr, size, PAGE_IS_WRITTEN, PM_SCAN_CHECK_WPASYNC | PM_SCAN_WP_MATCHING, runs))
        {
            runs.resize(runs_before);
            return false;
        }
        return true;
    }

    bool faultCount(uint64_t& out) noexcept
    {
        rusage usage{};
        if (::getrusage(RUSAGE_SELF, &usage) != 0)
        {
            return false;
        }
        out = static_cast<uint64_t>(usage.ru_minflt) + static_cast<uint64_t>(usage.ru_majflt);
        return true;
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
