#include "platform/host_vm.hpp"

#include "platform/host_write_tracker.hpp"

#include <errno.h>
#include <fcntl.h>
#include <linux/fs.h>
#include <malloc.h>
#include <linux/udmabuf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace ame::platform
{
    namespace
    {
        int toPosixProt(VmProt prot) noexcept
        {
            int p = PROT_NONE;
            if (hasProt(prot, VmProt::read))
            {
                p |= PROT_READ;
            }
            if (hasProt(prot, VmProt::write))
            {
                p |= PROT_WRITE;
            }
            if (hasProt(prot, VmProt::exec))
            {
                p |= PROT_EXEC;
            }
            return p;
        }
    } // namespace

    void* vmReserve(void* hint, size_t size, bool exact) noexcept
    {
        int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE;
#ifdef MAP_FIXED_NOREPLACE
        if (exact && hint != nullptr)
        {
            flags |= MAP_FIXED_NOREPLACE;
        }
#endif
        void* ptr = ::mmap(hint, size, PROT_NONE, flags, -1, 0);
        if (ptr == MAP_FAILED)
        {
            return nullptr;
        }
        if (exact && hint != nullptr && ptr != hint)
        {
            ::munmap(ptr, size);
            return nullptr;
        }
        return ptr;
    }

    bool vmCommit(void* addr, size_t size, VmProt prot) noexcept
    {
        return ::mprotect(addr, size, toPosixProt(prot)) == 0;
    }

    bool vmDecommit(void* addr, size_t size) noexcept
    {
        ::madvise(addr, size, MADV_DONTNEED);
        WriteTracker::noteMappingChange();
        return ::mprotect(addr, size, PROT_NONE) == 0;
    }

    bool vmRelease(void* addr, size_t size) noexcept
    {
        const bool ok = ::munmap(addr, size) == 0;
        WriteTracker::noteMappingChange();
        return ok;
    }

    bool vmProtect(void* addr, size_t size, VmProt prot) noexcept
    {
        return ::mprotect(addr, size, toPosixProt(prot)) == 0;
    }

    void* vmReserveAligned(size_t size, size_t alignment) noexcept
    {
        if (alignment <= static_cast<size_t>(::sysconf(_SC_PAGESIZE)))
        {
            return vmReserve(nullptr, size, false);
        }
        // Over-reserve, then trim the unaligned head and tail.
        const size_t padded = size + alignment;
        void* raw = vmReserve(nullptr, padded, false);
        if (!raw)
        {
            return nullptr;
        }
        const uintptr_t raw_base = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t aligned = (raw_base + alignment - 1) & ~(static_cast<uintptr_t>(alignment) - 1);
        if (aligned > raw_base)
        {
            ::munmap(raw, aligned - raw_base);
        }
        const uintptr_t tail = aligned + size;
        const uintptr_t raw_end = raw_base + padded;
        if (raw_end > tail)
        {
            ::munmap(reinterpret_cast<void*>(tail), raw_end - tail);
        }
        return reinterpret_cast<void*>(aligned);
    }

    void* vmReserveAlignedIn(size_t size, size_t alignment, uint64_t lowest, uint64_t highest) noexcept
    {
        // mmap places unhinted mappings top-down from below the stack, so the window has to be probed with exact
        // reservations. Next-fit from where the last one in this window ended keeps the probes short; a probe that
        // hits a mapping moves on by at least 2 MiB, and the search wraps around once.
        constexpr uint64_t kMinStep = 2ull << 20;
        static std::mutex mutex;
        static std::map<uint64_t, uint64_t> cursors; // window start -> next candidate
        const uint64_t align = std::max<uint64_t>(alignment, static_cast<uint64_t>(::sysconf(_SC_PAGESIZE)));
        const uint64_t step = std::max(align, kMinStep);
        std::lock_guard lock(mutex);
        uint64_t& cursor = cursors.try_emplace(lowest, lowest).first->second;
        for (int pass = 0; pass < 2; ++pass)
        {
            for (uint64_t c = (std::max(cursor, lowest) + align - 1) & ~(align - 1); c < highest && size <= highest - c;
                 c = (c + step) & ~(align - 1))
            {
                if (void* ptr = vmReserve(reinterpret_cast<void*>(c), size, true))
                {
                    cursor = c + size;
                    return ptr;
                }
            }
            cursor = lowest;
        }
        return nullptr;
    }

    VmSectionHandle vmSectionCreate(uint64_t size) noexcept
    {
        // Sealable so vmSectionsExportDmabuf can add the F_SEAL_SHRINK udmabuf requires.
        const int fd = ::memfd_create("ame-section", MFD_CLOEXEC | MFD_ALLOW_SEALING);
        if (fd < 0)
        {
            return kInvalidVmSection;
        }
        // Only the size is set: memfd pages are allocated on first touch, so large sections cost nothing up front.
        if (::ftruncate(fd, static_cast<off_t>(size)) != 0)
        {
            ::close(fd);
            return kInvalidVmSection;
        }
        return fd;
    }

    VmSectionHandle vmSectionOpenFile(const std::filesystem::path& path, bool writable) noexcept
    {
        const int fd = ::open(path.c_str(), (writable ? O_RDWR : O_RDONLY) | O_CLOEXEC);
        return fd >= 0 ? fd : kInvalidVmSection;
    }

    bool vmSectionResize(VmSectionHandle section, uint64_t new_size) noexcept
    {
        return section >= 0 && ::ftruncate(static_cast<int>(section), static_cast<off_t>(new_size)) == 0;
    }

    void vmSectionDiscard(VmSectionHandle section, uint64_t offset, uint64_t size) noexcept
    {
        if (section < 0 || size == 0)
        {
            return;
        }
        (void)::fallocate(static_cast<int>(section), FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE,
                          static_cast<off_t>(offset), static_cast<off_t>(size));
        WriteTracker::noteMappingChange();
    }

    void vmSectionClose(VmSectionHandle section) noexcept
    {
        if (section >= 0)
        {
            ::close(static_cast<int>(section));
        }
    }

    namespace
    {
        int udmabufDevice() noexcept
        {
            static const int fd = ::open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
            return fd;
        }

        // udmabuf needs F_SEAL_SHRINK on the memfd.
        bool sealForDmabuf(VmSectionHandle section) noexcept
        {
            const int fd = static_cast<int>(section);
            return section >= 0 &&
                   ((::fcntl(fd, F_GET_SEALS) & F_SEAL_SHRINK) != 0 || ::fcntl(fd, F_ADD_SEALS, F_SEAL_SHRINK) == 0);
        }

        uint64_t readModuleParameter(const char* path, uint64_t fallback) noexcept
        {
            unsigned long long v = 0;
            FILE* f = std::fopen(path, "r");
            if (!f)
            {
                return fallback;
            }
            const bool ok = std::fscanf(f, "%llu", &v) == 1;
            std::fclose(f);
            return ok ? v : fallback;
        }
    } // namespace

    int vmSectionsExportDmabuf(std::span<const VmDmabufPart> parts) noexcept
    {
        const int udmabuf = udmabufDevice();
        if (udmabuf < 0 || parts.empty())
        {
            return -1;
        }
        for (const auto& p : parts)
        {
            if (!sealForDmabuf(p.section))
            {
                return -1; // file-backed sections are not memfds
            }
        }
        if (parts.size() == 1)
        {
            udmabuf_create create{};
            create.memfd = static_cast<uint32_t>(parts[0].section);
            create.flags = UDMABUF_FLAGS_CLOEXEC;
            create.offset = parts[0].offset;
            create.size = parts[0].size;
            return ::ioctl(udmabuf, UDMABUF_CREATE, &create);
        }
        // udmabuf_create_list ends in a flexible array of udmabuf_create_item.
        std::vector<uint64_t> storage(
            (sizeof(udmabuf_create_list) + parts.size() * sizeof(udmabuf_create_item) + 7) / sizeof(uint64_t), 0);
        auto* list = reinterpret_cast<udmabuf_create_list*>(storage.data());
        list->flags = UDMABUF_FLAGS_CLOEXEC;
        list->count = static_cast<uint32_t>(parts.size());
        for (size_t i = 0; i < parts.size(); ++i)
        {
            list->list[i].memfd = static_cast<uint32_t>(parts[i].section);
            list->list[i].offset = parts[i].offset;
            list->list[i].size = parts[i].size;
        }
        return ::ioctl(udmabuf, UDMABUF_CREATE_LIST, list);
    }

    bool vmRead(uint64_t addr, void* out, size_t size) noexcept
    {
        // Not process_vm_readv: the guest syscall guard (native_exec_linux.cpp) makes it fail with ENOSYS.
        static const int mem = ::open("/proc/self/mem", O_RDONLY | O_CLOEXEC);
        return mem >= 0 && ::pread(mem, out, size, static_cast<off_t>(addr)) == static_cast<ssize_t>(size);
    }

    bool vmRangeWritable(uint64_t addr, uint64_t size, bool anonymous_only) noexcept
    {
        if (size == 0 || addr > UINT64_MAX - size)
        {
            return false;
        }
#ifdef PROCMAP_QUERY
        static const int maps = ::open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
        if (maps < 0)
        {
            return true;
        }
        const uint64_t end = addr + size;
        for (uint64_t at = addr; at < end;)
        {
            procmap_query q{};
            q.size = sizeof(q);
            q.query_flags = PROCMAP_QUERY_VMA_READABLE | PROCMAP_QUERY_VMA_WRITABLE;
            q.query_addr = at;
            if (::ioctl(maps, PROCMAP_QUERY, &q) != 0)
            {
                // ENOENT: no readable and writable mapping covers `at`; ENOTTY/EINVAL: a kernel without the query.
                return errno != ENOENT;
            }
            if (anonymous_only && q.inode != 0)
            {
                return false;
            }
            at = q.vma_end;
        }
#else
        (void)anonymous_only;
#endif
        return true;
    }

    std::string vmDescribeMapping(uint64_t addr)
    {
        FILE* f = std::fopen("/proc/self/maps", "r");
        if (!f)
        {
            return {};
        }
        std::string out = "unmapped";
        char line[512];
        while (std::fgets(line, sizeof(line), f))
        {
            unsigned long long start = 0, end = 0, offset = 0;
            char perms[8] = {};
            int name_at = 0;
            if (std::sscanf(line, "%llx-%llx %7s %llx %*s %*s %n", &start, &end, perms, &offset, &name_at) < 4 ||
                addr < start || addr >= end)
            {
                continue;
            }
            std::string name = name_at > 0 ? std::string(line + name_at) : std::string();
            while (!name.empty() && (name.back() == '\n' || name.back() == ' '))
            {
                name.pop_back();
            }
            char buf[96];
            std::snprintf(buf, sizeof(buf), " (%s, offset 0x%llx, mapping 0x%llx-0x%llx)", perms, offset, start, end);
            out = (name.empty() ? std::string("anonymous") : name) + buf;
            break;
        }
        std::fclose(f);
        return out;
    }

    VmDmabufLimit vmDmabufLimits() noexcept
    {
        static const VmDmabufLimit limits = [] {
            if (udmabufDevice() < 0)
            {
                return VmDmabufLimit{};
            }
            return VmDmabufLimit{readModuleParameter("/sys/module/udmabuf/parameters/size_limit_mb", 64) << 20,
                                   static_cast<size_t>(
                                       readModuleParameter("/sys/module/udmabuf/parameters/list_limit", 1024))};
        }();
        return limits;
    }

    void closeDmabuf(int fd) noexcept
    {
        if (fd >= 0)
        {
            ::close(fd);
        }
    }

    void* vmMapView(VmSectionHandle section, uint64_t offset, size_t size, void* addr, VmPlacement placement,
                      VmProt prot, bool copy_on_write) noexcept
    {
        if (section < 0 || size == 0 || (placement != VmPlacement::anywhere && addr == nullptr))
        {
            return nullptr;
        }
        int flags = copy_on_write ? MAP_PRIVATE : MAP_SHARED;
        if (placement == VmPlacement::replace)
        {
            flags |= MAP_FIXED;
        }
#ifdef MAP_FIXED_NOREPLACE
        if (placement == VmPlacement::exact)
        {
            flags |= MAP_FIXED_NOREPLACE;
        }
#endif
        void* ptr =
            ::mmap(addr, size, toPosixProt(prot), flags, static_cast<int>(section), static_cast<off_t>(offset));
        if (ptr == MAP_FAILED)
        {
            return nullptr;
        }
        if (placement == VmPlacement::replace)
        {
            // Pages that change under a watch without a write fault; harvests must walk them.
            WriteTracker::noteMappingChange();
        }
        // Kernels without MAP_FIXED_NOREPLACE treat the address as a hint.
        if (placement == VmPlacement::exact && ptr != addr)
        {
            ::munmap(ptr, size);
            return nullptr;
        }
        return ptr;
    }

    bool vmUnmapView(void* addr, size_t size, bool keep_placeholder) noexcept
    {
        bool ok = false;
        if (!keep_placeholder)
        {
            ok = ::munmap(addr, size) == 0;
        }
        else
        {
            ok = ::mmap(addr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0) !=
                 MAP_FAILED;
        }
        WriteTracker::noteMappingChange();
        return ok;
    }

    void* vmReservePlaceholder(size_t size, size_t alignment) noexcept
    {
        return vmReserveAligned(size, alignment);
    }

    void* vmReservePlaceholderIn(size_t size, size_t alignment, uint64_t lowest, uint64_t highest) noexcept
    {
        return vmReserveAlignedIn(size, alignment, lowest, highest);
    }

    bool vmReleasePlaceholder(void* addr, size_t size) noexcept
    {
        const bool ok = ::munmap(addr, size) == 0;
        WriteTracker::noteMappingChange();
        return ok;
    }

    bool vmQueryProcessUsage(VmProcessUsage& out) noexcept
    {
        out = {};
        std::FILE* status = std::fopen("/proc/self/status", "r");
        if (!status)
        {
            return false;
        }
        char line[256];
        while (std::fgets(line, sizeof(line), status))
        {
            unsigned long long kib = 0;
            if (std::sscanf(line, "VmSize: %llu kB", &kib) == 1)
            {
                out.virtual_bytes = kib * 1024;
            }
            else if (std::sscanf(line, "RssAnon: %llu kB", &kib) == 1)
            {
                out.private_resident = kib * 1024;
            }
            else if (std::sscanf(line, "RssFile: %llu kB", &kib) == 1 || std::sscanf(line, "RssShmem: %llu kB", &kib) == 1)
            {
                out.shared_resident += kib * 1024;
            }
        }
        std::fclose(status);
        if (std::FILE* maps = std::fopen("/proc/self/maps", "r"))
        {
            for (int c = std::fgetc(maps); c != EOF; c = std::fgetc(maps))
            {
                out.mappings += c == '\n' ? 1 : 0;
            }
            std::fclose(maps);
        }
#if defined(__GLIBC__)
        const struct mallinfo2 mi = ::mallinfo2();
        out.heap_in_use = mi.uordblks + mi.hblkhd;
        out.heap_free = mi.fordblks;
#endif
        return true;
    }

    uint64_t vmPrivateResident() noexcept
    {
        // statm: size resident shared ... in pages; resident minus shared (file + shmem) is RssAnon.
        std::FILE* statm = std::fopen("/proc/self/statm", "r");
        if (!statm)
        {
            return 0;
        }
        unsigned long long size = 0, resident = 0, shared = 0;
        const int n = std::fscanf(statm, "%llu %llu %llu", &size, &resident, &shared);
        std::fclose(statm);
        if (n != 3 || shared > resident)
        {
            return 0;
        }
        return (resident - shared) * static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
    }

    namespace
    {
        // The process's cgroup v2 path ("/user.slice/.../app.scope"), empty if unknown.
        std::string ownCgroup()
        {
            std::string path;
            std::FILE* cgroup = std::fopen("/proc/self/cgroup", "r");
            if (!cgroup)
            {
                return path;
            }
            char line[4096];
            while (std::fgets(line, sizeof(line), cgroup))
            {
                if (std::strncmp(line, "0::", 3) == 0)
                {
                    path.assign(line + 3);
                    while (!path.empty() && (path.back() == '\n' || path.back() == '/'))
                    {
                        path.pop_back();
                    }
                    break;
                }
            }
            std::fclose(cgroup);
            return path;
        }

        bool readNumber(const std::string& file, unsigned long long& out)
        {
            std::FILE* f = std::fopen(file.c_str(), "r");
            if (!f)
            {
                return false;
            }
            const bool ok = std::fscanf(f, "%llu", &out) == 1;
            std::fclose(f);
            return ok;
        }

        // Calls `level(dir, max)` for every level of the process's cgroup path, own first, that sets a memory.max
        // ("max" means none at that level): a limit anywhere up the hierarchy applies.
        template <typename Fn> void forEachMemoryLimit(Fn&& level)
        {
            std::string path = ownCgroup();
            for (;;)
            {
                const std::string dir = "/sys/fs/cgroup" + path;
                unsigned long long max = 0;
                if (readNumber(dir + "/memory.max", max) && max != 0)
                {
                    level(dir, static_cast<uint64_t>(max));
                }
                const size_t slash = path.rfind('/');
                if (path.empty() || slash == std::string::npos)
                {
                    break;
                }
                path.resize(slash);
            }
        }

        // File pages of a cgroup (memory.stat active_file + inactive_file), which reclaim gives back to new charges.
        uint64_t reclaimableFile(const std::string& dir)
        {
            std::FILE* f = std::fopen((dir + "/memory.stat").c_str(), "r");
            if (!f)
            {
                return 0;
            }
            uint64_t bytes = 0;
            char key[64];
            unsigned long long value = 0;
            while (std::fscanf(f, "%63s %llu", key, &value) == 2)
            {
                if (std::strcmp(key, "active_file") == 0 || std::strcmp(key, "inactive_file") == 0)
                {
                    bytes += value;
                }
            }
            std::fclose(f);
            return bytes;
        }
    } // namespace

    uint64_t vmMemoryLimit() noexcept
    {
        const long pages = ::sysconf(_SC_PHYS_PAGES);
        uint64_t limit = pages > 0 ? static_cast<uint64_t>(pages) * static_cast<uint64_t>(::sysconf(_SC_PAGESIZE)) : 0;
        forEachMemoryLimit([&](const std::string&, uint64_t max) {
            if (limit == 0 || max < limit)
            {
                limit = max;
            }
        });
        return limit;
    }

    uint64_t vmMemoryHeadroom() noexcept
    {
        uint64_t headroom = UINT64_MAX;
        if (std::FILE* f = std::fopen("/proc/meminfo", "r"))
        {
            char key[64];
            unsigned long long kib = 0;
            while (std::fscanf(f, "%63s %llu kB", key, &kib) == 2)
            {
                if (std::strcmp(key, "MemAvailable:") == 0)
                {
                    headroom = static_cast<uint64_t>(kib) << 10;
                    break;
                }
            }
            std::fclose(f);
        }
        forEachMemoryLimit([&](const std::string& dir, uint64_t max) {
            unsigned long long current = 0;
            if (!readNumber(dir + "/memory.current", current))
            {
                return;
            }
            const uint64_t charged = static_cast<uint64_t>(current);
            const uint64_t held = charged - std::min(reclaimableFile(dir), charged);
            headroom = std::min(headroom, max > held ? max - held : 0);
        });
        return headroom;
    }

    void vmTrimHeap() noexcept
    {
#if defined(__GLIBC__)
        ::malloc_trim(0);
#endif
    }
} // namespace ame::platform
