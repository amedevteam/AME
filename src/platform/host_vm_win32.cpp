#include "platform/host_vm.hpp"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>

#include <cstdint>
#include <cstring>
#include <iterator>

namespace ame::platform
{
    namespace
    {
        // Copy-on-write views express writability as the WRITECOPY protections.
        DWORD toWin32Prot(VmProt prot, bool copy_on_write = false) noexcept
        {
            const bool r = hasProt(prot, VmProt::read);
            const bool w = hasProt(prot, VmProt::write);
            const bool x = hasProt(prot, VmProt::exec);
            if (x && w) return copy_on_write ? PAGE_EXECUTE_WRITECOPY : PAGE_EXECUTE_READWRITE;
            if (x && r) return PAGE_EXECUTE_READ;
            if (x) return PAGE_EXECUTE;
            if (w) return copy_on_write ? PAGE_WRITECOPY : PAGE_READWRITE;
            if (r) return PAGE_READONLY;
            return PAGE_NOACCESS;
        }
    } // namespace

    // Private reservations are write-watched, so the write tracker can use GetWriteWatch on them
    // (host_write_tracker_win32.cpp).
    void* vmReserve(void* hint, size_t size, bool exact) noexcept
    {
        void* ptr = ::VirtualAlloc(hint, size, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_NOACCESS);
        if (exact && hint != nullptr && ptr != hint)
        {
            if (ptr)
            {
                ::VirtualFree(ptr, 0, MEM_RELEASE);
            }
            return nullptr;
        }
        return ptr;
    }

    bool vmCommit(void* addr, size_t size, VmProt prot) noexcept
    {
        return ::VirtualAlloc(addr, size, MEM_COMMIT, toWin32Prot(prot)) != nullptr;
    }

    bool vmDecommit(void* addr, size_t size) noexcept
    {
        return ::VirtualFree(addr, size, MEM_DECOMMIT) != 0;
    }

    bool vmRelease(void* addr, size_t size) noexcept
    {
        MEMORY_BASIC_INFORMATION mbi{};
        if (::VirtualQuery(addr, &mbi, sizeof(mbi)) == 0)
        {
            return false;
        }
        void* const allocation = mbi.AllocationBase;
        auto* const end = static_cast<uint8_t*>(addr) + size;
        // VirtualFree releases whole reservations only; find where this one ends.
        auto* allocation_end = static_cast<uint8_t*>(mbi.BaseAddress) + mbi.RegionSize;
        while (allocation_end < end && ::VirtualQuery(allocation_end, &mbi, sizeof(mbi)) != 0 &&
               mbi.AllocationBase == allocation)
        {
            allocation_end = static_cast<uint8_t*>(mbi.BaseAddress) + mbi.RegionSize;
        }
        if (addr == allocation && allocation_end <= end)
        {
            return ::VirtualFree(addr, 0, MEM_RELEASE) != 0;
        }
        return ::VirtualFree(addr, size, MEM_DECOMMIT) != 0;
    }

    bool vmProtect(void* addr, size_t size, VmProt prot) noexcept
    {
        DWORD old_prot = 0;
        return ::VirtualProtect(addr, size, toWin32Prot(prot), &old_prot) != 0;
    }

    namespace
    {
        constexpr size_t kAllocationGranularity = 0x10000;

        void* reserveWithAlignment(size_t size, size_t alignment, ULONG extra_type, uint64_t lowest = 0,
                                     uint64_t highest = 0) noexcept
        {
            MEM_ADDRESS_REQUIREMENTS req{};
            MEM_EXTENDED_PARAMETER param{};
            ULONG param_count = 0;
            // Win32 reservations are always 64 KiB aligned; only stricter alignments or an address window need the
            // extended parameter.
            if (alignment > kAllocationGranularity || highest != 0)
            {
                req.Alignment = alignment > kAllocationGranularity ? alignment : 0;
                req.LowestStartingAddress = reinterpret_cast<void*>(lowest);
                req.HighestEndingAddress = highest != 0 ? reinterpret_cast<void*>(highest - 1) : nullptr;
                param.Type = MemExtendedParameterAddressRequirements;
                param.Pointer = &req;
                param_count = 1;
            }
            return ::VirtualAlloc2(nullptr, nullptr, size, MEM_RESERVE | extra_type, PAGE_NOACCESS,
                                   param_count ? &param : nullptr, param_count);
        }

        HANDLE mappingOf(VmSectionHandle section) noexcept
        {
            return reinterpret_cast<HANDLE>(section);
        }

        void* mapViewWithAny(HANDLE mapping, uint64_t offset, size_t size, void* addr, ULONG allocation_type,
                                const ULONG* candidates, size_t count) noexcept
        {
            for (size_t i = 0; i < count; ++i)
            {
                if (void* view = ::MapViewOfFile3(mapping, ::GetCurrentProcess(), addr, offset, size, allocation_type,
                                                  candidates[i], nullptr, 0))
                {
                    return view;
                }
            }
            return nullptr;
        }

        // Maps with the broadest protection the mapping object grants, then narrows to `prot`: MapViewOfFile3
        // rejects PAGE_NOACCESS (reserved views), and a file mapping may be read-only.
        void* mapViewOnce(HANDLE mapping, uint64_t offset, size_t size, void* addr, ULONG allocation_type,
                            VmProt prot, bool copy_on_write) noexcept
        {
            static constexpr ULONG kSharedCandidates[] = {PAGE_EXECUTE_READWRITE, PAGE_READWRITE, PAGE_EXECUTE_READ,
                                                          PAGE_READONLY};
            static constexpr ULONG kCopyCandidates[] = {PAGE_EXECUTE_WRITECOPY, PAGE_WRITECOPY};
            void* view = copy_on_write
                             ? mapViewWithAny(mapping, offset, size, addr, allocation_type, kCopyCandidates,
                                                 std::size(kCopyCandidates))
                             : mapViewWithAny(mapping, offset, size, addr, allocation_type, kSharedCandidates,
                                                 std::size(kSharedCandidates));
            if (!view)
            {
                return nullptr;
            }
            DWORD old_prot = 0;
            if (::VirtualProtect(view, size, toWin32Prot(prot, copy_on_write), &old_prot) == 0)
            {
                // The object does not grant `prot` (a writable shared view of a read-only file); Linux mmap fails
                // the same way.
                if ((allocation_type & MEM_REPLACE_PLACEHOLDER) != 0)
                {
                    (void)::UnmapViewOfFile2(::GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
                }
                else
                {
                    (void)::UnmapViewOfFile(view);
                }
                return nullptr;
            }
            return view;
        }

        // Turns the allocation unit at `unit` into a placeholder of exactly that size so a view can replace it.
        bool isolatePlaceholderUnit(void* unit) noexcept
        {
            MEMORY_BASIC_INFORMATION mbi{};
            if (::VirtualQuery(unit, &mbi, sizeof(mbi)) == 0)
            {
                return false;
            }
            if (mbi.Type == MEM_MAPPED)
            {
                // Replace views are one unit each, so unmapping leaves a unit-sized placeholder behind.
                return ::UnmapViewOfFile2(::GetCurrentProcess(), mbi.AllocationBase, MEM_PRESERVE_PLACEHOLDER) != 0;
            }
            if (mbi.State != MEM_RESERVE)
            {
                return false;
            }
            if (mbi.AllocationBase == unit && mbi.RegionSize == kAllocationGranularity)
            {
                return true;
            }
            return ::VirtualFree(unit, kAllocationGranularity, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER) != 0;
        }
    } // namespace

    void* vmReserveAligned(size_t size, size_t alignment) noexcept
    {
        return reserveWithAlignment(size, alignment, MEM_WRITE_WATCH);
    }

    void* vmReserveAlignedIn(size_t size, size_t alignment, uint64_t lowest, uint64_t highest) noexcept
    {
        return reserveWithAlignment(size, alignment, MEM_WRITE_WATCH, lowest, highest);
    }

    VmSectionHandle vmSectionCreate(uint64_t size) noexcept
    {
        // SEC_COMMIT charges commit up front, but pagefile pages are only materialized when first touched.
        HANDLE mapping = ::CreateFileMapping2(INVALID_HANDLE_VALUE, nullptr, FILE_MAP_ALL_ACCESS | FILE_MAP_EXECUTE,
                                              PAGE_EXECUTE_READWRITE, SEC_COMMIT, size, nullptr, nullptr, 0);
        return mapping ? reinterpret_cast<VmSectionHandle>(mapping) : kInvalidVmSection;
    }

    VmSectionHandle vmSectionOpenFile(const std::filesystem::path& path, bool writable) noexcept
    {
        HANDLE file = ::CreateFileW(path.c_str(), GENERIC_READ | GENERIC_EXECUTE | (writable ? GENERIC_WRITE : 0),
                                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                                    FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE)
        {
            return kInvalidVmSection;
        }
        // The mapping keeps the file referenced and spans the whole file.
        const ULONG desired_access = FILE_MAP_READ | FILE_MAP_EXECUTE | (writable ? FILE_MAP_WRITE : 0);
        HANDLE mapping = ::CreateFileMapping2(file, nullptr, desired_access,
                                              writable ? PAGE_EXECUTE_READWRITE : PAGE_EXECUTE_READ, SEC_COMMIT, 0,
                                              nullptr, nullptr, 0);
        ::CloseHandle(file);
        return mapping ? reinterpret_cast<VmSectionHandle>(mapping) : kInvalidVmSection;
    }

    bool vmSectionResize(VmSectionHandle, uint64_t) noexcept
    {
        return false;
    }

    void vmSectionDiscard(VmSectionHandle section, uint64_t offset, uint64_t size) noexcept
    {
        if (section == kInvalidVmSection || size == 0)
        {
            return;
        }
        // Win32 cannot hand individual section pages back to the pagefile; zero them so views read zero as on Linux.
        const uint64_t view_offset = offset & ~static_cast<uint64_t>(kAllocationGranularity - 1);
        const size_t lead = static_cast<size_t>(offset - view_offset);
        void* view = ::MapViewOfFile3(mappingOf(section), ::GetCurrentProcess(), nullptr, view_offset,
                                      lead + static_cast<size_t>(size), 0, PAGE_READWRITE, nullptr, 0);
        if (!view)
        {
            return;
        }
        std::memset(static_cast<uint8_t*>(view) + lead, 0, static_cast<size_t>(size));
        (void)::UnmapViewOfFile(view);
    }

    void vmSectionClose(VmSectionHandle section) noexcept
    {
        if (section != kInvalidVmSection)
        {
            ::CloseHandle(mappingOf(section));
        }
    }

    int vmSectionsExportDmabuf(std::span<const VmDmabufPart> /*parts*/) noexcept
    {
        return -1; // no dma-buf on Windows
    }

    VmDmabufLimit vmDmabufLimits() noexcept
    {
        return {};
    }

    std::string vmDescribeMapping(uint64_t /*addr*/)
    {
        return {};
    }

    bool vmRead(uint64_t addr, void* out, size_t size) noexcept
    {
        SIZE_T got = 0;
        return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(addr), out, size, &got) &&
               got == size;
    }

    bool vmRangeWritable(uint64_t addr, uint64_t size, bool /*anonymous_only*/) noexcept
    {
        if (size == 0 || addr > UINT64_MAX - size)
        {
            return false;
        }
        const uint64_t end = addr + size;
        for (uint64_t at = addr; at < end;)
        {
            MEMORY_BASIC_INFORMATION mbi{};
            if (VirtualQuery(reinterpret_cast<const void*>(at), &mbi, sizeof(mbi)) != sizeof(mbi) ||
                mbi.State != MEM_COMMIT || (mbi.Protect & PAGE_GUARD) != 0)
            {
                return false;
            }
            const DWORD p = mbi.Protect & 0xFF;
            if (p != PAGE_READWRITE && p != PAGE_EXECUTE_READWRITE)
            {
                return false;
            }
            at = reinterpret_cast<uint64_t>(mbi.BaseAddress) + mbi.RegionSize;
        }
        return true;
    }

    void closeDmabuf(int /*fd*/) noexcept
    {
    }

    void* vmMapView(VmSectionHandle section, uint64_t offset, size_t size, void* addr, VmPlacement placement,
                      VmProt prot, bool copy_on_write) noexcept
    {
        if (section == kInvalidVmSection || size == 0 || (placement != VmPlacement::anywhere && addr == nullptr))
        {
            return nullptr;
        }
        HANDLE mapping = mappingOf(section);
        switch (placement)
        {
        case VmPlacement::anywhere:
        {
            void* view = mapViewOnce(mapping, offset, size, addr, 0, prot, copy_on_write);
            if (!view && addr)
            {
                view = mapViewOnce(mapping, offset, size, nullptr, 0, prot, copy_on_write);
            }
            return view;
        }
        case VmPlacement::exact:
            // Without MEM_REPLACE_PLACEHOLDER a view only fits into free address space.
            return mapViewOnce(mapping, offset, size, addr, 0, prot, copy_on_write);
        case VmPlacement::replace: break;
        }

        const auto base = reinterpret_cast<uintptr_t>(addr);
        if ((base | size) % kAllocationGranularity != 0)
        {
            return nullptr;
        }
        // One view per allocation unit: a placeholder view can only be unmapped whole, and later replace or
        // keep-placeholder unmaps may cover any 64 KiB aligned part of this range.
        for (size_t done = 0; done < size; done += kAllocationGranularity)
        {
            void* unit = reinterpret_cast<void*>(base + done);
            if (!isolatePlaceholderUnit(unit) ||
                !mapViewOnce(mapping, offset + done, kAllocationGranularity, unit, MEM_REPLACE_PLACEHOLDER, prot,
                               copy_on_write))
            {
                return nullptr;
            }
        }
        return addr;
    }

    bool vmUnmapView(void* addr, size_t size, bool keep_placeholder) noexcept
    {
        auto* cur = static_cast<uint8_t*>(addr);
        auto* const end = cur + size;
        bool ok = true;
        while (cur < end)
        {
            MEMORY_BASIC_INFORMATION mbi{};
            if (::VirtualQuery(cur, &mbi, sizeof(mbi)) == 0 || mbi.RegionSize == 0)
            {
                return false;
            }
            cur = static_cast<uint8_t*>(mbi.BaseAddress) + mbi.RegionSize;
            if (mbi.Type != MEM_MAPPED)
            {
                continue;
            }
            ok = (keep_placeholder
                      ? ::UnmapViewOfFile2(::GetCurrentProcess(), mbi.AllocationBase, MEM_PRESERVE_PLACEHOLDER) != 0
                      : ::UnmapViewOfFile(mbi.AllocationBase) != 0) &&
                 ok;
        }
        return ok;
    }

    void* vmReservePlaceholder(size_t size, size_t alignment) noexcept
    {
        return reserveWithAlignment(size, alignment, MEM_RESERVE_PLACEHOLDER);
    }

    void* vmReservePlaceholderIn(size_t size, size_t alignment, uint64_t lowest, uint64_t highest) noexcept
    {
        return reserveWithAlignment(size, alignment, MEM_RESERVE_PLACEHOLDER, lowest, highest);
    }

    bool vmReleasePlaceholder(void* addr, size_t size) noexcept
    {
        // Mapping views splits the placeholder, so release every piece left inside the range.
        auto* cur = static_cast<uint8_t*>(addr);
        auto* const end = cur + size;
        bool ok = true;
        while (cur < end)
        {
            MEMORY_BASIC_INFORMATION mbi{};
            if (::VirtualQuery(cur, &mbi, sizeof(mbi)) == 0 || mbi.RegionSize == 0)
            {
                return false;
            }
            if (mbi.Type == MEM_MAPPED)
            {
                ok = ::UnmapViewOfFile(mbi.AllocationBase) != 0 && ok;
            }
            else if (mbi.State != MEM_FREE)
            {
                ok = ::VirtualFree(mbi.AllocationBase, 0, MEM_RELEASE) != 0 && ok;
            }
            cur = static_cast<uint8_t*>(mbi.BaseAddress) + mbi.RegionSize;
        }
        return ok;
    }

    bool vmQueryProcessUsage(VmProcessUsage& out) noexcept
    {
        out = {};
        PROCESS_MEMORY_COUNTERS_EX counters{};
        counters.cb = sizeof(counters);
        if (!K32GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                                     sizeof(counters)))
        {
            return false;
        }
        out.virtual_bytes = counters.PagefileUsage;
        out.private_resident = counters.PrivateUsage;
        out.shared_resident = counters.WorkingSetSize > counters.PrivateUsage ? counters.WorkingSetSize - counters.PrivateUsage : 0;
        return true;
    }

    uint64_t vmPrivateResident() noexcept
    {
        VmProcessUsage usage{};
        return vmQueryProcessUsage(usage) ? usage.private_resident : 0;
    }

    uint64_t vmMemoryLimit() noexcept
    {
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        return GlobalMemoryStatusEx(&status) ? status.ullTotalPhys : 0;
    }

    uint64_t vmMemoryHeadroom() noexcept
    {
        MEMORYSTATUSEX status{};
        status.dwLength = sizeof(status);
        return GlobalMemoryStatusEx(&status) ? status.ullAvailPhys : UINT64_MAX;
    }

    void vmTrimHeap() noexcept
    {
        HeapCompact(GetProcessHeap(), 0);
    }
} // namespace ame::platform
