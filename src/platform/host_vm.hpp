#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>

namespace ame::platform
{
    enum class VmProt : uint32_t
    {
        none = 0,
        read = 1u << 0,
        write = 1u << 1,
        exec = 1u << 2,
    };

    inline constexpr VmProt operator|(VmProt a, VmProt b) noexcept
    {
        return static_cast<VmProt>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
    }

    inline constexpr bool hasProt(VmProt value, VmProt flag) noexcept
    {
        return (static_cast<uint32_t>(value) & static_cast<uint32_t>(flag)) != 0;
    }

    void* vmReserve(void* hint, size_t size, bool exact = false) noexcept;
    bool vmCommit(void* addr, size_t size, VmProt prot) noexcept;
    bool vmDecommit(void* addr, size_t size) noexcept;
    // Releases [addr, addr + size), which may be a sub-range of a reservation. Win32 can only release whole
    // reservations, so a sub-range is decommitted there and its address range stays reserved.
    bool vmRelease(void* addr, size_t size) noexcept;
    bool vmProtect(void* addr, size_t size, VmProt prot) noexcept;

    // Reserves an inaccessible region whose base is a multiple of `alignment` (a power of two >= page size).
    void* vmReserveAligned(size_t size, size_t alignment) noexcept;
    // vmReserveAligned inside [lowest, highest): console graphics memory lives below 1 TiB, and titles and
    // system DLLs pack its addresses into 40-bit fields. Null when no hole in the window fits.
    void* vmReserveAlignedIn(size_t size, size_t alignment, uint64_t lowest, uint64_t highest) noexcept;

    // Host section: a shared-memory object whose views alias the same pages wherever they are mapped. Backs NT
    // sections and console physical pages (XMemAllocatePhysicalPages). Pagefile-backed sections are a memfd
    // (Linux) / pagefile file mapping (Windows); file-backed sections map the host file itself, so pages are
    // faulted in on demand and shared writes reach the file. Views stay valid after the handle is closed.
    using VmSectionHandle = intptr_t;
    inline constexpr VmSectionHandle kInvalidVmSection = -1;

    // Pagefile-backed section of `size` zero bytes; host pages are only allocated once touched.
    VmSectionHandle vmSectionCreate(uint64_t size) noexcept;
    // Section over the host file at `path` (views beyond the end of the file are not allowed).
    VmSectionHandle vmSectionOpenFile(const std::filesystem::path& path, bool writable) noexcept;
    // Existing views keep their size. Win32 cannot resize a file mapping and always fails.
    bool vmSectionResize(VmSectionHandle section, uint64_t new_size) noexcept;
    // Returns the pages of [offset, offset + size) to the host; every view reads them back as zero afterwards.
    void vmSectionDiscard(VmSectionHandle section, uint64_t offset, uint64_t size) noexcept;
    void vmSectionClose(VmSectionHandle section) noexcept;
    // A dma-buf over ranges of vmSectionCreate sections, in order, for drivers that cannot import shared
    // memory through a host pointer. Pages stay pinned while the dma-buf lives and the sections cannot shrink.
    // Linux udmabuf; -1 when unavailable.
    struct VmDmabufPart
    {
        VmSectionHandle section{kInvalidVmSection};
        uint64_t offset{0};
        uint64_t size{0};
    };
    int vmSectionsExportDmabuf(std::span<const VmDmabufPart> parts) noexcept;
    struct VmDmabufLimit
    {
        uint64_t max_bytes{0}; // 0: no dma-buf export
        size_t max_parts{0};
    };
    // udmabuf's module parameters (size_limit_mb, list_limit; 64 MiB and 1024 by default).
    VmDmabufLimit vmDmabufLimits() noexcept;
    // What backs the host mapping at `addr`, for diagnostics ("anonymous", a file or memfd name, "unmapped"; Linux
    // reads /proc/self/maps, so this is slow). Empty where unsupported.
    std::string vmDescribeMapping(uint64_t addr);
    // Copies `size` bytes from this process's `addr` without faulting on unmapped memory (diagnostics).
    bool vmRead(uint64_t addr, void* out, size_t size) noexcept;
    // Whether every page of [addr, addr + size) lies in readable and writable mappings, all of them anonymous when
    // `anonymous_only`: what drivers pin for a host-pointer import (VK_EXT_external_memory_host), which they refuse
    // only after a kernel call that logs the failure. True where the host cannot tell (Linux before 6.11).
    bool vmRangeWritable(uint64_t addr, uint64_t size, bool anonymous_only) noexcept;
    void closeDmabuf(int fd) noexcept;

    enum class VmPlacement : uint8_t
    {
        // `addr` is only a hint and may be null.
        anywhere,
        // The view must land at `addr`, which has to be free address space.
        exact,
        // `addr` lies inside a vmReservePlaceholder region and the view replaces whatever is mapped there.
        // Win32 places such views one 64 KiB allocation unit at a time, so `addr` and `size` must be 64 KiB aligned.
        replace,
    };

    // Maps [offset, offset + size) of `section`. `copy_on_write` gives the view private copies of the pages it
    // writes (PAGE_WRITECOPY views); otherwise writes are visible through every view and reach a backing file.
    void* vmMapView(VmSectionHandle section, uint64_t offset, size_t size, void* addr, VmPlacement placement,
                      VmProt prot, bool copy_on_write = false) noexcept;
    // `keep_placeholder` leaves the range reserved for a later VmPlacement::replace view.
    bool vmUnmapView(void* addr, size_t size, bool keep_placeholder = false) noexcept;

    // Address space that VmPlacement::replace views fill (a Win32 placeholder, plain PROT_NONE on Linux).
    void* vmReservePlaceholder(size_t size, size_t alignment) noexcept;
    void* vmReservePlaceholderIn(size_t size, size_t alignment, uint64_t lowest, uint64_t highest) noexcept;
    // Releases the whole region, including any views still mapped inside it.
    bool vmReleasePlaceholder(void* addr, size_t size) noexcept;

    // What the host OS charges this process (AME_MEM_STATS reports). Fields the OS does not expose stay 0.
    struct VmProcessUsage
    {
        uint64_t virtual_bytes{0};    // address space in use (Linux VmSize; Win32 commit charge)
        uint64_t private_resident{0}; // resident private memory (Linux RssAnon; Win32 private commit)
        uint64_t shared_resident{0};  // resident shared/file pages (Linux RssShmem + RssFile)
        uint64_t mappings{0};         // host mappings (Linux /proc/self/maps lines)
        uint64_t heap_in_use{0};      // bytes the host heap allocator has handed out (glibc mallinfo2)
        uint64_t heap_free{0};        // freed bytes it still holds in its arenas
    };
    bool vmQueryProcessUsage(VmProcessUsage& out) noexcept;
    // VmProcessUsage::private_resident alone, cheap enough to read before every large driver compile (0 if unknown).
    uint64_t vmPrivateResident() noexcept;
    // The most memory this process can hold: physical RAM, or less under a memory limit (Linux: the smallest cgroup v2
    // memory.max on the process's cgroup path, e.g. a systemd-run MemoryMax scope). 0 if unknown.
    uint64_t vmMemoryLimit() noexcept;
    // How much more memory this process can be charged before an allocation fails instead of reclaiming: available
    // RAM, or less under a memory limit (Linux: the tightest cgroup v2 memory.max minus what that level holds besides
    // reclaimable file pages). UINT64_MAX if unknown.
    uint64_t vmMemoryHeadroom() noexcept;
    // Hands memory the host heap allocator keeps cached (freed blocks in per-thread arenas) back to the OS.
    void vmTrimHeap() noexcept;
} // namespace ame::platform
