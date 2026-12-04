#pragma once

// Internal wiring between the HLE modules and HleRegistry.

#include "xbox/hle_com.hpp"
#include "xbox/hle_registry.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <span>
#include <vector>

namespace ame::xbox
{
    // Process-wide environment set by hleConfigure().
    const HleEnvironment& environment() noexcept;

    void registerXmemExports(HleRegistry& reg);
    void registerXgameruntimeExports(HleRegistry& reg);
    void registerDstorageExports(HleRegistry& reg);
    void registerGameinputExports(HleRegistry& reg);
    void registerAudioExports(HleRegistry& reg);
    void registerGraphicsExports(HleRegistry& reg);
    void registerAppcoreExports(HleRegistry& reg);
    void registerCombaseExports(HleRegistry& reg);
    void registerWs232Exports(HleRegistry& reg);
    void registerSystemDllExports(HleRegistry& reg);
    void registerUser32Exports(HleRegistry& reg);
    void registerFidelityfxExports(HleRegistry& reg);
    void registerBvhBuilderExports(HleRegistry& reg); // d3d12/bvh_builder.cpp

    // Copies between host memory and console physical pages (frame numbers from XMemAllocatePhysicalPages),
    // starting `page_offset` bytes into the first page. False if a page is not allocated.
    bool xmemCopyPhysical(const uint64_t* page_array, size_t page_offset, void* host, size_t size,
                            bool to_physical) noexcept;

    // True when every 64 KiB page of [va, va + pages * 64 KiB) shows a physical page (XMemMapPhysicalPages).
    bool xmemPagesMapped(uint64_t va, size_t pages) noexcept;
    // Mapping coverage of a guest byte range [va, va + size) in GPU-visible memory (physical pages, XMemAllocDefault
    // blocks, or committed non-image guest allocations). Inside a MEM_64K_PAGES placeholder, `partial` indicates that
    // at least one (but not every) 64 KiB page in the range currently backs a physical page (e.g. streamed mips).
    enum class XmemMappingState : uint8_t
    {
        unmapped = 0,
        partial = 1,
        full = 2,
    };
    XmemMappingState xmemRangeMappingState(uint64_t va, uint64_t size) noexcept;
    // True when every byte of [va, va + size) lies inside mapped console GPU-visible memory.
    // Rejects unmapped, partially mapped, reserved-only, and PE-image ranges.
    bool xmemRangeMapped(uint64_t va, uint64_t size) noexcept;
    // Returns the number of contiguous mapped GPU-visible bytes starting at `va`, capped at `max_bytes` (0 if unmapped).
    uint64_t xmemMappedSpan(uint64_t va, uint64_t max_bytes) noexcept;
    // What kind of guest memory `va` is, for diagnostics: "physical page in a placeholder <base>+<size>", "physical
    // page", "XMemAllocDefault block <base>+<size>", committed memory with the allocation it belongs to, or
    // "unmapped".
    std::string xmemDescribe(uint64_t va);
    // The physical page behind each mapped 64 KiB page of `va`, for GPU imports that cannot go through the
    // (possibly page-by-page) guest mapping itself. Every entry is written (an unmapped page gets host 0, section
    // -1); false if a page is not mapped.
    struct XmemPageView
    {
        uint64_t host;    // address of the page in its chunk's permanent host view
        intptr_t section; // platform::VmSectionHandle of the chunk
        uint64_t offset;  // of the page in the section
    };
    bool xmemPageViews(uint64_t va, size_t pages, XmemPageView* views) noexcept;
    // Other host addresses that show the bytes of [va, va + size): for each mapped physical page, its permanent host
    // view (where DirectStorage writes physical destinations) and every other VA it is mapped at. Unmapped parts of
    // the range add nothing. Write tracking is per view, so a range's tracker watches these too.
    struct XmemRange
    {
        uint64_t va;
        uint64_t size;
    };
    void xmemPageAliases(uint64_t va, uint64_t size, std::vector<XmemRange>& out);
    // The MEM_64K_PAGES reservation (XMemVirtualAlloc placeholder for XMemMapPhysicalPages) containing `va`.
    bool xmemPlaceholderRegion(uint64_t va, uint64_t& base, uint64_t& size) noexcept;
    // The allocation GPU-visible memory at `va` belongs to: its MEM_64K_PAGES reservation, its XMemAllocDefault
    // block, or the committed reservation (VAD) holding it. False when `va` is in none of them.
    bool xmemAllocationRegion(uint64_t va, uint64_t& base, uint64_t& size) noexcept;
    // The GPU holds [host, host + size) of the chunks' permanent host views for good (a long-lived import pins
    // the pages): pages freed there are zeroed in place instead of hole-punched, since punching would leave the
    // GPU on the old page while the CPU gets a new one.
    void xmemPinBacking(uint64_t host, uint64_t size) noexcept;
    // Called (outside xmem's lock) with the host view of every page XMemFreePhysicalPages releases, so GPU imports
    // that pin the old page can be dropped before the page is handed out again.
    void xmemSetPageReleaseHook(void (*hook)(uint64_t host)) noexcept;
    // Called (outside xmem's lock) with the ranges whose physical page mappings changed (XMemMapPhysicalPages, its
    // scatter form, GPU page-table copies), once per call or per xmemMappingBatch scope, so GPU views of them can
    // follow the new pages.
    void xmemSetMappingChangeHook(void (*hook)(const XmemRange* ranges, size_t count)) noexcept;
    // Called (outside xmem's lock) with GPU-visible memory the title allocates, once committed: XMemAllocDefault
    // blocks of at least 64 KiB and XMemVirtualAlloc commits of graphics memory (not MEM_64K_PAGES reservations,
    // whose pages are mapped later), so GPU address tables can cover memory reached only through pointers.
    void xmemSetGpuAllocHook(void (*hook)(uint64_t va, uint64_t size)) noexcept;
    // The GPU-visible allocations the hook above reports, as they are now (for a hook installed after some).
    std::vector<XmemRange> xmemGpuAllocations();
    // Holds this thread's mapping change notifications until the outermost scope ends and reports them together
    // (one GPU rebind for a batch of page-table copies).
    class XmemMappingBatch
    {
      public:
        XmemMappingBatch() noexcept;
        ~XmemMappingBatch();
        XmemMappingBatch(const XmemMappingBatch&) = delete;
        XmemMappingBatch& operator=(const XmemMappingBatch&) = delete;
    };
    // GPU page-table copies in the UMA model (GPU VA == CPU VA): page i at `destination_va` becomes another view of
    // the physical page mapped at `source_vas[i]` (0 maps a shared null page). The destination must lie inside an
    // XMemVirtualAlloc MEM_64K_PAGES reservation and every source must be a mapped physical page.
    bool xmemAliasPages(uint64_t destination_va, std::span<const uint64_t> source_vas) noexcept;

    // XMemAlloc / XMemFree as titles see them, title allocation hooks included. Other HLE modules allocate
    // through these where the console runtime does (d3d12_xs heaps), because titles hook specific allocations.
    void* xmemAlloc(size_t size, uint64_t attributes) noexcept;
    void xmemFree(void* ptr, uint64_t attributes) noexcept;
    // Direct default allocator bypassing title __XMemAllocationHooks__ (safe on host threads with no guest TEB).
    void* xmemAllocDefault(size_t size, uint64_t attributes) noexcept;
    void xmemFreeDefault(void* ptr, uint64_t attributes) noexcept;

    // Auto-assigned graphics addresses lie in [4 GiB, end) (graphics-memory-overview.md); D3D12ConfigureVirtualMemoryX
    // sets the end from the GPU page table size.
    void xmemSetGraphicsAddressEnd(uint64_t end) noexcept;
    uint64_t xmemGraphicsAddressEnd() noexcept;

    // The title's first top-level window (CreateWindowExA), 0 before it exists. GameOS shows exactly one
    // window per title; it is the one presented to environment().window.
    uint64_t user32MainWindow() noexcept;

    // CoCreateInstance for the MMDevice API classes (CLSID_MMDeviceEnumerator); kHrClassNotRegistered otherwise.
    Hresult mmdevapiCreateInstance(const Guid& clsid, const Guid& iid, void** out);
    // Stops the audio endpoint clock thread.
    void mmdevapiShutdown() noexcept;
    // Stops the ACP audio clock and any open XApu worker threads.
    void audioShutdown() noexcept;

    void xasyncShutdown() noexcept;
    // Stops the d3d12_xs fence waiter and drains the GPU.
    void graphicsShutdown() noexcept;
    // Releases opt-in FidelityFX upscaler contexts.
    void fidelityfxShutdown() noexcept;
    // Stops the GameInput device-callback thread.
    void gameinputShutdown() noexcept;
} // namespace ame::xbox
