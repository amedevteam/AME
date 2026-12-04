// xmem.dll: title memory, physical pages and aliasing.

#include "xbox/hle_com.hpp"
#include "xbox/hle_modules.hpp"

#include "common/byte_writer.hpp"
#include "common/interval_set.hpp"
#include "common/mem_stats.hpp"
#include "common/pe_image.hpp"

#include "nt/memory_space.hpp"
#include "platform/host_vm.hpp"
#include "platform/host_write_tracker.hpp"

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ame::xbox
{
    namespace
    {
        using BOOL = int32_t;

        constexpr uint64_t kPhysicalPageSize = 64 * 1024;
        constexpr uint64_t kFramesPerPage = kPhysicalPageSize / kPageSize;
        constexpr uint64_t kChunkPages = 4096; // 256 MiB of host shared memory per chunk
        constexpr uint64_t kMaxPages = 1ULL << 21; // titles pack page numbers as 21-bit (pfn >> 4)
        constexpr uint64_t kTwoMiB = 2ULL * 1024 * 1024;
        constexpr uint64_t kPagesPerCluster = kTwoMiB / kPhysicalPageSize;
        constexpr uint64_t kXMem2MbClusters = 0x20000000; // XMEM_2MB_CLUSTERS

        constexpr uint32_t kMemCommit = 0x00001000;
        constexpr uint32_t kMemReserve = 0x00002000;
        constexpr uint32_t kMemPhysical = 0x00400000;
        constexpr uint32_t kMem2MbPages = 0x20000000;
        constexpr uint32_t kMem64KPages = kMem2MbPages | kMemPhysical;
        constexpr uint32_t kMemPrivate = 0x00020000;
        constexpr uint32_t kMemMapped = 0x00040000;

        constexpr uint64_t kXMemGraphics = 0x3;
        constexpr uint64_t kXMemGraphics32BitAddress = 0x7;
        constexpr uint64_t kXMemAddressBitsShift = 12; // XMEM_46BIT_ADDRESS (1) .. XMEM_40BIT_ADDRESS (7)
        constexpr uint64_t kXAllocMemoryTypeShift = 29;  // XALLOC_ATTRIBUTES.MemoryType (4 bits)
        constexpr uint64_t kXAllocAddress32Bit = 1ULL << 33;

        // Where auto-assigned addresses go: graphics memory in [4 GiB, end of the GPU page tables), 32-bit graphics
        // memory in [2 GiB, 4 GiB). Host mmap would place them near the top of the 47-bit space, and XboxBvhBuilder
        // refuses acceleration structures above 40 bits.
        constexpr uint64_t kFourGiB = 4ULL << 30;
        constexpr uint64_t k32BitWindowStart = 2ULL << 30;
        // D3D12ConfigureVirtualMemoryX's default: 5 x 4 MiB of page tables end the range at about 159.375 GiB.
        constexpr uint64_t kDefaultGraphicsEnd = 163200ULL << 20;

        struct AddressWindow
        {
            uint64_t lowest{0};
            uint64_t highest{0}; // 0: anywhere
        };

        // XMEM_BASIC_INFORMATION (xmem.h)
        struct XmemBasicInformation
        {
            uint64_t base_address;
            uint64_t allocation_base;
            uint32_t allocation_protect;
            uint32_t pad0;
            uint64_t region_size;
            uint32_t state;
            uint32_t protect;
            uint32_t type;
            uint32_t pad1;
            uint64_t xmem_flags;
            uint32_t tag_code;
            char tag_fourcc[4];
        };
        static_assert(sizeof(XmemBasicInformation) == 64);
        static_assert(offsetof(XmemBasicInformation, region_size) == 24);
        static_assert(offsetof(XmemBasicInformation, xmem_flags) == 48);

        // XMEM_WORKING_SET_STATISTICS (xmem.h)
        struct XmemWorkingSetStatistics
        {
            uint64_t game_limit;
            uint64_t game_used;
            uint64_t tools_limit;
            uint64_t tools_used;
            uint32_t stack_used;
            uint32_t game_allocated_physical_page_count;
            uint64_t gpu_optimal_bandwidth_limit;
            uint64_t gpu_optimal_bandwidth_used;
            uint64_t tools_gpu_optimal_bandwidth_limit;
            uint64_t tools_gpu_optimal_bandwidth_used;
            uint32_t kernel_pool_used;
            uint32_t kernel_pool_limit;
            uint32_t direct_storage_used;
            uint32_t frame_preserve_buffer_size;
            uint64_t game_used_peak;
            uint32_t gpu_page_table_size;
            uint32_t cpu_page_table_size;
            uint64_t reserved1[2];
        };
        static_assert(sizeof(XmemWorkingSetStatistics) == 120);
        static_assert(offsetof(XmemWorkingSetStatistics, gpu_optimal_bandwidth_limit) == 40);
        static_assert(offsetof(XmemWorkingSetStatistics, game_used_peak) == 88);

        // XMEM_PHYSICAL_MEMORY_LAYOUT (xmem.h)
        struct XmemPhysicalMemoryLayout
        {
            uint64_t lowest_page_number;
            uint64_t lowest_page_number_gpu_optimal_bandwidth;
        };
        static_assert(sizeof(XmemPhysicalMemoryLayout) == 16);

        using AllocRoutine = void*(AME_WINABI*)(size_t, uint64_t);
        using FreeRoutine = void(AME_WINABI*)(void*, uint64_t);

        struct PhysicalChunk
        {
            platform::VmSectionHandle handle{platform::kInvalidVmSection};
            uint8_t* host_view{nullptr};
            bool pinned{false}; // xmemPinBacking
        };

        // Address ranges reserved for physical mappings (placeholders) and the protection their views get.
        struct PlaceholderRegion
        {
            uint64_t size{};
            uint32_t protect{};
            uint64_t flags{};
        };

        struct MappedPage
        {
            uint64_t page{0};
            platform::VmProt prot{};
            bool freed{false}; // the page was freed (zeroed) since it was mapped here
        };

        struct DefaultBlock
        {
            size_t size{};
            size_t alignment{};
            bool vm{false};
        };

        struct XmemState
        {
            std::mutex mutex{};
            std::vector<PhysicalChunk> chunks{};
            std::vector<uint8_t> page_allocated{}; // indexed by page number (pfn / 16)
            std::vector<uint32_t> free_pages{};
            uint64_t next_page{1};
            uint64_t allocated_pages{0};

            std::map<uint64_t, PlaceholderRegion> placeholders{};
            // Which physical page each mapped 64 KiB virtual page shows (by VA / 64 KiB), and with which access. GPU
            // page-table copies (CopyPageMappingsX) look up their source pages here.
            std::unordered_map<uint64_t, MappedPage> mapped_pages{};
            // The keys of mapped_pages as runs of pages, so that range queries take a tree lookup, not one per page.
            IntervalSet mapped_runs{};
            // Physical page -> every VA page showing it. A set per page: the null page alone shows in thousands of
            // VAs, and a multimap made every unmap of one of them walk all the others.
            std::unordered_map<uint64_t, std::unordered_set<uint64_t>> page_views{};
            uint64_t null_page{0}; // backs NULL_PAGES ranges, allocated on first use
            void (*page_release_hook)(uint64_t host){nullptr};
            void (*mapping_change_hook)(const XmemRange* ranges, size_t count){nullptr};
            void (*gpu_alloc_hook)(uint64_t va, uint64_t size){nullptr};
            std::unordered_map<uint64_t, uint64_t> virtual_flags{}; // XMemVirtualAlloc base -> XMem flags

            std::unordered_map<void*, DefaultBlock> default_blocks{};
            std::map<uint64_t, uint64_t> default_ranges{}; // base VA -> size (mirrors default_blocks for range lookup)
            uint64_t default_bytes{0};
            uint64_t peak_bytes{0};

            std::once_flag hooks_once{};
            AllocRoutine alloc_hook{nullptr};
            FreeRoutine free_hook{nullptr};
            bool hooks_overridden{false};

            std::atomic<uint64_t> graphics_end{kDefaultGraphicsEnd};
        };

        XmemState& state()
        {
            static XmemState st{};
            return st;
        }

        uint64_t usedBytesLocked(const XmemState& st)
        {
            return st.allocated_pages * kPhysicalPageSize + st.default_bytes;
        }

        void noteUsageLocked(XmemState& st)
        {
            st.peak_bytes = std::max(st.peak_bytes, usedBytesLocked(st));
        }

        platform::VmProt hostProt(uint32_t protect)
        {
            const uint32_t base = protect & 0xFF;
            if (base == 0)
            {
                return platform::VmProt::read | platform::VmProt::write;
            }
            return nt::MemorySpace::ntToHostProt(base);
        }

        bool ensureChunkLocked(XmemState& st, uint64_t page)
        {
            const uint64_t chunk = page / kChunkPages;
            while (st.chunks.size() <= chunk)
            {
                PhysicalChunk c{};
                c.handle = platform::vmSectionCreate(kChunkPages * kPhysicalPageSize);
                if (c.handle == platform::kInvalidVmSection)
                {
                    return false;
                }
                // A permanent host view lets DStorage and the GPU side reach pages whether or not they are mapped.
                c.host_view = static_cast<uint8_t*>(platform::vmMapView(
                    c.handle, 0, kChunkPages * kPhysicalPageSize, nullptr, platform::VmPlacement::anywhere,
                    platform::VmProt::read | platform::VmProt::write));
                if (!c.host_view)
                {
                    platform::vmSectionClose(c.handle);
                    return false;
                }
                platform::WriteTracker::instance().registerRegion(reinterpret_cast<uint64_t>(c.host_view),
                                                                  kChunkPages * kPhysicalPageSize);
                st.chunks.push_back(c);
            }
            if (st.page_allocated.size() <= page)
            {
                st.page_allocated.resize(std::max<size_t>(page + 1, st.page_allocated.size() * 2), 0);
            }
            return true;
        }

        // Page number for a frame number, if it names an allocated page.
        bool pageOfFrameLocked(const XmemState& st, uint64_t pfn, uint64_t& page)
        {
            if (pfn == 0 || (pfn % kFramesPerPage) != 0)
            {
                return false;
            }
            page = pfn / kFramesPerPage;
            return page < st.page_allocated.size() && st.page_allocated[page] != 0;
        }

        uint8_t* hostPageLocked(const XmemState& st, uint64_t page)
        {
            return st.chunks[page / kChunkPages].host_view + (page % kChunkPages) * kPhysicalPageSize;
        }

        uint32_t regionProtectLocked(const XmemState& st, uint64_t va)
        {
            auto it = st.placeholders.upper_bound(va);
            if (it != st.placeholders.begin())
            {
                --it;
                if (va < it->first + it->second.size)
                {
                    return it->second.protect;
                }
            }
            return nt::kPageReadWrite;
        }

        bool placeholderCoversLocked(const XmemState& st, uint64_t va, uint64_t size)
        {
            auto it = st.placeholders.upper_bound(va);
            if (it == st.placeholders.begin())
            {
                return false;
            }
            --it;
            return va >= it->first && va + size <= it->first + it->second.size;
        }

        void unmapPageLocked(XmemState& st, uint64_t vpage)
        {
            auto it = st.mapped_pages.find(vpage);
            if (it == st.mapped_pages.end())
            {
                return;
            }
            if (auto views = st.page_views.find(it->second.page); views != st.page_views.end())
            {
                views->second.erase(vpage);
                if (views->second.empty())
                {
                    st.page_views.erase(views);
                }
            }
            st.mapped_pages.erase(it);
            st.mapped_runs.subtract(vpage, vpage + 1u);
        }

        // Appends [va, va + size) to `ranges`, extending the last range when it ends at va.
        void appendRange(std::vector<XmemRange>& ranges, uint64_t va, uint64_t size)
        {
            if (!ranges.empty() && ranges.back().va + ranges.back().size == va)
            {
                ranges.back().size += size;
                return;
            }
            ranges.push_back({va, size});
        }

        // Unmaps `count` pages from va; the ones that were mapped go to `changed`.
        void forgetMappingsLocked(XmemState& st, uint64_t va, uint64_t count, std::vector<XmemRange>& changed)
        {
            for (uint64_t i = 0; i < count; ++i)
            {
                const uint64_t vpage = va / kPhysicalPageSize + i;
                if (st.mapped_pages.contains(vpage))
                {
                    appendRange(changed, vpage * kPhysicalPageSize, kPhysicalPageSize);
                }
                unmapPageLocked(st, vpage);
            }
        }

        // Maps `count` pages from va to the frames `pfns`. Pages that already show their frame with the same access
        // keep their mapping (their contents, write tracking and GPU views stay valid); the others go to `changed`.
        bool mapPagesLocked(XmemState& st, uint64_t va, size_t count, const uint64_t* pfns,
                              std::vector<XmemRange>& changed,
                              std::optional<platform::VmProt> prot_override = std::nullopt, bool register_uffd = true)
        {
            const platform::VmProt prot = prot_override.value_or(hostProt(regionProtectLocked(st, va)));
            auto unchanged = [&](size_t index, uint64_t page) {
                const auto it = st.mapped_pages.find(va / kPhysicalPageSize + index);
                return it != st.mapped_pages.end() && it->second.page == page && it->second.prot == prot &&
                       !it->second.freed;
            };
            size_t i = 0;
            while (i < count)
            {
                uint64_t page = 0;
                if (!pageOfFrameLocked(st, pfns[i], page))
                {
                    AME_LOG_WARN("xmem", "XMemMapPhysicalPages: frame 0x%llX is not an allocated page",
                                 static_cast<unsigned long long>(pfns[i]));
                    return false;
                }
                if (unchanged(i, page))
                {
                    ++i;
                    continue;
                }
                // Coalesce runs of consecutive pages in one chunk into a single host view.
                size_t run = 1;
                while (i + run < count)
                {
                    uint64_t next = 0;
                    if (!pageOfFrameLocked(st, pfns[i + run], next) || next != page + run ||
                        next / kChunkPages != page / kChunkPages || unchanged(i + run, next))
                    {
                        break;
                    }
                    ++run;
                }
                const auto& chunk = st.chunks[page / kChunkPages];
                void* at = reinterpret_cast<void*>(va + i * kPhysicalPageSize);
                if (!platform::vmMapView(chunk.handle, (page % kChunkPages) * kPhysicalPageSize,
                                           run * kPhysicalPageSize, at, platform::VmPlacement::replace, prot))
                {
                    return false;
                }
                for (size_t k = 0; k < run; ++k)
                {
                    const uint64_t vpage = va / kPhysicalPageSize + i + k;
                    unmapPageLocked(st, vpage);
                    st.mapped_pages.emplace(vpage, MappedPage{page + k, prot});
                    st.page_views[page + k].insert(vpage);
                }
                st.mapped_runs.insert(va / kPhysicalPageSize + i, va / kPhysicalPageSize + i + run);
                appendRange(changed, va + i * kPhysicalPageSize, run * kPhysicalPageSize);
                i += run;
            }
            if (register_uffd && count > 0)
            {
                platform::WriteTracker::instance().registerRegion(va, count * kPhysicalPageSize);
            }
            return true;
        }

        void bindTitleHooks(XmemState& st)
        {
            // The title exports XMEM_ALLOCATION_HOOKS as __XMemAllocationHooks__ (GTA 6 does); XMemAlloc/XMemFree
            // route through it. Read lazily so the title's relocations have been applied.
            std::call_once(st.hooks_once, [&] {
                const uint64_t hooks = pe::findMappedExport(environment().title_image_base, "__XMemAllocationHooks__");
                if (hooks == 0)
                {
                    return;
                }
                uint64_t alloc_fn = 0;
                uint64_t free_fn = 0;
                std::memcpy(&alloc_fn, reinterpret_cast<const void*>(hooks), 8);
                std::memcpy(&free_fn, reinterpret_cast<const void*>(hooks + 8), 8);
                std::lock_guard lock(st.mutex);
                if (!st.hooks_overridden)
                {
                    st.alloc_hook = reinterpret_cast<AllocRoutine>(alloc_fn);
                    st.free_hook = reinterpret_cast<FreeRoutine>(free_fn);
                }
                AME_LOG_INFO("xmem", "Bound title __XMemAllocationHooks__ (alloc=0x%llX free=0x%llX)",
                             static_cast<unsigned long long>(alloc_fn), static_cast<unsigned long long>(free_fn));
            });
        }

        AddressWindow graphicsWindow()
        {
            return {kFourGiB, state().graphics_end.load(std::memory_order_relaxed)};
        }

        bool isGraphicsMemory(uint64_t xmem_flags)
        {
            return (xmem_flags & kXMemGraphics) == kXMemGraphics;
        }

        // Committed GPU-visible memory the title allocated (outside xmem's lock): raw pointers stored in memory can
        // reach it before any descriptor names it.
        void noteGpuAllocation(uint64_t va, uint64_t size)
        {
            void (*hook)(uint64_t, uint64_t) = nullptr;
            {
                auto& st = state();
                std::lock_guard lock(st.mutex);
                hook = st.gpu_alloc_hook;
            }
            if (hook)
            {
                hook(va, size);
            }
        }

        // XMemVirtualAlloc: graphics memory in the graphics window, other memory below the address bits it asks for.
        AddressWindow windowForXmemFlags(uint64_t xmem_flags)
        {
            if ((xmem_flags & kXMemGraphics32BitAddress) == kXMemGraphics32BitAddress)
            {
                return {k32BitWindowStart, kFourGiB};
            }
            if ((xmem_flags & kXMemGraphics) == kXMemGraphics)
            {
                return graphicsWindow();
            }
            if (const uint64_t limit = (xmem_flags >> kXMemAddressBitsShift) & 7; limit != 0)
            {
                return {kFourGiB, 1ULL << (47 - limit)};
            }
            return {};
        }

        void* reserveIn(size_t size, size_t alignment, const AddressWindow& window)
        {
            if (window.highest == 0)
            {
                return platform::vmReserveAligned(size, alignment);
            }
            void* ptr = platform::vmReserveAlignedIn(size, alignment, window.lowest, window.highest);
            if (!ptr)
            {
                AME_LOG_WARN("xmem", "no 0x%llX-byte hole in [0x%llX, 0x%llX)", static_cast<unsigned long long>(size),
                             static_cast<unsigned long long>(window.lowest),
                             static_cast<unsigned long long>(window.highest));
            }
            return ptr;
        }

        void* reserveAlignedRegion(size_t size, size_t alignment, bool commit, uint32_t protect,
                                     const AddressWindow& window)
        {
            const uint64_t aligned_size = alignUp(size, kPageSize);
            const uint32_t alloc_type = nt::kMemReserve | (commit ? nt::kMemCommit : 0u);
            nt::MemorySpace* mem = environment().memory;
            if (mem)
            {
                // MemorySpace only aligns to the host page, so pick an aligned hole first and claim it exactly.
                for (int attempt = 0; attempt < 8; ++attempt)
                {
                    void* probe = reserveIn(aligned_size, alignment, window);
                    if (!probe)
                    {
                        return nullptr;
                    }
                    platform::vmRelease(probe, aligned_size);
                    uint64_t base = reinterpret_cast<uint64_t>(probe);
                    uint64_t region = aligned_size;
                    if (mem->allocate(base, region, alloc_type, protect) == nt::kStatusSuccess)
                    {
                        if (commit)
                        {
                            platform::WriteTracker::instance().registerRegion(base, region);
                        }
                        return reinterpret_cast<void*>(base);
                    }
                }
                return nullptr;
            }
            void* ptr = reserveIn(aligned_size, alignment, window);
            if (ptr && commit && !platform::vmCommit(ptr, aligned_size, hostProt(protect)))
            {
                platform::vmRelease(ptr, aligned_size);
                return nullptr;
            }
            if (ptr && commit)
            {
                platform::WriteTracker::instance().registerRegion(reinterpret_cast<uint64_t>(ptr), aligned_size);
            }
            return ptr;
        }

        struct MappingBatchState
        {
            uint32_t depth{0};
            std::vector<XmemRange> pending{};
        };
        thread_local MappingBatchState t_mapping_batch{};

        void reportMappingChanges(const std::vector<XmemRange>& ranges)
        {
            for (const XmemRange& r : ranges)
            {
                platform::WriteTracker::instance().dropProducerRange(r.va, r.size);
            }
            auto& st = state();
            void (*hook)(const XmemRange*, size_t) = nullptr;
            {
                std::lock_guard lock(st.mutex);
                hook = st.mapping_change_hook;
            }
            if (hook && !ranges.empty())
            {
                hook(ranges.data(), ranges.size());
            }
        }

        // Outside xmem's lock, like the page release hook: GPU views of the ranges still show the old pages.
        void notifyMappingChanges(std::vector<XmemRange> ranges)
        {
            if (t_mapping_batch.depth != 0)
            {
                t_mapping_batch.pending.insert(t_mapping_batch.pending.end(), ranges.begin(), ranges.end());
                return;
            }
            reportMappingChanges(ranges);
        }

        void releaseCommitted(void* ptr, size_t size)
        {
            const uint64_t aligned_size = alignUp(size, kPageSize);
            platform::WriteTracker::instance().unregisterRegion(reinterpret_cast<uint64_t>(ptr), aligned_size);
            if (nt::MemorySpace* mem = environment().memory)
            {
                uint64_t base = reinterpret_cast<uint64_t>(ptr);
                uint64_t region = 0;
                (void)mem->free(base, region, nt::kMemRelease);
                return;
            }
            platform::vmRelease(ptr, aligned_size);
        }

        void* AME_WINABI hle_xmem_alloc_default(size_t size, uint64_t attributes)
        {
            const uint32_t alignment_log = static_cast<uint32_t>((attributes >> 24) & 0x1F);
            const uint32_t page_size = static_cast<uint32_t>((attributes >> 14) & 0x3);
            size_t alignment = alignment_log ? (size_t{1} << alignment_log) : 16;
            if (page_size == 1)
            {
                alignment = std::max<size_t>(alignment, kPhysicalPageSize);
            }
            else if (page_size == 2)
            {
                alignment = std::max<size_t>(alignment, kTwoMiB);
            }
            const size_t actual = size ? size : 1;
            // GPU-visible memory types come from the graphics address range, as on the console.
            AddressWindow window{};
            if (attributes & kXAllocAddress32Bit)
            {
                window = {k32BitWindowStart, kFourGiB};
            }
            else if (((attributes >> kXAllocMemoryTypeShift) & 0xF) != 0)
            {
                window = graphicsWindow();
            }

            DefaultBlock block{actual, alignment, false};
            void* ptr = nullptr;
            if (alignment >= kPageSize || actual >= kPhysicalPageSize || window.highest != 0)
            {
                block.vm = true;
                block.alignment = std::max<size_t>(alignment, kPhysicalPageSize);
                ptr = reserveAlignedRegion(actual, block.alignment, true, nt::kPageReadWrite, window);
            }
            else
            {
                ptr = ::operator new(actual, std::align_val_t{alignment}, std::nothrow);
                if (ptr)
                {
                    std::memset(ptr, 0, actual);
                }
            }
            if (!ptr)
            {
                return nullptr;
            }
            auto& st = state();
            void (*hook)(uint64_t, uint64_t) = nullptr;
            {
                std::lock_guard lock(st.mutex);
                st.default_blocks[ptr] = block;
                st.default_ranges[reinterpret_cast<uint64_t>(ptr)] = actual;
                st.default_bytes += actual;
                mem_stats::add(mem_stats::Category::xmem_default, static_cast<int64_t>(actual));
                noteUsageLocked(st);
                hook = block.vm ? st.gpu_alloc_hook : nullptr;
            }
            if (hook)
            {
                hook(reinterpret_cast<uint64_t>(ptr), actual);
            }
            return ptr;
        }

        void AME_WINABI hle_xmem_free_default(void* ptr, uint64_t /*attributes*/)
        {
            if (!ptr)
            {
                return;
            }
            DefaultBlock block{};
            {
                auto& st = state();
                std::lock_guard lock(st.mutex);
                auto it = st.default_blocks.find(ptr);
                if (it == st.default_blocks.end())
                {
                    AME_LOG_WARN("xmem", "XMemFreeDefault: unknown pointer %p", ptr);
                    return;
                }
                block = it->second;
                st.default_bytes -= block.size;
                mem_stats::sub(mem_stats::Category::xmem_default, static_cast<int64_t>(block.size));
                st.default_ranges.erase(reinterpret_cast<uint64_t>(ptr));
                st.default_blocks.erase(it);
            }
            if (block.vm)
            {
                releaseCommitted(ptr, block.size);
            }
            else
            {
                ::operator delete(ptr, std::align_val_t{block.alignment});
            }
        }

        void* AME_WINABI hle_xmem_alloc(size_t size, uint64_t attributes)
        {
            auto& st = state();
            bindTitleHooks(st);
            AllocRoutine hook = nullptr;
            {
                std::lock_guard lock(st.mutex);
                hook = st.alloc_hook;
            }
            return hook ? callGuest(hook, size, attributes) : hle_xmem_alloc_default(size, attributes);
        }

        void AME_WINABI hle_xmem_free(void* ptr, uint64_t attributes)
        {
            auto& st = state();
            bindTitleHooks(st);
            FreeRoutine hook = nullptr;
            {
                std::lock_guard lock(st.mutex);
                hook = st.free_hook;
            }
            if (hook)
            {
                callGuest(hook, ptr, attributes);
                return;
            }
            hle_xmem_free_default(ptr, attributes);
        }

        void AME_WINABI hle_xmem_set_allocation_hooks(AllocRoutine alloc_fn, FreeRoutine free_fn)
        {
            auto& st = state();
            std::lock_guard lock(st.mutex);
            st.alloc_hook = alloc_fn;
            st.free_hook = free_fn;
            st.hooks_overridden = true;
        }

        uint64_t AME_WINABI hle_xmem_make_tag(uint32_t tag)
        {
            return static_cast<uint64_t>(tag) << 32;
        }

        BOOL AME_WINABI hle_xmem_preallocate_free_space(uint32_t /*mem_type*/, BOOL /*large_heap*/)
        {
            return 1;
        }

        BOOL AME_WINABI hle_xmem_set_allocation_hysteresis(uint32_t /*mem_type*/, BOOL /*large_heap*/, size_t /*size*/)
        {
            return 1;
        }

        size_t AME_WINABI hle_xmem_get_allocation_hysteresis(uint32_t /*mem_type*/, BOOL /*large_heap*/)
        {
            return 0;
        }

        // xmemallocatephysicalpages.md: fewer pages than requested may be allocated (the count is updated and the
        // call still succeeds); FALSE means nothing was allocated. XMEM_2MB_CLUSTERS hands out groups of 32
        // contiguous, 2 MiB-aligned pages and needs a multiple of 32.
        BOOL AME_WINABI hle_xmem_allocate_physical_pages(uint64_t xmem_flags, uint64_t* number_of_pages,
                                                         uint64_t* page_array)
        {
            if (!number_of_pages || (*number_of_pages != 0 && !page_array))
            {
                return 0;
            }
            const uint64_t wanted = *number_of_pages;
            const bool clusters = (xmem_flags & kXMem2MbClusters) != 0;
            const uint64_t group = clusters ? kPagesPerCluster : 1;
            if (wanted % group != 0)
            {
                *number_of_pages = 0;
                return 0;
            }
            auto& st = state();
            std::lock_guard lock(st.mutex);
            const uint64_t game_limit = memoryLimits(environment().console).game_limit_bytes;
            const uint64_t budget_bytes = game_limit - std::min(game_limit, st.default_bytes);
            const uint64_t budget_pages = budget_bytes / kPhysicalPageSize - std::min(budget_bytes / kPhysicalPageSize, st.allocated_pages);
            const uint64_t target = std::min(wanted, budget_pages - budget_pages % group);
            uint64_t got = 0;
            auto take = [&](uint64_t page) {
                st.page_allocated[page] = 1;
                page_array[got++] = page * kFramesPerPage;
                ++st.allocated_pages;
                mem_stats::add(mem_stats::Category::xmem_physical, kPhysicalPageSize);
            };
            while (got < target)
            {
                if (!clusters && !st.free_pages.empty())
                {
                    const uint64_t page = st.free_pages.back();
                    st.free_pages.pop_back();
                    take(page);
                    continue;
                }
                // Fresh pages; a cluster starts on a 32-page (2 MiB) boundary and the skipped pages stay free.
                const uint64_t first = alignUp(st.next_page, group);
                const uint64_t last = first + group - 1;
                if (last >= kMaxPages || !ensureChunkLocked(st, first) || !ensureChunkLocked(st, last))
                {
                    break;
                }
                for (uint64_t page = st.next_page; page < first; ++page)
                {
                    st.free_pages.push_back(static_cast<uint32_t>(page));
                }
                for (uint64_t page = first; page <= last; ++page)
                {
                    take(page);
                }
                st.next_page = last + 1;
            }
            if (got < wanted)
            {
                AME_LOG_WARN("xmem", "XMemAllocatePhysicalPages: %llu of %llu pages allocated",
                             static_cast<unsigned long long>(got), static_cast<unsigned long long>(wanted));
            }
            *number_of_pages = got;
            noteUsageLocked(st);
            return got != 0 || wanted == 0 ? 1 : 0;
        }

        BOOL AME_WINABI hle_xmem_free_physical_pages(uint64_t number_of_pages, const uint64_t* page_array)
        {
            if (number_of_pages != 0 && !page_array)
            {
                return 0;
            }
            auto& st = state();
            std::vector<uint32_t> freed_pages;
            std::vector<uint64_t> released;
            void (*hook)(uint64_t) = nullptr;
            BOOL ok = 1;
            {
                std::lock_guard lock(st.mutex);
                hook = st.page_release_hook;
                freed_pages.reserve(number_of_pages);
                if (hook)
                {
                    released.reserve(number_of_pages);
                }
                for (uint64_t i = 0; i < number_of_pages; ++i)
                {
                    uint64_t page = 0;
                    if (!pageOfFrameLocked(st, page_array[i], page))
                    {
                        ok = 0;
                        continue;
                    }
                    st.page_allocated[page] = 0;
                    --st.allocated_pages;
                    mem_stats::sub(mem_stats::Category::xmem_physical, kPhysicalPageSize);
                    // Views that still show the page keep their mapping; the contents read back as zero, like a
                    // page the console recycled.
                    const auto& chunk = st.chunks[page / kChunkPages];
                    if (chunk.pinned)
                    {
                        std::memset(hostPageLocked(st, page), 0, kPhysicalPageSize);
                    }
                    else
                    {
                        platform::vmSectionDiscard(chunk.handle, (page % kChunkPages) * kPhysicalPageSize,
                                                     kPhysicalPageSize);
                    }
                    // Its contents changed unreported: mapping it there again is a change too.
                    if (const auto views = st.page_views.find(page); views != st.page_views.end())
                    {
                        for (const uint64_t vpage : views->second)
                        {
                            st.mapped_pages[vpage].freed = true;
                        }
                    }
                    freed_pages.push_back(static_cast<uint32_t>(page));
                    if (hook)
                    {
                        released.push_back(reinterpret_cast<uint64_t>(hostPageLocked(st, page)));
                    }
                }
            }
            // Outside st.mutex: retire GPU imports referencing these physical pages BEFORE making the pages
            // available for reallocation, so a concurrent allocation cannot lose its brand-new import.
            for (const uint64_t host : released)
            {
                hook(host);
            }
            if (!freed_pages.empty())
            {
                std::lock_guard lock(st.mutex);
                st.free_pages.insert(st.free_pages.end(), freed_pages.begin(), freed_pages.end());
            }
            return ok;
        }

        void* AME_WINABI hle_xmem_map_physical_pages(void* virtual_address, uint64_t number_of_pages,
                                                     const uint64_t* page_array)
        {
            const uint64_t va = reinterpret_cast<uint64_t>(virtual_address);
            if (va == 0 || (va % kPhysicalPageSize) != 0)
            {
                return nullptr;
            }
            if (number_of_pages == 0)
            {
                return virtual_address;
            }
            const uint64_t total_size = number_of_pages * kPhysicalPageSize;
            auto& st = state();
            bool ok = false;

            // Remove unmapped ranges from WriteTracker outside st.mutex before tearing down the VMA so st.mutex
            // never nests with WriteTracker::mutex_ during harvest().
            if (!page_array)
            {
                platform::WriteTracker::instance().unregisterRegion(va, total_size);
            }

            std::vector<XmemRange> changed;
            {
                std::lock_guard lock(st.mutex);
                if (!page_array)
                {
                    forgetMappingsLocked(st, va, number_of_pages, changed);
                    ok = platform::vmUnmapView(virtual_address, total_size, true);
                }
                else
                {
                    ok = mapPagesLocked(st, va, number_of_pages, page_array, changed, std::nullopt, false);
                }
            }

            // Retire stale GPU imports immediately before UFFDIO_REGISTER (which takes mmap_write_lock). After a
            // failure any page may have changed.
            if (!ok)
            {
                changed = {XmemRange{va, total_size}};
            }
            notifyMappingChanges(std::move(changed));

            // Only mapped views are pre-registered with uffd_wp; unmaps leave unregistered placeholders and must
            // never acquire mmap_write_lock via UFFDIO_REGISTER.
            if (page_array)
            {
                if (ok)
                {
                    platform::WriteTracker::instance().registerRegion(va, total_size);
                }
                else
                {
                    platform::WriteTracker::instance().unregisterRegion(va, total_size);
                }
            }

            return ok ? virtual_address : nullptr;
        }

        BOOL AME_WINABI hle_xmem_map_physical_pages_scatter(void** virtual_address_array, uint64_t number_of_pages,
                                                            const uint64_t* page_array)
        {
            if (!virtual_address_array)
            {
                return 0;
            }

            // Pre-unregister consecutive unmap runs outside st.mutex before vmUnmapView runs.
            for (uint64_t i = 0; i < number_of_pages;)
            {
                const uint64_t pfn = page_array ? page_array[i] : 0;
                const uint64_t va = reinterpret_cast<uint64_t>(virtual_address_array[i]);
                if (pfn != 0 || va == 0 || (va % kPhysicalPageSize) != 0)
                {
                    ++i;
                    continue;
                }

                uint64_t n = 1;
                while (i + n < number_of_pages)
                {
                    const uint64_t next_pfn = page_array ? page_array[i + n] : 0;
                    const uint64_t next_va = reinterpret_cast<uint64_t>(virtual_address_array[i + n]);
                    if (next_pfn != 0 || next_va != va + n * kPhysicalPageSize)
                    {
                        break;
                    }
                    ++n;
                }
                platform::WriteTracker::instance().unregisterRegion(va, n * kPhysicalPageSize);
                i += n;
            }

            auto& st = state();
            uint64_t done = 0;
            bool ok = true;
            std::vector<XmemRange> changed;
            {
                std::lock_guard lock(st.mutex);
                for (; done < number_of_pages; ++done)
                {
                    const uint64_t va = reinterpret_cast<uint64_t>(virtual_address_array[done]);
                    if (va == 0 || (va % kPhysicalPageSize) != 0)
                    {
                        ok = false;
                        break;
                    }
                    // A null array or a zero frame clears the address (GTA 6 passes 0 to unmap).
                    const uint64_t pfn = page_array ? page_array[done] : 0;
                    if (pfn == 0)
                    {
                        forgetMappingsLocked(st, va, 1, changed);
                        if (!platform::vmUnmapView(virtual_address_array[done], kPhysicalPageSize, true))
                        {
                            ok = false;
                            break;
                        }
                    }
                    else
                    {
                        if (!mapPagesLocked(st, va, 1, &pfn, changed, std::nullopt, false))
                        {
                            appendRange(changed, va, kPhysicalPageSize);
                            ok = false;
                            break;
                        }
                    }
                }
            }
            // The pages whose mapping changed, consecutive ones as one range, all in one notification, outside
            // st.mutex before UFFDIO_REGISTER runs.
            notifyMappingChanges(std::move(changed));
            // Consecutive mapped addresses are pre-registered outside st.mutex; unmaps never call registerRegion().
            if (page_array)
            {
                for (uint64_t i = 0; i < done;)
                {
                    if (page_array[i] == 0)
                    {
                        ++i;
                        continue;
                    }
                    const uint64_t va = reinterpret_cast<uint64_t>(virtual_address_array[i]);
                    uint64_t n = 1;
                    while (i + n < done && page_array[i + n] != 0 &&
                           reinterpret_cast<uint64_t>(virtual_address_array[i + n]) == va + n * kPhysicalPageSize)
                    {
                        ++n;
                    }
                    platform::WriteTracker::instance().registerRegion(va, n * kPhysicalPageSize);
                    i += n;
                }
            }
            return ok ? 1 : 0;
        }

        BOOL AME_WINABI hle_xmem_get_physical_memory_layout(XmemPhysicalMemoryLayout* layout)
        {
            const XmemPhysicalMemoryLayout value{
                .lowest_page_number = kFramesPerPage,
                .lowest_page_number_gpu_optimal_bandwidth = kFramesPerPage,
            };
            return copyStructOut(layout, sizeof(*layout), value) ? 1 : 0;
        }

        void* AME_WINABI hle_xmem_virtual_alloc(void* base_address, size_t size, uint32_t allocation_type,
                                                uint64_t xmem_flags, uint32_t page_protection)
        {
            if (size == 0)
            {
                return nullptr;
            }
            const bool pages_64k = (allocation_type & kMem64KPages) == kMem64KPages;
            const bool pages_2mb = !pages_64k && (allocation_type & kMem2MbPages) != 0;
            const size_t alignment = pages_2mb ? kTwoMiB : kPhysicalPageSize;
            const uint64_t aligned_size = alignUp(size, alignment);
            const uint32_t protect = page_protection & 0x7FF;
            auto& st = state();

            if (base_address && (allocation_type & kMemReserve) == 0)
            {
                // Commit inside an earlier reservation.
                if (nt::MemorySpace* mem = environment().memory)
                {
                    uint64_t base = reinterpret_cast<uint64_t>(base_address);
                    uint64_t region = size;
                    if (mem->allocate(base, region, nt::kMemCommit, protect) != nt::kStatusSuccess)
                    {
                        return nullptr;
                    }
                    platform::WriteTracker::instance().registerRegion(base, region);
                    uint64_t reservation_flags = 0;
                    if (nt::MemoryBasicInformation mbi{}; mem->query(base, mbi) == nt::kStatusSuccess)
                    {
                        std::lock_guard lock(st.mutex);
                        if (auto f = st.virtual_flags.find(mbi.allocation_base); f != st.virtual_flags.end())
                        {
                            reservation_flags = f->second;
                        }
                    }
                    if (isGraphicsMemory(xmem_flags | reservation_flags))
                    {
                        noteGpuAllocation(base, region);
                    }
                    return reinterpret_cast<void*>(base);
                }
                const uint64_t commit_size = alignUp(size, kPageSize);
                if (!platform::vmCommit(base_address, commit_size, hostProt(protect)))
                {
                    return nullptr;
                }
                platform::WriteTracker::instance().registerRegion(reinterpret_cast<uint64_t>(base_address),
                                                                  commit_size);
                return base_address;
            }

            if (pages_64k && (allocation_type & kMemCommit) == 0)
            {
                // Address space for XMemMapPhysicalPages; views of physical pages replace it page by page.
                const AddressWindow window = windowForXmemFlags(xmem_flags);
                void* ptr = window.highest != 0
                                ? platform::vmReservePlaceholderIn(aligned_size, alignment, window.lowest, window.highest)
                                : platform::vmReservePlaceholder(aligned_size, alignment);
                if (!ptr)
                {
                    return nullptr;
                }
                platform::WriteTracker::instance().registerRegion(reinterpret_cast<uint64_t>(ptr), aligned_size);
                std::lock_guard lock(st.mutex);
                st.placeholders[reinterpret_cast<uint64_t>(ptr)] = PlaceholderRegion{aligned_size, protect, xmem_flags};
                return ptr;
            }

            void* ptr = reserveAlignedRegion(aligned_size, alignment, (allocation_type & kMemCommit) != 0, protect,
                                               windowForXmemFlags(xmem_flags));
            if (!ptr)
            {
                AME_LOG_WARN("xmem", "XMemVirtualAlloc(0x%llX bytes, type 0x%X, flags 0x%llX, protect 0x%X) failed",
                             static_cast<unsigned long long>(size), allocation_type,
                             static_cast<unsigned long long>(xmem_flags), page_protection);
                return nullptr;
            }
            {
                std::lock_guard lock(st.mutex);
                st.virtual_flags[reinterpret_cast<uint64_t>(ptr)] = xmem_flags;
            }
            if ((allocation_type & kMemCommit) != 0 && isGraphicsMemory(xmem_flags))
            {
                noteGpuAllocation(reinterpret_cast<uint64_t>(ptr), aligned_size);
            }
            return ptr;
        }

        BOOL AME_WINABI hle_xmem_virtual_query(void* /*process*/, const void* address, XmemBasicInformation* info)
        {
            const uint64_t va = reinterpret_cast<uint64_t>(address);
            auto& st = state();
            {
                std::lock_guard lock(st.mutex);
                auto it = st.placeholders.upper_bound(va);
                if (it != st.placeholders.begin())
                {
                    --it;
                    if (va < it->first + it->second.size)
                    {
                        const XmemBasicInformation value{
                            .base_address = alignDown(va, kPhysicalPageSize),
                            .allocation_base = it->first,
                            .allocation_protect = it->second.protect,
                            .pad0 = 0,
                            .region_size = kPhysicalPageSize,
                            .state = nt::kMemCommit,
                            .protect = it->second.protect,
                            .type = kMemMapped,
                            .pad1 = 0,
                            .xmem_flags = it->second.flags,
                            .tag_code = 0,
                            .tag_fourcc = {},
                        };
                        return copyStructOut(info, sizeof(*info), value) ? 1 : 0;
                    }
                }
            }
            nt::MemorySpace* mem = environment().memory;
            if (!mem)
            {
                return 0;
            }
            nt::MemoryBasicInformation mbi{};
            if (mem->query(va, mbi) != nt::kStatusSuccess)
            {
                return 0;
            }
            uint64_t flags = 0;
            {
                std::lock_guard lock(st.mutex);
                if (auto f = st.virtual_flags.find(mbi.allocation_base); f != st.virtual_flags.end())
                {
                    flags = f->second;
                }
                else if (mbi.state == nt::kMemCommit)
                {
                    flags = kXMemGraphics; // unified memory: every committed page is GPU-visible
                }
            }
            const XmemBasicInformation value{
                .base_address = mbi.base_address,
                .allocation_base = mbi.allocation_base,
                .allocation_protect = mbi.allocation_protect,
                .pad0 = 0,
                .region_size = mbi.region_size,
                .state = mbi.state,
                .protect = mbi.protect,
                .type = mbi.type ? mbi.type : kMemPrivate,
                .pad1 = 0,
                .xmem_flags = flags,
                .tag_code = 0,
                .tag_fourcc = {},
            };
            return copyStructOut(info, sizeof(*info), value) ? 1 : 0;
        }

        BOOL AME_WINABI hle_xmem_transfer_memory(uint32_t /*transfer_type*/, size_t /*transfer_size*/)
        {
            // The host has no fixed title/system split to move memory across.
            return 1;
        }

        BOOL AME_WINABI hle_xmem_get_working_set_statistics(uint32_t /*flags*/, XmemWorkingSetStatistics* stats)
        {
            auto& st = state();
            std::lock_guard lock(st.mutex);
            const uint64_t used = usedBytesLocked(st);
            const ConsoleMemoryLimits limits = memoryLimits(environment().console);
            const XmemWorkingSetStatistics value{
                .game_limit = limits.game_limit_bytes,
                .game_used = used,
                .tools_limit = 0,
                .tools_used = 0,
                .stack_used = 0,
                .game_allocated_physical_page_count = static_cast<uint32_t>(st.allocated_pages),
                .gpu_optimal_bandwidth_limit = limits.gpu_optimal_limit_bytes,
                .gpu_optimal_bandwidth_used = std::min(used, limits.gpu_optimal_limit_bytes),
                .tools_gpu_optimal_bandwidth_limit = 0,
                .tools_gpu_optimal_bandwidth_used = 0,
                .kernel_pool_used = 0,
                .kernel_pool_limit = 0,
                .direct_storage_used = 0,
                .frame_preserve_buffer_size = 0,
                .game_used_peak = st.peak_bytes,
                .gpu_page_table_size = 0,
                .cpu_page_table_size = 0,
                .reserved1 = {},
            };
            return copyStructOut(stats, sizeof(*stats), value) ? 1 : 0;
        }

        BOOL AME_WINABI hle_xmem_is_tools_mem_available()
        {
            return 0; // retail console
        }
    } // namespace

    bool xmemCopyPhysical(const uint64_t* page_array, size_t page_offset, void* host, size_t size,
                            bool to_physical) noexcept
    {
        if (!page_array || !host)
        {
            return false;
        }
        auto& st = state();
        std::vector<platform::WriteRange> written_views;
        bool ok = true;
        {
            std::lock_guard lock(st.mutex);
            auto* bytes = static_cast<uint8_t*>(host);
            size_t index = page_offset / kPhysicalPageSize;
            size_t offset = page_offset % kPhysicalPageSize;
            size_t done = 0;
            while (done < size)
            {
                uint64_t page = 0;
                if (!pageOfFrameLocked(st, page_array[index], page))
                {
                    ok = false;
                    break;
                }
                const size_t n = std::min<size_t>(size - done, kPhysicalPageSize - offset);
                uint8_t* phys = hostPageLocked(st, page) + offset;
                if (to_physical)
                {
                    std::memcpy(phys, bytes + done, n);
                    if (const auto views = st.page_views.find(page); views != st.page_views.end())
                    {
                        for (const uint64_t view : views->second)
                        {
                            const uint64_t dst_va = view * kPhysicalPageSize + offset;
                            if (!written_views.empty() &&
                                written_views.back().addr + written_views.back().size == dst_va)
                            {
                                written_views.back().size += n;
                            }
                            else
                            {
                                written_views.push_back({dst_va, n});
                            }
                        }
                    }
                }
                else
                {
                    std::memcpy(bytes + done, phys, n);
                }
                done += n;
                offset = 0;
                ++index;
            }
        }
        if (!written_views.empty())
        {
            if (written_views.size() > 1)
            {
                std::sort(written_views.begin(), written_views.end(),
                          [](const platform::WriteRange& a, const platform::WriteRange& b) { return a.addr < b.addr; });
                size_t out_n = 0;
                for (const platform::WriteRange& cur : written_views)
                {
                    if (out_n > 0)
                    {
                        platform::WriteRange& prev = written_views[out_n - 1];
                        const uint64_t prev_end = prev.addr + prev.size;
                        if (cur.addr <= prev_end)
                        {
                            const uint64_t cur_end = cur.addr + cur.size;
                            if (cur_end > prev_end)
                            {
                                prev.size = cur_end - prev.addr;
                            }
                            continue;
                        }
                    }
                    written_views[out_n++] = cur;
                }
                written_views.resize(out_n);
            }
            // Only the storage loader writes physical pages from the host.
            platform::WriteTracker::instance().noteProducerWrites(written_views);
        }
        return ok;
    }

    bool xmemPagesMapped(uint64_t va, size_t pages) noexcept
    {
        if (va % kPhysicalPageSize != 0)
        {
            return false;
        }
        auto& st = state();
        std::lock_guard lock(st.mutex);
        const uint64_t first_page = va / kPhysicalPageSize;
        return pages == 0 || st.mapped_runs.contains(first_page, first_page + pages);
    }

    XmemMappingState xmemRangeMappingState(uint64_t va, uint64_t size) noexcept
    {
        if (va < 0x10000u || size == 0u || va > UINT64_MAX - size)
        {
            return XmemMappingState::unmapped;
        }
        const uint64_t end = va + size;
        const uint64_t first_page = va / kPhysicalPageSize;
        const uint64_t last_page = (end - 1u) / kPhysicalPageSize;
        {
            auto& st = state();
            std::lock_guard lock(st.mutex);
            bool in_placeholder = false;
            if (auto it = st.placeholders.upper_bound(va); it != st.placeholders.begin())
            {
                --it;
                in_placeholder = va < it->first + it->second.size;
            }
            if (in_placeholder || st.mapped_pages.contains(first_page))
            {
                const uint64_t mapped = st.mapped_runs.coveredLength(first_page, last_page + 1u);
                const uint64_t total = last_page - first_page + 1u;
                if (mapped == total)
                {
                    return XmemMappingState::full;
                }
                return mapped != 0 ? XmemMappingState::partial : XmemMappingState::unmapped;
            }
            if (auto it = st.default_ranges.upper_bound(va); it != st.default_ranges.begin())
            {
                --it;
                if (end <= it->first + it->second)
                {
                    return XmemMappingState::full;
                }
            }
        }
        if (nt::MemorySpace* mem = environment().memory)
        {
            const uint64_t committed = mem->queryCommittedDataSpan(va, size);
            if (committed >= size)
            {
                return XmemMappingState::full;
            }
            if (committed > 0)
            {
                return XmemMappingState::partial;
            }
        }
        return XmemMappingState::unmapped;
    }

    bool xmemRangeMapped(uint64_t va, uint64_t size) noexcept
    {
        return xmemRangeMappingState(va, size) == XmemMappingState::full;
    }

    uint64_t xmemMappedSpan(uint64_t va, uint64_t max_bytes) noexcept
    {
        if (va < 0x10000u || max_bytes == 0u)
        {
            return 0u;
        }
        const uint64_t cap = std::min(max_bytes, UINT64_MAX - va);
        const uint64_t end_limit = va + cap;
        const uint64_t first_page = va / kPhysicalPageSize;
        {
            auto& st = state();
            std::lock_guard lock(st.mutex);
            bool in_placeholder = false;
            uint64_t placeholder_end = end_limit;
            if (auto it = st.placeholders.upper_bound(va); it != st.placeholders.begin())
            {
                --it;
                if (va < it->first + it->second.size)
                {
                    in_placeholder = true;
                    placeholder_end = std::min(end_limit, it->first + it->second.size);
                }
            }
            if (in_placeholder || st.mapped_pages.contains(first_page))
            {
                const uint64_t page_end = (placeholder_end - 1u) / kPhysicalPageSize;
                const uint64_t p = std::min(st.mapped_runs.endOfIntervalAt(first_page), page_end + 1u);
                if (p == first_page)
                {
                    return 0u;
                }
                const uint64_t mapped_end = std::min(placeholder_end, p * kPhysicalPageSize);
                return mapped_end > va ? mapped_end - va : 0u;
            }
            if (auto it = st.default_ranges.upper_bound(va); it != st.default_ranges.begin())
            {
                --it;
                if (va < it->first + it->second)
                {
                    return std::min(cap, it->first + it->second - va);
                }
            }
        }
        if (nt::MemorySpace* mem = environment().memory)
        {
            return mem->queryCommittedDataSpan(va, cap);
        }
        return 0u;
    }

    std::string xmemDescribe(uint64_t va)
    {
        char buf[160];
        {
            auto& st = state();
            std::lock_guard lock(st.mutex);
            const bool physical = st.mapped_pages.contains(va / kPhysicalPageSize);
            if (auto it = st.placeholders.upper_bound(va); it != st.placeholders.begin())
            {
                --it;
                if (va < it->first + it->second.size)
                {
                    std::snprintf(buf, sizeof(buf), "%s in placeholder 0x%llX+0x%llX",
                                  physical ? "physical page" : "unmapped page",
                                  static_cast<unsigned long long>(it->first),
                                  static_cast<unsigned long long>(it->second.size));
                    return buf;
                }
            }
            if (physical)
            {
                return "physical page";
            }
            if (auto it = st.default_ranges.upper_bound(va); it != st.default_ranges.begin())
            {
                --it;
                if (va < it->first + it->second)
                {
                    std::snprintf(buf, sizeof(buf), "XMemAllocDefault block 0x%llX+0x%llX",
                                  static_cast<unsigned long long>(it->first),
                                  static_cast<unsigned long long>(it->second));
                    return buf;
                }
            }
        }
        nt::MemorySpace* mem = environment().memory;
        if (!mem || mem->queryCommittedDataSpan(va, 1) == 0)
        {
            return "unmapped";
        }
        nt::MemoryBasicInformation mbi{};
        if (mem->query(va, mbi) != nt::kStatusSuccess)
        {
            return "committed";
        }
        auto& st = state();
        std::lock_guard lock(st.mutex);
        const auto f = st.virtual_flags.find(mbi.allocation_base);
        std::snprintf(buf, sizeof(buf), "committed in %s 0x%llX (flags 0x%llX)",
                      f != st.virtual_flags.end() ? "XMemVirtualAlloc" : "VirtualAlloc",
                      static_cast<unsigned long long>(mbi.allocation_base),
                      static_cast<unsigned long long>(f != st.virtual_flags.end() ? f->second : 0));
        return buf;
    }

    bool xmemPageViews(uint64_t va, size_t pages, XmemPageView* views) noexcept
    {
        if (va % kPhysicalPageSize != 0)
        {
            return false;
        }
        auto& st = state();
        std::lock_guard lock(st.mutex);
        bool all = true;
        for (size_t i = 0; i < pages; ++i)
        {
            auto it = st.mapped_pages.find(va / kPhysicalPageSize + i);
            if (it == st.mapped_pages.end())
            {
                views[i] = XmemPageView{0, platform::kInvalidVmSection, 0};
                all = false;
                continue;
            }
            const uint64_t page = it->second.page;
            views[i] = XmemPageView{reinterpret_cast<uint64_t>(hostPageLocked(st, page)),
                                      st.chunks[page / kChunkPages].handle, (page % kChunkPages) * kPhysicalPageSize};
        }
        return all;
    }

    bool xmemPlaceholderRegion(uint64_t va, uint64_t& base, uint64_t& size) noexcept
    {
        auto& st = state();
        std::lock_guard lock(st.mutex);
        auto it = st.placeholders.upper_bound(va);
        if (it == st.placeholders.begin())
        {
            return false;
        }
        --it;
        if (va >= it->first + it->second.size)
        {
            return false;
        }
        base = it->first;
        size = it->second.size;
        return true;
    }

    bool xmemAllocationRegion(uint64_t va, uint64_t& base, uint64_t& size) noexcept
    {
        if (xmemPlaceholderRegion(va, base, size))
        {
            return true;
        }
        {
            auto& st = state();
            std::lock_guard lock(st.mutex);
            if (auto it = st.default_ranges.upper_bound(va); it != st.default_ranges.begin())
            {
                --it;
                if (va < it->first + it->second)
                {
                    base = it->first;
                    size = it->second;
                    return true;
                }
            }
        }
        nt::MemorySpace* mem = environment().memory;
        return mem != nullptr && mem->allocationRange(va, base, size);
    }

    void xmemPinBacking(uint64_t host, uint64_t size) noexcept
    {
        auto& st = state();
        std::lock_guard lock(st.mutex);
        const uint64_t chunk_bytes = kChunkPages * kPhysicalPageSize;
        for (PhysicalChunk& c : st.chunks)
        {
            const uint64_t view = reinterpret_cast<uint64_t>(c.host_view);
            if (host < view + chunk_bytes && view < host + size)
            {
                c.pinned = true;
            }
        }
    }

    XmemMappingBatch::XmemMappingBatch() noexcept
    {
        ++t_mapping_batch.depth;
    }

    XmemMappingBatch::~XmemMappingBatch()
    {
        if (--t_mapping_batch.depth == 0 && !t_mapping_batch.pending.empty())
        {
            std::vector<XmemRange> ranges = std::move(t_mapping_batch.pending);
            t_mapping_batch.pending.clear();
            reportMappingChanges(ranges);
        }
    }

    void xmemPageAliases(uint64_t va, uint64_t size, std::vector<XmemRange>& out)
    {
        if (size == 0 || va > UINT64_MAX - size)
        {
            return;
        }
        auto& st = state();
        std::lock_guard lock(st.mutex);
        const uint64_t end = va + size;
        for (uint64_t vpage = va / kPhysicalPageSize; vpage * kPhysicalPageSize < end; ++vpage)
        {
            auto it = st.mapped_pages.find(vpage);
            // The null page backs every NULL_PAGES mapping (thousands of VAs, GPU writes land there): its bytes are
            // undefined, and watching all its views made each image over one watch hundreds of ranges.
            if (it == st.mapped_pages.end() || (st.null_page != 0 && it->second.page == st.null_page))
            {
                continue;
            }
            // The part of this 64 KiB page inside [va, end), as an offset into the page.
            const uint64_t lo = std::max(va, vpage * kPhysicalPageSize) - vpage * kPhysicalPageSize;
            const uint64_t hi = std::min(end, (vpage + 1) * kPhysicalPageSize) - vpage * kPhysicalPageSize;
            auto add = [&out, lo, hi](uint64_t page_base) {
                if (!out.empty() && out.back().va + out.back().size == page_base + lo)
                {
                    out.back().size += hi - lo;
                }
                else
                {
                    out.push_back({page_base + lo, hi - lo});
                }
            };
            // Writes through host_view only occur in xmemCopyPhysical(), which notifies WriteTracker directly;
            // only additional guest virtual mappings of the same physical page need separate page-table watches.
            if (const auto views = st.page_views.find(it->second.page); views != st.page_views.end())
            {
                for (const uint64_t view : views->second)
                {
                    if (view != vpage)
                    {
                        add(view * kPhysicalPageSize);
                    }
                }
            }
        }
    }

    void xmemSetGraphicsAddressEnd(uint64_t end) noexcept
    {
        state().graphics_end.store(std::max(end, kFourGiB + kTwoMiB), std::memory_order_relaxed);
    }

    uint64_t xmemGraphicsAddressEnd() noexcept
    {
        return state().graphics_end.load(std::memory_order_relaxed);
    }

    void xmemSetPageReleaseHook(void (*hook)(uint64_t host)) noexcept
    {
        auto& st = state();
        std::lock_guard lock(st.mutex);
        st.page_release_hook = hook;
    }

    std::vector<XmemRange> xmemGpuAllocations()
    {
        std::vector<XmemRange> out;
        std::vector<uint64_t> graphics;
        {
            auto& st = state();
            std::lock_guard lock(st.mutex);
            for (const auto& [va, size] : st.default_ranges)
            {
                if (auto b = st.default_blocks.find(reinterpret_cast<void*>(va)); b != st.default_blocks.end() &&
                                                                                  b->second.vm)
                {
                    out.push_back({va, size});
                }
            }
            for (const auto& [base, flags] : st.virtual_flags)
            {
                if (isGraphicsMemory(flags))
                {
                    graphics.push_back(base);
                }
            }
        }
        nt::MemorySpace* mem = environment().memory;
        for (const uint64_t base : graphics)
        {
            uint64_t alloc_base = 0;
            uint64_t size = 0;
            if (mem && mem->allocationRange(base, alloc_base, size))
            {
                out.push_back({alloc_base, size});
            }
        }
        return out;
    }

    void xmemSetGpuAllocHook(void (*hook)(uint64_t va, uint64_t size)) noexcept
    {
        auto& st = state();
        std::lock_guard lock(st.mutex);
        st.gpu_alloc_hook = hook;
    }

    void xmemSetMappingChangeHook(void (*hook)(const XmemRange* ranges, size_t count)) noexcept
    {
        auto& st = state();
        std::lock_guard lock(st.mutex);
        st.mapping_change_hook = hook;
    }

    static bool aliasPages(uint64_t destination_va, std::span<const uint64_t> source_vas,
                           std::vector<XmemRange>& changed) noexcept
    {
        if (destination_va % kPhysicalPageSize != 0)
        {
            return false;
        }
        auto& st = state();
        std::lock_guard lock(st.mutex);
        if (!placeholderCoversLocked(st, destination_va, source_vas.size() * kPhysicalPageSize))
        {
            AME_LOG_WARN("xmem", "page mapping destination 0x%llX (%zu pages) is not inside an XMemVirtualAlloc "
                                 "MEM_64K_PAGES reservation",
                         static_cast<unsigned long long>(destination_va), source_vas.size());
            return false;
        }
        std::vector<uint64_t> pfns(source_vas.size());
        for (size_t i = 0; i < source_vas.size(); ++i)
        {
            if (source_vas[i] == 0)
            {
                if (st.null_page == 0)
                {
                    // One page outside the title's budget; GPU writes through null mappings land here.
                    const uint64_t page = st.next_page;
                    if (page >= kMaxPages || !ensureChunkLocked(st, page))
                    {
                        return false;
                    }
                    st.next_page = page + 1;
                    st.page_allocated[page] = 1;
                    st.null_page = page;
                }
                pfns[i] = st.null_page * kFramesPerPage;
                continue;
            }
            auto it = st.mapped_pages.find(source_vas[i] / kPhysicalPageSize);
            if (source_vas[i] % kPhysicalPageSize != 0 || it == st.mapped_pages.end())
            {
                AME_LOG_WARN("xmem", "page mapping source 0x%llX is not a mapped physical page",
                             static_cast<unsigned long long>(source_vas[i]));
                return false;
            }
            pfns[i] = it->second.page * kFramesPerPage;
        }
        // On the console the destination is GPU-only (its CPU protection may be PAGE_NOACCESS). Here the GPU reaches
        // it through the host mapping, so these views are always read/write.
        return mapPagesLocked(st, destination_va, pfns.size(), pfns.data(), changed,
                                platform::VmProt::read | platform::VmProt::write, false);
    }

    bool xmemAliasPages(uint64_t destination_va, std::span<const uint64_t> source_vas) noexcept
    {
        std::vector<XmemRange> changed;
        const bool ok = aliasPages(destination_va, source_vas, changed);
        // Pages mapped again to the page they showed keep their mapping and are not reported; after a failure any
        // page may have changed.
        if (!ok)
        {
            changed = {XmemRange{destination_va, source_vas.size() * kPhysicalPageSize}};
        }
        notifyMappingChanges(std::move(changed));
        if (ok && !source_vas.empty())
        {
            platform::WriteTracker::instance().registerRegion(destination_va, source_vas.size() * kPhysicalPageSize);
        }
        return ok;
    }

    void* xmemAlloc(size_t size, uint64_t attributes) noexcept
    {
        return hle_xmem_alloc(size, attributes);
    }

    void xmemFree(void* ptr, uint64_t attributes) noexcept
    {
        hle_xmem_free(ptr, attributes);
    }

    void* xmemAllocDefault(size_t size, uint64_t attributes) noexcept
    {
        return hle_xmem_alloc_default(size, attributes);
    }

    void xmemFreeDefault(void* ptr, uint64_t attributes) noexcept
    {
        hle_xmem_free_default(ptr, attributes);
    }

    void registerXmemExports(HleRegistry& reg)
    {
        constexpr std::string_view dll = "xmem.dll";
        reg.registerExport(dll, "XMemAlloc", entryAddr<&hle_xmem_alloc>());
        reg.registerExport(dll, "XMemAllocDefault", entryAddr<&hle_xmem_alloc_default>());
        reg.registerExport(dll, "XMemFree", entryAddr<&hle_xmem_free>());
        reg.registerExport(dll, "XMemFreeDefault", entryAddr<&hle_xmem_free_default>());
        reg.registerExport(dll, "XMemSetAllocationHooks", entryAddr<&hle_xmem_set_allocation_hooks>());
        reg.registerExport(dll, "XMemMakeTag", entryAddr<&hle_xmem_make_tag>());
        reg.registerExport(dll, "XMemPreallocateFreeSpace", entryAddr<&hle_xmem_preallocate_free_space>());
        reg.registerExport(dll, "XMemSetAllocationHysteresis", entryAddr<&hle_xmem_set_allocation_hysteresis>());
        reg.registerExport(dll, "XMemGetAllocationHysteresis", entryAddr<&hle_xmem_get_allocation_hysteresis>());
        reg.registerExport(dll, "XMemAllocatePhysicalPages", entryAddr<&hle_xmem_allocate_physical_pages>());
        reg.registerExport(dll, "XMemFreePhysicalPages", entryAddr<&hle_xmem_free_physical_pages>());
        reg.registerExport(dll, "XMemMapPhysicalPages", entryAddr<&hle_xmem_map_physical_pages>());
        reg.registerExport(dll, "XMemMapPhysicalPagesScatter", entryAddr<&hle_xmem_map_physical_pages_scatter>());
        reg.registerExport(dll, "XMemGetPhysicalMemoryLayout", entryAddr<&hle_xmem_get_physical_memory_layout>());
        reg.registerExport(dll, "XMemVirtualAlloc", entryAddr<&hle_xmem_virtual_alloc>());
        reg.registerExport(dll, "XMemVirtualQuery", entryAddr<&hle_xmem_virtual_query>());
        reg.registerExport(dll, "XMemTransferMemory", entryAddr<&hle_xmem_transfer_memory>());
        reg.registerExport(dll, "XMemGetWorkingSetStatistics", entryAddr<&hle_xmem_get_working_set_statistics>());
        reg.registerExport(dll, "XMemIsToolsMemAvailable", entryAddr<&hle_xmem_is_tools_mem_available>());
    }
} // namespace ame::xbox
