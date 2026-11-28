#include "nt/memory_space.hpp"
#include "common/mem_stats.hpp"
#include "common/types.hpp"

#include <algorithm>
#include <cstddef>

namespace ame::nt
{
    namespace
    {
        int64_t committedBytes(const std::vector<uint32_t>& states, size_t first, size_t count) noexcept
        {
            int64_t pages = 0;
            for (size_t i = first; i < first + count && i < states.size(); ++i)
            {
                pages += states[i] == kMemCommit ? 1 : 0;
            }
            return pages * static_cast<int64_t>(kPageSize);
        }

        // Accounts pages leaving the address space: decommitted or released private pages, or a whole view.
        // `whole` drops the allocation from the object count.
        void accountRelease(bool shared, uint64_t size, int64_t committed, bool whole) noexcept
        {
            if (shared)
            {
                mem_stats::sub(mem_stats::Category::guest_views, static_cast<int64_t>(size));
            }
            else
            {
                mem_stats::sub(mem_stats::Category::guest_private, committed, whole ? 1 : 0);
            }
        }
    } // namespace

    MemorySpace::~MemorySpace()
    {
        std::lock_guard lock(mutex_);
        for (const auto& [base, region] : vads_)
        {
            releaseHostLocked(region);
        }
        vads_.clear();
    }

    void MemorySpace::releaseHostLocked(const Vad& region) noexcept
    {
        if (region.shared)
        {
            platform::vmUnmapView(reinterpret_cast<void*>(region.base), region.size);
        }
        else
        {
            platform::vmRelease(reinterpret_cast<void*>(region.base), region.size);
        }
    }

    platform::VmProt MemorySpace::ntToHostProt(uint32_t nt_prot) noexcept
    {
        const uint32_t base = nt_prot & 0xFF;
        switch (base)
        {
        case kPageReadOnly: return platform::VmProt::read;
        case kPageReadWrite:
        case kPageWriteCopy: return platform::VmProt::read | platform::VmProt::write;
        case kPageExecute: return platform::VmProt::exec;
        case kPageExecuteRead: return platform::VmProt::read | platform::VmProt::exec;
        case kPageExecuteReadWrite:
        case kPageExecuteWriteCopy:
            return platform::VmProt::read | platform::VmProt::write | platform::VmProt::exec;
        case kPageNoAccess:
        default: return platform::VmProt::none;
        }
    }

    Ntstatus MemorySpace::allocate(uint64_t& base_address, uint64_t& region_size, uint32_t alloc_type, uint32_t protect)
    {
        if (region_size == 0)
        {
            return kStatusInvalidParameter;
        }

        const bool want_reserve = (alloc_type & kMemReserve) != 0;
        const bool want_commit = (alloc_type & kMemCommit) != 0;
        if (!want_reserve && !want_commit)
        {
            return kStatusInvalidParameter;
        }

        std::lock_guard lock(mutex_);

        if (want_reserve || base_address == 0)
        {
            const uint64_t aligned_size = alignUp(region_size, kPageSize);
            void* hint = reinterpret_cast<void*>(alignDown(base_address, kAllocGranularity));
            const bool exact = (base_address != 0);

            // Windows hands out reservations on 64 KiB boundaries; RtlHeap/segment heap rely on it.
            void* mapped = exact ? platform::vmReserve(hint, aligned_size, true)
                                 : platform::vmReserveAligned(aligned_size, kAllocGranularity);
            if (!mapped)
            {
                return exact ? kStatusConflictingAddresses : kStatusNoMemory;
            }

            return finishReservationLocked(mapped, aligned_size, want_commit, protect, base_address, region_size);
        }

        // Commit inside an existing reservation.
        const uint64_t aligned_base = alignDown(base_address, kPageSize);
        const uint64_t aligned_end = alignUp(base_address + region_size, kPageSize);
        const uint64_t aligned_size = aligned_end - aligned_base;

        auto it = vads_.upper_bound(aligned_base);
        if (it == vads_.begin())
        {
            return kStatusInvalidParameter;
        }
        --it;
        if (aligned_end > it->second.base + it->second.size)
        {
            return kStatusInvalidParameter;
        }

        if (!platform::vmCommit(reinterpret_cast<void*>(aligned_base), aligned_size, ntToHostProt(protect)))
        {
            return kStatusNoMemory;
        }

        const size_t first_page = static_cast<size_t>((aligned_base - it->second.base) / kPageSize);
        const size_t page_count = static_cast<size_t>(aligned_size / kPageSize);
        if (!it->second.shared)
        {
            mem_stats::add(mem_stats::Category::guest_private,
                           static_cast<int64_t>(aligned_size) -
                               committedBytes(it->second.page_states, first_page, page_count),
                           0);
        }
        for (size_t i = 0; i < page_count; ++i)
        {
            it->second.page_states[first_page + i] = kMemCommit;
            it->second.page_protects[first_page + i] = protect;
        }
        base_address = aligned_base;
        region_size = aligned_size;
        return kStatusSuccess;
    }

    Ntstatus MemorySpace::finishReservationLocked(void* mapped, uint64_t size, bool commit, uint32_t protect,
                                                     uint64_t& base_address, uint64_t& region_size)
    {
        if (commit && !platform::vmCommit(mapped, static_cast<size_t>(size), ntToHostProt(protect)))
        {
            platform::vmRelease(mapped, static_cast<size_t>(size));
            return kStatusNoMemory;
        }

        Vad entry{};
        entry.base = reinterpret_cast<uint64_t>(mapped);
        entry.size = size;
        entry.initial_protect = protect;
        const size_t num_pages = static_cast<size_t>(size / kPageSize);
        entry.page_protects.assign(num_pages, commit ? protect : kPageNoAccess);
        entry.page_states.assign(num_pages, commit ? kMemCommit : kMemReserve);
        base_address = entry.base;
        region_size = size;
        vads_[entry.base] = std::move(entry);
        mem_stats::add(mem_stats::Category::guest_private, commit ? static_cast<int64_t>(size) : 0);
        return kStatusSuccess;
    }

    Ntstatus MemorySpace::allocateConstrained(uint64_t& base_address, uint64_t& region_size, uint32_t alloc_type,
                                                uint32_t protect, uint64_t lowest, uint64_t highest, uint64_t alignment)
    {
        if (alignment == 0)
        {
            alignment = kAllocGranularity;
        }
        if (base_address != 0 || (lowest == 0 && highest == 0 && alignment == kAllocGranularity))
        {
            return allocate(base_address, region_size, alloc_type, protect);
        }
        if (region_size == 0 || (alignment & (alignment - 1)) != 0 || (alloc_type & (kMemReserve | kMemCommit)) == 0)
        {
            return kStatusInvalidParameter;
        }

        const uint64_t size = alignUp(region_size, kPageSize);
        const bool commit = (alloc_type & kMemCommit) != 0;
        std::lock_guard lock(mutex_);
        if (highest == 0)
        {
            void* mapped = platform::vmReserveAligned(static_cast<size_t>(size), static_cast<size_t>(alignment));
            if (!mapped)
            {
                return kStatusNoMemory;
            }
            if (reinterpret_cast<uint64_t>(mapped) < lowest)
            {
                platform::vmRelease(mapped, static_cast<size_t>(size));
                return kStatusNoMemory;
            }
            return finishReservationLocked(mapped, size, commit, protect, base_address, region_size);
        }

        // Bounded request: probe aligned candidates bottom-up with exact (no-replace) reservations.
        const uint64_t step = std::max<uint64_t>(alignment, alignUp(size, kAllocGranularity));
        uint64_t candidate = alignUp(std::max<uint64_t>(lowest, kAllocGranularity), alignment);
        for (int attempt = 0; attempt < 4096 && candidate + size - 1 <= highest; ++attempt, candidate += step)
        {
            if (void* mapped = platform::vmReserve(reinterpret_cast<void*>(candidate), static_cast<size_t>(size), true))
            {
                return finishReservationLocked(mapped, size, commit, protect, base_address, region_size);
            }
        }
        return kStatusNoMemory;
    }

    Ntstatus MemorySpace::free(uint64_t& base_address, uint64_t& region_size, uint32_t free_type)
    {
        std::lock_guard lock(mutex_);
        const uint64_t aligned_base = alignDown(base_address, kPageSize);
        auto it = vads_.upper_bound(aligned_base);
        if (it == vads_.begin())
        {
            return kStatusInvalidParameter;
        }
        --it;
        if (aligned_base < it->second.base || aligned_base >= it->second.base + it->second.size)
        {
            return kStatusInvalidParameter;
        }

        if (it->second.type != kMemPrivate)
        {
            return kStatusUnableToDeleteSection;
        }

        if ((free_type & kMemRelease) != 0)
        {
            const uint64_t vad_base = it->second.base;
            const uint64_t vad_end = vad_base + it->second.size;
            if (region_size == 0)
            {
                // A zero size releases the whole allocation and must name its base.
                if (aligned_base != vad_base)
                {
                    return kStatusInvalidParameter;
                }
                platform::vmRelease(reinterpret_cast<void*>(vad_base), it->second.size);
                accountRelease(false, it->second.size,
                                committedBytes(it->second.page_states, 0, it->second.page_states.size()), true);
                vads_.erase(it);
                base_address = vad_base;
                region_size = vad_end - vad_base;
                return kStatusSuccess;
            }

            // Partial release (RtlHeap / RtlSecMem trim reservations this way): split the VAD around the hole.
            const uint64_t rel_end = alignUp(base_address + region_size, kPageSize);
            if (rel_end > vad_end)
            {
                return kStatusInvalidParameter;
            }
            if (aligned_base == vad_base && rel_end == vad_end)
            {
                platform::vmRelease(reinterpret_cast<void*>(vad_base), it->second.size);
                accountRelease(false, it->second.size,
                                committedBytes(it->second.page_states, 0, it->second.page_states.size()), true);
                vads_.erase(it);
            }
            else
            {
                platform::vmRelease(reinterpret_cast<void*>(aligned_base), rel_end - aligned_base);
                accountRelease(false, rel_end - aligned_base,
                                committedBytes(it->second.page_states,
                                                static_cast<size_t>((aligned_base - vad_base) / kPageSize),
                                                static_cast<size_t>((rel_end - aligned_base) / kPageSize)),
                                false);
                Vad original = std::move(it->second);
                vads_.erase(it);
                auto make_piece = [&](uint64_t piece_base, uint64_t piece_end) {
                    if (piece_end <= piece_base)
                    {
                        return;
                    }
                    const size_t first = static_cast<size_t>((piece_base - original.base) / kPageSize);
                    const size_t count = static_cast<size_t>((piece_end - piece_base) / kPageSize);
                    Vad piece{};
                    piece.base = piece_base;
                    piece.size = piece_end - piece_base;
                    piece.initial_protect = original.initial_protect;
                    piece.type = original.type;
                    piece.page_protects.assign(original.page_protects.begin() + static_cast<ptrdiff_t>(first),
                                               original.page_protects.begin() + static_cast<ptrdiff_t>(first + count));
                    piece.page_states.assign(original.page_states.begin() + static_cast<ptrdiff_t>(first),
                                             original.page_states.begin() + static_cast<ptrdiff_t>(first + count));
                    vads_[piece_base] = std::move(piece);
                };
                make_piece(vad_base, aligned_base);
                make_piece(rel_end, vad_end);
                if (aligned_base > vad_base && rel_end < vad_end)
                {
                    mem_stats::add(mem_stats::Category::guest_private, 0); // split in two
                }
            }
            base_address = aligned_base;
            region_size = rel_end - aligned_base;
            return kStatusSuccess;
        }

        if ((free_type & kMemDecommit) != 0)
        {
            const uint64_t size = (region_size == 0) ? (it->second.base + it->second.size - aligned_base)
                                                     : alignUp(region_size, kPageSize);
            if (aligned_base + size > it->second.base + it->second.size)
            {
                return kStatusInvalidParameter;
            }
            platform::vmDecommit(reinterpret_cast<void*>(aligned_base), size);
            const size_t first_page = static_cast<size_t>((aligned_base - it->second.base) / kPageSize);
            const size_t page_count = static_cast<size_t>(size / kPageSize);
            accountRelease(false, size, committedBytes(it->second.page_states, first_page, page_count), false);
            for (size_t i = 0; i < page_count; ++i)
            {
                it->second.page_states[first_page + i] = kMemReserve;
                it->second.page_protects[first_page + i] = kPageNoAccess;
            }
            base_address = aligned_base;
            region_size = size;
            return kStatusSuccess;
        }

        return kStatusInvalidParameter;
    }

    Ntstatus MemorySpace::protect(uint64_t& base_address, uint64_t& region_size, uint32_t new_protect, uint32_t& old_protect)
    {
        if (region_size == 0)
        {
            return kStatusInvalidParameter;
        }
        std::lock_guard lock(mutex_);
        const uint64_t aligned_base = alignDown(base_address, kPageSize);
        const uint64_t aligned_size = alignUp(base_address + region_size, kPageSize) - aligned_base;

        auto it = vads_.upper_bound(aligned_base);
        if (it == vads_.begin())
        {
            return kStatusInvalidParameter;
        }
        --it;
        if (aligned_base + aligned_size > it->second.base + it->second.size)
        {
            return kStatusInvalidParameter;
        }

        const size_t first_page = static_cast<size_t>((aligned_base - it->second.base) / kPageSize);
        const size_t page_count = static_cast<size_t>(aligned_size / kPageSize);
        old_protect = it->second.page_protects[first_page];
        if (!platform::vmProtect(reinterpret_cast<void*>(aligned_base), aligned_size, ntToHostProt(new_protect)))
        {
            return kStatusAccessDenied;
        }
        for (size_t i = 0; i < page_count; ++i)
        {
            it->second.page_protects[first_page + i] = new_protect;
        }
        base_address = aligned_base;
        region_size = aligned_size;
        return kStatusSuccess;
    }

    Ntstatus MemorySpace::query(uint64_t address, MemoryBasicInformation& out_info) const
    {
        std::lock_guard lock(mutex_);
        out_info = {};
        const uint64_t page = alignDown(address, kPageSize);
        auto it = vads_.upper_bound(page);
        if (it != vads_.begin())
        {
            --it;
            if (page >= it->second.base && page < it->second.base + it->second.size)
            {
                const size_t start_idx = static_cast<size_t>((page - it->second.base) / kPageSize);
                const uint32_t prot = it->second.page_protects[start_idx];
                const uint32_t state = it->second.page_states[start_idx];
                size_t end_idx = start_idx + 1;
                while (end_idx < it->second.page_protects.size() &&
                       it->second.page_protects[end_idx] == prot &&
                       it->second.page_states[end_idx] == state)
                {
                    ++end_idx;
                }

                out_info.base_address = page;
                out_info.allocation_base = it->second.base;
                out_info.allocation_protect = it->second.initial_protect;
                out_info.region_size = static_cast<uint64_t>(end_idx - start_idx) * kPageSize;
                out_info.state = state;
                out_info.protect = prot;
                out_info.type = it->second.type;
                return kStatusSuccess;
            }
        }
        out_info.base_address = page;
        out_info.state = kMemFree;
        out_info.protect = kPageNoAccess;
        return kStatusSuccess;
    }

    Ntstatus MemorySpace::mapShared(platform::VmSectionHandle section, uint64_t offset, uint64_t& base_address,
                                      uint64_t size, bool commit, uint32_t protect, uint32_t mem_type,
                                      bool copy_on_write)
    {
        if (size == 0)
        {
            return kStatusInvalidParameter;
        }
        const uint64_t aligned_size = alignUp(size, kPageSize);
        const bool exact = base_address != 0;
        void* hint = exact ? reinterpret_cast<void*>(alignDown(base_address, kAllocGranularity)) : nullptr;
        if (!exact)
        {
            // Pick a 64 KiB aligned hole, then place the view on it.
            hint = platform::vmReserveAligned(static_cast<size_t>(aligned_size), kAllocGranularity);
            if (!hint)
            {
                return kStatusNoMemory;
            }
            platform::vmRelease(hint, static_cast<size_t>(aligned_size));
        }

        std::lock_guard lock(mutex_);
        const auto host_prot = commit ? ntToHostProt(protect) : platform::VmProt::none;
        void* mapped = platform::vmMapView(section, offset, static_cast<size_t>(aligned_size), hint,
                                             exact ? platform::VmPlacement::exact : platform::VmPlacement::anywhere,
                                             host_prot, copy_on_write);
        if (!mapped)
        {
            return exact ? kStatusConflictingAddresses : kStatusNoMemory;
        }

        Vad entry{};
        entry.base = reinterpret_cast<uint64_t>(mapped);
        entry.size = aligned_size;
        entry.initial_protect = protect;
        entry.type = mem_type;
        entry.shared = true;
        const size_t num_pages = static_cast<size_t>(aligned_size / kPageSize);
        entry.page_protects.assign(num_pages, commit ? protect : kPageNoAccess);
        entry.page_states.assign(num_pages, commit ? kMemCommit : kMemReserve);
        base_address = entry.base;
        vads_[entry.base] = std::move(entry);
        mem_stats::add(mem_stats::Category::guest_views, static_cast<int64_t>(aligned_size));
        return kStatusSuccess;
    }

    Ntstatus MemorySpace::unmapView(uint64_t address, uint64_t& out_base, uint64_t& out_size)
    {
        std::lock_guard lock(mutex_);
        auto it = vads_.upper_bound(address);
        if (it == vads_.begin())
        {
            return kStatusNotMappedView;
        }
        --it;
        if (address < it->second.base || address >= it->second.base + it->second.size)
        {
            return kStatusNotMappedView;
        }
        out_base = it->second.base;
        out_size = it->second.size;
        accountRelease(it->second.shared, it->second.size,
                        committedBytes(it->second.page_states, 0, it->second.page_states.size()), true);
        releaseHostLocked(it->second);
        vads_.erase(it);
        return kStatusSuccess;
    }

    bool MemorySpace::setRegionType(uint64_t base, uint32_t mem_type)
    {
        std::lock_guard lock(mutex_);
        auto it = vads_.find(base);
        if (it == vads_.end())
        {
            return false;
        }
        it->second.type = mem_type;
        return true;
    }
} // namespace ame::nt
