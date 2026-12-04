#pragma once

// Guest memory that raw 64-bit addresses stored in memory can reach, tracked in 64 MiB cells.
//
// Programs store pointers in memory and dereference them (XboxBvhBuilder's init kernel writes each BLAS header
// through a list of header addresses), so the address table must cover guest memory no descriptor names. Cells are
// noted where pointers can lead: root descriptors (with the allocation around them) and the GPU-visible memory the
// title allocates. Address-table writes cover the dirty parts of noted cells (VkBackend::cover): a newly noted cell
// is dirty as a whole, and later only what changed in it: page mapping changes, and imports of committed memory
// retired over it.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <iterator>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

namespace ame::xbox::d3d12::raw_cells
{
    constexpr uint64_t kCellBytes = 64ull << 20;
    constexpr uint64_t kPageBytes = 64ull << 10;
    // A reservation noted as a whole is capped here (the title's page pools reach several GiB).
    constexpr uint64_t kMaxRegionBytes = 4ull << 30;

    constexpr uint64_t cellOf(uint64_t va) noexcept
    {
        return va & ~(kCellBytes - 1u);
    }

    using Range = std::pair<uint64_t, uint64_t>; // base, size

    // Sorts and merges overlapping or adjacent ranges in place.
    inline void mergeRanges(std::vector<Range>& ranges)
    {
        std::sort(ranges.begin(), ranges.end());
        size_t out = 0;
        for (const Range& r : ranges)
        {
            if (r.second == 0)
            {
                continue;
            }
            if (out != 0 && r.first <= ranges[out - 1].first + ranges[out - 1].second)
            {
                Range& last = ranges[out - 1];
                last.second = std::max(last.first + last.second, r.first + r.second) - last.first;
            }
            else
            {
                ranges[out++] = r;
            }
        }
        ranges.resize(out);
    }

    // The cells of one device. Its mutex is a leaf: xmem's allocation and mapping hooks note cells from guest
    // threads that may already hold the device lock (XMemAlloc from inside a d3d12 call, through the title's
    // allocation hooks), so nothing else is ever taken or called while it is held. Address-table writes compare
    // generation() with the one they last covered.
    class CellSet
    {
      public:
        // Notes the cells [va, va + size) touches; true (and a new generation) when one was new. A new cell is
        // dirty as a whole.
        bool note(uint64_t va, uint64_t size)
        {
            std::lock_guard lock(mutex_);
            if (size == 0 || va > UINT64_MAX - size)
            {
                return false;
            }
            bool added = false;
            for (uint64_t c = cellOf(va); c < va + size; c += kCellBytes)
            {
                if (cells_.insert(c).second)
                {
                    dirty_.emplace_back(c, kCellBytes);
                    added = true;
                }
                if (c > UINT64_MAX - kCellBytes)
                {
                    break;
                }
            }
            if (added)
            {
                generation_.fetch_add(1, std::memory_order_release);
            }
            return added;
        }

        // [va, va + size) changed (pages mapped or unmapped, imports over it retired): its part inside noted cells
        // is dirty, with a new generation when there is such a part.
        void changed(uint64_t va, uint64_t size)
        {
            std::lock_guard lock(mutex_);
            if (size == 0 || va > UINT64_MAX - size)
            {
                return;
            }
            const uint64_t end = va + size;
            bool any = false;
            for (auto it = cells_.lower_bound(cellOf(va)); it != cells_.end() && *it < end; ++it)
            {
                const uint64_t from = std::max(va, *it);
                const uint64_t to = std::min(end, *it + kCellBytes);
                dirty_.emplace_back(from, to - from);
                any = true;
            }
            if (any)
            {
                generation_.fetch_add(1, std::memory_order_release);
            }
        }

        // Ranges to cover again at the next pass, without a new generation (an import that failed: the next
        // generation change retries it rather than every table write).
        void retryLater(const std::vector<Range>& ranges)
        {
            std::lock_guard lock(mutex_);
            dirty_.insert(dirty_.end(), ranges.begin(), ranges.end());
        }

        // The dirty ranges, merged; clean afterwards.
        std::vector<Range> takeDirty()
        {
            std::vector<Range> out;
            {
                std::lock_guard lock(mutex_);
                out.swap(dirty_);
            }
            mergeRanges(out);
            return out;
        }

        bool contains(uint64_t va) const
        {
            std::lock_guard lock(mutex_);
            return cells_.contains(cellOf(va));
        }

        uint64_t generation() const noexcept
        {
            return generation_.load(std::memory_order_acquire);
        }

      private:
        mutable std::mutex mutex_{};
        std::set<uint64_t> cells_{};
        std::vector<Range> dirty_{};
        std::atomic<uint64_t> generation_{0};
    };
} // namespace ame::xbox::d3d12::raw_cells
