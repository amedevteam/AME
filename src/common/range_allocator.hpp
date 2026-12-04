#pragma once

#include "common/interval_set.hpp"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <vector>

namespace ame
{
    // Ranges of a fixed-size block (a VkDeviceMemory suballocated by offset). Best fit: a range goes into the free
    // gap it leaves least of, so large gaps stay whole for large requests; freed ranges merge with free neighbours.
    // Not thread-safe; the owner's lock covers it.
    class RangeAllocator
    {
      public:
        explicit RangeAllocator(uint64_t size) : size_(size), free_bytes_(size)
        {
            if (size != 0)
            {
                free_.push_back({0, size});
            }
        }

        // The offset of `size` bytes aligned to `alignment` (a power of two), or none when no gap holds them.
        std::optional<uint64_t> allocate(uint64_t size, uint64_t alignment)
        {
            if (size == 0 || size > free_bytes_)
            {
                return std::nullopt;
            }
            alignment = std::max<uint64_t>(alignment, 1u);
            auto best = free_.end();
            uint64_t best_offset = 0;
            uint64_t best_left = UINT64_MAX;
            for (auto it = free_.begin(); it != free_.end(); ++it)
            {
                const uint64_t offset = (it->start + alignment - 1) & ~(alignment - 1);
                if (offset >= it->end || it->end - offset < size)
                {
                    continue;
                }
                const uint64_t left = (it->end - it->start) - size;
                if (left < best_left)
                {
                    best = it;
                    best_offset = offset;
                    best_left = left;
                    if (left == 0)
                    {
                        break;
                    }
                }
            }
            if (best == free_.end())
            {
                return std::nullopt;
            }
            const uint64_t end = best_offset + size;
            if (best_offset > best->start && end < best->end)
            {
                const uint64_t tail = best->end;
                best->end = best_offset;
                free_.insert(std::next(best), Interval{end, tail});
            }
            else if (best_offset > best->start)
            {
                best->end = best_offset;
            }
            else if (end < best->end)
            {
                best->start = end;
            }
            else
            {
                free_.erase(best);
            }
            free_bytes_ -= size;
            ++live_;
            return best_offset;
        }

        // Gives back a range allocate() returned. False (and nothing changes) when it is not inside the block or
        // overlaps free space, as a second free of it would.
        bool free(uint64_t offset, uint64_t size)
        {
            if (size == 0 || offset > size_ || size > size_ - offset || live_ == 0)
            {
                return false;
            }
            const uint64_t end = offset + size;
            auto it = std::lower_bound(free_.begin(), free_.end(), offset,
                                       [](const Interval& r, uint64_t off) { return r.start < off; });
            const bool after_prev = it == free_.begin() || std::prev(it)->end <= offset;
            const bool before_next = it == free_.end() || end <= it->start;
            if (!after_prev || !before_next)
            {
                return false;
            }
            const bool merge_prev = it != free_.begin() && std::prev(it)->end == offset;
            const bool merge_next = it != free_.end() && it->start == end;
            if (merge_prev && merge_next)
            {
                std::prev(it)->end = it->end;
                free_.erase(it);
            }
            else if (merge_prev)
            {
                std::prev(it)->end = end;
            }
            else if (merge_next)
            {
                it->start = offset;
            }
            else
            {
                free_.insert(it, Interval{offset, end});
            }
            free_bytes_ += size;
            --live_;
            return true;
        }

        uint64_t size() const noexcept { return size_; }
        uint64_t freeBytes() const noexcept { return free_bytes_; }
        uint32_t live() const noexcept { return live_; }
        bool empty() const noexcept { return live_ == 0; }
        uint64_t largestFree() const noexcept
        {
            uint64_t largest = 0;
            for (const Interval& r : free_)
            {
                largest = std::max(largest, r.end - r.start);
            }
            return largest;
        }
        // Free gaps by offset, disjoint and never touching.
        const std::vector<Interval>& freeRanges() const noexcept { return free_; }

      private:
        uint64_t size_{0};
        uint64_t free_bytes_{0};
        uint32_t live_{0};
        std::vector<Interval> free_{};
    };
} // namespace ame
