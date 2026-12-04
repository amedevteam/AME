#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <vector>

namespace ame
{
    struct Interval
    {
        uint64_t start{0};
        uint64_t end{0};
    };

    // Disjoint [start, end) intervals in a balanced tree keyed by start; touching intervals merge, so neighbours are
    // always separated by a gap.
    class IntervalSet
    {
        // The first interval ending after `addr`: the one holding it, else the next one.
        template <typename Map>
        static auto firstEndingAfter(Map& map, uint64_t addr) noexcept
        {
            auto it = map.upper_bound(addr);
            if (it != map.begin())
            {
                const auto prev = std::prev(it);
                if (prev->second > addr)
                {
                    return prev;
                }
            }
            return it;
        }

      public:
        // False when [start, end) was already covered.
        bool insert(uint64_t start, uint64_t end)
        {
            if (end <= start)
            {
                return false;
            }
            // From the first interval ending at or after `start`: touching intervals merge.
            auto it = start > 0 ? firstEndingAfter(map_, start - 1) : map_.begin();
            if (it != map_.end() && it->first <= start && it->second >= end)
            {
                return false;
            }
            uint64_t new_start = start;
            uint64_t new_end = end;
            auto merge_end = it;
            while (merge_end != map_.end() && merge_end->first <= new_end)
            {
                new_start = std::min(new_start, merge_end->first);
                new_end = std::max(new_end, merge_end->second);
                ++merge_end;
            }
            if (it != merge_end && it->first == new_start)
            {
                it->second = new_end;
                map_.erase(std::next(it), merge_end);
            }
            else
            {
                map_.emplace_hint(map_.erase(it, merge_end), new_start, new_end);
            }
            return true;
        }

        // False when nothing of [start, end) was in the set.
        bool subtract(uint64_t start, uint64_t end)
        {
            if (end <= start)
            {
                return false;
            }
            auto it = firstEndingAfter(map_, start);
            if (it == map_.end() || it->first >= end)
            {
                return false;
            }
            if (it->first < start && it->second > end)
            {
                const uint64_t tail_end = it->second;
                it->second = start;
                map_.emplace_hint(std::next(it), end, tail_end);
                return true;
            }
            if (it->first < start)
            {
                it->second = start;
                ++it;
            }
            auto erase_end = it;
            while (erase_end != map_.end() && erase_end->second <= end)
            {
                ++erase_end;
            }
            if (erase_end != map_.end() && erase_end->first < end)
            {
                // The key is the start, so the clipped tail is a new node.
                const uint64_t tail_end = erase_end->second;
                map_.emplace_hint(map_.erase(it, std::next(erase_end)), end, tail_end);
                return true;
            }
            map_.erase(it, erase_end);
            return true;
        }

        // Whether one interval covers all of [start, end).
        bool contains(uint64_t start, uint64_t end) const noexcept
        {
            if (end <= start)
            {
                return false;
            }
            auto it = map_.upper_bound(start);
            if (it == map_.begin())
            {
                return false;
            }
            --it;
            return it->second >= end;
        }

        bool intersects(uint64_t start, uint64_t end) const noexcept
        {
            if (end <= start)
            {
                return false;
            }
            const auto it = firstEndingAfter(map_, start);
            return it != map_.end() && it->first < end;
        }

        // How much of [start, end) the set covers.
        uint64_t coveredLength(uint64_t start, uint64_t end) const noexcept
        {
            uint64_t covered = 0;
            if (end <= start)
            {
                return covered;
            }
            for (auto it = firstEndingAfter(map_, start); it != map_.end() && it->first < end; ++it)
            {
                covered += std::min(it->second, end) - std::max(it->first, start);
            }
            return covered;
        }

        // The end of the interval holding `addr`, or `addr` when none does.
        uint64_t endOfIntervalAt(uint64_t addr) const noexcept
        {
            auto it = map_.upper_bound(addr);
            if (it == map_.begin())
            {
                return addr;
            }
            --it;
            return it->second > addr ? it->second : addr;
        }

        // Appends the parts of the set inside [start, end), in order.
        void intersect(uint64_t start, uint64_t end, std::vector<Interval>& out) const
        {
            if (end <= start)
            {
                return;
            }
            for (auto it = firstEndingAfter(map_, start); it != map_.end() && it->first < end; ++it)
            {
                const uint64_t lo = std::max(it->first, start);
                const uint64_t hi = std::min(it->second, end);
                if (hi > lo)
                {
                    out.push_back({lo, hi});
                }
            }
        }

        template <typename Fn>
        void forEach(Fn&& fn) const
        {
            for (const auto& [start, end] : map_)
            {
                fn(Interval{start, end});
            }
        }

        size_t size() const noexcept { return map_.size(); }
        bool empty() const noexcept { return map_.empty(); }
        void clear() noexcept { map_.clear(); }

      private:
        std::map<uint64_t, uint64_t> map_{};
    };
} // namespace ame
