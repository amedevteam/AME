#include "platform/host_write_tracker.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace ame::platform
{
    const char* writeTrackingName(WriteTracking mode) noexcept
    {
        switch (mode)
        {
        case WriteTracking::none:
            return "none";
        case WriteTracking::uffd_wp:
            return "userfaultfd write protection";
        case WriteTracking::soft_dirty:
            return "soft-dirty bits";
        case WriteTracking::write_watch:
            return "write watches";
        case WriteTracking::guard_pages:
            return "guard pages";
        }
        return "unknown";
    }

    WriteTracker& WriteTracker::instance()
    {
        static WriteTracker tracker;
        return tracker;
    }

    WriteTracker::WriteTracker() : mode_(write_tracker_os::init()) {}

    std::vector<WriteRange> WriteTracker::normalizeRanges(std::span<const WriteRange> ranges, uint64_t page,
                                                          bool merge_adjacent)
    {
        std::vector<WriteRange> out;
        out.reserve(ranges.size());
        for (const WriteRange& r : ranges)
        {
            if (r.size == 0 || r.addr > UINT64_MAX - r.size)
            {
                continue;
            }
            const uint64_t raw_end = r.addr + r.size;
            if (raw_end > UINT64_MAX - (page - 1))
            {
                continue;
            }
            const uint64_t begin = r.addr & ~(page - 1);
            const uint64_t end = (raw_end + page - 1) & ~(page - 1);
            if (end <= begin)
            {
                continue;
            }
            out.push_back({begin, end - begin});
        }
        if (out.empty())
        {
            return out;
        }
        // Sort and coalesce overlapping ranges (and adjacent ranges in uffd_wp mode) so multi-mip and physical
        // alias watches execute minimal ioctls and produce minimal entries in the spatial index.
        std::sort(out.begin(), out.end(),
                  [](const WriteRange& a, const WriteRange& b) { return a.addr < b.addr; });
        size_t out_n = 0;
        for (size_t i = 0; i < out.size(); ++i)
        {
            const WriteRange& cur = out[i];
            if (out_n > 0)
            {
                WriteRange& prev = out[out_n - 1];
                const uint64_t prev_end = prev.addr + prev.size;
                if (merge_adjacent ? (cur.addr <= prev_end) : (cur.addr < prev_end))
                {
                    const uint64_t cur_end = cur.addr + cur.size;
                    if (cur_end > prev_end)
                    {
                        prev.size = cur_end - prev.addr;
                    }
                    continue;
                }
            }
            out[out_n++] = cur;
        }
        out.resize(out_n);
        return out;
    }

    bool WriteTracker::insertInterval(std::vector<Interval>& list, uint64_t start, uint64_t end)
    {
        if (end <= start)
        {
            return false;
        }
        auto it = std::lower_bound(list.begin(), list.end(), start,
                                   [](const Interval& iv, uint64_t val) { return iv.end < val; });
        if (it != list.end() && it->start <= start && it->end >= end)
        {
            return false;
        }
        uint64_t new_start = start;
        uint64_t new_end = end;
        auto merge_end = it;
        while (merge_end != list.end() && merge_end->start <= new_end)
        {
            new_start = std::min(new_start, merge_end->start);
            new_end = std::max(new_end, merge_end->end);
            ++merge_end;
        }
        if (it == merge_end)
        {
            list.insert(it, {new_start, new_end});
        }
        else
        {
            *it = {new_start, new_end};
            list.erase(it + 1, merge_end);
        }
        return true;
    }

    bool WriteTracker::subtractInterval(std::vector<Interval>& list, uint64_t start, uint64_t end)
    {
        if (end <= start)
        {
            return false;
        }
        auto it = std::lower_bound(list.begin(), list.end(), start,
                                   [](const Interval& iv, uint64_t val) { return iv.end <= val; });
        if (it == list.end() || it->start >= end)
        {
            return false;
        }
        if (it->start < start && it->end > end)
        {
            const uint64_t tail_end = it->end;
            it->end = start;
            list.insert(it + 1, {end, tail_end});
            return true;
        }
        if (it->start < start)
        {
            it->end = start;
            ++it;
        }
        auto erase_end = it;
        while (erase_end != list.end() && erase_end->end <= end)
        {
            ++erase_end;
        }
        if (erase_end != list.end() && erase_end->start < end)
        {
            erase_end->start = end;
        }
        list.erase(it, erase_end);
        return true;
    }

    bool WriteTracker::containsInterval(const std::vector<Interval>& list, uint64_t start, uint64_t end) noexcept
    {
        if (end <= start)
        {
            return false;
        }
        const auto it = std::lower_bound(list.begin(), list.end(), end,
                                         [](const Interval& iv, uint64_t val) { return iv.end < val; });
        return it != list.end() && it->start <= start;
    }

    bool WriteTracker::intersectsInterval(const std::vector<Interval>& list, uint64_t start, uint64_t end) noexcept
    {
        if (end <= start)
        {
            return false;
        }
        const auto it = std::lower_bound(list.begin(), list.end(), start,
                                         [](const Interval& iv, uint64_t val) { return iv.end <= val; });
        return it != list.end() && it->start < end;
    }

    void WriteTracker::intersectIntervals(const std::vector<Interval>& list, uint64_t start, uint64_t end,
                                          std::vector<Interval>& out)
    {
        if (end <= start)
        {
            return;
        }
        auto it = std::lower_bound(list.begin(), list.end(), start,
                                   [](const Interval& iv, uint64_t val) { return iv.end <= val; });
        while (it != list.end() && it->start < end)
        {
            const uint64_t lo = std::max(it->start, start);
            const uint64_t hi = std::min(it->end, end);
            if (hi > lo)
            {
                out.push_back({lo, hi});
            }
            ++it;
        }
    }

    template <typename Fn>
    void WriteTracker::forEachOverlappingEntryLocked(uint64_t start, uint64_t end, Fn&& fn) const
    {
        if (end <= start)
        {
            return;
        }
        const uint64_t first_bucket = start >> kBucketShift;
        const uint64_t last_bucket = (end - 1) >> kBucketShift;
        const uint64_t num_buckets = last_bucket - first_bucket + 1;
        if (num_buckets <= buckets_.size())
        {
            for (uint64_t b = first_bucket; b <= last_bucket; ++b)
            {
                const auto it = buckets_.find(b);
                if (it == buckets_.end())
                {
                    continue;
                }
                for (const BucketEntry& e : it->second)
                {
                    if (e.start < end && e.end > start)
                    {
                        fn(e);
                    }
                }
            }
        }
        else
        {
            for (const auto& [b, entries] : buckets_)
            {
                if (b < first_bucket || b > last_bucket)
                {
                    continue;
                }
                for (const BucketEntry& e : entries)
                {
                    if (e.start < end && e.end > start)
                    {
                        fn(e);
                    }
                }
            }
        }
        for (const BucketEntry& e : large_entries_)
        {
            if (e.start < end && e.end > start)
            {
                fn(e);
            }
        }
    }

    void WriteTracker::registerRegion(uint64_t addr, uint64_t size) noexcept
    {
        if (mode_ != WriteTracking::uffd_wp || size == 0 || addr > UINT64_MAX - size)
        {
            return;
        }
        const uint64_t page = write_tracker_os::pageSize();
        const uint64_t raw_end = addr + size;
        if (raw_end > UINT64_MAX - (page - 1))
        {
            return;
        }
        const uint64_t begin = addr & ~(page - 1);
        const uint64_t end = (raw_end + page - 1) & ~(page - 1);
        if (end <= begin)
        {
            return;
        }
        if (!write_tracker_os::registerRegion(begin, end - begin))
        {
            return;
        }
        std::lock_guard lock(mutex_);
        const bool added = insertInterval(registered_regions_, begin, end);
        const bool cleared_hot = subtractInterval(hot_unwatched_gaps_, begin, end);
        subtractInterval(seen_unwatched_gaps_, begin, end);
        if ((added || cleared_hot) && !watches_.empty())
        {
            spans_dirty_ = true;
        }
    }

    void WriteTracker::unregisterRegion(uint64_t addr, uint64_t size) noexcept
    {
        if (mode_ != WriteTracking::uffd_wp || size == 0 || addr > UINT64_MAX - size)
        {
            return;
        }
        const uint64_t page = write_tracker_os::pageSize();
        const uint64_t raw_end = addr + size;
        const uint64_t begin = addr & ~(page - 1);
        uint64_t end = 0;
        if (raw_end > UINT64_MAX - (page - 1))
        {
            end = UINT64_MAX & ~(page - 1);
        }
        else
        {
            end = (raw_end + page - 1) & ~(page - 1);
        }
        if (end <= begin)
        {
            return;
        }

        std::lock_guard lock(mutex_);
        const bool removed_reg = subtractInterval(registered_regions_, begin, end);
        subtractInterval(armed_intervals_, begin, end);
        subtractInterval(hot_unwatched_gaps_, begin, end);
        subtractInterval(seen_unwatched_gaps_, begin, end);
        if (removed_reg && !watches_.empty())
        {
            spans_dirty_ = true;
        }
    }

    void WriteTracker::excludeBridgedRange(uint64_t addr, uint64_t size) noexcept
    {
        if (mode_ != WriteTracking::uffd_wp || size == 0 || addr > UINT64_MAX - size)
        {
            return;
        }

        const uint64_t page = write_tracker_os::pageSize();
        const uint64_t raw_end = addr + size;
        const uint64_t begin = addr & ~(page - 1);
        uint64_t end = 0;
        if (raw_end > UINT64_MAX - (page - 1))
        {
            end = UINT64_MAX & ~(page - 1);
        }
        else
        {
            end = (raw_end + page - 1) & ~(page - 1);
        }
        if (end <= begin)
        {
            return;
        }

        std::vector<Interval> to_unprotect;
        {
            std::lock_guard lock(mutex_);
            intersectIntervals(armed_intervals_, begin, end, to_unprotect);
            subtractInterval(armed_intervals_, begin, end);
            subtractInterval(seen_unwatched_gaps_, begin, end);
            if (insertInterval(hot_unwatched_gaps_, begin, end) && !watches_.empty())
            {
                spans_dirty_ = true;
            }
        }
        for (const Interval& sub : to_unprotect)
        {
            write_tracker_os::unprotect(sub.start, sub.end - sub.start);
        }
    }

    void WriteTracker::watchesOverlapping(std::span<const WriteRange> ranges, std::vector<WatchId>& out) const
    {
        out.clear();
        if (ranges.empty())
        {
            return;
        }

        std::lock_guard lock(mutex_);
        if (watches_.empty())
        {
            return;
        }

        std::unordered_set<WatchId> seen;
        for (const WriteRange& r : ranges)
        {
            if (r.size == 0)
            {
                continue;
            }
            uint64_t end = UINT64_MAX;
            if (r.addr <= UINT64_MAX - r.size)
            {
                end = r.addr + r.size;
            }
            forEachOverlappingEntryLocked(r.addr, end, [&](const BucketEntry& e) {
                if (seen.insert(e.watch).second)
                {
                    out.push_back(e.watch);
                }
            });
        }
    }

    bool WriteTracker::isWatchIntact(WatchId id) const
    {
        std::lock_guard lock(mutex_);
        const auto it = watches_.find(id);
        return it != watches_.end() && !it->second.degraded;
    }

    void WriteTracker::insertIndexEntryLocked(uint64_t start, uint64_t end, WatchId id)
    {
        if (end <= start)
        {
            return;
        }
        const BucketEntry entry{start, end, id};
        if (end - start > kLargeRangeThreshold)
        {
            large_entries_.push_back(entry);
            return;
        }
        const uint64_t first_bucket = start >> kBucketShift;
        const uint64_t last_bucket = (end - 1) >> kBucketShift;
        for (uint64_t b = first_bucket; b <= last_bucket; ++b)
        {
            buckets_[b].push_back(entry);
        }
    }

    void WriteTracker::eraseIndexEntryLocked(uint64_t start, uint64_t end, WatchId id) noexcept
    {
        if (end <= start)
        {
            return;
        }
        auto eraseOne = [start, end, id](std::vector<BucketEntry>& vec) noexcept {
            for (size_t i = 0; i < vec.size(); ++i)
            {
                if (vec[i].watch == id && vec[i].start == start && vec[i].end == end)
                {
                    vec[i] = vec.back();
                    vec.pop_back();
                    return;
                }
            }
        };
        if (end - start > kLargeRangeThreshold)
        {
            eraseOne(large_entries_);
            return;
        }
        const uint64_t first_bucket = start >> kBucketShift;
        const uint64_t last_bucket = (end - 1) >> kBucketShift;
        for (uint64_t b = first_bucket; b <= last_bucket; ++b)
        {
            auto it = buckets_.find(b);
            if (it == buckets_.end())
            {
                continue;
            }
            eraseOne(it->second);
            if (it->second.empty())
            {
                buckets_.erase(it);
            }
        }
    }

    WriteTracker::WatchId WriteTracker::watch(std::span<const WriteRange> ranges)
    {
        if (mode_ == WriteTracking::none)
        {
            return 0;
        }
        const uint64_t page = write_tracker_os::pageSize();
        WatchState w{};
        w.ranges = normalizeRanges(ranges, page, mode_ == WriteTracking::uffd_wp);
        if (w.ranges.empty())
        {
            return 0;
        }

        std::lock_guard lock(mutex_);
        w.modes.reserve(w.ranges.size());
        for (const WriteRange& r : w.ranges)
        {
            const WriteTracking m = write_tracker_os::arm(r.addr, r.size);
            if (m == WriteTracking::none)
            {
                for (size_t i = 0; i < w.modes.size(); ++i)
                {
                    write_tracker_os::disarm(w.ranges[i].addr, w.ranges[i].size, w.modes[i]);
                }
                return 0;
            }
            if (m == WriteTracking::uffd_wp)
            {
                insertInterval(armed_intervals_, r.addr, r.addr + r.size);
            }
            w.modes.push_back(m);
        }
        w.live_epoch = epoch_;
        const WatchId id = next_id_++;
        for (const WriteRange& r : w.ranges)
        {
            const uint64_t r_end = r.addr + r.size;
            insertIndexEntryLocked(r.addr, r_end, id);
            subtractInterval(hot_unwatched_gaps_, r.addr, r_end);
            subtractInterval(seen_unwatched_gaps_, r.addr, r_end);
        }
        spans_dirty_ = true;
        watches_.emplace(id, std::move(w));
        return id;
    }

    void WriteTracker::watchBatch(std::span<const std::vector<WriteRange>> batch_ranges, std::span<WatchId> out_ids)
    {
        std::fill(out_ids.begin(), out_ids.end(), WatchId{0});
        const size_t count = std::min(batch_ranges.size(), out_ids.size());
        if (count == 0 || mode_ == WriteTracking::none)
        {
            return;
        }

        const uint64_t page = write_tracker_os::pageSize();
        const bool uffd_mode = (mode_ == WriteTracking::uffd_wp);
        std::vector<WatchState> states(count);
        size_t total_ranges = 0;
        for (size_t i = 0; i < count; ++i)
        {
            states[i].ranges = normalizeRanges(batch_ranges[i], page, uffd_mode);
            total_ranges += states[i].ranges.size();
        }
        if (total_ranges == 0)
        {
            return;
        }

        std::vector<Interval> merged_spans;
        if (uffd_mode)
        {
            merged_spans.reserve(total_ranges);
            for (const WatchState& s : states)
            {
                for (const WriteRange& r : s.ranges)
                {
                    merged_spans.push_back({r.addr, r.addr + r.size});
                }
            }
            std::sort(merged_spans.begin(), merged_spans.end(), [](const Interval& a, const Interval& b) {
                return a.start < b.start || (a.start == b.start && a.end < b.end);
            });
            size_t merged_n = 0;
            for (const Interval& iv : merged_spans)
            {
                if (merged_n > 0 && iv.start <= merged_spans[merged_n - 1].end)
                {
                    merged_spans[merged_n - 1].end = std::max(merged_spans[merged_n - 1].end, iv.end);
                }
                else
                {
                    merged_spans[merged_n++] = iv;
                }
            }
            merged_spans.resize(merged_n);
        }

        std::lock_guard lock(mutex_);
        if (uffd_mode)
        {
            std::vector<Interval> failed_spans;
            for (const Interval& span : merged_spans)
            {
                if (write_tracker_os::arm(span.start, span.end - span.start) == WriteTracking::uffd_wp)
                {
                    insertInterval(armed_intervals_, span.start, span.end);
                }
                else
                {
                    failed_spans.push_back(span);
                }
            }

            for (size_t i = 0; i < count; ++i)
            {
                WatchState& s = states[i];
                if (s.ranges.empty())
                {
                    continue;
                }
                if (failed_spans.empty())
                {
                    s.modes.assign(s.ranges.size(), WriteTracking::uffd_wp);
                    continue;
                }
                bool ok = true;
                s.modes.reserve(s.ranges.size());
                for (const WriteRange& r : s.ranges)
                {
                    const uint64_t r_end = r.addr + r.size;
                    if (!intersectsInterval(failed_spans, r.addr, r_end))
                    {
                        s.modes.push_back(WriteTracking::uffd_wp);
                        continue;
                    }
                    const WriteTracking m = write_tracker_os::arm(r.addr, r.size);
                    if (m == WriteTracking::none)
                    {
                        ok = false;
                        break;
                    }
                    if (m == WriteTracking::uffd_wp)
                    {
                        insertInterval(armed_intervals_, r.addr, r_end);
                    }
                    s.modes.push_back(m);
                }
                if (!ok)
                {
                    s.modes.clear();
                }
            }
        }
        else
        {
            for (size_t i = 0; i < count; ++i)
            {
                WatchState& s = states[i];
                if (s.ranges.empty())
                {
                    continue;
                }
                s.modes.reserve(s.ranges.size());
                bool ok = true;
                for (const WriteRange& r : s.ranges)
                {
                    const WriteTracking m = write_tracker_os::arm(r.addr, r.size);
                    if (m == WriteTracking::none)
                    {
                        for (size_t k = 0; k < s.modes.size(); ++k)
                        {
                            write_tracker_os::disarm(s.ranges[k].addr, s.ranges[k].size, s.modes[k]);
                        }
                        s.modes.clear();
                        ok = false;
                        break;
                    }
                    s.modes.push_back(m);
                }
                if (!ok)
                {
                    continue;
                }
            }
        }

        bool any_added = false;
        for (size_t i = 0; i < count; ++i)
        {
            WatchState& s = states[i];
            if (s.ranges.empty() || s.modes.size() != s.ranges.size())
            {
                continue;
            }
            s.live_epoch = epoch_;
            const WatchId id = next_id_++;
            for (const WriteRange& r : s.ranges)
            {
                const uint64_t r_end = r.addr + r.size;
                insertIndexEntryLocked(r.addr, r_end, id);
                subtractInterval(hot_unwatched_gaps_, r.addr, r_end);
                subtractInterval(seen_unwatched_gaps_, r.addr, r_end);
            }
            watches_.emplace(id, std::move(s));
            out_ids[i] = id;
            any_added = true;
        }
        if (any_added)
        {
            spans_dirty_ = true;
        }
    }

    void WriteTracker::unwatch(WatchId id) noexcept
    {
        std::lock_guard lock(mutex_);
        auto it = watches_.find(id);
        if (it == watches_.end())
        {
            return;
        }
        const WatchState& w = it->second;
        for (size_t i = 0; i < w.ranges.size(); ++i)
        {
            if (w.modes[i] == WriteTracking::none)
            {
                continue;
            }
            write_tracker_os::disarm(w.ranges[i].addr, w.ranges[i].size, w.modes[i]);
            eraseIndexEntryLocked(w.ranges[i].addr, w.ranges[i].addr + w.ranges[i].size, id);
        }
        pending_watches_.erase(id);
        spans_dirty_ = true;
        watches_.erase(it);
    }

    bool WriteTracker::markOverlappingLocked(WatchId except, uint64_t addr, uint64_t size)
    {
        if (size == 0)
        {
            return false;
        }
        const uint64_t end = (addr > UINT64_MAX - size) ? UINT64_MAX : (addr + size);
        bool matched = false;
        forEachOverlappingEntryLocked(addr, end, [&](const BucketEntry& e) {
            if (e.watch == except)
            {
                return;
            }
            matched = true;
            if (auto wit = watches_.find(e.watch); wit != watches_.end() && !wit->second.pending)
            {
                wit->second.pending = true;
                pending_watches_.insert(e.watch);
            }
        });
        return matched;
    }

    void WriteTracker::collectOverlappingLocked(uint64_t start, uint64_t end, std::vector<WatchId>& watches_out,
                                                std::vector<Interval>* intervals_out) const
    {
        std::unordered_set<WatchId> seen;
        forEachOverlappingEntryLocked(start, end, [&](const BucketEntry& e) {
            if (seen.insert(e.watch).second)
            {
                watches_out.push_back(e.watch);
            }
            if (intervals_out)
            {
                intervals_out->push_back({std::max(e.start, start), std::min(e.end, end)});
            }
        });
    }

    void WriteTracker::handleUnwatchedRunLocked(uint64_t start, uint64_t end)
    {
        if (end <= start)
        {
            return;
        }
        if (intersectsInterval(seen_unwatched_gaps_, start, end))
        {
            // This unwatched gap range showed up dirty at least twice, so it is an actively written CPU buffer.
            // Remove WP immediately so future CPU writes take zero faults, and exclude it from gap bridging.
            write_tracker_os::unprotect(start, end - start);
            subtractInterval(armed_intervals_, start, end);
            subtractInterval(seen_unwatched_gaps_, start, end);
            const uint64_t touch_lo = start > 0 ? start - 1 : 0;
            const uint64_t touch_hi = end < UINT64_MAX ? end + 1 : UINT64_MAX;
            if (hot_unwatched_gaps_.size() < kMaxHotUnwatchedGaps ||
                intersectsInterval(hot_unwatched_gaps_, touch_lo, touch_hi))
            {
                if (insertInterval(hot_unwatched_gaps_, start, end))
                {
                    spans_dirty_ = true;
                }
            }
            return;
        }
        // First time seen dirty: PM_SCAN_WP_MATCHING just write-protected it. Static alignment padding stays clean
        // forever; if written again, the next harvest promotes it to hot_unwatched_gaps_.
        if (seen_unwatched_gaps_.size() >= kMaxSeenUnwatchedGaps)
        {
            seen_unwatched_gaps_.clear();
        }
        insertInterval(seen_unwatched_gaps_, start, end);
    }

    void WriteTracker::pruneUnregisteredGapsLocked(uint64_t span_start, uint64_t span_end,
                                                   std::vector<Interval>& watched_intervals, bool no_watch_failed)
    {
        if (watched_intervals.empty())
        {
            return;
        }
        std::sort(watched_intervals.begin(), watched_intervals.end(), [](const Interval& a, const Interval& b) {
            return a.start < b.start || (a.start == b.start && a.end < b.end);
        });
        size_t merged_n = 0;
        for (const Interval& iv : watched_intervals)
        {
            if (merged_n > 0 && iv.start <= watched_intervals[merged_n - 1].end)
            {
                watched_intervals[merged_n - 1].end = std::max(watched_intervals[merged_n - 1].end, iv.end);
            }
            else
            {
                watched_intervals[merged_n++] = iv;
            }
        }
        watched_intervals.resize(merged_n);

        std::vector<Interval> gaps;
        for (size_t i = 1; i < watched_intervals.size(); ++i)
        {
            if (watched_intervals[i - 1].end < watched_intervals[i].start)
            {
                gaps.push_back({watched_intervals[i - 1].end, watched_intervals[i].start});
            }
        }
        if (gaps.empty())
        {
            return;
        }

        std::vector<Interval> bad_gaps;
        auto probe = [&](auto& self, size_t lo, size_t hi) -> void {
            const uint64_t probe_start = gaps[lo].start;
            const uint64_t probe_end = gaps[hi].end;
            if (write_tracker_os::checkWpAsync(probe_start, probe_end - probe_start))
            {
                return;
            }
            if (lo == hi)
            {
                bad_gaps.push_back(gaps[lo]);
                return;
            }
            const size_t mid = lo + (hi - lo) / 2;
            self(self, lo, mid);
            self(self, mid + 1, hi);
        };
        probe(probe, 0, gaps.size() - 1);

        if (bad_gaps.empty() && no_watch_failed && !write_tracker_os::checkWpAsync(span_start, span_end - span_start))
        {
            bad_gaps = std::move(gaps);
        }
        for (const Interval& g : bad_gaps)
        {
            subtractInterval(registered_regions_, g.start, g.end);
            subtractInterval(armed_intervals_, g.start, g.end);
            subtractInterval(hot_unwatched_gaps_, g.start, g.end);
            subtractInterval(seen_unwatched_gaps_, g.start, g.end);
            spans_dirty_ = true;
        }
    }

    void WriteTracker::rebuildUffdSpansLocked()
    {
        merged_uffd_spans_.clear();
        std::vector<Interval> ranges;
        ranges.reserve(watches_.size());
        for (const auto& [id, w] : watches_)
        {
            for (size_t i = 0; i < w.ranges.size(); ++i)
            {
                if (w.modes[i] != WriteTracking::uffd_wp)
                {
                    continue;
                }
                const WriteRange& r = w.ranges[i];
                if (r.size > 0)
                {
                    ranges.push_back({r.addr, r.addr + r.size});
                }
            }
        }
        if (ranges.empty())
        {
            spans_dirty_ = false;
            return;
        }
        std::sort(ranges.begin(), ranges.end(), [](const Interval& a, const Interval& b) {
            return a.start < b.start || (a.start == b.start && a.end < b.end);
        });

        // Collapse touching and overlapping watched ranges first so gaps are strictly separated.
        size_t merged_n = 0;
        for (const Interval& cur : ranges)
        {
            if (merged_n > 0 && cur.start <= ranges[merged_n - 1].end)
            {
                ranges[merged_n - 1].end = std::max(ranges[merged_n - 1].end, cur.end);
            }
            else
            {
                ranges[merged_n++] = cur;
            }
        }
        ranges.resize(merged_n);

        const uint64_t page = write_tracker_os::pageSize();
        for (const Interval& cur : ranges)
        {
            if (!merged_uffd_spans_.empty())
            {
                UffdSpan& back = merged_uffd_spans_.back();
                const uint64_t back_end = back.addr + back.size;
                const uint64_t gap_size = cur.start - back_end;
                if (gap_size <= kMaxBridgeGap && cur.end - back.addr <= kMaxBridgedSpanSize &&
                    containsInterval(registered_regions_, back_end - page, cur.start + page) &&
                    !intersectsInterval(hot_unwatched_gaps_, back_end, cur.start))
                {
                    back.size = cur.end - back.addr;
                    back.bridged = true;
                    continue;
                }
            }
            merged_uffd_spans_.push_back({cur.start, cur.end - cur.start, false});
        }
        spans_dirty_ = false;
    }

    bool WriteTracker::collectLocked(WatchId id, WatchState& w, uint32_t* dead_detached, bool* had_failure)
    {
        bool written = std::exchange(w.pending, false);
        pending_watches_.erase(id);
        std::vector<WriteRange> runs;
        for (size_t i = 0; i < w.ranges.size(); ++i)
        {
            if (w.modes[i] == WriteTracking::none)
            {
                continue;
            }
            const WriteRange& r = w.ranges[i];
            runs.clear();
            if (w.modes[i] == WriteTracking::soft_dirty)
            {
                // The bits stay set until the epoch ends, so they only tell something once per epoch.
                if (w.live_epoch == epoch_)
                {
                    continue;
                }
                if (!write_tracker_os::collect(r.addr, r.size, w.modes[i], false, runs) || !runs.empty())
                {
                    written = true;
                }
                continue;
            }
            // Re-arming clears what an overlapping watch would see, so it learns about the runs here.
            bool rearmed = true;
            if (!write_tracker_os::collect(r.addr, r.size, w.modes[i], true, runs, true, &rearmed))
            {
                if (had_failure)
                {
                    *had_failure = true;
                }
                written = true;
                markOverlappingLocked(id, r.addr, r.size);
                const uint64_t r_end = r.addr + r.size;
                if (rearmed)
                {
                    if (w.modes[i] == WriteTracking::uffd_wp)
                    {
                        insertInterval(armed_intervals_, r.addr, r_end);
                    }
                }
                else
                {
                    // The underlying VMA was unmapped or cannot be re-registered: detach the dead range from
                    // the index and registered_regions_ so it cannot poison coalesced harvest() spans.
                    eraseIndexEntryLocked(r.addr, r_end, id);
                    subtractInterval(registered_regions_, r.addr, r_end);
                    subtractInterval(armed_intervals_, r.addr, r_end);
                    subtractInterval(hot_unwatched_gaps_, r.addr, r_end);
                    subtractInterval(seen_unwatched_gaps_, r.addr, r_end);
                    w.modes[i] = WriteTracking::none;
                    w.degraded = true;
                    spans_dirty_ = true;
                    if (dead_detached)
                    {
                        ++(*dead_detached);
                    }
                }
                continue;
            }
            for (const WriteRange& run : runs)
            {
                if (w.modes[i] == WriteTracking::uffd_wp)
                {
                    insertInterval(armed_intervals_, run.addr, run.addr + run.size);
                }
                written = true;
                markOverlappingLocked(id, run.addr, run.size);
            }
        }
        w.live_epoch = epoch_;
        return written;
    }

    bool WriteTracker::takeWritten(WatchId id)
    {
        std::lock_guard lock(mutex_);
        auto it = watches_.find(id);
        return it != watches_.end() && collectLocked(id, it->second);
    }

    void WriteTracker::markWritten(std::span<const WriteRange> ranges)
    {
        if (mode_ == WriteTracking::none || ranges.empty())
        {
            return;
        }
        std::lock_guard lock(mutex_);
        for (const WriteRange& r : ranges)
        {
            if (r.size > 0)
            {
                markOverlappingLocked(0, r.addr, r.size);
            }
        }
    }

    bool WriteTracker::harvest(std::vector<WatchId>& pending_out, HarvestStats* stats)
    {
        if (stats)
        {
            *stats = {};
        }
        if (mode_ != WriteTracking::uffd_wp)
        {
            return false;
        }
        using Clock = std::chrono::steady_clock;
        const Clock::time_point t_lock_start = stats ? Clock::now() : Clock::time_point{};
        std::lock_guard lock(mutex_);
        if (stats)
        {
            stats->lock_wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_lock_start).count();
        }
        if (spans_dirty_)
        {
            rebuildUffdSpansLocked();
        }
        if (stats)
        {
            stats->spans_scanned = static_cast<uint32_t>(merged_uffd_spans_.size());
        }
        const Clock::time_point t_scan_start = stats ? Clock::now() : Clock::time_point{};
        std::vector<WriteRange> runs;
        for (const UffdSpan& span : merged_uffd_spans_)
        {
            runs.clear();
            const bool ok = write_tracker_os::collect(span.addr, span.size, WriteTracking::uffd_wp, true, runs, false);
            if (stats)
            {
                stats->dirty_runs += static_cast<uint32_t>(runs.size());
            }
            for (const WriteRange& run : runs)
            {
                insertInterval(armed_intervals_, run.addr, run.addr + run.size);
                if (!markOverlappingLocked(0, run.addr, run.size))
                {
                    if (stats)
                    {
                        ++stats->unwatched_runs;
                    }
                    if (ok)
                    {
                        handleUnwatchedRunLocked(run.addr, run.addr + run.size);
                    }
                }
            }
            if (ok)
            {
                continue;
            }
            if (stats)
            {
                ++stats->span_fallbacks;
            }
            // A VMA inside the coalesced span was remapped or unmapped and lost VM_UFFD_WP: snapshot overlapping
            // watch IDs and intervals first (collectLocked may detach dead ranges), then scan each watch so only
            // affected ranges are re-armed or detached.
            const uint64_t span_end = span.addr + span.size;
            std::vector<WatchId> overlapping;
            std::vector<Interval> watched_intervals;
            collectOverlappingLocked(span.addr, span_end, overlapping, span.bridged ? &watched_intervals : nullptr);
            if (stats)
            {
                stats->fallback_watches += static_cast<uint32_t>(overlapping.size());
            }
            bool any_watch_failed = false;
            for (const WatchId wid : overlapping)
            {
                auto wit = watches_.find(wid);
                if (wit == watches_.end())
                {
                    continue;
                }
                bool watch_failed = false;
                if (collectLocked(wid, wit->second, stats ? &stats->dead_detached : nullptr, &watch_failed))
                {
                    wit->second.pending = true;
                    pending_watches_.insert(wid);
                }
                if (watch_failed)
                {
                    any_watch_failed = true;
                }
            }
            if (span.bridged)
            {
                pruneUnregisteredGapsLocked(span.addr, span_end, watched_intervals, !any_watch_failed);
            }
        }
        if (stats)
        {
            stats->scan_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_scan_start).count();
        }
        if (spans_dirty_)
        {
            rebuildUffdSpansLocked();
        }
        pending_out.assign(pending_watches_.begin(), pending_watches_.end());
        return true;
    }

    bool WriteTracker::takePending(WatchId id)
    {
        std::lock_guard lock(mutex_);
        auto it = watches_.find(id);
        if (it == watches_.end() || !it->second.pending)
        {
            return false;
        }
        it->second.pending = false;
        pending_watches_.erase(id);
        return true;
    }

    void WriteTracker::nextEpoch()
    {
        if (mode_ != WriteTracking::soft_dirty)
        {
            return;
        }
        std::lock_guard lock(mutex_);
        std::vector<WriteRange> runs;
        for (auto& [id, w] : watches_)
        {
            for (const WriteRange& r : w.ranges)
            {
                runs.clear();
                if (!write_tracker_os::collect(r.addr, r.size, WriteTracking::soft_dirty, false, runs) ||
                    !runs.empty())
                {
                    w.pending = true;
                    pending_watches_.insert(id);
                    break;
                }
            }
        }
        write_tracker_os::clearEpoch();
        ++epoch_;
    }

    size_t WriteTracker::watchCount() const
    {
        std::lock_guard lock(mutex_);
        return watches_.size();
    }

    size_t WriteTracker::coalescedSpanCount() const
    {
        std::lock_guard lock(mutex_);
        return merged_uffd_spans_.size();
    }
} // namespace ame::platform
