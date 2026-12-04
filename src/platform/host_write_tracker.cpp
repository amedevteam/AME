#include "platform/host_write_tracker.hpp"

#include "common/config.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <thread>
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
        case WriteTracking::producer:
            return "reported by the writer";
        }
        return "unknown";
    }

    namespace
    {
        // Runs fn(i) for every i < count on the calling thread and a few helpers. A PAGEMAP_SCAN walks every page
        // table entry of its range under the shared mmap lock, so a harvest over many GiB of watched textures takes
        // milliseconds per call on one thread, while independent spans walk in parallel. One job at a time: a caller
        // that finds the pool busy runs its job alone.
        class SpanScanPool
        {
          public:
            // Never destroyed: its detached helpers wait on it until the process exits.
            static SpanScanPool& instance()
            {
                static SpanScanPool* pool = new SpanScanPool();
                return *pool;
            }

            void run(size_t count, const std::function<void(size_t)>& fn)
            {
                std::unique_lock job_lock(job_mutex_, std::try_to_lock);
                if (!job_lock.owns_lock() || helpers_.empty() || count < 2)
                {
                    for (size_t i = 0; i < count; ++i)
                    {
                        fn(i);
                    }
                    return;
                }
                {
                    std::lock_guard lock(mutex_);
                    fn_ = &fn;
                    count_ = count;
                    next_.store(0, std::memory_order_relaxed);
                    busy_ = helpers_.size();
                    ++generation_;
                }
                wake_.notify_all();
                drain();
                std::unique_lock lock(mutex_);
                done_.wait(lock, [this] { return busy_ == 0; });
                fn_ = nullptr;
            }

          private:
            SpanScanPool()
            {
                const unsigned n = std::clamp(std::thread::hardware_concurrency() / 4u, 1u, 8u) - 1u;
                for (unsigned i = 0; i < n; ++i)
                {
                    helpers_.emplace_back([this] { helperMain(); });
                    helpers_.back().detach();
                }
            }

            void drain()
            {
                for (size_t i = next_.fetch_add(1, std::memory_order_relaxed); i < count_;
                     i = next_.fetch_add(1, std::memory_order_relaxed))
                {
                    (*fn_)(i);
                }
            }

            void helperMain()
            {
                uint64_t seen = 0;
                for (;;)
                {
                    {
                        std::unique_lock lock(mutex_);
                        wake_.wait(lock, [&] { return generation_ != seen; });
                        seen = generation_;
                    }
                    drain();
                    std::lock_guard lock(mutex_);
                    if (--busy_ == 0)
                    {
                        done_.notify_one();
                    }
                }
            }

            std::mutex job_mutex_{};
            std::mutex mutex_{};
            std::condition_variable wake_{};
            std::condition_variable done_{};
            std::vector<std::thread> helpers_{};
            const std::function<void(size_t)>* fn_{nullptr};
            size_t count_{0};
            std::atomic<size_t> next_{0};
            size_t busy_{0};
            uint64_t generation_{0};
        };

        // WriteTracker::noteMappingChange(), bumped after the change.
        std::atomic<uint64_t> g_mapping_changes{0};
    } // namespace

    void WriteTracker::noteMappingChange() noexcept
    {
        g_mapping_changes.fetch_add(1, std::memory_order_acq_rel);
    }

    WriteTracker& WriteTracker::instance()
    {
        static WriteTracker tracker;
        return tracker;
    }

    WriteTracker::WriteTracker() : mode_(write_tracker_os::init())
    {
        producer_enabled_ = ame::config().platform.write_tracker_producer;
        uint64_t faults = 0;
        fault_gate_ = mode_ == WriteTracking::uffd_wp && ame::config().platform.harvest_fault_gate &&
                      write_tracker_os::faultCount(faults);
    }

    void WriteTracker::addUffdEdgeLocked(uint64_t start, uint64_t end, int delta)
    {
        if (end <= start)
        {
            return;
        }
        uffd_edge_log_.push_back({start, delta});
        uffd_edge_log_.push_back({end, -delta});
        // Bounded when nothing rebuilds the spans for a while.
        if (uffd_edge_log_.size() > std::max<size_t>(65536, uffd_edges_.size()))
        {
            foldUffdEdgesLocked();
        }
        spans_dirty_ = true;
    }

    void WriteTracker::foldUffdEdgesLocked()
    {
        if (uffd_edge_log_.empty())
        {
            return;
        }
        std::sort(uffd_edge_log_.begin(), uffd_edge_log_.end(),
                  [](const UffdEdge& a, const UffdEdge& b) { return a.first < b.first; });
        std::vector<UffdEdge> merged;
        merged.reserve(uffd_edges_.size() + uffd_edge_log_.size());
        auto push = [&](const UffdEdge& e) {
            if (!merged.empty() && merged.back().first == e.first)
            {
                merged.back().second += e.second;
                if (merged.back().second == 0)
                {
                    merged.pop_back();
                }
            }
            else
            {
                merged.push_back(e);
            }
        };
        size_t i = 0;
        size_t j = 0;
        while (i < uffd_edges_.size() || j < uffd_edge_log_.size())
        {
            if (j == uffd_edge_log_.size() ||
                (i < uffd_edges_.size() && uffd_edges_[i].first <= uffd_edge_log_[j].first))
            {
                push(uffd_edges_[i++]);
            }
            else
            {
                push(uffd_edge_log_[j++]);
            }
        }
        uffd_edges_ = std::move(merged);
        uffd_edge_log_.clear();
    }

    bool WriteTracker::producerOwnedLocked(const WriteRange& r) const noexcept
    {
        return producer_enabled_ && producer_intervals_.contains(r.addr, r.addr + r.size);
    }

    void WriteTracker::noteProducerWrites(std::span<const WriteRange> ranges)
    {
        if (mode_ == WriteTracking::none || ranges.empty())
        {
            return;
        }
        const uint64_t page = write_tracker_os::pageSize();
        std::lock_guard lock(mutex_);
        writer_version_.fetch_add(1, std::memory_order_release);
        for (const WriteRange& r : ranges)
        {
            if (r.size == 0 || r.addr > UINT64_MAX - r.size)
            {
                continue;
            }
            markOverlappingLocked(0, r.addr, r.size, write_cause::producer);
            // Only whole pages: the rest of a partly written page may be written by the CPU.
            const uint64_t begin = (r.addr + page - 1) & ~(page - 1);
            const uint64_t end = (r.addr + r.size) & ~(page - 1);
            if (producer_enabled_ && end > begin)
            {
                producer_intervals_.insert(begin, end);
            }
        }
    }

    void WriteTracker::dropProducerRange(uint64_t addr, uint64_t size) noexcept
    {
        if (size == 0 || addr > UINT64_MAX - size)
        {
            return;
        }
        noteMappingChange();
        std::lock_guard lock(mutex_);
        producer_intervals_.subtract(addr, addr + size);
    }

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

    uint8_t WriteTracker::primaryCause(const WatchState& w, uint64_t addr, uint64_t size) noexcept
    {
        const uint64_t end = addr > UINT64_MAX - size ? UINT64_MAX : addr + size;
        return addr < w.primary.addr + w.primary.size && end > w.primary.addr ? write_cause::primary : 0;
    }

    size_t WriteTracker::indexClass(uint64_t length) noexcept
    {
        if (length <= (1ull << indexShift(0)))
        {
            return 0;
        }
        const size_t log2_ceil = static_cast<size_t>(std::bit_width(length - 1));
        return std::min<size_t>((log2_ceil - indexShift(0) + 3) / 4, kIndexClasses - 1);
    }

    template <typename Fn>
    void WriteTracker::forEachOverlappingEntryLocked(uint64_t start, uint64_t end, Fn&& fn) const
    {
        if (end <= start)
        {
            return;
        }
        for (uint64_t used = index_classes_used_; used != 0; used &= used - 1)
        {
            const size_t c = static_cast<size_t>(std::countr_zero(used));
            const uint32_t shift = indexShift(c);
            const auto& buckets = index_[c];
            const uint64_t first = start >> shift;
            const uint64_t last = (end - 1) >> shift;
            // A range in two buckets is reported from the first one the query covers.
            auto visit = [&](uint64_t b, const std::vector<IndexEntry>& entries) {
                for (const IndexEntry& e : entries)
                {
                    if (e.start < end && e.end > start && std::max(e.start >> shift, first) == b)
                    {
                        fn(e);
                    }
                }
            };
            if (last - first < buckets.size())
            {
                for (uint64_t b = first;; ++b)
                {
                    if (const auto it = buckets.find(b); it != buckets.end())
                    {
                        visit(b, it->second);
                    }
                    if (b == last)
                    {
                        break;
                    }
                }
            }
            else
            {
                for (const auto& [b, entries] : buckets)
                {
                    if (b >= first && b <= last)
                    {
                        visit(b, entries);
                    }
                }
            }
        }
    }

    bool WriteTracker::beginUnlockedScanLocked() noexcept
    {
        if (scan_waiters_ > 0)
        {
            return false;
        }
        ++scans_in_flight_;
        return true;
    }

    void WriteTracker::endUnlockedScanLocked() noexcept
    {
        if (--scans_in_flight_ == 0 && scan_waiters_ > 0)
        {
            scans_done_.notify_all();
        }
    }

    void WriteTracker::waitForScansLocked(std::unique_lock<std::mutex>& lock)
    {
        if (scans_in_flight_ == 0)
        {
            return;
        }
        ++scan_waiters_;
        scans_done_.wait(lock, [this] { return scans_in_flight_ == 0; });
        --scan_waiters_;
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
        noteMappingChange();
        std::lock_guard lock(mutex_);
        const bool added = registered_regions_.insert(begin, end);
        const bool cleared_hot = hot_unwatched_gaps_.subtract(begin, end);
        seen_unwatched_gaps_.subtract(begin, end);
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

        noteMappingChange();
        std::lock_guard lock(mutex_);
        producer_intervals_.subtract(begin, end);
        const bool removed_reg = registered_regions_.subtract(begin, end);
        armed_intervals_.subtract(begin, end);
        hot_unwatched_gaps_.subtract(begin, end);
        seen_unwatched_gaps_.subtract(begin, end);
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
            armed_intervals_.intersect(begin, end, to_unprotect);
            armed_intervals_.subtract(begin, end);
            seen_unwatched_gaps_.subtract(begin, end);
            if (hot_unwatched_gaps_.insert(begin, end) && !watches_.empty())
            {
                spans_dirty_ = true;
            }
        }
        for (const Interval& sub : to_unprotect)
        {
            write_tracker_os::unprotect(sub.start, sub.end - sub.start);
        }
        // Writes to the unprotected pages no longer fault.
        noteMappingChange();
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
            forEachOverlappingEntryLocked(r.addr, end, [&](const IndexEntry& e) {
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
        const size_t c = indexClass(end - start);
        const uint32_t shift = indexShift(c);
        for (uint64_t b = start >> shift; b <= (end - 1) >> shift; ++b)
        {
            index_[c][b].push_back({start, end, id});
        }
        index_classes_used_ |= 1ull << c;
    }

    void WriteTracker::eraseIndexEntryLocked(uint64_t start, uint64_t end, WatchId id) noexcept
    {
        if (end <= start)
        {
            return;
        }
        const size_t c = indexClass(end - start);
        const uint32_t shift = indexShift(c);
        auto& buckets = index_[c];
        for (uint64_t b = start >> shift; b <= (end - 1) >> shift; ++b)
        {
            const auto it = buckets.find(b);
            if (it == buckets.end())
            {
                continue;
            }
            std::vector<IndexEntry>& entries = it->second;
            for (size_t i = 0; i < entries.size(); ++i)
            {
                if (entries[i].watch == id && entries[i].start == start && entries[i].end == end)
                {
                    entries[i] = entries.back();
                    entries.pop_back();
                    break;
                }
            }
            if (entries.empty())
            {
                buckets.erase(it);
            }
        }
        if (buckets.empty())
        {
            index_classes_used_ &= ~(1ull << c);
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
        w.primary = normalizeRanges(ranges.first(1), page, false).front();
        w.exact = normalizeRanges(ranges, 1, false);

        std::unique_lock lock(mutex_);
        waitForScansLocked(lock);
        w.modes.reserve(w.ranges.size());
        bool any_os = false;
        for (const WriteRange& r : w.ranges)
        {
            if (producerOwnedLocked(r))
            {
                w.modes.push_back(WriteTracking::producer);
                continue;
            }
            const WriteTracking m =
                mode_ == WriteTracking::uffd_wp
                    ? (armKeepingWritesLocked(r.addr, r.addr + r.size) ? WriteTracking::uffd_wp : WriteTracking::none)
                    : write_tracker_os::arm(r.addr, r.size);
            if (m == WriteTracking::none)
            {
                for (size_t i = 0; i < w.modes.size(); ++i)
                {
                    if (w.modes[i] != WriteTracking::producer)
                    {
                        write_tracker_os::disarm(w.ranges[i].addr, w.ranges[i].size, w.modes[i]);
                    }
                }
                return 0;
            }
            any_os = true;
            w.modes.push_back(m);
        }
        w.live_epoch = epoch_;
        const WatchId id = next_id_++;
        for (size_t i = 0; i < w.ranges.size(); ++i)
        {
            const WriteRange& r = w.ranges[i];
            const uint64_t r_end = r.addr + r.size;
            if (w.modes[i] == WriteTracking::uffd_wp)
            {
                addUffdEdgeLocked(r.addr, r_end, 1);
            }
            insertIndexEntryLocked(r.addr, r_end, id);
            hot_unwatched_gaps_.subtract(r.addr, r_end);
            seen_unwatched_gaps_.subtract(r.addr, r_end);
        }
        spans_dirty_ = spans_dirty_ || any_os;
        watches_.emplace(id, std::move(w));
        return id;
    }

    WriteTracker::WatchId WriteTracker::watchReported(std::span<const WriteRange> ranges)
    {
        if (mode_ == WriteTracking::none)
        {
            return 0;
        }
        const uint64_t page = write_tracker_os::pageSize();
        WatchState w{};
        w.ranges = normalizeRanges(ranges, page, true);
        if (w.ranges.empty())
        {
            return 0;
        }
        w.primary = normalizeRanges(ranges.first(1), page, false).front();
        w.exact = normalizeRanges(ranges, 1, false);
        w.modes.assign(w.ranges.size(), WriteTracking::producer);
        w.keep_spans = true;
        std::lock_guard lock(mutex_);
        w.live_epoch = epoch_;
        const WatchId id = next_id_++;
        for (const WriteRange& r : w.ranges)
        {
            insertIndexEntryLocked(r.addr, r.addr + r.size, id);
        }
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
            if (!states[i].ranges.empty())
            {
                states[i].primary = normalizeRanges(std::span(batch_ranges[i]).first(1), page, false).front();
                states[i].exact = normalizeRanges(batch_ranges[i], 1, false);
            }
            total_ranges += states[i].ranges.size();
        }
        if (total_ranges == 0)
        {
            return;
        }

        // Every range sorted by start before taking the mutex; which ones the producer owns is only known under it.
        struct SortedRange
        {
            uint64_t start;
            uint64_t end;
            uint32_t watch;
            uint32_t range;
        };
        std::vector<SortedRange> sorted;
        if (uffd_mode)
        {
            sorted.reserve(total_ranges);
            for (size_t i = 0; i < count; ++i)
            {
                for (size_t k = 0; k < states[i].ranges.size(); ++k)
                {
                    const WriteRange& r = states[i].ranges[k];
                    sorted.push_back({r.addr, r.addr + r.size, static_cast<uint32_t>(i), static_cast<uint32_t>(k)});
                }
            }
            std::sort(sorted.begin(), sorted.end(),
                      [](const SortedRange& a, const SortedRange& b) { return a.start < b.start; });
        }

        std::unique_lock lock(mutex_);
        waitForScansLocked(lock);
        // Producer-owned ranges are decided first and never armed.
        bool any_os = false;
        for (WatchState& s : states)
        {
            s.modes.assign(s.ranges.size(), WriteTracking::none);
            for (size_t k = 0; k < s.ranges.size(); ++k)
            {
                if (producerOwnedLocked(s.ranges[k]))
                {
                    s.modes[k] = WriteTracking::producer;
                }
                else
                {
                    any_os = true;
                }
            }
        }

        std::vector<Interval> merged_spans;
        if (uffd_mode)
        {
            for (const SortedRange& sr : sorted)
            {
                if (states[sr.watch].modes[sr.range] == WriteTracking::producer)
                {
                    continue;
                }
                if (!merged_spans.empty() && sr.start <= merged_spans.back().end)
                {
                    merged_spans.back().end = std::max(merged_spans.back().end, sr.end);
                }
                else
                {
                    merged_spans.push_back({sr.start, sr.end});
                }
            }
        }

        if (uffd_mode)
        {
            IntervalSet failed_spans;
            for (const Interval& span : merged_spans)
            {
                if (!armKeepingWritesLocked(span.start, span.end))
                {
                    failed_spans.insert(span.start, span.end);
                }
            }

            for (size_t i = 0; i < count; ++i)
            {
                WatchState& s = states[i];
                if (s.ranges.empty())
                {
                    continue;
                }
                bool ok = true;
                for (size_t k = 0; k < s.ranges.size(); ++k)
                {
                    if (s.modes[k] == WriteTracking::producer)
                    {
                        continue;
                    }
                    const WriteRange& r = s.ranges[k];
                    const uint64_t r_end = r.addr + r.size;
                    if (!failed_spans.intersects(r.addr, r_end))
                    {
                        s.modes[k] = WriteTracking::uffd_wp;
                        continue;
                    }
                    if (!armKeepingWritesLocked(r.addr, r_end))
                    {
                        ok = false;
                        break;
                    }
                    s.modes[k] = WriteTracking::uffd_wp;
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
                for (size_t k = 0; k < s.ranges.size(); ++k)
                {
                    if (s.modes[k] == WriteTracking::producer)
                    {
                        continue;
                    }
                    const WriteTracking m = write_tracker_os::arm(s.ranges[k].addr, s.ranges[k].size);
                    if (m == WriteTracking::none)
                    {
                        for (size_t j = 0; j < k; ++j)
                        {
                            if (s.modes[j] != WriteTracking::producer)
                            {
                                write_tracker_os::disarm(s.ranges[j].addr, s.ranges[j].size, s.modes[j]);
                            }
                        }
                        s.modes.clear();
                        break;
                    }
                    s.modes[k] = m;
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
            for (size_t k = 0; k < s.ranges.size(); ++k)
            {
                const WriteRange& r = s.ranges[k];
                const uint64_t r_end = r.addr + r.size;
                if (s.modes[k] == WriteTracking::uffd_wp)
                {
                    addUffdEdgeLocked(r.addr, r_end, 1);
                }
                insertIndexEntryLocked(r.addr, r_end, id);
                hot_unwatched_gaps_.subtract(r.addr, r_end);
                seen_unwatched_gaps_.subtract(r.addr, r_end);
            }
            watches_.emplace(id, std::move(s));
            out_ids[i] = id;
            any_added = true;
        }
        if (any_added && any_os)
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
            if (w.modes[i] != WriteTracking::producer)
            {
                write_tracker_os::disarm(w.ranges[i].addr, w.ranges[i].size, w.modes[i]);
            }
            if (w.modes[i] == WriteTracking::uffd_wp)
            {
                addUffdEdgeLocked(w.ranges[i].addr, w.ranges[i].addr + w.ranges[i].size, -1);
            }
            eraseIndexEntryLocked(w.ranges[i].addr, w.ranges[i].addr + w.ranges[i].size, id);
        }
        pending_watches_.erase(id);
        spans_dirty_ = true;
        watches_.erase(it);
    }

    bool WriteTracker::markOverlappingLocked(WatchId except, uint64_t addr, uint64_t size, uint8_t cause)
    {
        if (size == 0)
        {
            return false;
        }
        const uint64_t end = (addr > UINT64_MAX - size) ? UINT64_MAX : (addr + size);
        bool matched = false;
        forEachOverlappingEntryLocked(addr, end, [&](const IndexEntry& e) {
            if (e.watch == except)
            {
                return;
            }
            matched = true;
            if (auto wit = watches_.find(e.watch); wit != watches_.end())
            {
                WatchState& w = wit->second;
                // Reported writes are exact: a texture loaded next to this one in a shared page did not touch it.
                if ((cause & (write_cause::producer | write_cause::reported)) != 0 &&
                    std::none_of(w.exact.begin(), w.exact.end(), [&](const WriteRange& r) {
                        return r.addr < end && r.addr + r.size > addr;
                    }))
                {
                    return;
                }
                const uint8_t primary = primaryCause(w, addr, end - addr);
                if (w.keep_spans && (cause & (write_cause::producer | write_cause::reported)) != 0)
                {
                    const uint64_t version = writer_version_.load(std::memory_order_relaxed);
                    const uint64_t p_end = w.primary.addr + w.primary.size;
                    if (primary != 0)
                    {
                        w.written.write(std::max(addr, w.primary.addr), std::min(end, p_end), version);
                    }
                    else
                    {
                        w.written.write(w.primary.addr, p_end, version, SpanState::unknown);
                    }
                }
                w.causes |= cause | primary;
                // Logged when already pending too: a consumer that let the flag stand (an image waiting for its
                // upload) learns of the newer write.
                w.pending = true;
                notePendingLocked(e.watch);
            }
        });
        return matched;
    }

    void WriteTracker::collectOverlappingLocked(uint64_t start, uint64_t end, std::vector<WatchId>& watches_out,
                                                std::vector<Interval>* intervals_out) const
    {
        std::unordered_set<WatchId> seen;
        forEachOverlappingEntryLocked(start, end, [&](const IndexEntry& e) {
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

    bool WriteTracker::armKeepingWritesLocked(uint64_t start, uint64_t end)
    {
        std::vector<Interval> held;
        armed_intervals_.intersect(start, end, held);
        auto arm = [](uint64_t from, uint64_t to) {
            return to <= from || write_tracker_os::arm(from, to - from) == WriteTracking::uffd_wp;
        };
        bool ok = true;
        uint64_t at = start;
        for (const Interval& iv : held)
        {
            ok = arm(at, iv.start) && ok;
            std::vector<WriteRange> runs;
            if (write_tracker_os::collectAndProtect(iv.start, iv.end - iv.start, runs))
            {
                for (const WriteRange& run : runs)
                {
                    (void)markOverlappingLocked(0, run.addr, run.size, write_cause::rearm);
                }
            }
            else
            {
                // Lost its tracking (remapped): what the walk protected before failing is unknown.
                (void)markOverlappingLocked(0, iv.start, iv.end - iv.start, write_cause::lost);
                ok = arm(iv.start, iv.end) && ok;
            }
            at = iv.end;
        }
        ok = arm(at, end) && ok;
        if (ok)
        {
            armed_intervals_.insert(start, end);
        }
        return ok;
    }

    void WriteTracker::handleUnwatchedRunLocked(uint64_t start, uint64_t end)
    {
        if (end <= start)
        {
            return;
        }
        if (seen_unwatched_gaps_.intersects(start, end))
        {
            // This unwatched gap range showed up dirty at least twice, so it is an actively written CPU buffer.
            // Remove WP immediately so future CPU writes take zero faults, and exclude it from gap bridging.
            write_tracker_os::unprotect(start, end - start);
            armed_intervals_.subtract(start, end);
            seen_unwatched_gaps_.subtract(start, end);
            const uint64_t touch_lo = start > 0 ? start - 1 : 0;
            const uint64_t touch_hi = end < UINT64_MAX ? end + 1 : UINT64_MAX;
            if (hot_unwatched_gaps_.size() < kMaxHotUnwatchedGaps ||
                hot_unwatched_gaps_.intersects(touch_lo, touch_hi))
            {
                if (hot_unwatched_gaps_.insert(start, end))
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
        seen_unwatched_gaps_.insert(start, end);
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
            registered_regions_.subtract(g.start, g.end);
            armed_intervals_.subtract(g.start, g.end);
            hot_unwatched_gaps_.subtract(g.start, g.end);
            seen_unwatched_gaps_.subtract(g.start, g.end);
            spans_dirty_ = true;
        }
    }

    void WriteTracker::rebuildUffdSpansLocked()
    {
        merged_uffd_spans_.clear();
        foldUffdEdgesLocked();
        // Touching and overlapping watched ranges come out merged, so gaps are strictly separated.
        std::vector<Interval> ranges;
        int64_t depth = 0;
        uint64_t open = 0;
        for (const auto& [addr, delta] : uffd_edges_)
        {
            const int64_t before = depth;
            depth += delta;
            if (before == 0 && depth > 0)
            {
                open = addr;
            }
            else if (before > 0 && depth == 0)
            {
                ranges.push_back({open, addr});
            }
        }
        if (ranges.empty())
        {
            spans_dirty_ = false;
            return;
        }

        const uint64_t page = write_tracker_os::pageSize();
        for (const Interval& cur : ranges)
        {
            if (!merged_uffd_spans_.empty())
            {
                UffdSpan& back = merged_uffd_spans_.back();
                const uint64_t back_end = back.addr + back.size;
                const uint64_t gap_size = cur.start - back_end;
                if (gap_size <= kMaxBridgeGap && cur.end - back.addr <= kMaxBridgedSpanSize &&
                    registered_regions_.contains(back_end - page, cur.start + page) &&
                    !hot_unwatched_gaps_.intersects(back_end, cur.start))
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

    bool WriteTracker::collectLocked(WatchId id, WatchState& w, uint32_t* dead_detached, bool* had_failure,
                                     uint8_t* causes)
    {
        bool written = std::exchange(w.pending, false);
        uint8_t found = std::exchange(w.causes, 0);
        pending_watches_.erase(id);
        pendingConsumedLocked(id, w);
        std::vector<WriteRange> runs;
        for (size_t i = 0; i < w.ranges.size(); ++i)
        {
            if (w.modes[i] == WriteTracking::none || w.modes[i] == WriteTracking::producer)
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
                    found |= write_cause::own | primaryCause(w, r.addr, r.size);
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
                found |= write_cause::lost | primaryCause(w, r.addr, r.size);
                ++lost_ranges_;
                markOverlappingLocked(id, r.addr, r.size, write_cause::lost);
                const uint64_t r_end = r.addr + r.size;
                if (rearmed)
                {
                    if (w.modes[i] == WriteTracking::uffd_wp)
                    {
                        armed_intervals_.insert(r.addr, r_end);
                    }
                }
                else
                {
                    // The underlying VMA was unmapped or cannot be re-registered: detach the dead range from
                    // the index and registered_regions_ so it cannot poison coalesced harvest() spans.
                    if (w.modes[i] == WriteTracking::uffd_wp)
                    {
                        addUffdEdgeLocked(r.addr, r_end, -1);
                    }
                    eraseIndexEntryLocked(r.addr, r_end, id);
                    registered_regions_.subtract(r.addr, r_end);
                    armed_intervals_.subtract(r.addr, r_end);
                    hot_unwatched_gaps_.subtract(r.addr, r_end);
                    seen_unwatched_gaps_.subtract(r.addr, r_end);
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
                    armed_intervals_.insert(run.addr, run.addr + run.size);
                }
                written = true;
                found |= write_cause::own | primaryCause(w, run.addr, run.size);
                markOverlappingLocked(id, run.addr, run.size, write_cause::rearm);
            }
        }
        w.live_epoch = epoch_;
        if (causes)
        {
            *causes = written ? found : 0;
        }
        return written;
    }

    bool WriteTracker::takeWritten(WatchId id, uint8_t* causes)
    {
        std::unique_lock lock(mutex_);
        waitForScansLocked(lock);
        auto it = watches_.find(id);
        return it != watches_.end() && collectLocked(id, it->second, nullptr, nullptr, causes);
    }

    void WriteTracker::rearmBatch(std::span<const WatchId> ids, std::span<uint8_t> written)
    {
        if (ids.empty())
        {
            return;
        }
        std::fill(written.begin(), written.end(), uint8_t{0});
        // Records what was found for ids[i]; true when the watch lost tracking and stays pending.
        auto report = [&](size_t i, WatchId id, WatchState& w, bool was_written, uint8_t causes) {
            if (!was_written || i >= written.size())
            {
                return false;
            }
            written[i] = causes != 0 ? causes : write_cause::rearm;
            if ((causes & write_cause::lost) == 0)
            {
                return false;
            }
            w.pending = true;
            w.causes |= causes;
            notePendingLocked(id);
            return true;
        };
        std::unique_lock lock(mutex_);
        if (mode_ != WriteTracking::uffd_wp)
        {
            for (size_t i = 0; i < ids.size(); ++i)
            {
                if (auto it = watches_.find(ids[i]); it != watches_.end())
                {
                    uint8_t causes = 0;
                    const bool was_written = collectLocked(ids[i], it->second, nullptr, nullptr, &causes);
                    report(i, ids[i], it->second, was_written, causes);
                }
            }
            return;
        }
        std::vector<Interval> spans;
        for (const WatchId id : ids)
        {
            const auto it = watches_.find(id);
            if (it == watches_.end())
            {
                continue;
            }
            const WatchState& w = it->second;
            for (size_t i = 0; i < w.ranges.size(); ++i)
            {
                if (w.modes[i] == WriteTracking::uffd_wp)
                {
                    spans.push_back({w.ranges[i].addr, w.ranges[i].addr + w.ranges[i].size});
                }
            }
        }
        const bool unlocked = beginUnlockedScanLocked();
        if (unlocked)
        {
            lock.unlock();
        }
        std::sort(spans.begin(), spans.end(), [](const Interval& a, const Interval& b) { return a.start < b.start; });
        size_t n = 0;
        for (const Interval& s : spans)
        {
            if (n > 0 && s.start <= spans[n - 1].end)
            {
                spans[n - 1].end = std::max(spans[n - 1].end, s.end);
            }
            else
            {
                spans[n++] = s;
            }
        }
        spans.resize(n);

        bool any_failed = false;
        std::vector<WriteRange> runs;
        for (const Interval& s : spans)
        {
            if (!write_tracker_os::collect(s.start, s.end - s.start, WriteTracking::uffd_wp, true, runs, false))
            {
                any_failed = true;
            }
        }
        if (unlocked)
        {
            lock.lock();
            endUnlockedScanLocked();
        }

        // As in harvest(): the runs found while re-arming are written for every watch over them.
        for (const WriteRange& run : runs)
        {
            armed_intervals_.insert(run.addr, run.addr + run.size);
            markOverlappingLocked(0, run.addr, run.size, write_cause::rearm);
        }
        for (size_t i = 0; i < ids.size(); ++i)
        {
            const WatchId id = ids[i];
            const auto it = watches_.find(id);
            if (it == watches_.end())
            {
                continue;
            }
            if (any_failed)
            {
                // Remapped pages: let the per-watch path re-arm or detach each range.
                uint8_t causes = 0;
                const bool was_written = collectLocked(id, it->second, nullptr, nullptr, &causes);
                report(i, id, it->second, was_written, causes);
                continue;
            }
            if (report(i, id, it->second, it->second.pending, it->second.causes))
            {
                continue;
            }
            it->second.pending = false;
            it->second.causes = 0;
            it->second.live_epoch = epoch_;
            pending_watches_.erase(id);
            pendingConsumedLocked(id, it->second);
        }
    }

    void WriteTracker::markWritten(std::span<const WriteRange> ranges)
    {
        if (mode_ == WriteTracking::none || ranges.empty())
        {
            return;
        }
        std::lock_guard lock(mutex_);
        writer_version_.fetch_add(1, std::memory_order_release);
        for (const WriteRange& r : ranges)
        {
            if (r.size > 0)
            {
                markOverlappingLocked(0, r.addr, r.size, write_cause::reported);
            }
        }
    }

    namespace
    {
        // The parts of [start, end) without uffd write protection tracking, found by halving down to 64 KiB.
        void untrackedIntervals(uint64_t start, uint64_t end, std::vector<Interval>& out)
        {
            constexpr uint64_t kGranule = 64ull << 10;
            if (end <= start || write_tracker_os::checkWpAsync(start, end - start))
            {
                return;
            }
            if (end - start <= kGranule)
            {
                if (!out.empty() && out.back().end == start)
                {
                    out.back().end = end;
                }
                else
                {
                    out.push_back({start, end});
                }
                return;
            }
            const uint64_t page = write_tracker_os::pageSize();
            const uint64_t mid = start + ((end - start) / 2 & ~(page - 1));
            untrackedIntervals(start, mid, out);
            untrackedIntervals(mid, end, out);
        }
    } // namespace

    void WriteTracker::notePendingLocked(WatchId id)
    {
        pending_watches_.insert(id);
        if (!pending_log_on_)
        {
            return;
        }
        if (pending_log_.size() >= kPendingLogMax)
        {
            const auto half = pending_log_.begin() + static_cast<ptrdiff_t>(kPendingLogMax / 2);
            pending_log_floor_ = std::prev(half)->first;
            pending_log_.erase(pending_log_.begin(), half);
        }
        pending_log_.emplace_back(++pending_seq_, id);
    }

    void WriteTracker::handOutPendingLocked(std::vector<WatchId>& out, uint64_t* cursor)
    {
        if (!cursor || *cursor == 0 || !pending_log_on_ || *cursor < pending_log_floor_)
        {
            out.assign(pending_watches_.begin(), pending_watches_.end());
            if (cursor)
            {
                pending_log_on_ = true;
                *cursor = pending_seq_;
            }
            return;
        }
        out.clear();
        const auto first = std::upper_bound(pending_log_.begin(), pending_log_.end(), *cursor,
                                            [](uint64_t seq, const auto& e) { return seq < e.first; });
        for (auto it = first; it != pending_log_.end(); ++it)
        {
            const auto w = watches_.find(it->second);
            if (w != watches_.end() && w->second.pending)
            {
                out.push_back(it->second);
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        *cursor = pending_seq_;
    }

    bool WriteTracker::harvest(std::vector<WatchId>& pending_out, HarvestStats* stats, uint64_t* cursor)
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
        std::unique_lock lock(mutex_);
        if (stats)
        {
            stats->lock_wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_lock_start).count();
        }
        // Read before the walk: a write after this either faults later (counted) or lands on a page the walk
        // still finds written. The one write it can miss is another thread's through a page table entry whose
        // fault has made it writable but not been counted yet (a fault still being handled when this runs).
        const uint64_t mappings = g_mapping_changes.load(std::memory_order_acquire);
        uint64_t faults = 0;
        const bool counted = fault_gate_ && write_tracker_os::faultCount(faults);
        if (counted && gate_valid_ && faults == gate_faults_)
        {
            if (mappings == gate_mappings_)
            {
                ++harvests_skipped_;
                if (stats)
                {
                    stats->skipped = true;
                }
                waitForScansLocked(lock);
                if (spans_dirty_)
                {
                    rebuildUffdSpansLocked();
                }
                handOutPendingLocked(pending_out, cursor);
                return true;
            }
            if (stats)
            {
                stats->after_remap = true;
            }
        }
        const uint64_t walk = ++walks_started_;
        bool fell_back = false;
        if (spans_dirty_)
        {
            rebuildUffdSpansLocked();
        }
        if (stats)
        {
            stats->spans_scanned = static_cast<uint32_t>(merged_uffd_spans_.size());
        }
        const Clock::time_point t_scan_start = stats ? Clock::now() : Clock::time_point{};
        const std::vector<UffdSpan> spans = merged_uffd_spans_;
        // Touching watches merge without limit (a title's texture heap is one span of GiBs), and a walk costs per
        // page table entry and per VMA, so one long span would walk on one thread while the others idle.
        struct Piece
        {
            uint64_t addr{0};
            uint64_t size{0};
            size_t span{0};
        };
        std::vector<Piece> pieces;
        pieces.reserve(spans.size());
        for (size_t i = 0; i < spans.size(); ++i)
        {
            const uint64_t end = spans[i].addr + spans[i].size;
            for (uint64_t at = spans[i].addr; at < end;)
            {
                const uint64_t next = std::min(end, (at & ~(kScanPieceSize - 1)) + kScanPieceSize);
                pieces.push_back({at, next - at, i});
                at = next;
            }
        }
        if (stats)
        {
            stats->pieces_scanned = static_cast<uint32_t>(pieces.size());
            for (const UffdSpan& span : spans)
            {
                stats->bytes_scanned += span.size;
                stats->largest_span = std::max(stats->largest_span, span.size);
            }
        }
        const bool unlocked = beginUnlockedScanLocked();
        if (unlocked)
        {
            lock.unlock();
        }
        std::vector<std::vector<WriteRange>> piece_runs(pieces.size());
        std::vector<uint8_t> piece_ok(pieces.size());
        SpanScanPool::instance().run(pieces.size(), [&](size_t i) {
            piece_ok[i] = write_tracker_os::collect(pieces[i].addr, pieces[i].size, WriteTracking::uffd_wp, true,
                                                    piece_runs[i], false);
        });
        if (stats)
        {
            stats->walk_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_scan_start).count();
        }
        // Pieces come in span order: a span is good when all of its pieces are, else the fallback below takes the
        // whole span as before (the runs its good pieces found and re-armed are marked either way).
        std::vector<WriteRange> runs;
        std::vector<size_t> runs_end(spans.size());
        std::vector<uint8_t> span_ok(spans.size(), 1);
        for (size_t p = 0; p < pieces.size(); ++p)
        {
            runs.insert(runs.end(), piece_runs[p].begin(), piece_runs[p].end());
            runs_end[pieces[p].span] = runs.size();
            span_ok[pieces[p].span] &= piece_ok[p];
        }
        if (unlocked)
        {
            lock.lock();
            endUnlockedScanLocked();
        }

        size_t run_at = 0;
        for (size_t i = 0; i < spans.size(); ++i)
        {
            const UffdSpan& span = spans[i];
            const bool ok = span_ok[i] != 0;
            if (stats)
            {
                stats->dirty_runs += static_cast<uint32_t>(runs_end[i] - run_at);
                stats->spans_touched += runs_end[i] != run_at ? 1u : 0u;
                for (size_t r = run_at; r < runs_end[i]; ++r)
                {
                    stats->dirty_bytes += runs[r].size;
                }
            }
            for (; run_at < runs_end[i]; ++run_at)
            {
                const WriteRange& run = runs[run_at];
                armed_intervals_.insert(run.addr, run.addr + run.size);
                if (!markOverlappingLocked(0, run.addr, run.size, write_cause::scan))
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
            ++span_fallbacks_;
            fell_back = true;
            if (stats)
            {
                ++stats->span_fallbacks;
            }
            // A VMA inside the coalesced span was remapped or unmapped and lost VM_UFFD_WP. The parts that kept their
            // tracking are scanned as one; only the watches over the lost parts are read one by one (collectLocked
            // re-arms or detaches their ranges), since that costs a registration each and reads as written.
            const uint64_t span_end = span.addr + span.size;
            std::vector<Interval> lost;
            untrackedIntervals(span.addr, span_end, lost);
            if (lost.empty())
            {
                lost.push_back({span.addr, span_end});
            }
            uint64_t good_from = span.addr;
            auto scan_good = [&](uint64_t start, uint64_t end) {
                if (end <= start)
                {
                    return;
                }
                std::vector<WriteRange> good_runs;
                if (!write_tracker_os::collect(start, end - start, WriteTracking::uffd_wp, true, good_runs, false))
                {
                    lost.push_back({start, end});
                    return;
                }
                for (const WriteRange& run : good_runs)
                {
                    armed_intervals_.insert(run.addr, run.addr + run.size);
                    if (!markOverlappingLocked(0, run.addr, run.size, write_cause::scan))
                    {
                        handleUnwatchedRunLocked(run.addr, run.addr + run.size);
                    }
                }
            };
            const size_t lost_found = lost.size();
            for (size_t k = 0; k < lost_found; ++k)
            {
                const Interval iv = lost[k];
                scan_good(good_from, iv.start);
                good_from = iv.end;
            }
            scan_good(good_from, span_end);
            std::vector<WatchId> overlapping;
            for (const Interval& iv : lost)
            {
                collectOverlappingLocked(iv.start, iv.end, overlapping, nullptr);
            }
            std::sort(overlapping.begin(), overlapping.end());
            overlapping.erase(std::unique(overlapping.begin(), overlapping.end()), overlapping.end());
            std::vector<Interval> watched_intervals;
            if (span.bridged)
            {
                std::vector<WatchId> unused;
                collectOverlappingLocked(span.addr, span_end, unused, &watched_intervals);
            }
            fallback_collects_ += overlapping.size();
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
                uint8_t causes = 0;
                if (collectLocked(wid, wit->second, stats ? &stats->dead_detached : nullptr, &watch_failed, &causes))
                {
                    wit->second.pending = true;
                    wit->second.causes |= causes;
                    notePendingLocked(wid);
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
        if (counted && walk > gate_walk_)
        {
            // A newer walk's baseline is kept; one that fell back re-armed or dropped ranges one by one, and leaves
            // none until the next clean walk.
            gate_walk_ = walk;
            gate_valid_ = !fell_back;
            gate_faults_ = faults;
            gate_mappings_ = mappings;
        }
        else if (fell_back)
        {
            gate_valid_ = false;
        }
        waitForScansLocked(lock);
        if (spans_dirty_)
        {
            rebuildUffdSpansLocked();
        }
        handOutPendingLocked(pending_out, cursor);
        return true;
    }

    bool WriteTracker::takePending(WatchId id, uint8_t* causes)
    {
        std::lock_guard lock(mutex_);
        auto it = watches_.find(id);
        if (it == watches_.end() || !it->second.pending)
        {
            return false;
        }
        it->second.pending = false;
        if (causes)
        {
            *causes = it->second.causes;
        }
        it->second.causes = 0;
        pending_watches_.erase(id);
        pendingConsumedLocked(id, it->second);
        return true;
    }

    void WriteTracker::pendingConsumedLocked(WatchId id, WatchState& w)
    {
        if (!w.keep_spans)
        {
            w.written.clear();
            return;
        }
        if (!w.written.empty())
        {
            w.pending = true;
            w.causes |= write_cause::producer | write_cause::primary;
            notePendingLocked(id);
        }
    }

    uint64_t WriteTracker::writerVersion() const
    {
        return writer_version_.load(std::memory_order_acquire);
    }

    void WriteTracker::keepWrittenSpans(WatchId id)
    {
        std::lock_guard lock(mutex_);
        if (auto it = watches_.find(id); it != watches_.end())
        {
            it->second.keep_spans = true;
        }
    }

    void WriteTracker::takeWrittenSpans(WatchId id, uint64_t through_version, std::vector<CoveredSpan>& out)
    {
        out.clear();
        std::lock_guard lock(mutex_);
        auto it = watches_.find(id);
        if (it == watches_.end())
        {
            return;
        }
        for (const CoveredSpan& span : it->second.written.since(0))
        {
            if (span.version <= through_version)
            {
                out.push_back(span);
            }
        }
        it->second.written.dropThrough(through_version);
    }

    bool WriteTracker::isPending(WatchId id) const
    {
        std::lock_guard lock(mutex_);
        const auto it = watches_.find(id);
        return it != watches_.end() && it->second.pending;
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
            for (size_t i = 0; i < w.ranges.size(); ++i)
            {
                const WriteRange& r = w.ranges[i];
                if (w.modes[i] == WriteTracking::producer)
                {
                    continue;
                }
                runs.clear();
                if (!write_tracker_os::collect(r.addr, r.size, WriteTracking::soft_dirty, false, runs) ||
                    !runs.empty())
                {
                    w.causes |= write_cause::epoch | primaryCause(w, r.addr, r.size);
                    w.pending = true;
                    notePendingLocked(id);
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

    WriteTracker::Counters WriteTracker::counters() const
    {
        std::lock_guard lock(mutex_);
        Counters c{};
        c.watches = watches_.size();
        for (const auto& [id, w] : watches_)
        {
            c.ranges += w.ranges.size();
            for (const WriteRange& r : w.ranges)
            {
                c.watched_bytes += r.size;
            }
        }
        c.spans = merged_uffd_spans_.size();
        c.pending = pending_watches_.size();
        c.span_fallbacks = span_fallbacks_;
        c.fallback_collects = fallback_collects_;
        c.lost_ranges = lost_ranges_;
        c.harvests_skipped = harvests_skipped_;
        return c;
    }
} // namespace ame::platform
