#include "platform/host_write_tracker.hpp"

#include <algorithm>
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

    WriteTracker::WatchId WriteTracker::watch(std::span<const WriteRange> ranges)
    {
        if (mode_ == WriteTracking::none)
        {
            return 0;
        }
        const uint64_t page = write_tracker_os::pageSize();
        WatchState w{};
        for (const WriteRange& r : ranges)
        {
            const uint64_t begin = r.addr & ~(page - 1);
            const uint64_t end = (r.addr + r.size + page - 1) & ~(page - 1);
            if (end <= begin)
            {
                continue;
            }
            w.ranges.push_back({begin, end - begin});
        }
        if (w.ranges.empty())
        {
            return 0;
        }
        std::lock_guard lock(mutex_);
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
            w.modes.push_back(m);
        }
        w.live_epoch = epoch_;
        const WatchId id = next_id_++;
        for (const WriteRange& r : w.ranges)
        {
            by_addr_.emplace(r.addr, std::pair{r.addr + r.size, id});
            max_range_ = std::max(max_range_, r.size);
        }
        watches_.emplace(id, std::move(w));
        return id;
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
            write_tracker_os::disarm(w.ranges[i].addr, w.ranges[i].size, w.modes[i]);
            auto [first, last] = by_addr_.equal_range(w.ranges[i].addr);
            for (auto e = first; e != last; ++e)
            {
                if (e->second.second == id)
                {
                    by_addr_.erase(e);
                    break;
                }
            }
        }
        watches_.erase(it);
    }

    void WriteTracker::markOverlappingLocked(WatchId except, uint64_t addr, uint64_t size)
    {
        const uint64_t end = addr + size;
        for (auto it = by_addr_.lower_bound(addr > max_range_ ? addr - max_range_ : 0);
             it != by_addr_.end() && it->first < end; ++it)
        {
            if (it->second.first > addr && it->second.second != except)
            {
                watches_[it->second.second].pending = true;
            }
        }
    }

    bool WriteTracker::collectLocked(WatchId id, WatchState& w)
    {
        bool written = std::exchange(w.pending, false);
        std::vector<WriteRange> runs;
        for (size_t i = 0; i < w.ranges.size(); ++i)
        {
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
            if (!write_tracker_os::collect(r.addr, r.size, w.modes[i], true, runs))
            {
                written = true;
                markOverlappingLocked(id, r.addr, r.size);
                continue;
            }
            for (const WriteRange& run : runs)
            {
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
} // namespace ame::platform
