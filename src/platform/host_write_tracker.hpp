#pragma once

#include "common/interval_set.hpp"

#include <array>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ame::platform
{
    // How writes are noticed. Every mode tracks page table entries, so a write through one view of shared memory
    // does not mark the same page in another view: callers watch every view that can be written.
    enum class WriteTracking : uint8_t
    {
        none,
        // Linux: userfaultfd write protection in async mode, read and re-armed per range through PAGEMAP_SCAN.
        uffd_wp,
        // Linux: soft-dirty bits. Clearing them is process-wide, so they are harvested and cleared once per epoch.
        soft_dirty,
        // Win32: GetWriteWatch on MEM_WRITE_WATCH reservations.
        write_watch,
        // Win32: read-only pages and a vectored exception handler that marks the page and restores write access.
        guard_pages,
        // Not watched by the OS: the only writer reports its writes (noteProducerWrites).
        producer,
    };

    const char* writeTrackingName(WriteTracking mode) noexcept;

    struct WriteRange
    {
        uint64_t addr{0};
        uint64_t size{0};
        bool operator==(const WriteRange&) const noexcept = default;
    };

    // Why a watch reads as written (bits, for diagnostics).
    namespace write_cause
    {
        constexpr uint8_t scan = 1;      // a written run found by harvest()
        constexpr uint8_t rearm = 2;     // a written run found while re-arming or collecting another watch
        constexpr uint8_t lost = 4;      // a range lost its tracking (remapped or unmapped): read as written
        constexpr uint8_t producer = 8;  // noteProducerWrites()
        constexpr uint8_t reported = 16; // markWritten()
        constexpr uint8_t epoch = 32;    // soft-dirty bits at an epoch end
        constexpr uint8_t own = 64;      // the watch's own collection found the run
        constexpr uint8_t primary = 128; // a run hit the watch's first range, not only the aliases after it
    } // namespace write_cause

    // Process-wide (soft-dirty clears and userfaultfd registrations are per process); thread-safe.
    class WriteTracker
    {
      public:
        using WatchId = uint64_t; // 0: not tracked

        static WriteTracker& instance();

        // The process's mode (AME_WRITE_TRACKER=off|uffd|soft-dirty picks one on Linux). Win32 decides per range
        // between write_watch and guard_pages and reports write_watch.
        WriteTracking mode() const noexcept { return mode_; }

        // Starts tracking writes to `ranges` (widened to whole pages); writes before the call are not reported. 0
        // when a range cannot be tracked, and the caller compares contents instead.
        WatchId watch(std::span<const WriteRange> ranges);
        // Batched form of watch(): registers multiple watches under a single lock acquisition and coalesces
        // touching/overlapping uffd_wp arm() ioctls across the batch. Writes 0 to out_ids[i] when item i cannot
        // be tracked.
        void watchBatch(std::span<const std::vector<WriteRange>> batch_ranges, std::span<WatchId> out_ids);
        void unwatch(WatchId id) noexcept;

        // Pre-registers a freshly mapped VMA [addr, addr + size) with userfaultfd WP mode without write-protecting
        // any pages. Future arm()/watch() calls inside the VMA then use UFFDIO_WRITEPROTECT under shared
        // mmap_read_lock with zero VMA splits, and harvest() can bridge small gaps within the registered region.
        // No-op outside uffd_wp mode.
        void registerRegion(uint64_t addr, uint64_t size) noexcept;

        // Removes [addr, addr + size) from the recorded registered uffd_wp region intervals without issuing any
        // kernel ioctl (for ranges that were unmapped or replaced with unregistered mappings). No-op outside
        // uffd_wp mode.
        void unregisterRegion(uint64_t addr, uint64_t size) noexcept;

        // Clears uffd_wp write protection on [addr, addr + size) and prevents harvest() from bridging gaps across it
        // (e.g. ranges imported via amdgpu userptr where write-protection would ping-pong with hmm_range_fault).
        // No-op outside uffd_wp mode.
        void excludeBridgedRange(uint64_t addr, uint64_t size) noexcept;

        // Appends every unique WatchId whose watched ranges (including aliases) overlap `ranges`.
        void watchesOverlapping(std::span<const WriteRange> ranges, std::vector<WatchId>& out) const;

        // True when `id` is live and none of its ranges were dropped after becoming unmapped/un-rearmable.
        bool isWatchIntact(WatchId id) const;

        // Whether a page of the watch was written since the watch started or since the last call that returned
        // true. Cheap enough to call before every use. With soft_dirty, a write is reported at most once per epoch
        // as it happens and again after the epoch ends (one spare true), and writes after the first call of an
        // epoch only after it ends.
        bool takeWritten(WatchId id, uint8_t* causes = nullptr);
        // takeWritten() for many watches whose result is not needed (re-arming before their pages are read again):
        // one lock and one scan per coalesced span instead of one per watch.
        void rearmBatch(std::span<const WatchId> ids);

        // Marks every watch overlapping `ranges` as written (for host-side physical copies that bypass watched
        // guest VA page tables, such as XMem physical-page DMA).
        void markWritten(std::span<const WriteRange> ranges);

        // markWritten() for a writer that reports every write it makes, such as the storage loader filling texture
        // memory from files. The whole pages it wrote count as written by it alone from then on: later watches
        // inside them are not write-protected and only see writes reported here. This assumes the title never
        // writes loaded data with the CPU (AME_WRITE_TRACKER_PRODUCER=0 protects them anyway).
        void noteProducerWrites(std::span<const WriteRange> ranges);
        // [addr, addr + size) was remapped or freed: its pages are no longer the producer's.
        void dropProducerRange(uint64_t addr, uint64_t size) noexcept;

        struct HarvestStats
        {
            uint32_t spans_scanned{0};
            uint32_t span_fallbacks{0};
            uint32_t fallback_watches{0};
            uint32_t dead_detached{0};
            uint32_t dirty_runs{0};
            uint32_t unwatched_runs{0};
            double lock_wait_ms{0.0};
            double scan_ms{0.0};
        };

        // In uffd_wp mode, sweeps all watched ranges in coalesced contiguous spans, re-arms written pages, records
        // every overlapping watch as pending, and returns the current set of pending watch IDs. Returns false when
        // the active mode does not support coalesced harvesting (callers fall back to per-watch takeWritten()).
        bool harvest(std::vector<WatchId>& pending_out, HarvestStats* stats = nullptr);

        // Consumes a pending dirty flag recorded by harvest(), markWritten(), or an overlapping takeWritten()
        // without issuing a kernel scan.
        bool takePending(WatchId id, uint8_t* causes = nullptr);
        // Whether takePending() would return true, without consuming the flag.
        bool isPending(WatchId id) const;

        // Ends a soft-dirty epoch (once per frame): records which watches were written and clears the bits. No-op in
        // the other modes.
        void nextEpoch();

        size_t watchCount() const;
        size_t coalescedSpanCount() const;

        // Sizes and totals since startup, for logs.
        struct Counters
        {
            size_t watches{0};
            size_t ranges{0};         // watched ranges, aliases included
            uint64_t watched_bytes{0};
            size_t spans{0};
            size_t pending{0};
            uint64_t span_fallbacks{0};   // harvest() spans that lost tracking somewhere and were read per watch
            uint64_t fallback_collects{0};
            uint64_t lost_ranges{0};      // ranges whose tracking was lost, re-armed or detached
        };
        Counters counters() const;

        WriteTracker(const WriteTracker&) = delete;
        WriteTracker& operator=(const WriteTracker&) = delete;

      private:
        WriteTracker();

        struct WatchState
        {
            std::vector<WriteRange> ranges{};
            std::vector<WriteTracking> modes{};
            bool pending{false};      // written, found while collecting an overlapping watch or at an epoch end
            uint8_t causes{0};        // write_cause bits behind `pending`
            WriteRange primary{};     // the first range given to watch(), page aligned
            std::vector<WriteRange> exact{}; // the ranges given to watch(), merged but not widened to pages
            bool degraded{false};     // at least one sub-range became unmapped/un-rearmable and was removed
            uint64_t live_epoch{0};   // soft_dirty: the epoch whose live bits were already reported
        };

        struct IndexEntry
        {
            uint64_t start{0};
            uint64_t end{0};
            WatchId watch{0};
        };

        struct UffdSpan
        {
            uint64_t addr{0};
            uint64_t size{0};
            bool bridged{false};
        };

        static constexpr uint64_t kMaxBridgeGap = 4ull << 20;           // max bridged gap inside a registered region
        static constexpr uint64_t kMaxBridgedSpanSize = 64ull << 20;    // cap bridged span size to bound scan/fallback
        static constexpr size_t kMaxHotUnwatchedGaps = 4096;
        static constexpr size_t kMaxSeenUnwatchedGaps = 16384;
        // Watched ranges are kept in a spatial hash per size class whose buckets are as large as the class's longest
        // range (64 KiB, 1 MiB, 16 MiB, ...), so every range sits in one or two buckets and a bucket holds only a few
        // ranges per overlapping view: inserts and erases touch two short vectors, and a query visits few buckets.
        static constexpr size_t kIndexClasses = 13;
        static constexpr uint32_t indexShift(size_t c) noexcept
        {
            return c + 1 < kIndexClasses ? static_cast<uint32_t>(16 + 4 * c) : 63;
        }

        static std::vector<WriteRange> normalizeRanges(std::span<const WriteRange> ranges, uint64_t page,
                                                       bool merge_adjacent);
        static size_t indexClass(uint64_t length) noexcept;

        template <typename Fn>
        void forEachOverlappingEntryLocked(uint64_t start, uint64_t end, Fn&& fn) const;

        bool collectLocked(WatchId id, WatchState& w, uint32_t* dead_detached = nullptr, bool* had_failure = nullptr,
                           uint8_t* causes = nullptr);
        void insertIndexEntryLocked(uint64_t start, uint64_t end, WatchId id);
        void eraseIndexEntryLocked(uint64_t start, uint64_t end, WatchId id) noexcept;
        bool markOverlappingLocked(WatchId except, uint64_t addr, uint64_t size, uint8_t cause);
        static uint8_t primaryCause(const WatchState& w, uint64_t addr, uint64_t size) noexcept;
        void collectOverlappingLocked(uint64_t start, uint64_t end, std::vector<WatchId>& watches_out,
                                      std::vector<Interval>* intervals_out) const;
        void handleUnwatchedRunLocked(uint64_t start, uint64_t end);
        void pruneUnregisteredGapsLocked(uint64_t span_start, uint64_t span_end,
                                         std::vector<Interval>& watched_intervals, bool no_watch_failed);
        void rebuildUffdSpansLocked();
        bool producerOwnedLocked(const WriteRange& r) const noexcept;
        // uffd_edges_ bookkeeping for a uffd_wp watch range entering (+1) or leaving (-1).
        void addUffdEdgeLocked(uint64_t start, uint64_t end, int delta);
        // harvest() and rearmBatch() read and re-arm pages with the mutex released. The kernel keeps the written
        // bits, so a scan racing another one or a markWritten() loses nothing; what the scanner owes is telling the
        // watches over the runs it re-armed, which it does after taking the mutex again. Until then those writes are
        // invisible to everyone else, so anything that answers "was it written" from the kernel or the pending flags
        // (harvest's result, takeWritten) first waits for unpublished scans, and so do new watches, which a scan
        // that started before them would otherwise mark with writes made before they existed. While someone waits,
        // new scans keep the mutex, so waiters are not starved.
        bool beginUnlockedScanLocked() noexcept;
        void endUnlockedScanLocked() noexcept;
        void waitForScansLocked(std::unique_lock<std::mutex>& lock);

        WriteTracking mode_{WriteTracking::none};
        bool producer_enabled_{true};
        IntervalSet producer_intervals_{};
        mutable std::mutex mutex_{};
        std::condition_variable scans_done_{};
        uint32_t scans_in_flight_{0};
        uint32_t scan_waiters_{0};
        WatchId next_id_{1};
        std::unordered_map<WatchId, WatchState> watches_{};
        std::unordered_set<WatchId> pending_watches_{};
        std::array<std::unordered_map<uint64_t, std::vector<IndexEntry>>, kIndexClasses> index_{};
        uint64_t index_classes_used_{0}; // bit c: index_[c] is not empty
        IntervalSet registered_regions_{};
        IntervalSet armed_intervals_{};
        IntervalSet hot_unwatched_gaps_{};
        IntervalSet seen_unwatched_gaps_{};
        std::vector<UffdSpan> merged_uffd_spans_{};
        // How many uffd_wp watch ranges start (+) and end (-) at each address, sorted by address with no zero
        // entries, so that the merged spans come from one walk instead of sorting every watch's ranges again.
        // Changes are appended to uffd_edge_log_ and folded in when the spans are rebuilt.
        using UffdEdge = std::pair<uint64_t, int64_t>;
        void foldUffdEdgesLocked();
        std::vector<UffdEdge> uffd_edges_{};
        std::vector<UffdEdge> uffd_edge_log_{};
        bool spans_dirty_{true};
        uint64_t epoch_{1};
        uint64_t span_fallbacks_{0};
        uint64_t fallback_collects_{0};
        uint64_t lost_ranges_{0};
    };

    // OS backend (host_write_tracker_{linux,win32}.cpp).
    namespace write_tracker_os
    {
        WriteTracking init() noexcept;
        // Pre-registers a whole VMA with uffd WP mode without write-protecting pages (no-op outside Linux uffd_wp).
        // Returns true if registration succeeded.
        bool registerRegion(uint64_t addr, uint64_t size) noexcept;
        // Clears uffd write protection on [addr, addr + size) without unregistering the VMA (no-op outside Linux
        // uffd_wp).
        void unprotect(uint64_t addr, uint64_t size) noexcept;
        // Read-only check that every VMA in [addr, addr + size) carries async uffd WP tracking (false outside Linux
        // uffd_wp).
        bool checkWpAsync(uint64_t addr, uint64_t size) noexcept;
        // Arms [addr, addr + size) (page aligned) and returns how it is tracked; none when it cannot be.
        WriteTracking arm(uint64_t addr, uint64_t size) noexcept;
        void disarm(uint64_t addr, uint64_t size, WriteTracking mode) noexcept;
        // Appends the runs of written pages to `runs`; with `reset` they are armed again. False when the range lost
        // its tracking (remapped) or cannot be read; when `rearm_on_fail` is true, tries to arm it again before
        // returning false and reports whether re-arming succeeded in `*rearmed` (when non-null).
        bool collect(uint64_t addr, uint64_t size, WriteTracking mode, bool reset,
                     std::vector<WriteRange>& runs, bool rearm_on_fail = true, bool* rearmed = nullptr) noexcept;
        void clearEpoch() noexcept;
        uint64_t pageSize() noexcept;
    } // namespace write_tracker_os
} // namespace ame::platform
