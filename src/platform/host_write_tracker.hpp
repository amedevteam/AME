#pragma once

#include "common/interval_set.hpp"
#include "common/span_coverage.hpp"

#include <array>
#include <atomic>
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
        // A watch the OS does not track: only reported writes (markWritten, noteProducerWrites) reach it, as kept
        // spans (keepWrittenSpans) of its first range, and harvest() never scans it. For memory whose other
        // writers do not matter to the caller, such as an image the GPU wrote, which only a newer reported write
        // replaces. 0 when tracking is off.
        WatchId watchReported(std::span<const WriteRange> ranges);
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
        // one lock and one scan per coalesced span instead of one per watch. With `written` (one entry per id), also
        // reports what takeWritten() would have returned for each: 0 when unwritten, else its write_cause bits. A
        // watch that lost tracking stays pending, so its next check sees it too.
        void rearmBatch(std::span<const WatchId> ids, std::span<uint8_t> written = {});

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
            uint32_t spans_touched{0};
            uint64_t dirty_bytes{0};
            uint32_t pieces_scanned{0}; // the spans cut to kScanPieceSize for the scan threads
            uint64_t bytes_scanned{0};
            uint64_t largest_span{0};
            double lock_wait_ms{0.0};
            double walk_ms{0.0}; // the PAGEMAP_SCANs (part of scan_ms)
            double scan_ms{0.0};
            bool skipped{false};     // nothing walked: no page faulted since a complete walk (fields above stay 0)
            bool after_remap{false}; // walked because a mapping changed since the last complete walk
        };

        // In uffd_wp mode, sweeps all watched ranges in coalesced contiguous spans, re-arms written pages, records
        // every overlapping watch as pending, and returns the current set of pending watch IDs. Returns false when
        // the active mode does not support coalesced harvesting (callers fall back to per-watch takeWritten()).
        // Every write to a protected page faults, so when the process has taken no page fault and changed no mapping
        // since a complete walk began, nothing was written since and the walk is skipped (AME_HARVEST_FAULT_GATE).
        // With `cursor` (0 at first, then what the last call left there) only the watches marked pending since that
        // call are handed out, so a consumer that let a pending flag stand is not handed the watch again until it is
        // written again; the cursor moves past them.
        bool harvest(std::vector<WatchId>& pending_out, HarvestStats* stats = nullptr, uint64_t* cursor = nullptr);

        // A mapping of the process was replaced, removed or discarded (host_vm): its pages can change without a
        // fault, so the next harvest walks them. Callable before the tracker exists.
        static void noteMappingChange() noexcept;

        // Consumes a pending dirty flag recorded by harvest(), markWritten(), or an overlapping takeWritten()
        // without issuing a kernel scan.
        bool takePending(WatchId id, uint8_t* causes = nullptr);

        // Writers that report their writes (markWritten, noteProducerWrites) give each call a version (read without
        // the lock: a write reported later has a higher one), and a watch records the bytes of its first range each
        // version wrote (the rest of the watch's ranges are views of the
        // same pages; a write seen only there leaves its first range unknown). Once kept, a watch's spans stay
        // until its consumer takes them, and the watch stays pending while it holds any: consuming the pending flag
        // elsewhere (a re-arm before an upload) cannot lose a write the consumer has not uploaded.
        uint64_t writerVersion() const;
        void keepWrittenSpans(WatchId id);
        // Moves the spans written at or before `through_version` into `out` (clears it first).
        void takeWrittenSpans(WatchId id, uint64_t through_version, std::vector<CoveredSpan>& out);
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
            uint64_t harvests_skipped{0}; // harvest() calls that walked nothing (no page fault since a walk)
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
            SpanCoverage written{};   // reported writes into `primary` by version (writerVersion())
            bool keep_spans{false};   // keepWrittenSpans()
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
        static constexpr uint64_t kScanPieceSize = 32ull << 20;         // the most harvest() walks in one scan job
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
        // Sets a watch pending (its `pending` flag is the caller's) and logs it for harvest()'s cursor.
        void notePendingLocked(WatchId id);
        void handOutPendingLocked(std::vector<WatchId>& out, uint64_t* cursor);
        // After a watch's pending flag was consumed: kept spans make it pending again, others are dropped.
        void pendingConsumedLocked(WatchId id, WatchState& w);
        void collectOverlappingLocked(uint64_t start, uint64_t end, std::vector<WatchId>& watches_out,
                                      std::vector<Interval>* intervals_out) const;
        void handleUnwatchedRunLocked(uint64_t start, uint64_t end);
        // uffd_wp: arms [start, end) for a new watch. Arming the pages other watches already hold would drop the
        // writes they have not been told about yet, so those are read and re-protected in one walk and the watches
        // over them marked first. False when part of the range cannot be armed.
        bool armKeepingWritesLocked(uint64_t start, uint64_t end);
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
        // Watches as they were marked pending, by sequence number, once a harvest() has asked with a cursor. The
        // oldest half goes past kPendingLogMax; a cursor from before pending_log_floor_ is handed every pending watch.
        static constexpr size_t kPendingLogMax = 65536;
        std::vector<std::pair<uint64_t, WatchId>> pending_log_{};
        uint64_t pending_seq_{1};
        uint64_t pending_log_floor_{0};
        bool pending_log_on_{false};
        std::atomic<uint64_t> writer_version_{0}; // raised under mutex_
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
        // The fault gate: the process's fault count and mapping changes read before the latest complete harvest walk
        // (by start) began, and that walk's sequence number. A walk with fallbacks leaves no baseline.
        bool fault_gate_{false};
        bool gate_valid_{false};
        uint64_t gate_faults_{0};
        uint64_t gate_mappings_{0};
        uint64_t gate_walk_{0};
        uint64_t walks_started_{0};
        uint64_t harvests_skipped_{0};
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
        // uffd_wp: appends the runs of written pages in [addr, addr + size) and write-protects them in the same walk,
        // so a write landing meanwhile either shows in the runs or faults and stays recorded. False when part of the
        // range lost its tracking (some written pages may then be protected without being reported).
        bool collectAndProtect(uint64_t addr, uint64_t size, std::vector<WriteRange>& runs) noexcept;
        // Page faults the process has taken so far (every thread, the kernel's own accesses to user memory included).
        // Every write to a write-protected page takes one. False when the OS cannot tell.
        bool faultCount(uint64_t& out) noexcept;
        void clearEpoch() noexcept;
        uint64_t pageSize() noexcept;
    } // namespace write_tracker_os
} // namespace ame::platform
