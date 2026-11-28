#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <span>
#include <unordered_map>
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
    };

    const char* writeTrackingName(WriteTracking mode) noexcept;

    struct WriteRange
    {
        uint64_t addr{0};
        uint64_t size{0};
    };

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
        void unwatch(WatchId id) noexcept;

        // Whether a page of the watch was written since the watch started or since the last call that returned
        // true. Cheap enough to call before every use. With soft_dirty, a write is reported at most once per epoch
        // as it happens and again after the epoch ends (one spare true), and writes after the first call of an
        // epoch only after it ends.
        bool takeWritten(WatchId id);

        // Ends a soft-dirty epoch (once per frame): records which watches were written and clears the bits. No-op in
        // the other modes.
        void nextEpoch();

        size_t watchCount() const;

        WriteTracker(const WriteTracker&) = delete;
        WriteTracker& operator=(const WriteTracker&) = delete;

      private:
        WriteTracker();

        struct WatchState
        {
            std::vector<WriteRange> ranges{};
            std::vector<WriteTracking> modes{};
            bool pending{false};      // written, found while collecting an overlapping watch or at an epoch end
            uint64_t live_epoch{0};   // soft_dirty: the epoch whose live bits were already reported
        };

        bool collectLocked(WatchId id, WatchState& w);
        void markOverlappingLocked(WatchId except, uint64_t addr, uint64_t size);

        WriteTracking mode_{WriteTracking::none};
        mutable std::mutex mutex_{};
        WatchId next_id_{1};
        std::unordered_map<WatchId, WatchState> watches_{};
        std::multimap<uint64_t, std::pair<uint64_t, WatchId>> by_addr_{}; // range start -> (end, watch)
        uint64_t max_range_{0};
        uint64_t epoch_{1};
    };

    // OS backend (host_write_tracker_{linux,win32}.cpp).
    namespace write_tracker_os
    {
        WriteTracking init() noexcept;
        // Arms [addr, addr + size) (page aligned) and returns how it is tracked; none when it cannot be.
        WriteTracking arm(uint64_t addr, uint64_t size) noexcept;
        void disarm(uint64_t addr, uint64_t size, WriteTracking mode) noexcept;
        // Appends the runs of written pages to `runs`; with `reset` they are armed again. False when the range lost
        // its tracking (remapped) or cannot be read; the caller then treats it as written and arms it again.
        bool collect(uint64_t addr, uint64_t size, WriteTracking mode, bool reset,
                     std::vector<WriteRange>& runs) noexcept;
        void clearEpoch() noexcept;
        uint64_t pageSize() noexcept;
    } // namespace write_tracker_os
} // namespace ame::platform
