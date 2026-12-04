#pragma once

#include "nt/guest_clock.hpp"
#include "nt/handle_table.hpp"
#include "nt/nt_types.hpp"
#include "nt/vfs.hpp"
#include "common/pe_image.hpp"
#include "platform/host_sync.hpp"
#include "platform/host_vm.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace ame::nt
{
    class WaitableObject : public NtObject
    {
      public:
        WaitableObject(ObjectType type, platform::SyncHandle handle, std::string name = {});
        ~WaitableObject() override;

        WaitableObject(const WaitableObject&) = delete;
        WaitableObject& operator=(const WaitableObject&) = delete;

        platform::SyncHandle nativeHandle() const noexcept { return handle_; }
        Ntstatus wait(std::optional<int64_t> timeout_100ns);

        static uint64_t currentThreadId() noexcept;
        // In guest time (guestDeadline): timeouts do not run while guest time is paused.
        static std::optional<GuestClock::time_point> computeDeadline(std::optional<int64_t> timeout_100ns) noexcept;

      protected:
        platform::SyncHandle handle_{platform::kInvalidSyncHandle};
    };

    class NtEvent final : public WaitableObject
    {
      public:
        NtEvent(EventType type, bool initial_state, std::string name = {});

        bool set();
        bool reset();
        bool pulse();

        bool isSignaled() const;
        EventType getEventType() const noexcept { return event_type_; }

      private:
        EventType event_type_;
    };

    class NtMutant final : public WaitableObject
    {
      public:
        explicit NtMutant(bool initial_owner, std::string name = {});

        Ntstatus release(int32_t* previous_count = nullptr);
    };

    class NtSemaphore final : public WaitableObject
    {
      public:
        NtSemaphore(int32_t initial_count, int32_t max_count, std::string name = {});

        Ntstatus release(int32_t release_count, int32_t* previous_count = nullptr);

        int32_t currentCount() const;
        int32_t maxCount() const noexcept { return max_count_; }

      private:
        int32_t max_count_{1};
    };

    class NtSection final : public NtObject
    {
      public:
        // Data sections are backed by one host shared-memory object so every view aliases the same pages:
        // an anonymous memfd for pagefile sections, the host file itself for file-backed ones (opened for
        // writing only when the section protection allows it). SEC_IMAGE sections keep the parsed PE and build
        // a private relocated copy per view.
        NtSection(std::shared_ptr<NtFile> backing_file, uint64_t max_size, uint32_t page_protection,
                   uint32_t alloc_attributes, std::string name = {},
                   std::shared_ptr<const pe::Image> image = nullptr);
        ~NtSection() override;

        const std::shared_ptr<NtFile>& backingFile() const noexcept { return backing_file_; }
        uint64_t maximumSize() const noexcept { return maximum_size_.load(std::memory_order_acquire); }
        uint32_t pageProtection() const noexcept { return page_protection_; }
        uint32_t allocationAttributes() const noexcept { return alloc_attributes_; }
        bool isImage() const noexcept { return image_ != nullptr; }
        const std::shared_ptr<const pe::Image>& image() const noexcept { return image_; }
        platform::VmSectionHandle hostSection() const noexcept { return host_section_; }
        // Whether shared (non copy-on-write) views may be writable.
        bool backingWritable() const noexcept;

        // NtExtendSection: grows a data section; existing views keep their size.
        Ntstatus extend(uint64_t new_size);

      private:
        std::shared_ptr<NtFile> backing_file_{};
        std::atomic<uint64_t> maximum_size_{0};
        uint32_t page_protection_{kPageReadWrite};
        uint32_t alloc_attributes_{kSecCommit};
        std::shared_ptr<const pe::Image> image_{};
        platform::VmSectionHandle host_section_{platform::kInvalidVmSection};
        std::mutex mutex_{};
    };

    class NtThread final : public WaitableObject
    {
      public:
        struct alignas(4096) TebStorage
        {
            Teb64 header{};
            uint8_t tail[0x2000 - sizeof(Teb64)]{};
        };
        static_assert(sizeof(TebStorage) == 0x2000);

        NtThread(uint64_t unique_process, uint64_t unique_thread, uint64_t peb_va, bool suspended);
        ~NtThread() override;

        Teb64& teb() noexcept { return teb_->header; }
        const Teb64& teb() const noexcept { return teb_->header; }
        uint64_t tebVa() const noexcept { return reinterpret_cast<uint64_t>(&teb_->header); }
        uint64_t uniqueProcess() const noexcept { return unique_process_; }
        uint64_t uniqueThread() const noexcept { return unique_thread_; }
        uint64_t* tlsArray() noexcept { return tls_array_; }

        Ntstatus exitStatus() const noexcept { return exit_status_.load(std::memory_order_acquire); }
        bool hasExited() const noexcept { return exited_.load(std::memory_order_acquire); }

        uint32_t resume() noexcept;
        uint32_t suspend() noexcept;
        void waitWhileSuspended() noexcept;
        void abortBeforeStart() noexcept;
        void markExited(Ntstatus status) noexcept;
        // Exit path for the thread itself: abandons the mutexes it still owns, then signals the thread.
        void exitCurrentThread(Ntstatus status) noexcept;

        void attachOsThread(std::thread t) noexcept { os_thread_ = std::move(t); }
        // The host thread has returned from its body, so join() does not block. NtTerminateThread marks a thread
        // exited while its host thread may still be running guest code.
        void markOsThreadDone() noexcept { os_thread_done_.store(true, std::memory_order_release); }
        bool osThreadDone() const noexcept { return os_thread_done_.load(std::memory_order_acquire); }
        void join() noexcept;

      private:
        uint64_t unique_process_{0};
        uint64_t unique_thread_{0};
        std::unique_ptr<TebStorage> teb_{};
        uint64_t tls_array_[64]{};

        std::mutex suspend_mutex_{};
        std::condition_variable suspend_cv_{};
        uint32_t suspend_count_{0};
        bool aborted_{false};

        std::atomic<Ntstatus> exit_status_{kStatusPending};
        std::atomic<bool> exited_{false};
        std::atomic<bool> os_thread_done_{false};
        std::thread os_thread_{};
    };

    Ntstatus waitForSingleObject(const std::shared_ptr<NtObject>& obj, std::optional<int64_t> timeout_100ns);
    Ntstatus waitForMultipleObjects(const std::vector<std::shared_ptr<NtObject>>& objs, bool wait_all,
                                       std::optional<int64_t> timeout_100ns);
} // namespace ame::nt
