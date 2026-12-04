#include "nt/sync_objects.hpp"

#include <span>
#include <utility>

namespace ame::nt
{
    namespace
    {
        Ntstatus mapWaitStatus(platform::SyncStatus st, bool wait_all, uint32_t index) noexcept
        {
            switch (st)
            {
            case platform::SyncStatus::ok:
                return wait_all ? kStatusSuccess : (kStatusWait0 + static_cast<Ntstatus>(index));
            case platform::SyncStatus::abandoned:
                return kStatusAbandonedWait0 + static_cast<Ntstatus>(wait_all ? 0u : index);
            case platform::SyncStatus::timeout:
                return kStatusTimeout;
            default:
                return kStatusInvalidParameter;
            }
        }

        // A host wait whose timeout runs in guest time: the host wait lasts the guest time left, and a host
        // timeout only counts once guest time reached the deadline (it does not while paused). Guest time never
        // runs faster than host time, so this never waits past the deadline.
        platform::SyncStatus guestTimedWait(const platform::SyncHandle* handles, uint32_t count, bool wait_all,
                                            std::optional<int64_t> timeout_100ns, uint32_t& out_index) noexcept
        {
            if (!timeout_100ns || *timeout_100ns == 0)
            {
                return platform::hostSync().wait(handles, count, wait_all, timeout_100ns.has_value(), 0, out_index);
            }
            const GuestClock::time_point deadline = *guestDeadline(timeout_100ns);
            for (;;)
            {
                const int64_t left_ns = (deadline - GuestClock::now()).count();
                const int64_t left_100ns = left_ns <= 0 ? 0 : (left_ns + 99) / 100;
                const auto st =
                    platform::hostSync().wait(handles, count, wait_all, true, -left_100ns, out_index);
                if (st != platform::SyncStatus::timeout || left_100ns == 0)
                {
                    return st;
                }
            }
        }
    } // namespace

    WaitableObject::WaitableObject(ObjectType type, platform::SyncHandle handle, std::string name)
        : NtObject(type, std::move(name)),
          handle_(handle)
    {
    }

    WaitableObject::~WaitableObject()
    {
        if (handle_ != platform::kInvalidSyncHandle)
        {
            platform::hostSync().close(handle_);
            handle_ = platform::kInvalidSyncHandle;
        }
    }

    uint64_t WaitableObject::currentThreadId() noexcept
    {
        return platform::hostSync().currentThreadId();
    }

    std::optional<GuestClock::time_point> WaitableObject::computeDeadline(std::optional<int64_t> timeout_100ns) noexcept
    {
        return guestDeadline(timeout_100ns);
    }

    Ntstatus WaitableObject::wait(std::optional<int64_t> timeout_100ns)
    {
        if (handle_ == platform::kInvalidSyncHandle)
        {
            return kStatusInvalidHandle;
        }
        uint32_t out_index = 0;
        const auto st = guestTimedWait(&handle_, 1, false, timeout_100ns, out_index);
        return mapWaitStatus(st, false, out_index);
    }

    NtEvent::NtEvent(EventType type, bool initial_state, std::string name)
        : WaitableObject(ObjectType::event,
                          platform::hostSync().createEvent(type == EventType::notification, initial_state),
                          std::move(name)),
          event_type_(type)
    {
    }

    bool NtEvent::set()
    {
        bool prev = false;
        (void)platform::hostSync().eventSet(handle_, &prev);
        return prev;
    }

    bool NtEvent::reset()
    {
        bool prev = false;
        (void)platform::hostSync().eventReset(handle_, &prev);
        return prev;
    }

    bool NtEvent::pulse()
    {
        bool prev = false;
        (void)platform::hostSync().eventPulse(handle_, &prev);
        return prev;
    }

    bool NtEvent::isSignaled() const
    {
        bool signaled = false;
        (void)platform::hostSync().eventRead(handle_, signaled);
        return signaled;
    }

    NtMutant::NtMutant(bool initial_owner, std::string name)
        : WaitableObject(ObjectType::mutant, platform::hostSync().createMutex(initial_owner), std::move(name))
    {
    }

    Ntstatus NtMutant::release(int32_t* previous_count)
    {
        const auto st = platform::hostSync().mutexRelease(handle_, previous_count);
        switch (st)
        {
        case platform::SyncStatus::ok:
            return kStatusSuccess;
        case platform::SyncStatus::not_owned:
            return kStatusMutantNotOwned;
        default:
            return kStatusInvalidParameter;
        }
    }

    NtSemaphore::NtSemaphore(int32_t initial_count, int32_t max_count, std::string name)
        : WaitableObject(ObjectType::semaphore, platform::hostSync().createSemaphore(initial_count, max_count),
                          std::move(name)),
          max_count_(max_count)
    {
    }

    Ntstatus NtSemaphore::release(int32_t release_count, int32_t* previous_count)
    {
        const auto st = platform::hostSync().semaphoreRelease(handle_, release_count, previous_count);
        switch (st)
        {
        case platform::SyncStatus::ok:
            return kStatusSuccess;
        case platform::SyncStatus::limit_exceeded:
            return kStatusSemaphoreLimitExceeded;
        default:
            return kStatusInvalidParameter;
        }
    }

    int32_t NtSemaphore::currentCount() const
    {
        int32_t count = 0;
        (void)platform::hostSync().semaphoreRead(handle_, count);
        return count;
    }

    NtSection::NtSection(std::shared_ptr<NtFile> backing_file, uint64_t max_size, uint32_t page_protection,
                           uint32_t alloc_attributes, std::string name, std::shared_ptr<const pe::Image> image)
        : NtObject(ObjectType::section, std::move(name)),
          backing_file_(std::move(backing_file)),
          maximum_size_(max_size),
          page_protection_(page_protection),
          alloc_attributes_(alloc_attributes),
          image_(std::move(image))
    {
        if (image_ || max_size == 0)
        {
            return;
        }
        host_section_ = backing_file_
                            ? platform::vmSectionOpenFile(backing_file_->hostPath(), backingWritable())
                            : platform::vmSectionCreate(max_size);
    }

    bool NtSection::backingWritable() const noexcept
    {
        const uint32_t base = page_protection_ & 0xFF;
        return base == kPageReadWrite || base == kPageExecuteReadWrite;
    }

    NtSection::~NtSection()
    {
        platform::vmSectionClose(host_section_);
    }

    Ntstatus NtSection::extend(uint64_t new_size)
    {
        std::lock_guard lock(mutex_);
        if (image_)
        {
            return kStatusSectionTooBig;
        }
        const uint64_t current = maximum_size_.load(std::memory_order_acquire);
        if (new_size <= current)
        {
            return kStatusSuccess;
        }
        if (!platform::vmSectionResize(host_section_, new_size))
        {
            return kStatusSectionTooBig;
        }
        maximum_size_.store(new_size, std::memory_order_release);
        return kStatusSuccess;
    }

    NtThread::NtThread(uint64_t unique_process, uint64_t unique_thread, uint64_t peb_va, bool suspended)
        : WaitableObject(ObjectType::thread, platform::hostSync().createEvent(true, false)),
          unique_process_(unique_process),
          unique_thread_(unique_thread),
          teb_(std::make_unique<TebStorage>()),
          suspend_count_(suspended ? 1u : 0u)
    {
        Teb64& t = teb_->header;
        t.self = reinterpret_cast<uint64_t>(&t);
        t.peb = peb_va;
        t.unique_process = unique_process;
        t.unique_thread = unique_thread;
        t.thread_local_storage = reinterpret_cast<uint64_t>(tls_array_);

        // As RtlpInitializeThread does: ActivationContextStackPointer -> the TEB's own empty ActivationStack.
        ActivationContextStack64& actctx = t.activation_stack;
        const uint64_t list_va = reinterpret_cast<uint64_t>(&actctx.frame_list_cache);
        actctx = ActivationContextStack64{
            .frame_list_cache = {.flink = list_va, .blink = list_va},
            .next_cookie_sequence_number = 1,
        };
        t.activation_context_stack_pointer = reinterpret_cast<uint64_t>(&actctx);
    }

    NtThread::~NtThread()
    {
        abortBeforeStart();
        join();
    }

    uint32_t NtThread::resume() noexcept
    {
        uint32_t prev = 0;
        {
            std::lock_guard lock(suspend_mutex_);
            prev = suspend_count_;
            if (suspend_count_ > 0)
            {
                --suspend_count_;
            }
        }
        suspend_cv_.notify_all();
        return prev;
    }

    uint32_t NtThread::suspend() noexcept
    {
        std::lock_guard lock(suspend_mutex_);
        const uint32_t prev = suspend_count_;
        ++suspend_count_;
        return prev;
    }

    void NtThread::waitWhileSuspended() noexcept
    {
        std::unique_lock lock(suspend_mutex_);
        suspend_cv_.wait(lock, [&]() { return suspend_count_ == 0 || aborted_; });
    }

    void NtThread::abortBeforeStart() noexcept
    {
        {
            std::lock_guard lock(suspend_mutex_);
            aborted_ = true;
            suspend_count_ = 0;
        }
        suspend_cv_.notify_all();
    }

    void NtThread::markExited(Ntstatus status) noexcept
    {
        bool expected = false;
        if (exited_.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
        {
            exit_status_.store(status, std::memory_order_release);
            (void)platform::hostSync().eventSet(handle_, nullptr);
        }
    }

    void NtThread::exitCurrentThread(Ntstatus status) noexcept
    {
        platform::hostSync().abandonThreadMutexes();
        markExited(status);
    }

    void NtThread::join() noexcept
    {
        if (os_thread_.joinable() && os_thread_.get_id() != std::this_thread::get_id())
        {
            os_thread_.join();
        }
    }

    Ntstatus waitForSingleObject(const std::shared_ptr<NtObject>& obj, std::optional<int64_t> timeout_100ns)
    {
        if (!obj)
        {
            return kStatusInvalidHandle;
        }
        auto waitable = std::dynamic_pointer_cast<WaitableObject>(obj);
        if (!waitable)
        {
            if (obj->type() == ObjectType::file)
            {
                return kStatusSuccess;
            }
            return kStatusObjectTypeMismatch;
        }
        return waitable->wait(timeout_100ns);
    }

    Ntstatus waitForMultipleObjects(const std::vector<std::shared_ptr<NtObject>>& objs, bool wait_all,
                                       std::optional<int64_t> timeout_100ns)
    {
        if (objs.empty() || objs.size() > 64)
        {
            return kStatusInvalidParameter;
        }

        platform::SyncHandle handles[64]{};
        for (size_t i = 0; i < objs.size(); ++i)
        {
            if (!objs[i])
            {
                return kStatusInvalidHandle;
            }
            auto w = std::dynamic_pointer_cast<WaitableObject>(objs[i]);
            if (!w)
            {
                return kStatusObjectTypeMismatch;
            }
            handles[i] = w->nativeHandle();
            if (handles[i] == platform::kInvalidSyncHandle)
            {
                return kStatusInvalidHandle;
            }
        }

        uint32_t out_index = 0;
        const auto st =
            guestTimedWait(handles, static_cast<uint32_t>(objs.size()), wait_all, timeout_100ns, out_index);
        return mapWaitStatus(st, wait_all, out_index);
    }
} // namespace ame::nt
