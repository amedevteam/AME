#include "xbox/xasync.hpp"
#include "xbox/hle_modules.hpp"
#include "nt/guest_clock.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace ame::xbox
{
    namespace
    {
        // Delayed callbacks and dispatch timeouts are in guest time: they do not run out while it is paused.
        using Clock = nt::GuestClock;

        constexpr uint32_t kQueueMagic = 0x51544D41;  // 'AMTQ'
        constexpr uint32_t kAsyncMagic = 0x41584D41;  // 'AMXA'
        constexpr uint32_t kInfinite = 0xFFFFFFFFu;

        struct TaskQueue;

        struct QueueEntry
        {
            TaskQueueCallback callback{};
            void* context{};
            Clock::time_point due{};
            // The queue the callback was submitted through. The entry holds a reference on it, so closing the
            // last handle does not drop queued callbacks (xtaskqueueclosehandle.md).
            TaskQueue* owner{};
            uint8_t slot{};          // owner port (work/completion) the entry is counted on
            bool termination{false}; // runs the owner's termination callbacks
        };

        // One dispatch port. Composite queues share ports with the queues they were built from.
        struct PortState : std::enable_shared_from_this<PortState>
        {
            TaskQueueDispatchMode mode{};
            TaskQueue* owner{}; // the queue that created the port; cleared when that queue is destroyed
            std::condition_variable cv{};
            std::deque<QueueEntry> ready{};
            std::vector<QueueEntry> delayed{};
            uint32_t workers{0};
            uint32_t idle_workers{0};
            bool closed{false};
            bool stop{false};
        };

        struct MonitorEntry
        {
            uint64_t token{};
            void* context{};
            TaskQueueMonitorCallback callback{};
        };

        struct TerminationCallback
        {
            void* context{};
            TaskQueueTerminatedCallback callback{};
        };

        struct TaskQueue
        {
            uint32_t magic{kQueueMagic};
            // Handles, queued entries, monitor registrations and composites built from our ports.
            int32_t refs{1};
            std::shared_ptr<PortState> ports[2]{};
            // A composite references the queues that own its ports for its whole lifetime
            // (XTaskQueue.h: "A composite task queue will duplicate the handles of queues that own the ports").
            TaskQueue* port_owners[2]{};
            std::vector<MonitorEntry> monitors{};
            uint32_t monitor_calls{0};
            std::condition_variable monitor_cv{};
            uint32_t pending[2]{}; // entries submitted through this queue and not yet run, per port
            bool terminated{false};
            bool termination_queued{false};
            bool termination_done{false};
            std::vector<TerminationCallback> termination_callbacks{};
            std::condition_variable termination_cv{};
        };

        // One lock guards every queue, port and the process queue. Callbacks always run with it released.
        struct RuntimeState
        {
            std::mutex mutex{};
            std::condition_variable workers_cv{};
            uint32_t active_workers{0};
            bool shutting_down{false};
            std::vector<std::weak_ptr<PortState>> ports{};
            TaskQueue* process_queue{nullptr};
            bool process_queue_set{false};
            uint64_t next_token{1};
        };

        RuntimeState& rtState()
        {
            static RuntimeState st{};
            return st;
        }

        using TqLock = std::unique_lock<std::mutex>;

        thread_local PortState* t_current_worker_port = nullptr;
        thread_local uint32_t t_monitor_depth = 0;

        uint32_t poolWorkerLimit()
        {
            return std::clamp(std::thread::hardware_concurrency(), 2u, 8u);
        }

        TaskQueue* asQueue(void* handle)
        {
            auto* q = static_cast<TaskQueue*>(handle);
            return (q && q->magic == kQueueMagic) ? q : nullptr;
        }

        std::shared_ptr<PortState> makePortLocked(RuntimeState& st, TaskQueueDispatchMode mode, TaskQueue* owner)
        {
            auto p = std::make_shared<PortState>();
            p->mode = mode;
            p->owner = owner;
            std::erase_if(st.ports, [](const auto& w) { return w.expired(); });
            st.ports.push_back(p);
            return p;
        }

        TaskQueue* newQueueLocked(RuntimeState& st, TaskQueueDispatchMode work, TaskQueueDispatchMode completion)
        {
            auto* q = new TaskQueue();
            q->ports[0] = makePortLocked(st, work, q);
            q->ports[1] = makePortLocked(st, completion, q);
            return q;
        }

        void releaseLocked(TaskQueue* queue)
        {
            std::vector<TaskQueue*> dying{queue};
            while (!dying.empty())
            {
                TaskQueue* q = dying.back();
                dying.pop_back();
                if (--q->refs > 0)
                {
                    continue;
                }
                for (int i = 0; i < 2; ++i)
                {
                    if (q->port_owners[i])
                    {
                        dying.push_back(q->port_owners[i]);
                    }
                    else if (q->ports[i] && q->ports[i]->owner == q)
                    {
                        // Workers exit once the port has drained.
                        q->ports[i]->owner = nullptr;
                        q->ports[i]->closed = true;
                        q->ports[i]->cv.notify_all();
                    }
                }
                q->magic = 0;
                delete q;
            }
        }

        TaskQueue* processQueueLocked(RuntimeState& st)
        {
            if (!st.process_queue && !st.process_queue_set && !st.shutting_down)
            {
                // The default process queue dispatches both ports on the thread pool.
                st.process_queue = newQueueLocked(st, TaskQueueDispatchMode::thread_pool,
                                                    TaskQueueDispatchMode::thread_pool);
            }
            return st.process_queue;
        }

        // A null handle stands for the process task queue; with none set, GDK APIs fail with E_NO_TASK_QUEUE
        // (xtaskqueuesetcurrentprocesstaskqueue.md).
        TaskQueue* resolveLocked(void* handle)
        {
            return handle ? asQueue(handle) : processQueueLocked(rtState());
        }

        Hresult resolveError(void* handle)
        {
            return handle ? kHrInvalidArg : kHrNoTaskQueue;
        }

        // Moves due delayed entries to the ready list; returns the earliest remaining due time.
        Clock::time_point promoteDueLocked(PortState& p, Clock::time_point now)
        {
            Clock::time_point next = Clock::time_point::max();
            for (auto it = p.delayed.begin(); it != p.delayed.end();)
            {
                if (it->due <= now)
                {
                    p.ready.push_back(*it);
                    it = p.delayed.erase(it);
                }
                else
                {
                    next = std::min(next, it->due);
                    ++it;
                }
            }
            return next;
        }

        struct WorkerArg
        {
            std::shared_ptr<PortState> port;
        };

        void runEntryLocked(TqLock& lock, const QueueEntry& e);

        uint64_t AME_WINABI port_worker_main(void* raw)
        {
            std::unique_ptr<WorkerArg> arg(static_cast<WorkerArg*>(raw));
            PortState& p = *arg->port;
            t_current_worker_port = &p;
            auto& st = rtState();
            TqLock lock(st.mutex);
            for (;;)
            {
                const auto next_due = promoteDueLocked(p, Clock::now());
                if (p.stop)
                {
                    break;
                }
                if (!p.ready.empty())
                {
                    const QueueEntry e = p.ready.front();
                    p.ready.pop_front();
                    runEntryLocked(lock, e);
                    continue;
                }
                if (p.closed && p.delayed.empty())
                {
                    break;
                }
                ++p.idle_workers;
                if (next_due == Clock::time_point::max())
                {
                    p.cv.wait(lock);
                }
                else
                {
                    p.cv.wait_until(lock, next_due);
                }
                --p.idle_workers;
            }
            --p.workers;
            t_current_worker_port = nullptr;
            --st.active_workers;
            st.workers_cv.notify_all();
            return 0;
        }

        // ThreadPool ports run callbacks "in order ... across multiple thread pool threads", SerializedThreadPool
        // ports "one at a time" (XTaskQueue.h), so the first grows up to poolWorkerLimit() workers while
        // callbacks wait and the second keeps one. Immediate ports only need one for delayed callbacks.
        bool ensureWorkersLocked(PortState& p)
        {
            if (p.mode == TaskQueueDispatchMode::manual)
            {
                return true;
            }
            const uint32_t limit = p.mode == TaskQueueDispatchMode::thread_pool ? poolWorkerLimit() : 1;
            const bool need = p.workers == 0 || p.idle_workers < p.ready.size();
            if (!need || p.workers >= limit)
            {
                return true;
            }
            auto& st = rtState();
            if (st.shutting_down)
            {
                return p.workers > 0;
            }
            ++st.active_workers;
            ++p.workers;
            auto* arg = new WorkerArg{p.shared_from_this()};
            const auto& starter = environment().start_guest_thread;
            bool started = false;
            if (starter)
            {
                started = starter(entryFn<&port_worker_main>(), arg);
            }
            else
            {
                std::thread(entryFn<&port_worker_main>(), static_cast<void*>(arg)).detach();
                started = true;
            }
            if (!started)
            {
                delete arg;
                --p.workers;
                --st.active_workers;
                AME_LOG_ERROR("xasync", "Failed to start a task-queue worker thread");
            }
            return started || p.workers > 0;
        }

        // Runs the queue's monitors for a submission; the lock is released while they run.
        void notifyMonitorsLocked(TqLock& lock, TaskQueue* q, TaskQueuePort port)
        {
            if (q->monitors.empty())
            {
                return;
            }
            const std::vector<MonitorEntry> monitors = q->monitors;
            ++q->monitor_calls;
            ++q->refs;
            lock.unlock();
            ++t_monitor_depth;
            for (const auto& m : monitors)
            {
                callGuest(m.callback, m.context, static_cast<void*>(q), port);
            }
            --t_monitor_depth;
            lock.lock();
            --q->monitor_calls;
            q->monitor_cv.notify_all();
            releaseLocked(q);
        }

        // Once a terminated queue has run (canceled) every callback submitted through it, its termination
        // callbacks go to its completion port: xtaskqueueterminate.md says they are "invoked from the
        // completion thread at the end of termination", so a manual completion port has to dispatch them.
        bool maybeQueueTerminationLocked(TaskQueue* q)
        {
            if (!q->terminated || q->termination_queued || q->pending[0] != 0 || q->pending[1] != 0)
            {
                return false;
            }
            q->termination_queued = true;
            ++q->refs;
            PortState& p = *q->ports[1];
            p.ready.push_back(QueueEntry{nullptr, nullptr, Clock::now(), q, 1, true});
            p.cv.notify_all();
            (void)ensureWorkersLocked(p);
            return true;
        }

        void runEntryLocked(TqLock& lock, const QueueEntry& e)
        {
            TaskQueue* q = e.owner;
            if (e.termination)
            {
                const auto callbacks = std::exchange(q->termination_callbacks, {});
                lock.unlock();
                for (const auto& cb : callbacks)
                {
                    callGuest(cb.callback, cb.context);
                }
                lock.lock();
                q->termination_done = true;
                q->termination_cv.notify_all();
                for (auto& p : q->ports)
                {
                    p->cv.notify_all();
                }
                releaseLocked(q);
                return;
            }
            const bool canceled = q->terminated;
            lock.unlock();
            callGuest(e.callback, e.context, canceled);
            lock.lock();
            --q->pending[e.slot];
            if (maybeQueueTerminationLocked(q))
            {
                notifyMonitorsLocked(lock, q, TaskQueuePort::completion);
            }
            releaseLocked(q);
        }

        Hresult submit(void* handle, TaskQueuePort port, uint32_t delay_ms, void* context,
                       TaskQueueCallback callback)
        {
            const auto slot = static_cast<uint32_t>(port);
            if (slot > 1 || !callback)
            {
                return kHrInvalidArg;
            }
            auto& st = rtState();
            TqLock lock(st.mutex);
            TaskQueue* q = resolveLocked(handle);
            if (!q)
            {
                return resolveError(handle);
            }
            PortState& p = *q->ports[slot];
            // xtaskqueueterminate.md: submitting to a terminated queue fails with E_ABORT.
            if (q->terminated || p.stop)
            {
                return kHrAbort;
            }
            ++q->refs;
            ++q->pending[slot];
            const QueueEntry e{callback, context, Clock::now() + std::chrono::milliseconds(delay_ms), q,
                                static_cast<uint8_t>(slot), false};
            if (p.mode == TaskQueueDispatchMode::immediate && delay_ms == 0)
            {
                runEntryLocked(lock, e);
                return kHrOk;
            }
            if (delay_ms == 0)
            {
                p.ready.push_back(e);
            }
            else
            {
                p.delayed.push_back(e);
            }
            (void)ensureWorkersLocked(p);
            p.cv.notify_all();
            notifyMonitorsLocked(lock, q, port);
            return kHrOk;
        }

        // Resolves a queue handle (null = process queue) and takes a reference the caller releases with
        // taskQueueCloseHandle.
        TaskQueue* acquireQueue(void* handle, Hresult& error)
        {
            TqLock lock(rtState().mutex);
            TaskQueue* q = resolveLocked(handle);
            if (!q)
            {
                error = resolveError(handle);
                return nullptr;
            }
            ++q->refs;
            return q;
        }

        struct AsyncState
        {
            XasyncBlock* block{};
            // Copied at XAsyncBegin: once the call has left the registry the title may free or reuse the block, so
            // completion never reads the callback from it.
            XasyncCompletionRoutine callback{};
            XasyncProvider provider{};
            const void* identity{};
            XasyncProviderData data{};
            TaskQueue* queue{};
            Hresult status{kHrPending};
            size_t required{0};
            bool completed{false};
            bool finished{false};
            bool cleaned{false};
        };

        struct AsyncRegistry
        {
            std::mutex mutex{};
            std::condition_variable cv{};
            std::unordered_map<XasyncBlock*, std::shared_ptr<AsyncState>> live{};
        };

        AsyncRegistry& asyncs()
        {
            static AsyncRegistry r{};
            return r;
        }

        // The block's internal bytes keep the final status from completion on, so status queries still answer once
        // the registry has forgotten the call.
        struct FinalRecord
        {
            uint32_t magic;
            Hresult status;
            uint64_t required;
        };
        static_assert(sizeof(FinalRecord) <= sizeof(XasyncBlock::internal));

        void writeRecord(XasyncBlock* block, Hresult status, size_t required)
        {
            FinalRecord r{kAsyncMagic, status, required};
            std::memcpy(block->internal, &r, sizeof(r));
        }

        bool readRecord(const XasyncBlock* block, FinalRecord& out)
        {
            std::memcpy(&out, block->internal, sizeof(out));
            return out.magic == kAsyncMagic;
        }

        std::shared_ptr<AsyncState> findAsyncLocked(XasyncBlock* block)
        {
            auto& reg = asyncs();
            auto it = reg.live.find(block);
            return it != reg.live.end() ? it->second : nullptr;
        }

        // The registry forgets a call once it has no payload left to hand out: the block then answers from its
        // final record, and XAsyncGetStatus(wait) no longer blocks on it.
        void detachLocked(const std::shared_ptr<AsyncState>& st)
        {
            auto& live = asyncs().live;
            auto it = live.find(st->block);
            if (it != live.end() && it->second == st)
            {
                live.erase(it);
            }
        }

        // Runs after the completion callback, which may have freed or reused the block: only the state is touched.
        void finalize(const std::shared_ptr<AsyncState>& st)
        {
            TaskQueue* q = nullptr;
            {
                auto& reg = asyncs();
                std::lock_guard lock(reg.mutex);
                st->finished = true;
                q =std::exchange(st->queue, nullptr);
                reg.cv.notify_all();
            }
            if (q)
            {
                taskQueueCloseHandle(q);
            }
        }

        struct CallbackHolder
        {
            std::shared_ptr<AsyncState> state;
        };

        void AME_WINABI completion_trampoline(void* context, bool /*canceled*/)
        {
            std::unique_ptr<CallbackHolder> holder(static_cast<CallbackHolder*>(context));
            if (holder->state->callback)
            {
                callGuest(holder->state->callback, holder->state->block);
            }
            finalize(holder->state);
        }

        // Completes this call only: once the call has left the registry, its block may already belong to a new one.
        void completeState(const std::shared_ptr<AsyncState>& st, Hresult result, size_t required_buffer_size)
        {
            XasyncBlock* const block = st->block;
            bool cleanup = false;
            {
                std::lock_guard lock(asyncs().mutex);
                if (st->completed)
                {
                    return;
                }
                st->completed = true;
                st->status = result;
                st->required = hrFailed(result) ? 0 : required_buffer_size;
                cleanup = st->required == 0;
                st->cleaned = cleanup;
                // The terminal status is visible before the completion callback runs. A call with nothing left to
                // fetch leaves the registry right away, the way the GDK runtime detaches its state from the block:
                // a completion callback may call XAsyncGetStatus(wait) on its own block (GTA 6 does, then frees it).
                writeRecord(block, st->status, st->required);
                if (cleanup)
                {
                    detachLocked(st);
                }
            }
            if (cleanup)
            {
                callGuest(st->provider, XasyncOp::cleanup, &st->data);
            }
            if (st->callback)
            {
                auto* holder = new CallbackHolder{st};
                if (!hrFailed(
                        submit(st->queue, TaskQueuePort::completion, 0, holder, entryFn<&completion_trampoline>())))
                {
                    return;
                }
                delete holder;
                // The queue is terminated: still let the title observe completion.
                callGuest(st->callback, block);
            }
            finalize(st);
        }

        void AME_WINABI work_trampoline(void* context, bool canceled)
        {
            std::unique_ptr<CallbackHolder> holder(static_cast<CallbackHolder*>(context));
            const auto& st = holder->state;
            if (canceled)
            {
                // The queue was terminated before the work ran.
                completeState(st, kHrAbort, 0);
                return;
            }
            {
                std::lock_guard lock(asyncs().mutex);
                if (st->completed)
                {
                    return;
                }
            }
            const Hresult hr = callGuest(st->provider, XasyncOp::do_work, &st->data);
            if (hr != kHrPending)
            {
                // Providers usually complete from DoWork themselves; this is a no-op then.
                completeState(st, hr, 0);
            }
        }

        const char kRunIdentity[] = "XAsyncRun";

        // XAsyncRun calls cannot be canceled (async-library-xasyncprovider-example-setup-cancelability.md), so
        // Cancel is a no-op here.
        Hresult AME_WINABI run_provider(XasyncOp op, const XasyncProviderData* data)
        {
            switch (op)
            {
            case XasyncOp::begin: return xasyncSchedule(data->async, 0);
            case XasyncOp::do_work: return callGuest(reinterpret_cast<XasyncWork>(data->context), data->async);
            default: return kHrOk;
            }
        }

        struct HostJob
        {
            XasyncHostWork work;
            std::vector<uint8_t> result{};
        };

        Hresult AME_WINABI host_job_provider(XasyncOp op, const XasyncProviderData* data)
        {
            auto* job = static_cast<HostJob*>(data->context);
            switch (op)
            {
            case XasyncOp::begin: return xasyncSchedule(data->async, 0);
            case XasyncOp::do_work: {
                const Hresult hr = job->work(job->result);
                xasyncComplete(data->async, hr, hrFailed(hr) ? 0 : job->result.size());
                return hr;
            }
            case XasyncOp::get_result:
                std::memcpy(data->buffer, job->result.data(), std::min(data->buffer_size, job->result.size()));
                return kHrOk;
            case XasyncOp::cleanup: delete job; return kHrOk;
            case XasyncOp::cancel: return kHrOk;
            }
            return kHrOk;
        }

        // Slot order as GTA 6's runtime thunks call it (byte offsets in comments).

        using SelfT = HleObject*;
        Hresult AME_WINABI m_get_status(SelfT, XasyncBlock* b, bool wait) { return xasyncGetStatus(b, wait); }
        Hresult AME_WINABI m_get_result_size(SelfT, XasyncBlock* b, size_t* s) { return xasyncGetResultSize(b, s); }
        void AME_WINABI m_cancel(SelfT, XasyncBlock* b) { xasyncCancel(b); }
        Hresult AME_WINABI m_run(SelfT, XasyncBlock* b, XasyncWork w) { return xasyncRun(b, w); }
        Hresult AME_WINABI m_begin(SelfT, XasyncBlock* b, void* c, const void* id, const char* n, XasyncProvider p)
        {
            return xasyncBegin(b, c, id, n, p);
        }
        Hresult AME_WINABI m_schedule(SelfT, XasyncBlock* b, uint32_t d) { return xasyncSchedule(b, d); }
        void AME_WINABI m_complete(SelfT, XasyncBlock* b, Hresult hr, size_t s) { xasyncComplete(b, hr, s); }
        Hresult AME_WINABI m_get_result(SelfT, XasyncBlock* b, const void* id, size_t s, void* buf, size_t* used)
        {
            return xasyncGetResult(b, id, s, buf, used);
        }
        Hresult AME_WINABI m_create(SelfT, TaskQueueDispatchMode w, TaskQueueDispatchMode c, void** q)
        {
            return taskQueueCreate(w, c, q);
        }
        Hresult AME_WINABI m_create_composite(SelfT, void* w, void* c, void** q)
        {
            return taskQueueCreateComposite(w, c, q);
        }
        Hresult AME_WINABI m_get_port(SelfT, void* q, TaskQueuePort p, void** out)
        {
            return taskQueueGetPort(q, p, out);
        }
        Hresult AME_WINABI m_duplicate(SelfT, void* q, void** out) { return taskQueueDuplicateHandle(q, out); }
        bool AME_WINABI m_dispatch(SelfT, void* q, TaskQueuePort p, uint32_t t) { return taskQueueDispatch(q, p, t); }
        void AME_WINABI m_close(SelfT, void* q) { taskQueueCloseHandle(q); }
        Hresult AME_WINABI m_submit(SelfT, void* q, TaskQueuePort p, void* c, TaskQueueCallback cb)
        {
            return taskQueueSubmitCallback(q, p, c, cb);
        }
        Hresult AME_WINABI m_submit_delayed(SelfT, void* q, TaskQueuePort p, uint32_t d, void* c, TaskQueueCallback cb)
        {
            return taskQueueSubmitDelayedCallback(q, p, d, c, cb);
        }
        Hresult AME_WINABI m_terminate(SelfT, void* q, bool w, void* c, TaskQueueTerminatedCallback cb)
        {
            return taskQueueTerminate(q, w, c, cb);
        }
        Hresult AME_WINABI m_register_monitor(SelfT, void* q, void* c, TaskQueueMonitorCallback cb, uint64_t* t)
        {
            return taskQueueRegisterMonitor(q, c, cb, t);
        }
        void AME_WINABI m_unregister_monitor(SelfT, void* q, uint64_t t) { taskQueueUnregisterMonitor(q, t); }
        bool AME_WINABI m_get_process_queue(SelfT, void** q) { return taskQueueGetCurrentProcessTaskQueue(q); }
        void AME_WINABI m_set_process_queue(SelfT, void* q) { taskQueueSetCurrentProcessTaskQueue(q); }
        // Debug check every runtime call makes that the caller is not a time-sensitive thread.
        void AME_WINABI m_check_thread(SelfT) {}

        const std::array<uint64_t, 31>& runtimeVtable()
        {
            static const auto table = [] {
                auto t = makeVtable<31>();
                t[0x18 / 8] = entryAddr<&m_get_status>();
                t[0x20 / 8] = entryAddr<&m_get_result_size>();
                t[0x28 / 8] = entryAddr<&m_cancel>();
                t[0x30 / 8] = entryAddr<&m_run>();
                t[0x38 / 8] = entryAddr<&m_begin>();
                t[0x48 / 8] = entryAddr<&m_schedule>();
                t[0x50 / 8] = entryAddr<&m_complete>();
                t[0x58 / 8] = entryAddr<&m_get_result>();
                t[0x60 / 8] = entryAddr<&m_create>();
                t[0x68 / 8] = entryAddr<&m_create_composite>();
                t[0x70 / 8] = entryAddr<&m_get_port>();
                t[0x78 / 8] = entryAddr<&m_duplicate>();
                t[0x80 / 8] = entryAddr<&m_dispatch>();
                t[0x88 / 8] = entryAddr<&m_close>();
                t[0x90 / 8] = entryAddr<&m_submit>();
                t[0x98 / 8] = entryAddr<&m_submit_delayed>();
                t[0xB0 / 8] = entryAddr<&m_terminate>();
                t[0xB8 / 8] = entryAddr<&m_register_monitor>();
                t[0xC0 / 8] = entryAddr<&m_unregister_monitor>();
                t[0xC8 / 8] = entryAddr<&m_get_process_queue>();
                t[0xD0 / 8] = entryAddr<&m_set_process_queue>();
                t[0xE8 / 8] = entryAddr<&m_check_thread>();
                return t;
            }();
            return table;
        }
    } // namespace

    Hresult AME_WINABI taskQueueCreate(TaskQueueDispatchMode work_mode, TaskQueueDispatchMode completion_mode,
                                         void** queue)
    {
        if (!queue || static_cast<uint32_t>(work_mode) > 3 || static_cast<uint32_t>(completion_mode) > 3)
        {
            return kHrInvalidArg;
        }
        auto& st = rtState();
        std::lock_guard lock(st.mutex);
        *queue = newQueueLocked(st, work_mode, completion_mode);
        return kHrOk;
    }

    Hresult AME_WINABI taskQueueCreateComposite(void* work_port, void* completion_port, void** queue)
    {
        if (!work_port || !completion_port || !queue)
        {
            return kHrInvalidArg;
        }
        auto& st = rtState();
        std::lock_guard lock(st.mutex);
        std::shared_ptr<PortState> ports[2];
        void* const handles[2] = {work_port, completion_port};
        for (int i = 0; i < 2; ++i)
        {
            for (const auto& w : st.ports)
            {
                auto p = w.lock();
                if (p && p.get() == handles[i] && p->owner)
                {
                    ports[i] = std::move(p);
                    break;
                }
            }
            if (!ports[i])
            {
                return kHrInvalidArg;
            }
        }
        auto* q = new TaskQueue();
        for (int i = 0; i < 2; ++i)
        {
            q->port_owners[i] = ports[i]->owner;
            ++q->port_owners[i]->refs;
            q->ports[i] = std::move(ports[i]);
        }
        *queue = q;
        return kHrOk;
    }

    Hresult AME_WINABI taskQueueGetPort(void* queue, TaskQueuePort port, void** port_handle)
    {
        if (!port_handle || static_cast<uint32_t>(port) > 1)
        {
            return kHrInvalidArg;
        }
        std::lock_guard lock(rtState().mutex);
        TaskQueue* q = resolveLocked(queue);
        if (!q)
        {
            return resolveError(queue);
        }
        *port_handle = q->ports[static_cast<uint32_t>(port)].get();
        return kHrOk;
    }

    Hresult AME_WINABI taskQueueDuplicateHandle(void* queue, void** duplicated)
    {
        std::lock_guard lock(rtState().mutex);
        TaskQueue* q = asQueue(queue);
        if (!q || !duplicated)
        {
            return kHrInvalidArg;
        }
        ++q->refs;
        *duplicated = q;
        return kHrOk;
    }

    // Any port can be dispatched manually; the callback runs on the calling thread (xtaskqueuedispatch.md). On a
    // terminated queue, dispatch still delivers the canceled callbacks and returns false once termination is over,
    // even with an INFINITE timeout.
    bool AME_WINABI taskQueueDispatch(void* queue, TaskQueuePort port, uint32_t timeout_ms)
    {
        const auto slot = static_cast<uint32_t>(port);
        if (slot > 1)
        {
            return false;
        }
        const auto deadline = timeout_ms == kInfinite ? Clock::time_point::max()
                                                      : Clock::now() + std::chrono::milliseconds(timeout_ms);
        TqLock lock(rtState().mutex);
        TaskQueue* q = resolveLocked(queue);
        if (!q)
        {
            return false;
        }
        ++q->refs;
        PortState& p = *q->ports[slot];
        bool dispatched = false;
        for (;;)
        {
            const auto next_due = promoteDueLocked(p, Clock::now());
            if (!p.ready.empty())
            {
                const QueueEntry e = p.ready.front();
                p.ready.pop_front();
                runEntryLocked(lock, e);
                dispatched = true;
                break;
            }
            if (p.stop || q->termination_done || Clock::now() >= deadline)
            {
                break;
            }
            const auto wake = std::min(next_due, deadline);
            if (wake == Clock::time_point::max())
            {
                p.cv.wait(lock);
            }
            else
            {
                p.cv.wait_until(lock, wake);
            }
        }
        releaseLocked(q);
        return dispatched;
    }

    void AME_WINABI taskQueueCloseHandle(void* queue)
    {
        std::lock_guard lock(rtState().mutex);
        if (TaskQueue* q = asQueue(queue))
        {
            releaseLocked(q);
        }
    }

    // xtaskqueueterminate.md: every callback submitted through this queue still runs, with canceled = true
    // (delayed ones right away), new submissions fail with E_ABORT, and the termination callback runs on the
    // completion port afterwards. Ports shared with other queues keep serving those queues.
    Hresult AME_WINABI taskQueueTerminate(void* queue, bool wait, void* context, TaskQueueTerminatedCallback cb)
    {
        TqLock lock(rtState().mutex);
        TaskQueue* q = asQueue(queue);
        if (!q)
        {
            return kHrInvalidArg;
        }
        ++q->refs;
        if (q->termination_done)
        {
            lock.unlock();
            if (cb)
            {
                callGuest(cb, context);
            }
            lock.lock();
            releaseLocked(q);
            return kHrOk;
        }
        if (cb)
        {
            q->termination_callbacks.push_back(TerminationCallback{context, cb});
        }
        if (!q->terminated)
        {
            q->terminated = true;
            for (uint8_t slot = 0; slot < 2; ++slot)
            {
                PortState& p = *q->ports[slot];
                for (auto it = p.delayed.begin(); it != p.delayed.end();)
                {
                    if (it->owner == q && it->slot == slot)
                    {
                        p.ready.push_back(*it);
                        it = p.delayed.erase(it);
                    }
                    else
                    {
                        ++it;
                    }
                }
                if (!p.ready.empty())
                {
                    (void)ensureWorkersLocked(p);
                }
                p.cv.notify_all();
            }
        }
        if (maybeQueueTerminationLocked(q))
        {
            notifyMonitorsLocked(lock, q, TaskQueuePort::completion);
        }
        // A serialized completion worker waiting on itself would never get to the termination callback.
        PortState& completion = *q->ports[1];
        const bool self_blocking =
            t_current_worker_port == &completion && completion.mode != TaskQueueDispatchMode::thread_pool;
        if (wait && !self_blocking)
        {
            q->termination_cv.wait(lock, [&] { return q->termination_done; });
        }
        releaseLocked(q);
        return kHrOk;
    }

    Hresult AME_WINABI taskQueueSubmitCallback(void* queue, TaskQueuePort port, void* context,
                                                  TaskQueueCallback callback)
    {
        return submit(queue, port, 0, context, callback);
    }

    Hresult AME_WINABI taskQueueSubmitDelayedCallback(void* queue, TaskQueuePort port, uint32_t delay_ms,
                                                          void* context, TaskQueueCallback callback)
    {
        return submit(queue, port, delay_ms, context, callback);
    }

    // A registration holds a reference on the queue until it is unregistered (xtaskqueueunregistermonitor.md).
    Hresult AME_WINABI taskQueueRegisterMonitor(void* queue, void* context, TaskQueueMonitorCallback callback,
                                                   uint64_t* token)
    {
        auto& st = rtState();
        std::lock_guard lock(st.mutex);
        TaskQueue* q = asQueue(queue);
        if (!q || !callback || !token)
        {
            return kHrInvalidArg;
        }
        const uint64_t t = st.next_token++;
        q->monitors.push_back(MonitorEntry{t, context, callback});
        ++q->refs;
        *token = t;
        return kHrOk;
    }

    // Blocks while monitor callbacks are running (XTaskQueue.h), except when called from inside one.
    void AME_WINABI taskQueueUnregisterMonitor(void* queue, uint64_t token)
    {
        TqLock lock(rtState().mutex);
        TaskQueue* q = asQueue(queue);
        if (!q)
        {
            return;
        }
        const auto removed = std::erase_if(q->monitors, [&](const MonitorEntry& m) { return m.token == token; });
        if (removed == 0)
        {
            return;
        }
        if (t_monitor_depth == 0)
        {
            q->monitor_cv.wait(lock, [&] { return q->monitor_calls == 0; });
        }
        releaseLocked(q);
    }

    bool AME_WINABI taskQueueGetCurrentProcessTaskQueue(void** queue)
    {
        if (!queue)
        {
            return false;
        }
        auto& st = rtState();
        std::lock_guard lock(st.mutex);
        TaskQueue* q = processQueueLocked(st);
        if (q)
        {
            ++q->refs;
        }
        *queue = q;
        return q != nullptr;
    }

    void AME_WINABI taskQueueSetCurrentProcessTaskQueue(void* queue)
    {
        auto& st = rtState();
        std::lock_guard lock(st.mutex);
        TaskQueue* q = asQueue(queue);
        if (q)
        {
            ++q->refs;
        }
        TaskQueue* old = std::exchange(st.process_queue, q);
        st.process_queue_set = true;
        if (old)
        {
            releaseLocked(old);
        }
    }

    Hresult AME_WINABI xasyncBegin(XasyncBlock* block, void* context, const void* identity, const char* name,
                                    XasyncProvider provider)
    {
        if (!block || !provider)
        {
            return kHrInvalidArg;
        }
        auto st = std::make_shared<AsyncState>();
        st->block = block;
        st->callback = block->callback;
        st->provider = provider;
        st->identity = identity;
        st->data = XasyncProviderData{block, 0, nullptr, context};
        {
            auto& reg = asyncs();
            std::lock_guard lock(reg.mutex);
            if (auto existing = findAsyncLocked(block); existing && !existing->finished)
            {
                AME_LOG_WARN("xasync", "XAsyncBegin on a block that is still in use (%s)", name ? name : "?");
                return kHrInvalidArg;
            }
            Hresult error = kHrOk;
            st->queue = acquireQueue(block->queue, error);
            if (!st->queue)
            {
                return error;
            }
            reg.live[block] = st;
            writeRecord(block, kHrPending, 0);
        }
        const Hresult hr = callGuest(provider, XasyncOp::begin, &st->data);
        if (hrFailed(hr))
        {
            TaskQueue* release = nullptr;
            {
                auto& reg = asyncs();
                std::lock_guard lock(reg.mutex);
                reg.live.erase(block);
                writeRecord(block, hr, 0);
                release = std::exchange(st->queue, nullptr);
            }
            taskQueueCloseHandle(release);
        }
        return hrFailed(hr) ? hr : kHrOk;
    }

    Hresult AME_WINABI xasyncSchedule(XasyncBlock* block, uint32_t delay_ms)
    {
        std::shared_ptr<AsyncState> st;
        {
            std::lock_guard lock(asyncs().mutex);
            st = findAsyncLocked(block);
        }
        if (!st || st->completed)
        {
            return kHrInvalidArg;
        }
        auto* holder = new CallbackHolder{st};
        const Hresult hr = submit(st->queue, TaskQueuePort::work, delay_ms, holder, entryFn<&work_trampoline>());
        if (hrFailed(hr))
        {
            delete holder;
        }
        return hr;
    }

    // E_PENDING means the provider has more work scheduled (xasynccomplete.md), so it does not complete the call.
    void AME_WINABI xasyncComplete(XasyncBlock* block, Hresult result, size_t required_buffer_size)
    {
        if (result == kHrPending)
        {
            return;
        }
        std::shared_ptr<AsyncState> st;
        {
            std::lock_guard lock(asyncs().mutex);
            st = findAsyncLocked(block);
        }
        if (st)
        {
            completeState(st, result, required_buffer_size);
        }
    }

    // With wait, a pending call returns only after its completion callback (if any) has returned (XAsync.h). Only
    // a pending call blocks, the way the GDK's wait covers E_PENDING only: a completed call answers at once, also
    // from inside its own completion callback, which could otherwise never return.
    Hresult AME_WINABI xasyncGetStatus(XasyncBlock* block, bool wait)
    {
        if (!block)
        {
            return kHrInvalidArg;
        }
        auto& reg = asyncs();
        std::unique_lock lock(reg.mutex);
        auto st = findAsyncLocked(block);
        if (!st)
        {
            FinalRecord r{};
            return readRecord(block, r) ? r.status : kHrInvalidArg;
        }
        if (wait && !st->completed)
        {
            reg.cv.wait(lock, [&] { return st->finished; });
        }
        return st->completed ? st->status : kHrPending;
    }

    Hresult AME_WINABI xasyncGetResultSize(XasyncBlock* block, size_t* buffer_size)
    {
        if (!block || !buffer_size)
        {
            return kHrInvalidArg;
        }
        std::lock_guard lock(asyncs().mutex);
        auto st = findAsyncLocked(block);
        if (!st)
        {
            FinalRecord r{};
            *buffer_size = 0;
            return readRecord(block, r) ? r.status : kHrInvalidArg;
        }
        if (!st->completed)
        {
            return kHrPending;
        }
        *buffer_size = st->required;
        return st->status;
    }

    // xasyncgetresult.md: a call without a data payload answers E_NOT_SUPPORTED, and an identity given to
    // XAsyncBegin must be passed again (E_INVALIDARG otherwise).
    Hresult AME_WINABI xasyncGetResult(XasyncBlock* block, const void* identity, size_t buffer_size, void* buffer,
                                         size_t* buffer_used)
    {
        if (!block)
        {
            return kHrInvalidArg;
        }
        std::shared_ptr<AsyncState> st;
        {
            std::lock_guard lock(asyncs().mutex);
            st = findAsyncLocked(block);
            if (!st)
            {
                FinalRecord r{};
                if (!readRecord(block, r))
                {
                    return kHrInvalidArg;
                }
                if (hrFailed(r.status))
                {
                    return r.status;
                }
                // Either there never was a payload, or it was already consumed.
                return r.required == 0 ? kHrNotSupported : kHrNotValidState;
            }
            if (!st->completed)
            {
                return kHrPending;
            }
            if (hrFailed(st->status))
            {
                return st->status;
            }
            if (st->identity && identity != st->identity)
            {
                return kHrInvalidArg;
            }
            if (st->required == 0)
            {
                return kHrNotSupported;
            }
            if (st->cleaned)
            {
                return kHrNotValidState;
            }
            if (!buffer || buffer_size < st->required)
            {
                return kHrNotSufficientBuffer;
            }
            st->cleaned = true;
            detachLocked(st);
        }
        st->data.buffer = buffer;
        st->data.buffer_size = buffer_size;
        const Hresult hr = callGuest(st->provider, XasyncOp::get_result, &st->data);
        if (buffer_used)
        {
            *buffer_used = st->required;
        }
        callGuest(st->provider, XasyncOp::cleanup, &st->data);
        return hr;
    }

    // Cancellation is up to the provider: it gets XAsyncOp::Cancel and completes the call with E_ABORT if and when
    // it can (xasynccancel.md: "may happen synchronously, asynchronously, or not at all").
    void AME_WINABI xasyncCancel(XasyncBlock* block)
    {
        std::shared_ptr<AsyncState> st;
        {
            std::lock_guard lock(asyncs().mutex);
            st = findAsyncLocked(block);
            if (!st || st->completed)
            {
                return;
            }
        }
        callGuest(st->provider, XasyncOp::cancel, &st->data);
    }

    Hresult AME_WINABI xasyncRun(XasyncBlock* block, XasyncWork work)
    {
        if (!work)
        {
            return kHrInvalidArg;
        }
        return xasyncBegin(block, reinterpret_cast<void*>(work), kRunIdentity, kRunIdentity, entryFn<&run_provider>());
    }

    Hresult xasyncBeginHostWork(XasyncBlock* block, const void* identity, const char* name, XasyncHostWork work)
    {
        auto* job = new HostJob{std::move(work)};
        const Hresult hr = xasyncBegin(block, job, identity, name, entryFn<&host_job_provider>());
        if (hrFailed(hr))
        {
            delete job;
        }
        return hr;
    }

    HleObject* xasyncRuntimeObject() noexcept
    {
        static HleObject obj{runtimeVtable().data(), "task queue"};
        return &obj;
    }

    void xasyncShutdown() noexcept
    {
        auto& st = rtState();
        TqLock lock(st.mutex);
        st.shutting_down = true;
        for (const auto& w : st.ports)
        {
            if (auto p = w.lock())
            {
                p->stop = true;
                p->cv.notify_all();
            }
        }
        st.workers_cv.wait_for(lock, std::chrono::seconds(5), [&] { return st.active_workers == 0; });
    }
} // namespace ame::xbox
