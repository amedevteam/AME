// Command queue batch orchestration, parking executor threads, completion workers, and submission dumps.

#include "common/nvtx.hpp"
#include "nt/guest_clock.hpp"
#include "xbox/d3d12/command_execute_internal.hpp"
#include "xbox/d3d12/compile_counts.hpp"
#include "xbox/d3d12/gpu_profile.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <utility>

namespace ame::xbox::d3d12
{
    namespace
    {
        // Runs CPU-side completions (see Translation::writeValue) as soon as their submission finishes, rather than
        // at the queue's next submit: the title may poll the value before submitting anything else.
        // Each VkQueueState gets its own FIFO thread (Q11) so a held queue never head-of-line blocks another queue's
        // writes (which could be the very write the held queue is waiting for).
        class CompletionWorker
        {
          public:
            void add(VkBackend& vk, VkQueueState& q, uint64_t value, std::vector<std::function<void()>> fns)
            {
                QueueRunner* runner = nullptr;
                {
                    std::lock_guard lock(map_mutex_);
                    auto& slot = queues_[&q];
                    if (!slot)
                    {
                        slot = std::make_unique<QueueRunner>();
                    }
                    runner = slot.get();
                }
                std::lock_guard lock(runner->mutex);
                if (!runner->started)
                {
                    runner->started = true;
                    std::thread([runner] { runner->run(); }).detach();
                }
                runner->items.push_back({&vk, &q, value, std::move(fns)});
                runner->cv.notify_one();
            }

          private:
            struct Item
            {
                VkBackend* vk;
                VkQueueState* queue;
                uint64_t value;
                std::vector<std::function<void()>> fns;
            };

            struct QueueRunner
            {
                std::mutex mutex{};
                std::condition_variable cv{};
                std::deque<Item> items{};
                bool started{false};

                void run()
                {
                    std::unique_lock lock(mutex);
                    for (;;)
                    {
                        cv.wait(lock, [&] { return !items.empty(); });
                        Item it = std::move(items.front());
                        items.pop_front();
                        lock.unlock();
                        // After a device loss the work never completes; the CPU writes still run, as complete.
                        uint32_t waited = 0;
                        while (!it.vk->waitValue(*it.queue, it.value, 1'000'000'000ull) && !it.vk->deviceLost())
                        {
                            // NVIDIA reports a GPU fault only to the next submission, and a title waiting on this
                            // submission's fence submits nothing more: ask every 10 s, and name the stuck work once.
                            if (++waited % 10 != 0)
                            {
                                continue;
                            }
                            if (waited == 10)
                            {
                                AME_LOG_WARN("d3d12_xs", "queue family %u: submission %llu not complete after 10 s",
                                             it.queue->family, static_cast<unsigned long long>(it.value));
                                reportLostSubmissions(*it.vk);
                            }
                            it.vk->probeDeviceLost(*it.queue);
                        }
                        for (const auto& fn : it.fns)
                        {
                            fn();
                        }
                        lock.lock();
                    }
                }
            };

            std::mutex map_mutex_{};
            std::map<VkQueueState*, std::unique_ptr<QueueRunner>> queues_{};
        };

        // A queue's executor waits for the shader variant its translation paused for. Guest time stands still while
        // it waits, as when a draw waited for its shader on the translating thread.
        void awaitShaderVariant(Device& dev, const std::shared_ptr<AsyncShader>& build)
        {
            if (build->ready())
            {
                return;
            }
            const auto started = std::chrono::steady_clock::now();
            const CompileCounts pending = variantCompileCounts();
            dev.vk->prioritizeCompile(build);
            {
                const nt::GuestTimePause pause{compileHoldMode() != CompileHoldMode::off};
                build->wait(true);
            }
            const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
            if (waited >= 1.0)
            {
                AME_LOG_INFO("d3d12_xs",
                             "a queue waited %.1f s for a shader variant (%llu variant compiles were pending); the "
                             "title was held at PresentX meanwhile",
                             waited, static_cast<unsigned long long>(pending.requested - pending.finished));
            }
        }

        CompletionWorker& completionsWorker()
        {
            // Never destroyed: its detached thread waits on the condition variable, and destroying that at exit
            // blocks the exit forever (glibc's pthread_cond_destroy waits for waiters).
            static CompletionWorker* w = new CompletionWorker();
            return *w;
        }

        struct VqScope
        {
            std::shared_ptr<VkVirtualQueueMark> mark{};
            uint64_t seq{0};
            explicit VqScope(std::shared_ptr<VkVirtualQueueMark> m) : mark(std::move(m)), seq(mark ? mark->issue() : 0)
            {
            }
            ~VqScope()
            {
                if (mark && seq != 0)
                {
                    mark->complete(seq);
                }
            }
        };

        struct PreparedList
        {
            std::shared_ptr<const CommandListStream> stream{};
            bool minimal{false};
            bool is_start{true};

            size_t commandCount() const noexcept { return stream ? stream->commands.size() : 0; }
        };

        struct PreparedBatch
        {
            // VkImageCache::harvestPoint() at ExecuteCommandLists: its translation reads guest writes made before.
            uint64_t harvest_point{0};
            std::shared_ptr<VqScope> vq_scope{};
            std::vector<PreparedList> lists{};
            std::deque<uint64_t> write_entry_ids{};
        };

        void prescanBatchWrites(uint64_t vq_id, PreparedBatch& batch)
        {
            for (const PreparedList& pl : batch.lists)
            {
                if (!pl.stream)
                {
                    continue;
                }
                for (const Cmd& c : pl.stream->commands)
                {
                    if (c.op == Cmd::Kind::write_value &&
                        (c.index & (kWriteValueGpuTimestamp | kWriteValueSystemTimestamp)) == 0)
                    {
                        batch.write_entry_ids.push_back(noteSnapshottedWrite(vq_id, c.a, c.b, c.count));
                    }
                }
            }
        }

        // A wait on `queue` passed on a value guest memory held rather than on a known queue's GPU write: the title
        // may have written what the work after it reads just before the value, so that work needs a newer harvest.
        void raiseHarvestFloor(CommandQueueObj& queue)
        {
            if (queue.dev->images)
            {
                queue.harvest_floor.store(queue.dev->images->harvestPoint(), std::memory_order_relaxed);
            }
        }

        uint64_t harvestPointOf(const CommandQueueObj& queue)
        {
            return queue.dev->images ? queue.dev->images->harvestPoint() : 0;
        }

        // Dedicated per-D3D-queue executor thread: translates and submits parked continuations so the global waiter
        // thread never blocks on submit_mutex or PSO compilation.
        void commandQueueExecutorMain(CommandQueueObj& queue)
        {
            std::unique_lock lock(queue.park_mutex);
            for (;;)
            {
                queue.park_cv.wait(lock, [&] {
                    return queue.executor_stop ||
                           (queue.park_active && !queue.parked.empty() && (!queue.park_waiting || queue.park_ready));
                });
                if (queue.executor_stop)
                {
                    return;
                }
                if (queue.park_ready)
                {
                    queue.park_ready = false;
                    auto gw = std::exchange(queue.park_unpark_wait, std::nullopt);
                    CommandQueueObj::ParkedItem item = std::move(queue.parked.front());
                    queue.parked.pop_front();
                    lock.unlock();
                    if (!gw)
                    {
                        // Released by guest memory (or a timeout), not by chaining onto the producer's submission.
                        raiseHarvestFloor(queue);
                    }
                    if (item.run)
                    {
                        if (auto cont = item.run(gw))
                        {
                            lock.lock();
                            queue.parked.push_front(std::move(*cont));
                        }
                        else
                        {
                            lock.lock();
                        }
                    }
                    else
                    {
                        lock.lock();
                    }
                }
                else if (queue.parked.front().has_gate)
                {
                    const CommandQueueObj::ParkedItem& front = queue.parked.front();
                    const MemoryWait gate{.va = front.gate_va,
                                          .bytes = front.gate_bytes,
                                          .func = front.gate_func,
                                          .reference = front.gate_reference,
                                          .mask = front.gate_mask};
                    const uint64_t own_entry_id = front.gate_own_entry_id;
                    queue.park_waiting = true;
                    objectAddRef(queue.refCount());
                    lock.unlock();
                    parkMemoryWait(*queue.dev->vk, queue.vq_id, queue.g.type, &queue, *queue.queue, gate, own_entry_id,
                                   [q = &queue](std::optional<std::pair<VkSemaphore, uint64_t>> gpu_wait) {
                                       {
                                           std::lock_guard ql(q->park_mutex);
                                           q->park_unpark_wait = gpu_wait;
                                           q->park_waiting = false;
                                           q->park_ready = true;
                                       }
                                       q->park_cv.notify_one();
                                       objRelease(q);
                                   });
                    lock.lock();
                    continue;
                }
                else
                {
                    CommandQueueObj::ParkedItem item = std::move(queue.parked.front());
                    queue.parked.pop_front();
                    lock.unlock();
                    if (auto cont = item.run(std::nullopt))
                    {
                        lock.lock();
                        queue.parked.push_front(std::move(*cont));
                    }
                    else
                    {
                        lock.lock();
                    }
                }

                if (queue.parked.empty() && !queue.park_waiting)
                {
                    queue.park_active = false;
                    lock.unlock();
                    if (objRelease(&queue) == 0)
                    {
                        return;
                    }
                    lock.lock();
                    if (queue.executor_stop)
                    {
                        return;
                    }
                }
            }
        }

        void enqueueOrRunOnCommandQueue(CommandQueueObj& queue, CommandQueueObj::ParkedItem item)
        {
            {
                std::lock_guard lock(queue.park_mutex);
                if (queue.park_active || !queue.parked.empty())
                {
                    queue.parked.push_back(std::move(item));
                    queue.park_cv.notify_one();
                    return;
                }
                queue.park_active = true;
            }
            std::optional<CommandQueueObj::ParkedItem> cont;
            if (!item.has_gate)
            {
                cont = item.run(std::nullopt);
            }
            else
            {
                cont = std::move(item);
            }
            std::lock_guard lock(queue.park_mutex);
            if (cont)
            {
                queue.parked.push_front(std::move(*cont));
            }
            if (queue.parked.empty())
            {
                queue.park_active = false;
                return;
            }
            // Hand active ownership to this queue's dedicated executor thread so the calling title thread never blocks.
            objectAddRef(queue.refCount());
            if (!queue.executor_started)
            {
                queue.executor_started = true;
                queue.executor_thread = std::thread([q = &queue] { commandQueueExecutorMain(*q); });
            }
            queue.park_cv.notify_one();
        }

        std::optional<CommandQueueObj::ParkedItem>
        runPreparedBatch(CommandQueueObj& queue, std::shared_ptr<PreparedBatch> batch, size_t start_list,
                         size_t start_cmd, std::vector<std::pair<VkSemaphore, uint64_t>> carried_waits,
                         std::optional<std::pair<VkSemaphore, uint64_t>> unpark_gpu_wait)
        {
            AME_NVTX_RANGE("translate");
            VkBackend& vk = *queue.dev->vk;
            VkQueueState& q = *queue.queue;
            if (queue.dev->images)
            {
                // Taken before the queue's lock: the harvest walks every watched page and needs none of it.
                const uint64_t floor = queue.harvest_floor.load(std::memory_order_relaxed);
                if (floor > batch->harvest_point && gpuProfileEnabled())
                {
                    gpuProfileAddCpu(GpuProfileCpu::harvest_floor, std::chrono::nanoseconds{0});
                }
                queue.dev->images->nextSubmission(std::max(batch->harvest_point, floor));
                queue.dev->images->harvestForTranslation();
            }
            std::unique_lock lock(q.submit_mutex);
            Translation tr{*queue.dev, vk};
            tr.batch_keepalive = batch;
            tr.vq_id = queue.vq_id;
            tr.vq_timeline = queue.vq_timeline;
            tr.vq_submitted = &queue.vq_submitted;
            tr.batch_write_ids = &batch->write_entry_ids;
            if (queue.dev->bindless)
            {
                tr.bindless_sync_token = queue.dev->bindless->nextSyncToken();
            }
            bool pinned_images = false;
            if (passDumps().armed.load(std::memory_order_acquire))
            {
                std::lock_guard pl(passDumps().mutex);
                tr.trace_draws = passDumps().draws;
                tr.log_draws = passDumps().draw_log;
                tr.dump_draw_targets = passDumps().draws && passDumps().pass_targets.load(std::memory_order_relaxed);
                tr.dump_dir = passDumps().dir;
                tr.dump_frame = passDumps().frame;
                if (queue.dev->images && passDumps().pass_targets.load(std::memory_order_relaxed))
                {
                    queue.dev->images->pin();
                    pinned_images = true;
                }
            }
            struct UnpinImages
            {
                VkImageCache* cache;
                ~UnpinImages()
                {
                    if (cache)
                    {
                        cache->unpin();
                    }
                }
            } unpin_images{pinned_images ? queue.dev->images.get() : nullptr};
            tr.cb = vk.beginCommands(q);
            tr.split_queue = &q;
            tr.profile = gpuProfileBegin(vk, tr.cb, q.index);
            tr.split_draws = vk.submitSplitDraws();
            tr.mark_tag = static_cast<uint32_t>((q.last_submitted.load() + 1) & 0xFFFF);
            if (vk.gpuMarkers())
            {
                tr.mark_queue = &q;
            }
            if (tr.cb == VK_NULL_HANDLE)
            {
                AME_LOG_ERROR("d3d12_xs", "ExecuteCommandLists: no command buffer");
                return std::nullopt;
            }
            tr.waits = std::move(carried_waits);
            for (const auto& w : std::exchange(queue.waits, {}))
            {
                tr.waits.push_back(w);
            }
            if (unpark_gpu_wait && unpark_gpu_wait->first != queue.vq_timeline && unpark_gpu_wait->first != q.progress)
            {
                tr.waits.push_back(*unpark_gpu_wait);
            }
            if (!queue.persisted_state)
            {
                queue.persisted_state = std::make_shared<ExecState>();
            }
            auto& st = *static_cast<ExecState*>(queue.persisted_state.get());

            for (size_t li = start_list; li < batch->lists.size(); ++li)
            {
                const PreparedList& pl = batch->lists[li];
                const size_t ci0 = (li == start_list) ? start_cmd : 0;
                tr.fullBarrier();
                tr.lists_follow = li + 1 < batch->lists.size();
                const size_t next_ci = tr.runStream(*pl.stream, pl.minimal, pl.is_start, st, ci0);
                if (tr.paused_wait || tr.paused_compile)
                {
                    const size_t resume_li = next_ci < pl.commandCount() ? li : li + 1;
                    const size_t resume_ci = next_ci < pl.commandCount() ? next_ci : 0;
                    std::vector<std::pair<VkSemaphore, uint64_t>> next_carried;
                    // A command paused for its shader may have recorded copies its resources need (plane resolves,
                    // bindless syncs) before it found the shader missing: that piece is submitted as is.
                    if (tr.piece_work == 0 && !tr.paused_compile)
                    {
                        vk.discardCommands(q, tr.cb);
                        next_carried = std::move(tr.waits);
                        if (tr.dump_submission && passDumps().armed.load(std::memory_order_acquire))
                        {
                            // Pieces cut for the readback cap were dumped under this number: their targets too.
                            const uint64_t value = q.last_submitted.load(std::memory_order_acquire);
                            lock.unlock();
                            dumpSubmission(*queue.dev, q, value, tr.touched, tr.draw_readbacks, tr.dump_submission);
                        }
                    }
                    else
                    {
                        const uint64_t value = tr.submitPiece(q);
                        if (passDumps().armed.load(std::memory_order_acquire) &&
                            passDumps().pass_targets.load(std::memory_order_relaxed))
                        {
                            lock.unlock();
                            dumpSubmission(*queue.dev, q, value, tr.touched, tr.draw_readbacks, tr.dump_submission);
                        }
                    }
                    CommandQueueObj::ParkedItem cont{};
                    if (tr.paused_compile)
                    {
                        // Parked on this queue's executor thread until the shader is ready, then the command runs
                        // again. The title goes on to PresentX, which holds it while variant compiles are pending,
                        // and the window keeps showing the last frame meanwhile (idlePresent).
                        cont.run = [&queue, batch = std::move(batch), resume_li, resume_ci,
                                    next_carried = std::move(next_carried), build = std::move(tr.paused_compile)](
                                       std::optional<std::pair<VkSemaphore, uint64_t>> gw) mutable {
                            awaitShaderVariant(*queue.dev, build);
                            return runPreparedBatch(queue, std::move(batch), resume_li, resume_ci,
                                                    std::move(next_carried), gw);
                        };
                        return cont;
                    }
                    const auto [gate, own_entry_id] = *tr.paused_wait;
                    cont.has_gate = true;
                    cont.gate_va = gate.va;
                    cont.gate_bytes = gate.bytes;
                    cont.gate_func = gate.func;
                    cont.gate_reference = gate.reference;
                    cont.gate_mask = gate.mask;
                    cont.gate_own_entry_id = own_entry_id;
                    cont.run = [&queue, batch = std::move(batch), resume_li, resume_ci,
                                next_carried = std::move(next_carried)](
                                   std::optional<std::pair<VkSemaphore, uint64_t>> gw) mutable {
                        return runPreparedBatch(queue, std::move(batch), resume_li, resume_ci, std::move(next_carried),
                                                gw);
                    };
                    return cont;
                }
            }

            if (start_list >= batch->lists.size() && tr.piece_work == 0)
            {
                // Continuation resumed past the final command (e.g. a wait at the very end of a list): hand any
                // GPU timeline waits to the queue's next submission (such as a following Signal) and skip an empty cb.
                for (const auto& w : tr.waits)
                {
                    queue.waits.push_back(w);
                }
                vk.discardCommands(q, tr.cb);
                return std::nullopt;
            }

            const uint64_t value = tr.submitPiece(q);
            if (passDumps().armed.load(std::memory_order_acquire) &&
                passDumps().pass_targets.load(std::memory_order_relaxed))
            {
                // The readback submits on the universal queue, which may be this one.
                lock.unlock();
                dumpSubmission(*queue.dev, q, value, tr.touched, tr.draw_readbacks, tr.dump_submission);
            }
            return std::nullopt;
        }

        std::shared_ptr<CommandListStream> snapshotOpenSlice(CommandListObj& l, size_t start_cmd)
        {
            auto s = std::make_shared<CommandListStream>();
            const CommandListStream& src = *l.stream;
            s->commands.assign(src.commands.begin() + static_cast<ptrdiff_t>(start_cmd), src.commands.end());
            s->constants = src.constants;
            s->data = src.data;
            s->referenced_psos = src.referenced_psos;
            for (PipelineStateObj* p : s->referenced_psos)
            {
                objectAddRef(p->refCount());
            }
            s->referenced_queries = src.referenced_queries;
            for (QueryHeapObj* q : s->referenced_queries)
            {
                objectAddRef(q->refCount());
            }
            return s;
        }
    } // namespace

    void enqueueCompletions(VkBackend& vk, VkQueueState& q, uint64_t value, std::vector<std::function<void()>> fns)
    {
        completionsWorker().add(vk, q, value, std::move(fns));
    }

    void runAfterSubmission(VkBackend& vk, VkQueueState& queue, uint64_t value, std::function<void()> fn)
    {
        std::vector<std::function<void()>> fns;
        fns.push_back(std::move(fn));
        completionsWorker().add(vk, queue, value, std::move(fns));
    }

    void recordMemoryBarrier(VkCommandBuffer cb, VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstStageMask = dst_stage;
        mb.dstAccessMask = dst_access;
        VkDependencyInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cb, &di);
    }

    VkQueryPool timestampPool(Device& dev, uint32_t& index)
    {
        {
            std::lock_guard lock(dev.mutex);
            if (dev.timestamps == VK_NULL_HANDLE)
            {
                VkQueryPoolCreateInfo qi{};
                qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
                qi.queryCount = kTimestampQueries;
                vkCreateQueryPool(dev.vk->device(), &qi, nullptr, &dev.timestamps);
            }
        }
        // A ring: an entry is reused only kTimestampQueries writes later, long after its copy has run.
        index = dev.next_timestamp.fetch_add(1) % kTimestampQueries;
        return dev.timestamps;
    }

    void writeDrawDumps(const std::filesystem::path& dir, uint64_t frame, uint32_t submission,
                        std::vector<std::unique_ptr<ImageReadback>>& draws)
    {
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
        for (auto& rb : draws)
        {
            char name[160];
            std::snprintf(name, sizeof(name), "frame%06llu_s%03u_%s", static_cast<unsigned long long>(frame),
                          submission, rb->name.c_str());
            writeDump(dir / name, finishReadback(*rb), rb->what.c_str());
            rb.reset();
        }
        draws.clear();
    }

    void dumpSubmission(Device& dev, VkQueueState& q, uint64_t value, std::vector<VkGuestImage*>& touched,
                        std::vector<std::unique_ptr<ImageReadback>>& draws, std::optional<uint32_t> submission_taken)
    {
        // The dump's settings are copied out: the readbacks below take the universal queue's submit_mutex, and a
        // translation holds its queue's submit_mutex while it takes this mutex.
        std::filesystem::path dir;
        uint64_t frame = 0;
        uint32_t submission = 0;
        bool raw = false;
        {
            PassDump& d = passDumps();
            std::lock_guard pl(d.mutex);
            if (!d.armed.load(std::memory_order_relaxed))
            {
                return;
            }
            submission = submission_taken ? *submission_taken : d.submission++;
            dir = d.dir;
            frame = d.frame;
            raw = d.raw;
        }
        if (!draws.empty() && dev.vk->waitValue(q, value, 10'000'000'000ull))
        {
            writeDrawDumps(dir, frame, submission, draws);
        }
        draws.clear();
        std::sort(touched.begin(), touched.end());
        touched.erase(std::unique(touched.begin(), touched.end()), touched.end());
        struct Target
        {
            uint64_t va;
            VkImage image;
            VkFormat format;
            uint32_t width, height;
            const char* suffix;
            uint32_t depth{1};
        };
        std::vector<Target> targets;
        dev.images->pin();
        {
            // Only images still in the cache: one the title destroyed meanwhile may be gone already.
            std::lock_guard il(dev.images->mutex());
            std::vector<VkGuestImage*> live;
            dev.images->eachImage([&](VkGuestImage& img) { live.push_back(&img); });
            std::sort(live.begin(), live.end());
            for (VkGuestImage* img : touched)
            {
                if (!std::binary_search(live.begin(), live.end(), img))
                {
                    continue;
                }
                const VkImageDesc& desc = img->desc;
                if (desc.type == VK_IMAGE_TYPE_2D && desc.samples == VK_SAMPLE_COUNT_1_BIT &&
                    frameDumpSupported(desc.format))
                {
                    targets.push_back({desc.va, img->image, desc.format, desc.width, desc.height, ""});
                }
                else if (desc.type == VK_IMAGE_TYPE_3D && frameDumpSupported(desc.format))
                {
                    targets.push_back({desc.va, img->image, desc.format, desc.width, desc.height, "",
                                       desc.depth});
                }
                // Shader stores to a depth/stencil image land in its planes first; dumped beside the image, they
                // show whether the image got them back before a depth/stencil test read it.
                for (uint8_t i = 0; i < img->planes.size(); ++i)
                {
                    const VkGuestImage* p = img->planes[i].get();
                    if (p && p->layout_ready && frameDumpSupported(p->desc.format))
                    {
                        targets.push_back({desc.va, p->image, p->desc.format, desc.width, desc.height,
                                           i == kPlaneStencil ? "_stencilplane" : "_depthplane"});
                    }
                }
            }
        }
        AME_LOG_INFO("d3d12_xs", "frame dump: frame %llu submission %u wrote %zu image(s), %zu dumpable",
                     static_cast<unsigned long long>(frame), submission, touched.size(), targets.size());
        for (const Target& t : targets)
        {
            char name[128];
            char slices[16] = "";
            if (t.depth > 1u)
            {
                std::snprintf(slices, sizeof(slices), "x%u", t.depth);
            }
            std::snprintf(name, sizeof(name), "frame%06llu_s%03u_%011llx_%ux%u%s_f%d%s.png",
                          static_cast<unsigned long long>(frame), submission, static_cast<unsigned long long>(t.va),
                          t.width, t.height, slices, t.format, t.suffix);
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            dumpImage(*dev.vk, q, dir / name, t.image, t.format, t.width, t.height, "pass target", raw, t.depth);
        }
        dev.images->unpin();
    }

    CommandQueueObj::~CommandQueueObj()
    {
        {
            std::lock_guard lock(park_mutex);
            executor_stop = true;
        }
        park_cv.notify_all();
        if (executor_thread.joinable())
        {
            if (executor_thread.get_id() == std::this_thread::get_id())
            {
                executor_thread.detach();
            }
            else
            {
                executor_thread.join();
            }
        }
        if (dev && dev->vk && vq_timeline != VK_NULL_HANDLE)
        {
            VkBackend* backend = dev->vk.get();
            VkSemaphore sem = vq_timeline;
            backend->retireAfterQueues([backend, sem] { vkDestroySemaphore(backend->device(), sem, nullptr); });
        }
    }

    void submitOnCommandQueue(CommandQueueObj& queue, std::function<void()> fn)
    {
        auto scope = std::make_shared<VqScope>(queue.vq_mark);
        CommandQueueObj::ParkedItem item{};
        item.run = [&queue, scope = std::move(scope), fn = std::move(fn)](
                       std::optional<std::pair<VkSemaphore, uint64_t>>) mutable
            -> std::optional<CommandQueueObj::ParkedItem> {
            VkQueueState& q = *queue.queue;
            const uint64_t before = q.last_submitted.load(std::memory_order_acquire);
            fn();
            const uint64_t after = q.last_submitted.load(std::memory_order_acquire);
            if (after > before && scope)
            {
                std::lock_guard lock(q.submit_mutex);
                q.retire.emplace_back(after, [s = std::move(scope)] {});
            }
            return std::nullopt;
        };
        enqueueOrRunOnCommandQueue(queue, std::move(item));
    }

    void enqueueFenceWait(CommandQueueObj& queue, FenceObj& fence, uint64_t value)
    {
        objectAddRef(fence.refCount());
        FenceObj* fence_ptr = &fence;
        CommandQueueObj::ParkedItem item{};
        item.run = [&queue, fence_ptr, value](
                       std::optional<std::pair<VkSemaphore, uint64_t>>) -> std::optional<CommandQueueObj::ParkedItem> {
            VkBackend& vk = *queue.dev->vk;
            VkQueueState& q = *queue.queue;
            const MemoryWait w{.va = reinterpret_cast<uint64_t>(fence_ptr->value_mirror),
                               .bytes = 8,
                               .func = 7, // >=
                               .reference = value,
                               .mask = ~uint64_t{0}};
            const WaitResolution res = resolveMemoryWait(vk, queue.vq_id, q, w);
            if (res.action == WaitResolution::Action::pass)
            {
                if (res.memory_passed)
                {
                    raiseHarvestFloor(queue);
                }
                objRelease(fence_ptr);
                return std::nullopt;
            }
            if (res.action == WaitResolution::Action::gpu_wait)
            {
                if (res.wait_semaphore != queue.vq_timeline && res.wait_semaphore != q.progress)
                {
                    std::lock_guard lock(q.submit_mutex);
                    queue.waits.emplace_back(res.wait_semaphore, res.wait_value);
                }
                objRelease(fence_ptr);
                return std::nullopt;
            }
            CommandQueueObj::ParkedItem cont{};
            cont.has_gate = true;
            cont.gate_va = w.va;
            cont.gate_bytes = w.bytes;
            cont.gate_func = w.func;
            cont.gate_reference = w.reference;
            cont.gate_mask = w.mask;
            cont.gate_own_entry_id = res.own_entry_id;
            cont.run = [&queue, fence_ptr](std::optional<std::pair<VkSemaphore, uint64_t>> gw) {
                if (gw && gw->first != queue.vq_timeline && gw->first != queue.queue->progress)
                {
                    std::lock_guard lock(queue.queue->submit_mutex);
                    queue.waits.push_back(*gw);
                }
                objRelease(fence_ptr);
                return std::optional<CommandQueueObj::ParkedItem>{};
            };
            return cont;
        };
        enqueueOrRunOnCommandQueue(queue, std::move(item));
    }

    void executeCommandLists(CommandQueueObj& queue, uint32_t count, CommandListObj* const* lists)
    {
        auto batch = std::make_shared<PreparedBatch>();
        batch->harvest_point = harvestPointOf(queue);
        batch->vq_scope = std::make_shared<VqScope>(queue.vq_mark);
        batch->lists.reserve(count);
        for (uint32_t i = 0; i < count; ++i)
        {
            CommandListObj* l = lists[i];
            if (!l)
            {
                continue;
            }
            PreparedList pl{};
            bool skip = false;
            {
                std::lock_guard rl(l->record_mutex);
                pl.minimal = l->minimal_state;
                if (l->open)
                {
                    // Execute-before-close (C5, P7): snapshot the current slice under record_mutex so concurrent
                    // recording on another thread cannot reallocate vectors out from under translation.
                    if (l->attached_queue != nullptr)
                    {
                        static std::atomic<bool> logged{false};
                        logOnce(logged, "ExecuteCommandLists: open list %p is already attached to a queue",
                                static_cast<void*>(l));
                        skip = true;
                    }
                    else
                    {
                        l->attached_queue = &queue;
                        const size_t start_cmd = l->submitted_commands;
                        pl.is_start = start_cmd == 0;
                        l->submitted_commands = l->stream->commands.size();
                        pl.stream = snapshotOpenSlice(*l, start_cmd);
                    }
                }
                else
                {
                    // Closed list: share its immutable CommandListStream in O(1); a subsequent Reset() on `l` detaches
                    // a fresh stream without touching this batch (Step 4 / R7).
                    pl.is_start = true;
                    pl.stream = l->stream;
                }
            }
            if (skip || !pl.stream)
            {
                continue;
            }
            batch->lists.push_back(std::move(pl));
        }
        if (batch->lists.empty())
        {
            return;
        }
        prescanBatchWrites(queue.vq_id, *batch);
        CommandQueueObj::ParkedItem item{};
        item.run = [&queue, batch = std::move(batch)](std::optional<std::pair<VkSemaphore, uint64_t>> gw) mutable {
            return runPreparedBatch(queue, std::move(batch), 0, 0, {}, gw);
        };
        enqueueOrRunOnCommandQueue(queue, std::move(item));
    }

    void flushOpenCommandList(CommandQueueObj& queue, CommandListObj& list)
    {
        PreparedList pl{};
        {
            std::lock_guard rl(list.record_mutex);
            if (list.submitted_commands >= list.stream->commands.size())
            {
                return;
            }
            const size_t start_cmd = list.submitted_commands;
            pl.is_start = start_cmd == 0;
            pl.minimal = list.minimal_state;
            list.submitted_commands = list.stream->commands.size();
            pl.stream = snapshotOpenSlice(list, start_cmd);
        }
        auto batch = std::make_shared<PreparedBatch>();
        batch->harvest_point = harvestPointOf(queue);
        batch->vq_scope = std::make_shared<VqScope>(queue.vq_mark);
        batch->lists.push_back(std::move(pl));
        prescanBatchWrites(queue.vq_id, *batch);
        CommandQueueObj::ParkedItem item{};
        item.run = [&queue, batch = std::move(batch)](std::optional<std::pair<VkSemaphore, uint64_t>> gw) mutable {
            return runPreparedBatch(queue, std::move(batch), 0, 0, {}, gw);
        };
        enqueueOrRunOnCommandQueue(queue, std::move(item));
    }
} // namespace ame::xbox::d3d12
