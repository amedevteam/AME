// AME_GPU_PROFILE: per-command GPU timestamps aggregated per program and queue (see gpu_profile.hpp).

#include "xbox/d3d12/gpu_profile.hpp"

#include "common/config.hpp"
#include "common/log.hpp"
#include "platform/host_vm.hpp"
#include "shader/compiler.hpp"
#include "shader/graphics.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/memory_wait.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace ame::xbox::d3d12
{
    namespace
    {
        using Clock = std::chrono::steady_clock;
        using Kind = RecordedCommand::Kind;

        constexpr uint32_t kPoolQueries = 512;
        constexpr uint32_t kMaxSegmentPools = 64;
        constexpr size_t kReportRows = 30;

        uint32_t reportFrames()
        {
            const uint32_t n = ame::config().debug.gpu_profile;
            return n == 1 ? 600u : n;
        }

        const char* opName(uint8_t op)
        {
            switch (op)
            {
            case kGpuProfileUpload: return "upload";
            case kGpuProfileAsPasses: return "build_as: shadow headers and native_as.comp";
            case kGpuProfileAsBlas: return "build_as: BLAS vkCmdBuildAccelerationStructuresKHR";
            case kGpuProfileAsTlas: return "build_as: TLAS vkCmdBuildAccelerationStructuresKHR";
            default: break;
            }
            switch (static_cast<Kind>(op))
            {
            case Kind::dispatch: return "dispatch";
            case Kind::copy_buffer: return "copy_buffer";
            case Kind::clear_rtv: return "clear_rtv";
            case Kind::clear_dsv: return "clear_dsv";
            case Kind::clear_uav: return "clear_uav";
            case Kind::draw: return "draw";
            case Kind::draw_indexed: return "draw_indexed";
            case Kind::dispatch_mesh: return "dispatch_mesh";
            case Kind::execute_indirect: return "execute_indirect";
            case Kind::write_value: return "write_value";
            case Kind::resolve_query: return "resolve_query";
            case Kind::copy_texture: return "copy_texture";
            case Kind::blit_texture: return "blit_texture";
            case Kind::build_as: return "build_as";
            case Kind::copy_as: return "copy_as";
            default: return "other";
            }
        }

        struct ProgramInfo
        {
            const char* stage{"CS"};
            std::string layout{};
            size_t words{0};
        };

        // One aggregation row: a program (pair) or a kind of command without one.
        struct Row
        {
            uint64_t count{0};
            double total_ns{0};
            double max_ns{0};
            uint64_t items{0}; // groups, or vertices x instances, summed
            uint32_t queues{0}; // bit per VkQueue
            GpuProfileWork last{};
            GpuProfileWork largest{};
            uint64_t largest_items{0};
        };

        struct Interval
        {
            uint32_t queue{0};
            uint64_t begin{0};
            uint64_t end{0};
        };

        struct BvhSpan
        {
            uint32_t queue{0};
            uint64_t begin{0};
            uint64_t end{0};
            uint64_t lo{0};
            uint64_t hi{0};
            uint64_t program{0};
        };
        constexpr size_t kBvhSpans = 4096;
        constexpr uint32_t kBvhRacesLogged = 32;

        uint64_t items(const GpuProfileWork& w)
        {
            return uint64_t{w.dims[0]} * std::max(w.dims[1], 1u) * std::max(w.dims[2], 1u) *
                   std::max(w.indirect_count, 1u);
        }

        struct Profiler
        {
            std::mutex mutex{};
            VkDevice device{VK_NULL_HANDLE};
            double period_ns{1.0};
            std::vector<VkQueryPool> free_pools{};
            std::unordered_map<uint64_t, ProgramInfo> programs{};

            // The current report window.
            std::map<std::tuple<uint8_t, uint64_t, uint64_t>, Row> rows{};
            std::vector<Interval> intervals{};
            std::deque<BvhSpan> bvh_spans{}; // the newest BVH builder dispatches, across report windows
            uint32_t bvh_races{0};
            uint64_t segments{0};
            uint64_t dropped_marks{0};
            Clock::duration translate{};
            // Taken without the mutex: the image lock wait is added on every contended lock.
            std::array<std::atomic<int64_t>, static_cast<size_t>(GpuProfileCpu::count)> cpu_parts{};
            std::array<std::atomic<int64_t>, static_cast<size_t>(GpuProfileCpu::count)> cpu_part_calls{};
            std::array<std::atomic<int64_t>, static_cast<size_t>(GpuProfileCpu::count)> cpu_part_max{};
            std::array<std::atomic<uint64_t>, static_cast<size_t>(GpuProfileCount::count)> counts{};
            // GpuProfileHarvestScan sums (largest_span: the window's largest).
            struct HarvestScans
            {
                std::atomic<uint64_t> bytes{0};
                std::atomic<uint64_t> largest_span{0};
                std::atomic<uint64_t> dirty_bytes{0};
                std::atomic<uint64_t> spans{0};
                std::atomic<uint64_t> pieces{0};
                std::atomic<uint64_t> dirty_runs{0};
                std::atomic<uint64_t> fallbacks{0};
                std::atomic<uint64_t> pending{0};
            } harvest_scans{};
            Clock::duration submit{};
            uint64_t submits{0};
            // vkQueueSubmit2 calls by VkQueue, by what they waited for and by the depth of their queue.
            struct SubmitTime
            {
                uint64_t count{0};
                Clock::duration total{};
                Clock::duration max{};
                void add(Clock::duration d)
                {
                    ++count;
                    total += d;
                    max = std::max(max, d);
                }
            };
            std::map<uint32_t, SubmitTime> submit_queues{};
            SubmitTime submit_wsi{};       // alongside a vkAcquireNextImageKHR or vkQueuePresentKHR
            SubmitTime submit_unreached{}; // with a timeline wait no queue had reached
            SubmitTime submit_binary{};    // with a binary semaphore wait
            SubmitTime submit_image_locked{}; // made with VkImageCache's lock held
            std::array<SubmitTime, 4> submit_depth{}; // 0-1, 2-3, 4-7, 8+ submissions in flight on the queue
            std::atomic<uint64_t> wsi_begun{0};
            std::atomic<uint64_t> wsi_ended{0};
            Clock::duration frame_wait{};
            Clock::duration present{};
            uint32_t frames{0};
            Clock::time_point window_start{Clock::now()};
            std::chrono::nanoseconds held_at_start{};

            VkQueryPool takePool()
            {
                if (!free_pools.empty())
                {
                    VkQueryPool p = free_pools.back();
                    free_pools.pop_back();
                    return p;
                }
                VkQueryPoolCreateInfo qi{};
                qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
                qi.queryCount = kPoolQueries;
                VkQueryPool p = VK_NULL_HANDLE;
                if (vkCreateQueryPool(device, &qi, nullptr, &p) != VK_SUCCESS)
                {
                    return VK_NULL_HANDLE;
                }
                vkResetQueryPool(device, p, 0, kPoolQueries);
                return p;
            }

            void report();
        };

        Profiler& profiler()
        {
            static Profiler* p = new Profiler();
            return *p;
        }

        std::string layoutOf(bool tir, std::initializer_list<std::pair<bool, const char*>> forms)
        {
            std::string s = "subgroup";
            for (const auto& [on, name] : forms)
            {
                if (on)
                {
                    s = name;
                    break;
                }
            }
            return tir ? s + " tir" : s;
        }

        void noteProgram(uint64_t code_hash, ProgramInfo info)
        {
            auto& p = profiler();
            std::lock_guard lock(p.mutex);
            p.programs.try_emplace(code_hash, std::move(info));
        }

        std::string describe(const Profiler& p, uint64_t code_hash)
        {
            char buf[160];
            const auto it = p.programs.find(code_hash);
            if (it == p.programs.end())
            {
                std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(code_hash));
            }
            else
            {
                std::snprintf(buf, sizeof(buf), "%s %016llx [%s, %zu words]", it->second.stage,
                              static_cast<unsigned long long>(code_hash), it->second.layout.c_str(),
                              it->second.words);
            }
            return buf;
        }

        std::string dimsOf(const GpuProfileWork& w)
        {
            char buf[96];
            if (w.indirect_args != 0)
            {
                std::snprintf(buf, sizeof(buf), "%ux%ux%u x%u indirect", w.dims[0], w.dims[1], w.dims[2],
                              w.indirect_count);
            }
            else
            {
                std::snprintf(buf, sizeof(buf), "%ux%ux%u", w.dims[0], w.dims[1], w.dims[2]);
            }
            return buf;
        }

        void Profiler::report()
        {
            const double frames_d = std::max<double>(frames, 1);
            const auto per_frame = [&](double ns) { return ns / 1e6 / frames_d; };
            const auto ns_of = [](Clock::duration d) { return static_cast<double>(d.count()); };
            const double wall_ns = ns_of(Clock::now() - window_start);
            const std::chrono::nanoseconds held_now = memoryWaitHeldTime();

            // GPU busy time: per queue, and the union over all queues (time any queue had work).
            std::sort(intervals.begin(), intervals.end(),
                      [](const Interval& a, const Interval& b) { return a.begin < b.begin; });
            double union_ns = 0;
            uint64_t open_begin = 0;
            uint64_t open_end = 0;
            struct QueueTime
            {
                uint64_t pieces{0};
                double busy_ns{0};
                double gap_ns{0};
                double max_ns{0};
                uint64_t last_end{0};
            };
            std::map<uint32_t, QueueTime> queues;
            for (const Interval& iv : intervals)
            {
                if (iv.begin >= open_end)
                {
                    union_ns += static_cast<double>(open_end - open_begin) * period_ns;
                    open_begin = iv.begin;
                    open_end = iv.end;
                }
                else
                {
                    open_end = std::max(open_end, iv.end);
                }
                QueueTime& q = queues[iv.queue];
                const double busy = static_cast<double>(iv.end - iv.begin) * period_ns;
                q.busy_ns += busy;
                q.max_ns = std::max(q.max_ns, busy);
                if (q.pieces++ != 0 && iv.begin > q.last_end)
                {
                    q.gap_ns += static_cast<double>(iv.begin - q.last_end) * period_ns;
                }
                q.last_end = std::max(q.last_end, iv.end);
            }
            union_ns += static_cast<double>(open_end - open_begin) * period_ns;
            const double span_ns =
                intervals.empty() ? 0.0
                                  : static_cast<double>(open_end - intervals.front().begin) * period_ns;

            AME_LOG_INFO("gpu_profile",
                         "%u frames, %.2f ms/frame wall; GPU busy (any queue) %.2f ms/frame, idle %.2f ms/frame of "
                         "the %.2f ms/frame timed span; CPU translate %.2f ms/frame, vkQueueSubmit2 %.3f ms/frame "
                         "(%.1f/frame), present %.2f ms/frame, WaitFrameEventX %.2f ms/frame, memory waits held "
                         "%.2f ms/frame; %llu submissions, %llu marks dropped",
                         frames, per_frame(wall_ns), per_frame(union_ns), per_frame(span_ns - union_ns),
                         per_frame(span_ns), per_frame(ns_of(translate)), per_frame(ns_of(submit)),
                         static_cast<double>(submits) / frames_d, per_frame(ns_of(present)),
                         per_frame(ns_of(frame_wait)),
                         per_frame(static_cast<double>((held_now - held_at_start).count())),
                         static_cast<unsigned long long>(segments), static_cast<unsigned long long>(dropped_marks));
            const auto part = [&](GpuProfileCpu k) {
                return per_frame(static_cast<double>(cpu_parts[static_cast<size_t>(k)].exchange(0)));
            };
            const auto calls = [&](GpuProfileCpu k) {
                return static_cast<double>(cpu_part_calls[static_cast<size_t>(k)].exchange(0)) / frames_d;
            };
            const double lock_wait = part(GpuProfileCpu::image_lock_wait);
            const double lock_waits = calls(GpuProfileCpu::image_lock_wait);
            const double bindless = part(GpuProfileCpu::bindless_sync);
            const double syncs = calls(GpuProfileCpu::bindless_sync);
            const double idle = part(GpuProfileCpu::bindless_idle);
            const double idle_syncs = calls(GpuProfileCpu::bindless_idle);
            const double make = part(GpuProfileCpu::bindless_make);
            const double sync_wait = part(GpuProfileCpu::bindless_wait);
            const double uploads = part(GpuProfileCpu::image_upload);
            const double batches = calls(GpuProfileCpu::image_upload);
            const double harvest = part(GpuProfileCpu::harvest);
            const double harvests = calls(GpuProfileCpu::harvest);
            const double scan = part(GpuProfileCpu::harvest_scan);
            const double scans = calls(GpuProfileCpu::harvest_scan);
            AME_LOG_INFO("gpu_profile",
                         "  CPU translate parts: image cache lock wait %.2f ms/frame (%.0f contended locks/frame), "
                         "bindless heap sync %.2f ms/frame (%.0f calls/frame; %.0f/frame with nothing to sync "
                         "%.2f ms/frame, images and views made %.2f ms/frame, waits for other syncs or retiring "
                         "slots %.2f ms/frame), image uploads %.2f ms/frame (%.0f batches/frame), guest-write "
                         "harvests %.2f ms/frame (%.0f translations/frame; %.0f scans/frame, %.2f ms/frame scanning)",
                         lock_wait, lock_waits, bindless, syncs, idle_syncs, idle, make, sync_wait, uploads, batches,
                         harvest, harvests, scans, scan);
            const auto max_ms = [&](GpuProfileCpu k) {
                return static_cast<double>(cpu_part_max[static_cast<size_t>(k)].exchange(0)) / 1e6;
            };
            const auto count = [&](GpuProfileCount k) {
                return static_cast<double>(counts[static_cast<size_t>(k)].exchange(0)) / frames_d;
            };
            std::string held_line;
            double held_total = 0.0;
            double draws_dispatches = 0.0;
            double holds = 0.0;
            for (const auto& [k, name] : std::initializer_list<std::pair<GpuProfileCpu, const char*>>{
                     {GpuProfileCpu::image_held_draw, "draws"},
                     {GpuProfileCpu::image_held_dispatch, "dispatches"},
                     {GpuProfileCpu::image_held_copy, "texture copies"},
                     {GpuProfileCpu::image_held_clear, "clears"},
                     {GpuProfileCpu::image_held_frame, "frame upkeep"},
                     {GpuProfileCpu::image_held_harvest, "harvests"},
                     {GpuProfileCpu::image_held_other, "other"}})
            {
                const double n = calls(k);
                const double longest = max_ms(k);
                const double t = part(k);
                held_total += t;
                if (k == GpuProfileCpu::image_held_draw || k == GpuProfileCpu::image_held_dispatch)
                {
                    draws_dispatches += t;
                }
                holds += n;
                char buf[128];
                std::snprintf(buf, sizeof(buf), "%s%s %.2f ms/frame (%.0f/frame, longest %.2f ms)",
                              held_line.empty() ? "" : ", ", name, t, n, longest);
                held_line += buf;
            }
            // Read before the sites' loop below takes them: the rest of the draws' and dispatches' holds.
            std::string phase_line;
            double phased = 0.0;
            for (const auto& [k, name] : std::initializer_list<std::pair<GpuProfileCpu, const char*>>{
                     {GpuProfileCpu::image_phase_bindless_sync, "bindless syncs"},
                     {GpuProfileCpu::image_phase_bindless_upload, "their uploads"},
                     {GpuProfileCpu::image_phase_tables, "descriptor tables"},
                     {GpuProfileCpu::image_phase_table_upload, "table uploads"}})
            {
                calls(k);
                const double longest = max_ms(k);
                const double t = part(k);
                phased += t;
                char buf[96];
                std::snprintf(buf, sizeof(buf), "%s %.2f ms/frame (longest %.2f ms), ", name, t, longest);
                phase_line += buf;
            }
            const double long_holds = calls(GpuProfileCpu::image_held_long);
            max_ms(GpuProfileCpu::image_held_long);
            const double long_held = part(GpuProfileCpu::image_held_long);
            const double prio_calls = calls(GpuProfileCpu::memory_priority);
            const double prio_max = max_ms(GpuProfileCpu::memory_priority);
            const double prio = part(GpuProfileCpu::memory_priority);
            const double misses = calls(GpuProfileCpu::image_miss_upkeep);
            const double miss_max = max_ms(GpuProfileCpu::image_miss_upkeep);
            const double miss_upkeep = part(GpuProfileCpu::image_miss_upkeep);
            AME_LOG_INFO("gpu_profile",
                         "  image cache lock held %.2f ms/frame (%.0f holds/frame): %s; holds of 1 ms or more %.1f/frame "
                         "(%.2f ms/frame); with it held: vkQueueSubmit2 %.2f ms/frame (%.1f/frame, max %.2f ms), image "
                         "uploads and bindless syncs above, image lookups that missed: overwritten images and reaps "
                         "%.2f ms/frame (%.0f/frame, max %.2f ms); memory priority changes (off the lock) %.2f "
                         "ms/frame (%.1f/frame, max %.2f ms)",
                         held_total, holds, held_line.c_str(), long_holds, long_held,
                         per_frame(ns_of(submit_image_locked.total)),
                         static_cast<double>(submit_image_locked.count) / frames_d, ns_of(submit_image_locked.max) / 1e6,
                         miss_upkeep, misses, miss_max, prio, prio_calls, prio_max);
            AME_LOG_INFO("gpu_profile",
                         "  image cache lock held by draws and dispatches, by phase: %sthe rest %.2f ms/frame",
                         phase_line.c_str(), std::max(0.0, draws_dispatches - phased));
            const double smp = part(GpuProfileCpu::bindless_sampler);
            const double smp_syncs = calls(GpuProfileCpu::bindless_sampler);
            const double b_scan = part(GpuProfileCpu::bindless_scan);
            const double b_stale = part(GpuProfileCpu::bindless_stale);
            const double b_entries = part(GpuProfileCpu::bindless_entries);
            const double b_check = part(GpuProfileCpu::bindless_check);
            const double b_busy = calls(GpuProfileCpu::bindless_scan);
            const double b_longest = max_ms(GpuProfileCpu::bindless_sync);
            for (const GpuProfileCpu k : {GpuProfileCpu::bindless_stale, GpuProfileCpu::bindless_entries,
                                          GpuProfileCpu::bindless_check})
            {
                calls(k);
            }
            std::string busy_line;
            for (const auto& [k, name] : std::initializer_list<std::pair<GpuProfileCount, const char*>>{
                     {GpuProfileCount::bindless_busy_scan, "first of the translation"},
                     {GpuProfileCount::bindless_busy_dirty, "entries written"},
                     {GpuProfileCount::bindless_busy_imports, "imports"},
                     {GpuProfileCount::bindless_busy_stale, "stale slots"},
                     {GpuProfileCount::bindless_busy_memory, "memory mapped"},
                     {GpuProfileCount::bindless_busy_writes, "guest writes"},
                     {GpuProfileCount::bindless_busy_starved, "starved entries"},
                     {GpuProfileCount::bindless_busy_unready, "images to upload"},
                     {GpuProfileCount::bindless_busy_replaced, "images replaced"},
                     {GpuProfileCount::bindless_busy_unharvested, "harvest failed"},
                     {GpuProfileCount::bindless_busy_planes, "planes"},
                     {GpuProfileCount::bindless_busy_unwatched, "unwatched images"},
                     {GpuProfileCount::bindless_busy_making, "other syncs making views"}})
            {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%s%s %.1f", busy_line.empty() ? "" : ", ", name, count(k));
                busy_line += buf;
            }
            const double entries = count(GpuProfileCount::bindless_entries);
            const double new_keys = count(GpuProfileCount::bindless_new_keys);
            AME_LOG_INFO("gpu_profile",
                         "  bindless heap sync parts: sampler heaps %.2f ms/frame (%.0f/frame); resource heaps with "
                         "work %.0f/frame: retired slots, imports, harvest and heap scan %.2f ms/frame, stale slots "
                         "%.2f ms/frame, written entries %.2f ms/frame (%.0f entries/frame, %.0f new slots), image "
                         "checks %.2f ms/frame; longest sync %.2f ms; why not idle (per frame): %s",
                         smp, smp_syncs, b_busy, b_scan, b_stale, b_entries, entries, new_keys, b_check, b_longest,
                         busy_line.c_str());
            const double harvest_wait = part(GpuProfileCpu::harvest_wait);
            const double harvest_waits = calls(GpuProfileCpu::harvest_wait);
            const double walk = part(GpuProfileCpu::harvest_walk);
            const double apply = part(GpuProfileCpu::harvest_apply);
            const double empty = part(GpuProfileCpu::harvest_empty);
            const double empties = calls(GpuProfileCpu::harvest_empty);
            const double skip = part(GpuProfileCpu::harvest_skip);
            const double skips = calls(GpuProfileCpu::harvest_skip);
            (void)part(GpuProfileCpu::harvest_remap);
            const double remaps = calls(GpuProfileCpu::harvest_remap);
            (void)part(GpuProfileCpu::harvest_floor);
            const double floors = calls(GpuProfileCpu::harvest_floor);
            const double restart = part(GpuProfileCpu::harvest_restart);
            const double restarts = calls(GpuProfileCpu::harvest_restart);
            HarvestScans& hs = harvest_scans;
            const double scans_n = std::max(1.0, (scans - skips) * frames_d);
            const double mib = 1.0 / (1024.0 * 1024.0);
            AME_LOG_INFO("gpu_profile",
                         "  guest-write harvest parts: waits for another thread's harvest %.2f ms/frame (%.0f/frame), "
                         "page table walks %.2f ms/frame, marking images %.2f ms/frame, %.0f/frame scans found "
                         "nothing written (%.2f ms/frame), %.0f/frame skipped with no page fault since a walk "
                         "(%.2f ms/frame), %.0f/frame walked for a mapping change alone; per walk %.0f MiB walked in %.0f spans (%.0f pieces, "
                         "largest span %.0f MiB this window), %.0f written runs (%.2f MiB), %.1f span fallbacks, %.0f "
                         "watches handed out; translations needing a harvest past their ExecuteCommandLists: "
                         "%.0f/frame after a memory wait before them, %.0f/frame for one inside them (%.2f ms/frame)",
                         harvest_wait, harvest_waits, walk, apply, empties, empty, skips, skip, remaps,
                         static_cast<double>(hs.bytes.exchange(0)) * mib / scans_n,
                         static_cast<double>(hs.spans.exchange(0)) / scans_n,
                         static_cast<double>(hs.pieces.exchange(0)) / scans_n,
                         static_cast<double>(hs.largest_span.exchange(0)) * mib,
                         static_cast<double>(hs.dirty_runs.exchange(0)) / scans_n,
                         static_cast<double>(hs.dirty_bytes.exchange(0)) * mib / scans_n,
                         static_cast<double>(hs.fallbacks.exchange(0)) / scans_n,
                         static_cast<double>(hs.pending.exchange(0)) / scans_n, floors, restarts, restart);
            const auto submit_part = [&](const SubmitTime& t) {
                char buf[96];
                std::snprintf(buf, sizeof(buf), "%.2f ms/frame (%.1f/frame, max %.2f ms)", per_frame(ns_of(t.total)),
                              static_cast<double>(t.count) / frames_d, ns_of(t.max) / 1e6);
                return std::string(buf);
            };
            std::string by_queue;
            for (const auto& [index, t] : submit_queues)
            {
                by_queue += " VkQueue " + std::to_string(index) + " " + submit_part(t) + ";";
            }
            AME_LOG_INFO("gpu_profile",
                         "  vkQueueSubmit2 parts:%s alongside an acquire or present %s; with a timeline wait not "
                         "reached yet %s; with a binary wait %s; by submissions in flight on the queue 0-1 %s, 2-3 %s, "
                         "4-7 %s, 8+ %s",
                         by_queue.c_str(), submit_part(submit_wsi).c_str(), submit_part(submit_unreached).c_str(),
                         submit_part(submit_binary).c_str(), submit_part(submit_depth[0]).c_str(),
                         submit_part(submit_depth[1]).c_str(), submit_part(submit_depth[2]).c_str(),
                         submit_part(submit_depth[3]).c_str());
            const double slot_wait = part(GpuProfileCpu::present_slot_wait);
            const double acquire = part(GpuProfileCpu::present_acquire);
            const double queue_present = part(GpuProfileCpu::present_queue);
            for (const GpuProfileCpu k :
                 {GpuProfileCpu::present_slot_wait, GpuProfileCpu::present_acquire, GpuProfileCpu::present_queue})
            {
                calls(k);
            }
            AME_LOG_INFO("gpu_profile",
                         "  present parts: waiting for the frame two back %.2f ms/frame, vkAcquireNextImageKHR %.2f "
                         "ms/frame, vkQueuePresentKHR %.2f ms/frame",
                         slot_wait, acquire, queue_present);
            for (const auto& [index, q] : queues)
            {
                AME_LOG_INFO("gpu_profile",
                             "  VkQueue %u: %.1f submissions/frame, busy %.2f ms/frame, idle between them %.2f "
                             "ms/frame, %.3f ms mean, %.2f ms max",
                             index, static_cast<double>(q.pieces) / frames_d, per_frame(q.busy_ns),
                             per_frame(q.gap_ns), q.busy_ns / 1e6 / static_cast<double>(q.pieces), q.max_ns / 1e6);
            }

            std::vector<std::pair<const std::tuple<uint8_t, uint64_t, uint64_t>*, const Row*>> sorted;
            double timed_ns = 0;
            for (const auto& [key, row] : rows)
            {
                sorted.emplace_back(&key, &row);
                timed_ns += row.total_ns;
            }
            const size_t shown = std::min(sorted.size(), kReportRows);
            std::partial_sort(sorted.begin(), sorted.begin() + static_cast<ptrdiff_t>(shown), sorted.end(),
                              [](const auto& a, const auto& b) { return a.second->total_ns > b.second->total_ns; });
            AME_LOG_INFO("gpu_profile", "  top %zu of %zu by GPU time (%.2f ms/frame timed):", shown, sorted.size(),
                         per_frame(timed_ns));
            for (size_t i = 0; i < shown; ++i)
            {
                const auto& [op, a, b] = *sorted[i].first;
                const Row& r = *sorted[i].second;
                std::string what = opName(r.last.op);
                if (a != 0)
                {
                    what += " " + describe(*this, a);
                }
                if (b != 0)
                {
                    what += " + " + describe(*this, b);
                }
                AME_LOG_INFO("gpu_profile",
                             "  #%zu %.3f ms/frame %.1f%% n=%llu (%.1f/frame) mean %.1f us max %.1f us items/call "
                             "%.0f last %s largest %s queues 0x%X: %s",
                             i + 1, per_frame(r.total_ns), timed_ns > 0 ? 100.0 * r.total_ns / timed_ns : 0.0,
                             static_cast<unsigned long long>(r.count), static_cast<double>(r.count) / frames_d,
                             r.total_ns / 1e3 / static_cast<double>(r.count), r.max_ns / 1e3,
                             static_cast<double>(r.items) / static_cast<double>(r.count), dimsOf(r.last).c_str(),
                             dimsOf(r.largest).c_str(), r.queues, what.c_str());
            }

            rows.clear();
            intervals.clear();
            segments = 0;
            dropped_marks = 0;
            translate = submit = frame_wait = present = {};
            submits = 0;
            submit_queues.clear();
            submit_wsi = submit_unreached = submit_binary = submit_image_locked = {};
            submit_depth = {};
            frames = 0;
            window_start = Clock::now();
            held_at_start = held_now;
        }
    } // namespace

    struct GpuProfileSegment
    {
        uint32_t queue{0};
        std::vector<VkQueryPool> pools{};
        uint32_t written{0};
        std::vector<GpuProfileWork> work{};
        Clock::time_point cpu_begin{Clock::now()};

        bool write(VkCommandBuffer cb, VkPipelineStageFlags2 stage)
        {
            if (written == pools.size() * kPoolQueries)
            {
                if (pools.size() == kMaxSegmentPools)
                {
                    return false;
                }
                auto& p = profiler();
                std::lock_guard lock(p.mutex);
                const VkQueryPool pool = p.takePool();
                if (pool == VK_NULL_HANDLE)
                {
                    return false;
                }
                pools.push_back(pool);
            }
            vkCmdWriteTimestamp2(cb, stage, pools[written / kPoolQueries], written % kPoolQueries);
            ++written;
            return true;
        }
    };

    void GpuProfileSegmentDeleter::operator()(GpuProfileSegment* s) const noexcept
    {
        auto& p = profiler();
        {
            std::lock_guard lock(p.mutex);
            for (VkQueryPool pool : s->pools)
            {
                vkResetQueryPool(p.device, pool, 0, kPoolQueries);
                p.free_pools.push_back(pool);
            }
        }
        delete s;
    }

    bool gpuProfileEnabled() noexcept
    {
        return reportFrames() != 0;
    }

    void gpuProfileNoteProgram(uint64_t code_hash, const shader::CompiledSpirv& s)
    {
        if (gpuProfileEnabled())
        {
            noteProgram(code_hash,
                        {"CS",
                         layoutOf(s.tir, {{s.per_thread, "per_thread"},
                                          {s.simt, "simt"},
                                          {s.dual_bank, "dual_bank"},
                                          {s.half_wave, "half_wave"}}) +
                             (s.cfg == shader::CfgForm::dispatch_loop ? " dispatch_loop" : ""),
                         s.words.size()});
        }
    }

    void gpuProfileNoteProgram(uint64_t code_hash, VkShaderStageFlagBits stage, const shader::CompiledGraphicsStage& g)
    {
        if (gpuProfileEnabled())
        {
            const char* name = stage == VK_SHADER_STAGE_FRAGMENT_BIT ? "PS"
                               : stage == VK_SHADER_STAGE_MESH_BIT_EXT ? "MS"
                               : stage == VK_SHADER_STAGE_GEOMETRY_BIT ? "GS"
                                                                       : "VS";
            noteProgram(code_hash, {name, layoutOf(g.tir, {{g.per_thread, "per_thread"}}), g.spirv.size()});
        }
    }

    GpuProfileSegmentPtr gpuProfileBegin(VkBackend& vk, VkCommandBuffer cb, uint32_t queue)
    {
        if (!gpuProfileEnabled() || cb == VK_NULL_HANDLE)
        {
            return nullptr;
        }
        {
            auto& p = profiler();
            std::lock_guard lock(p.mutex);
            p.device = vk.device();
            p.period_ns = vk.timestampPeriodNs();
        }
        GpuProfileSegmentPtr s{new GpuProfileSegment{}};
        s->queue = queue;
        s->write(cb, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT);
        return s;
    }

    void gpuProfileMark(GpuProfileSegment& s, VkCommandBuffer cb, const GpuProfileWork& work)
    {
        if (s.written != 0 && s.write(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT))
        {
            s.work.push_back(work);
            return;
        }
        auto& p = profiler();
        std::lock_guard lock(p.mutex);
        ++p.dropped_marks;
    }

    std::function<void()> gpuProfileFinish(GpuProfileSegmentPtr s, VkCommandBuffer cb)
    {
        if (!s || s->written == 0)
        {
            return {};
        }
        // Without room for it the last mark ends the segment; the pools stay with it until the GPU is done.
        s->write(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
        const Clock::duration cpu = Clock::now() - s->cpu_begin;
        return [s = std::shared_ptr<GpuProfileSegment>(s.release(), GpuProfileSegmentDeleter{}), cpu] {
            auto& p = profiler();
            std::vector<uint64_t> ts(s->written);
            for (uint32_t i = 0; i * kPoolQueries < s->written; ++i)
            {
                const uint32_t n = std::min(kPoolQueries, s->written - i * kPoolQueries);
                if (vkGetQueryPoolResults(p.device, s->pools[i], 0, n, n * sizeof(uint64_t),
                                          ts.data() + size_t{i} * kPoolQueries, sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
                {
                    return;
                }
            }
            // Indirect dispatch sizes as the GPU read them (the submission is done, its writes have landed).
            for (GpuProfileWork& w : s->work)
            {
                if (w.indirect_args != 0 && w.compute)
                {
                    platform::vmRead(w.indirect_args, w.dims.data(), sizeof(w.dims));
                }
            }
            std::lock_guard lock(p.mutex);
            ++p.segments;
            p.translate += cpu;
            p.intervals.push_back({s->queue, ts.front(), std::max(ts.front(), ts.back())});
            for (size_t i = 0; i < s->work.size(); ++i)
            {
                const GpuProfileWork& w = s->work[i];
                if (w.bvh_scratch[0] == 0)
                {
                    continue;
                }
                const BvhSpan span{s->queue, ts[i], std::max(ts[i], ts[i + 1]), w.bvh_scratch[0], w.bvh_scratch[1],
                                   w.programs[0]};
                for (const BvhSpan& o : p.bvh_spans)
                {
                    if (o.queue == span.queue || o.begin >= span.end || span.begin >= o.end || o.lo > span.hi ||
                        span.lo > o.hi)
                    {
                        continue;
                    }
                    if (p.bvh_races++ < kBvhRacesLogged)
                    {
                        AME_LOG_WARN("gpu_profile",
                                     "BVH race: %016llx on VkQueue %u [0x%llX, 0x%llX] ran %.1f us alongside %016llx on "
                                     "VkQueue %u [0x%llX, 0x%llX]",
                                     static_cast<unsigned long long>(span.program), span.queue,
                                     static_cast<unsigned long long>(span.lo), static_cast<unsigned long long>(span.hi),
                                     static_cast<double>(std::min(o.end, span.end) - std::max(o.begin, span.begin)) *
                                         p.period_ns / 1000.0,
                                     static_cast<unsigned long long>(o.program), o.queue,
                                     static_cast<unsigned long long>(o.lo), static_cast<unsigned long long>(o.hi));
                    }
                    break;
                }
                if (p.bvh_spans.empty())
                {
                    AME_LOG_INFO("gpu_profile", "BVH race check: first builder dispatch timed (%016llx, [0x%llX, 0x%llX])",
                                 static_cast<unsigned long long>(span.program), static_cast<unsigned long long>(span.lo),
                                 static_cast<unsigned long long>(span.hi));
                }
                p.bvh_spans.push_back(span);
                if (p.bvh_spans.size() > kBvhSpans)
                {
                    p.bvh_spans.pop_front();
                }
            }
            for (size_t i = 0; i < s->work.size(); ++i)
            {
                const GpuProfileWork& w = s->work[i];
                const double ns = ts[i + 1] > ts[i] ? static_cast<double>(ts[i + 1] - ts[i]) * p.period_ns : 0.0;
                const bool program = w.programs[0] != 0 || w.programs[1] != 0;
                Row& r = p.rows[{program ? uint8_t{w.compute} : w.op, w.programs[0], w.programs[1]}];
                ++r.count;
                r.total_ns += ns;
                r.max_ns = std::max(r.max_ns, ns);
                const uint64_t n = items(w);
                r.items += n;
                r.queues |= 1u << (s->queue & 31u);
                r.last = w;
                if (n >= r.largest_items)
                {
                    r.largest_items = n;
                    r.largest = w;
                }
            }
        };
    }

    void gpuProfileAddCpu(GpuProfileCpu part, std::chrono::nanoseconds cpu)
    {
        auto& p = profiler();
        const auto i = static_cast<size_t>(part);
        p.cpu_parts[i].fetch_add(cpu.count(), std::memory_order_relaxed);
        p.cpu_part_calls[i].fetch_add(1, std::memory_order_relaxed);
        int64_t longest = p.cpu_part_max[i].load(std::memory_order_relaxed);
        while (cpu.count() > longest &&
               !p.cpu_part_max[i].compare_exchange_weak(longest, cpu.count(), std::memory_order_relaxed))
        {
        }
    }

    void gpuProfileCount(GpuProfileCount what, uint64_t n) noexcept
    {
        profiler().counts[static_cast<size_t>(what)].fetch_add(n, std::memory_order_relaxed);
    }

    namespace
    {
        thread_local bool t_image_lock_held = false;
    }

    void gpuProfileImageLockHeld(bool held) noexcept
    {
        t_image_lock_held = held;
    }

    void gpuProfileAddHarvestScan(const GpuProfileHarvestScan& scan)
    {
        auto& hs = profiler().harvest_scans;
        hs.bytes.fetch_add(scan.bytes, std::memory_order_relaxed);
        hs.dirty_bytes.fetch_add(scan.dirty_bytes, std::memory_order_relaxed);
        hs.spans.fetch_add(scan.spans, std::memory_order_relaxed);
        hs.pieces.fetch_add(scan.pieces, std::memory_order_relaxed);
        hs.dirty_runs.fetch_add(scan.dirty_runs, std::memory_order_relaxed);
        hs.fallbacks.fetch_add(scan.fallbacks, std::memory_order_relaxed);
        hs.pending.fetch_add(scan.pending, std::memory_order_relaxed);
        uint64_t largest = hs.largest_span.load(std::memory_order_relaxed);
        while (largest < scan.largest_span &&
               !hs.largest_span.compare_exchange_weak(largest, scan.largest_span, std::memory_order_relaxed))
        {
        }
    }

    void gpuProfileWsiCall(bool begin) noexcept
    {
        auto& p = profiler();
        (begin ? p.wsi_begun : p.wsi_ended).fetch_add(1, std::memory_order_acq_rel);
    }

    void gpuProfileSubmitBegin(GpuProfileSubmit& s) noexcept
    {
        auto& p = profiler();
        // Ended first: a call that ends between the two reads still counts as running.
        s.wsi_ended = p.wsi_ended.load(std::memory_order_acquire);
        s.wsi_begun = p.wsi_begun.load(std::memory_order_acquire);
    }

    void gpuProfileAddSubmit(std::chrono::nanoseconds cpu, const GpuProfileSubmit& s)
    {
        auto& p = profiler();
        // Running when the submit began, or begun before it returned.
        const bool wsi = s.wsi_begun != s.wsi_ended || p.wsi_begun.load(std::memory_order_acquire) != s.wsi_begun;
        std::lock_guard lock(p.mutex);
        p.submit += cpu;
        ++p.submits;
        if (t_image_lock_held)
        {
            p.submit_image_locked.add(cpu);
        }
        p.submit_queues[s.queue].add(cpu);
        if (wsi)
        {
            p.submit_wsi.add(cpu);
        }
        if (s.unreached_waits != 0)
        {
            p.submit_unreached.add(cpu);
        }
        if (s.binary_waits != 0)
        {
            p.submit_binary.add(cpu);
        }
        p.submit_depth[s.in_flight < 2 ? 0 : s.in_flight < 4 ? 1 : s.in_flight < 8 ? 2 : 3].add(cpu);
    }

    void gpuProfileAddFrameWait(std::chrono::nanoseconds cpu)
    {
        auto& p = profiler();
        std::lock_guard lock(p.mutex);
        p.frame_wait += cpu;
    }

    void gpuProfilePresent(std::chrono::nanoseconds cpu)
    {
        auto& p = profiler();
        std::lock_guard lock(p.mutex);
        p.present += cpu;
        if (++p.frames >= reportFrames())
        {
            p.report();
        }
    }
} // namespace ame::xbox::d3d12
