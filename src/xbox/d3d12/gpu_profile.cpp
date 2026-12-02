// AME_GPU_PROFILE: per-command GPU timestamps aggregated per program and queue (see gpu_profile.hpp).

#include "xbox/d3d12/gpu_profile.hpp"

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
            static const uint32_t frames = [] {
                const char* v = std::getenv("AME_GPU_PROFILE");
                const unsigned long n = v ? std::strtoul(v, nullptr, 10) : 0;
                return n == 0 ? 0u : n == 1 ? 600u : static_cast<uint32_t>(n);
            }();
            return frames;
        }

        const char* opName(uint8_t op)
        {
            if (op == kGpuProfileUpload)
            {
                return "upload";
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
            uint64_t segments{0};
            uint64_t dropped_marks{0};
            Clock::duration translate{};
            // Taken without the mutex: the image lock wait is added on every contended lock.
            std::array<std::atomic<int64_t>, static_cast<size_t>(GpuProfileCpu::count)> cpu_parts{};
            std::array<std::atomic<int64_t>, static_cast<size_t>(GpuProfileCpu::count)> cpu_part_calls{};
            Clock::duration submit{};
            uint64_t submits{0};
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
            const double uploads = part(GpuProfileCpu::image_upload);
            const double batches = calls(GpuProfileCpu::image_upload);
            AME_LOG_INFO("gpu_profile",
                         "  CPU translate parts: image cache lock wait %.2f ms/frame (%.0f contended locks/frame), "
                         "bindless heap sync %.2f ms/frame (%.0f calls/frame), image uploads %.2f ms/frame (%.0f "
                         "batches/frame)",
                         lock_wait, lock_waits, bindless, syncs, uploads, batches);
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
        p.cpu_parts[static_cast<size_t>(part)].fetch_add(cpu.count(), std::memory_order_relaxed);
        p.cpu_part_calls[static_cast<size_t>(part)].fetch_add(1, std::memory_order_relaxed);
    }

    void gpuProfileAddSubmit(std::chrono::nanoseconds cpu)
    {
        auto& p = profiler();
        std::lock_guard lock(p.mutex);
        p.submit += cpu;
        ++p.submits;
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
