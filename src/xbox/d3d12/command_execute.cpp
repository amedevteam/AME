// Command stream translation: compute dispatch, copies, queries, memory waits, piece splitting, and dispatch loop.

#include "xbox/d3d12/command_execute_internal.hpp"
#include "platform/host_vm.hpp"
#include "xbox/d3d12/bvh_check.hpp"
#include "xbox/d3d12/texture_layout.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ame::xbox::d3d12
{
    namespace
    {
        std::unordered_set<uint64_t> programList(const char* env_name)
        {
            std::unordered_set<uint64_t> out;
            const char* env = std::getenv(env_name);
            for (const char* p = env; p && *p;)
            {
                char* end = nullptr;
                const uint64_t h = std::strtoull(p, &end, 16);
                if (end == p || (*end != ',' && *end != '\0'))
                {
                    // Not a hash (a keyword such as "refused"): skip the token.
                    const char* comma = std::strchr(p, ',');
                    if (!comma)
                    {
                        break;
                    }
                    p = comma + 1;
                    continue;
                }
                out.insert(h);
                p = *end == ',' ? end + 1 : end;
            }
            return out;
        }

        // AME_SKIP_PROGRAMS=<code hash>[,...]: dispatches of these programs are dropped, to see past a kernel that
        // hangs the GPU. Whatever they would have written stays as it was. AME_TRACE_PROGRAMS=<code hash>[,...]:
        // the first dispatch of each is logged.
        bool skipProgram(const shader::NativeProgram& program)
        {
            static const std::unordered_set<uint64_t> skipped = programList("AME_SKIP_PROGRAMS");
            static const std::unordered_set<uint64_t> traced = programList("AME_TRACE_PROGRAMS");
            if (skipped.empty() && traced.empty())
            {
                return false;
            }
            static std::mutex mutex;
            static std::unordered_map<const uint32_t*, bool> by_code;
            std::lock_guard lock(mutex);
            auto [it, inserted] = by_code.try_emplace(program.code.data(), false);
            if (inserted)
            {
                const uint64_t h = shader::programCodeHash(program.code);
                it->second = skipped.contains(h);
                if (it->second || traced.contains(h))
                {
                    AME_LOG_WARN("d3d12_xs", "program %016llx: first dispatch%s", static_cast<unsigned long long>(h),
                                 it->second ? " (skipped, AME_SKIP_PROGRAMS)" : "");
                }
            }
            return it->second;
        }

        // AME_TRACE_PROGRAMS=<code hash>[,...]|all: every dispatch of a traced program also logs its queue, size,
        // whether a barrier came before it and the images it samples and writes.
        // AME_TRACE_DUMP=<dir>,<first>,<last>[,<clock hash>]: dispatches first..last of each traced program (counted
        // from 0) also dump those images and their buffers once their submission has completed (nothing waits for
        // it, so the frame keeps its timing). With a clock program, the window is instead every traced dispatch
        // translated after the clock program's first-th dispatch and up to its (last+1)-th, i.e. about one frame
        // per step when the clock runs once a frame; "all" then logs and dumps (written images only) just there.
        struct TraceDump
        {
            std::filesystem::path dir{};
            uint32_t first{1};
            uint32_t last{0};
            uint64_t clock{0};
        };
        const TraceDump& traceDump()
        {
            static const TraceDump d = [] {
                TraceDump out;
                if (const char* env = std::getenv("AME_TRACE_DUMP"); env && *env)
                {
                    const std::string spec(env);
                    const size_t c1 = spec.find(',');
                    const size_t c2 = c1 == std::string::npos ? c1 : spec.find(',', c1 + 1);
                    if (c2 != std::string::npos)
                    {
                        out.dir = spec.substr(0, c1);
                        out.first = static_cast<uint32_t>(std::strtoul(spec.c_str() + c1 + 1, nullptr, 10));
                        out.last = static_cast<uint32_t>(std::strtoul(spec.c_str() + c2 + 1, nullptr, 10));
                        if (const size_t c3 = spec.find(',', c2 + 1); c3 != std::string::npos)
                        {
                            out.clock = std::strtoull(spec.c_str() + c3 + 1, nullptr, 16);
                        }
                    }
                }
                return out;
            }();
            return d;
        }

        std::atomic<bool> trace_window_open{false};

        struct TraceDecision
        {
            uint32_t ordinal{0};
            bool dump{false};
            bool all{false}; // traced through "all": dump written images only
        };

        std::optional<TraceDecision> traceDispatch(const shader::NativeProgram& program, uint64_t& hash)
        {
            static const char* env = std::getenv("AME_TRACE_PROGRAMS");
            static const bool all = env && std::strstr(env, "all") != nullptr;
            static const std::unordered_set<uint64_t> traced = programList("AME_TRACE_PROGRAMS");
            if (traced.empty() && !all)
            {
                return std::nullopt;
            }
            struct Entry
            {
                uint64_t hash;
                bool traced;
                uint32_t next;
            };
            static std::mutex mutex;
            static std::unordered_map<const uint32_t*, Entry> by_code;
            static uint32_t clock_ticks = 0;
            const TraceDump& td = traceDump();
            std::lock_guard lock(mutex);
            auto [it, inserted] = by_code.try_emplace(program.code.data(), Entry{0, false, 0});
            if (inserted)
            {
                const uint64_t h = shader::programCodeHash(program.code);
                it->second = {h, traced.contains(h), 0};
            }
            hash = it->second.hash;
            const bool listed = it->second.traced;
            if (td.clock != 0 && hash == td.clock)
            {
                ++clock_ticks;
            }
            const bool in_clock_window = td.clock != 0 && clock_ticks > td.first && clock_ticks <= td.last + 1u;
            trace_window_open.store(in_clock_window, std::memory_order_relaxed);
            if (!listed && !(all && in_clock_window))
            {
                return std::nullopt;
            }
            TraceDecision d{};
            d.ordinal = it->second.next++;
            d.all = !listed;
            d.dump = !td.dir.empty() &&
                     (td.clock != 0 ? in_clock_window : (d.ordinal >= td.first && d.ordinal <= td.last));
            return d;
        }

        // AME_WHITE_PROGRAMS=refused|<code hash>[,...]: instead of running, the dispatch clears the storage images
        // it would write to AME_WHITE_VALUE (default 1.0), e.g. a fully lit shadow mask for ray-traced shadow
        // kernels the driver cannot compile. "refused" covers every compute program without a translated shader.
        struct WhitePrograms
        {
            bool refused{false};
            std::unordered_set<uint64_t> hashes{};
            float value{1.0f};
        };
        const WhitePrograms& whitePrograms()
        {
            static const WhitePrograms w = [] {
                WhitePrograms out;
                if (const char* env = std::getenv("AME_WHITE_PROGRAMS"))
                {
                    out.refused = std::strstr(env, "refused") != nullptr;
                    out.hashes = programList(env);
                }
                if (const char* v = std::getenv("AME_WHITE_VALUE"))
                {
                    out.value = std::strtof(v, nullptr);
                }
                return out;
            }();
            return w;
        }

        bool whitenProgram(const shader::NativeProgram& program, bool refused)
        {
            const WhitePrograms& w = whitePrograms();
            if (refused)
            {
                return w.refused;
            }
            if (w.hashes.empty())
            {
                return false;
            }
            static std::mutex mutex;
            static std::unordered_map<const uint32_t*, bool> by_code;
            std::lock_guard lock(mutex);
            auto [it, inserted] = by_code.try_emplace(program.code.data(), false);
            if (inserted)
            {
                it->second = w.hashes.contains(shader::programCodeHash(program.code));
            }
            return it->second;
        }
    } // namespace

    namespace
    {
        // AME_BVH_CHECK=1: XboxBvhBuilder.dll's build chain (leaf prep, Karras build, counter fill, treelet
        // restructure, fill, refit; roles from the kernels' DXIL). Every dispatch of these programs is logged with
        // its roots, constants, bound root ranges and whether a title barrier came before it; before each
        // restructure and refit the work recorded so far is submitted and waited for, and the counters and the
        // tree they climb are checked on the CPU (bvh_check.hpp). Waiting serializes the queue, which may itself
        // hide an ordering bug: a hang that goes away with the check is evidence of one.
        enum BvhRole : int
        {
            bvh_leaves = 0,
            bvh_build,
            bvh_fill,
            bvh_restructure,
            bvh_refit,
        };
        struct BvhKernel
        {
            uint64_t hash;
            const char* name;
        };
        constexpr std::array<BvhKernel, 5> kBvhKernels{{
            {0xd8792f38aaef7c46ull, "leaves@0xA3B80"},
            {0x18942cbd3b151ba6ull, "build@0x5D1D0"},
            {0x9c2d654fed8c2ebfull, "fill@0xB76E0"},
            {0xc2e2ab4c037cd6faull, "restructure@0xAE100"},
            {0xe71051496ceed11aull, "refit@0x53FD0"},
        }};
        constexpr uint32_t kBvhTracedDispatches = 600;
        constexpr uint32_t kBvhReportedChecks = 64;
        constexpr uint32_t kBvhMaxLeaves = 1u << 24;

        bool bvhCheckEnabled()
        {
            static const bool on = [] {
                const char* env = std::getenv("AME_BVH_CHECK");
                return env && *env && std::strcmp(env, "0") != 0;
            }();
            return on;
        }

        int bvhRole(const shader::NativeProgram& program)
        {
            static std::mutex mutex;
            static std::unordered_map<const uint32_t*, int> by_code;
            std::lock_guard lock(mutex);
            auto [it, inserted] = by_code.try_emplace(program.code.data(), -1);
            if (inserted)
            {
                const uint64_t h = shader::programCodeHash(program.code);
                for (size_t i = 0; i < kBvhKernels.size(); ++i)
                {
                    if (kBvhKernels[i].hash == h)
                    {
                        it->second = static_cast<int>(i);
                    }
                }
            }
            return it->second;
        }

        struct BvhFill
        {
            uint64_t va{0};
            uint64_t bytes{0};
            uint32_t value{0};
            uint64_t seq{0};
        };
        struct BvhState
        {
            std::mutex mutex;
            std::deque<BvhFill> fills;
            uint64_t seq{0};
            uint32_t traced{0};
            uint32_t checks_reported{0};
        };
        BvhState& bvhState()
        {
            static BvhState s;
            return s;
        }

        uint64_t bvhRootVa(const ExecState& st, uint32_t slot)
        {
            return slot < st.compute.params.size() ? st.compute.params[slot].va : 0u;
        }

        // The program's root constants (its one constants entry in the root layout).
        std::vector<uint32_t> bvhConstants(const ExecState& st, const shader::NativeProgram& program)
        {
            for (const auto& rl : program.root_layout)
            {
                if (rl.root_type == shader::root_entry::constants && rl.root_slot < st.compute.params.size())
                {
                    const auto& c = st.compute.params[rl.root_slot].constants;
                    return {c.begin(), c.begin() + std::min<size_t>(rl.user_sgprs, c.size())};
                }
            }
            return {};
        }

        std::vector<uint32_t> bvhRead(uint64_t va, uint64_t dwords)
        {
            std::vector<uint32_t> out(dwords);
            if (va == 0 || !platform::vmRead(va, out.data(), dwords * 4u))
            {
                out.clear();
            }
            return out;
        }

        uint32_t bvhRead32(uint64_t va)
        {
            const auto v = bvhRead(va, 1);
            return v.empty() ? 0u : v[0];
        }

        // Leaf count as the kernel computes it (0 = unknown).
        uint32_t bvhLeafCount(int role, const ExecState& st, const shader::NativeProgram& program)
        {
            if (role == bvh_refit)
            {
                return bvhRead32(bvhRootVa(st, 0) + 12u); // u0 header dword 3
            }
            const auto c = bvhConstants(st, program);
            if (c.size() < 5)
            {
                return 0;
            }
            // cb0 qword 0: header VA; cb0[1].x: -1 = count in the header, -2 = per-instance table (not decoded),
            // else an index into the 28-byte records at header + 80.
            const uint64_t header = (uint64_t{c[0]} | uint64_t{c[1]} << 32) & ((uint64_t{1} << 48) - 1u);
            if (c[4] == 0xFFFFFFFFu)
            {
                return bvhRead32(header + 12u);
            }
            if (c[4] == 0xFFFFFFFEu)
            {
                return 0;
            }
            return bvhRead32(header + 80u + uint64_t{c[4]} * 28u);
        }
    } // namespace

    int Translation::bvhBefore(const ExecState& st, const Cmd& c, const shader::NativeProgram& program)
    {
        bvh_leaves = 0;
        // A compute-to-compute barrier before every BVH builder kernel (AME_BVH_SERIALIZE=0 turns it off). The
        // title records the build stages back to back with no barrier between them (AME_BVH_CHECK shows
        // "barrier-before NO"), so without one the Karras build races the fill that initializes its children
        // and the refit climbs a corrupt tree forever. Where the console gets this ordering from is open.
        static const bool serialize = [] {
            const char* env = std::getenv("AME_BVH_SERIALIZE");
            return !(env && std::strcmp(env, "0") == 0);
        }();
        // AME_SERIALIZE_DISPATCHES=1: the same barrier before every dispatch, to tell missing ordering between
        // dispatches the title records without barriers from bad data.
        static const bool serialize_all = [] {
            const char* env = std::getenv("AME_SERIALIZE_DISPATCHES");
            return env && *env && std::strcmp(env, "0") != 0;
        }();
        if (!barrier_since_dispatch && (serialize_all || (serialize && bvhRole(program) >= 0)))
        {
            endRendering();
            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
        }
        if (!bvhCheckEnabled())
        {
            return -1;
        }
        const int role = bvhRole(program);
        if (role != bvh_restructure && role != bvh_refit)
        {
            return role;
        }
        if (!split_queue || open_queries != 0 || !cut())
        {
            AME_LOG_WARN("d3d12_xs", "AME_BVH_CHECK: %s: cannot submit the work before it, not checked",
                         kBvhKernels[role].name);
            return role;
        }
        if (!vk.waitSubmitted(*split_queue, 10'000'000'000ull))
        {
            AME_LOG_WARN("d3d12_xs", "AME_BVH_CHECK: %s: the work before it did not complete in 10 s",
                         kBvhKernels[role].name);
            return role;
        }
        const uint32_t leaves = bvhLeafCount(role, st, program);
        bvh_leaves = leaves;
        if (leaves == 0 || leaves > kBvhMaxLeaves)
        {
            AME_LOG_WARN("d3d12_xs", "AME_BVH_CHECK: %s: leaf count %u not checked", kBvhKernels[role].name, leaves);
            return role;
        }
        // Refit: u1 counters, u2 parent, u3 children. Restructure: u0 parent, u1 children, u2 counters.
        const bool refit = role == bvh_refit;
        const uint64_t counters_va = bvhRootVa(st, refit ? 1u : 2u);
        const uint64_t parent_va = bvhRootVa(st, refit ? 2u : 0u);
        const uint64_t children_va = bvhRootVa(st, refit ? 3u : 1u);
        const uint32_t internal = bvh_check::internalCount(leaves);
        const uint32_t nodes = bvh_check::nodeCount(leaves);
        const auto counters = bvhRead(counters_va, internal);
        const auto parent = bvhRead(parent_va, nodes);
        const auto children = bvhRead(children_va, uint64_t{internal} * 2u);
        BvhState& s = bvhState();
        std::lock_guard lock(s.mutex);
        if (counters.empty() || parent.empty() || children.empty())
        {
            AME_LOG_WARN("d3d12_xs",
                         "AME_BVH_CHECK: %s: unreadable buffers (counters 0x%llX %s, parent 0x%llX %s, children "
                         "0x%llX %s)",
                         kBvhKernels[role].name, static_cast<unsigned long long>(counters_va),
                         counters.empty() ? "no" : "ok", static_cast<unsigned long long>(parent_va),
                         parent.empty() ? "no" : "ok", static_cast<unsigned long long>(children_va),
                         children.empty() ? "no" : "ok");
            return role;
        }
        const bvh_check::Report r = bvh_check::check(leaves, counters, parent, children);
        // The newest fill covering the counters, if any.
        const BvhFill* cover = nullptr;
        for (auto it = s.fills.rbegin(); it != s.fills.rend() && !cover; ++it)
        {
            if (it->va <= counters_va && counters_va + uint64_t{internal} * 4u <= it->va + it->bytes)
            {
                cover = &*it;
            }
        }
        if (!r.ok() || s.checks_reported < kBvhReportedChecks)
        {
            ++s.checks_reported;
            char fill[128];
            if (cover)
            {
                std::snprintf(fill, sizeof(fill), "fill 0x%llX+0x%llX value %u, %llu BVH dispatches ago",
                              static_cast<unsigned long long>(cover->va), static_cast<unsigned long long>(cover->bytes),
                              cover->value, static_cast<unsigned long long>(s.seq - cover->seq));
            }
            else
            {
                std::snprintf(fill, sizeof(fill), "no recent fill covers them");
            }
            const std::string text = bvh_check::describe(r);
            if (r.ok())
            {
                AME_LOG_INFO("d3d12_xs", "AME_BVH_CHECK: %s (vq %llu) ok: %s; counters 0x%llX: %s",
                             kBvhKernels[role].name, static_cast<unsigned long long>(vq_id), text.c_str(),
                             static_cast<unsigned long long>(counters_va), fill);
            }
            else
            {
                AME_LOG_WARN("d3d12_xs", "AME_BVH_CHECK: %s (vq %llu) BAD: %s; counters 0x%llX: %s; parent 0x%llX "
                             "children 0x%llX",
                             kBvhKernels[role].name, static_cast<unsigned long long>(vq_id), text.c_str(),
                             static_cast<unsigned long long>(counters_va), fill,
                             static_cast<unsigned long long>(parent_va), static_cast<unsigned long long>(children_va));
            }
        }
        return role;
    }

    void Translation::bvhAfter(int role, const ExecState& st, const Cmd& c, const shader::NativeProgram& program,
                               const std::vector<RootRange>& ranges)
    {
        const auto consts = bvhConstants(st, program);
        const bool thread_dims = c.op == Cmd::Kind::dispatch && (c.index & kDispatchFlagUseThreadDimensions) != 0u;
        BvhState& s = bvhState();
        std::lock_guard lock(s.mutex);
        const uint64_t seq = ++s.seq;
        if (role == bvh_fill && consts.size() >= 3)
        {
            const uint64_t threads = thread_dims ? c.xyz[0] : uint64_t{c.xyz[0]} * 32u;
            const uint64_t elements = std::min<uint64_t>(consts[1], threads);
            s.fills.push_back({bvhRootVa(st, 1), elements * 16u, consts[2], seq});
            if (s.fills.size() > 32)
            {
                s.fills.pop_front();
            }
        }
        if (s.traced >= kBvhTracedDispatches)
        {
            return;
        }
        ++s.traced;
        std::string roots;
        char buf[160];
        for (const auto& rl : program.root_layout)
        {
            if (rl.root_type != shader::root_entry::descriptor)
            {
                continue;
            }
            uint64_t range = UINT64_MAX;
            for (const auto& rr : ranges)
            {
                if (rr.user_data_dword == rl.first_user_data_dword)
                {
                    range = std::min(range, rr.range);
                }
            }
            if (range == UINT64_MAX)
            {
                std::snprintf(buf, sizeof(buf), " p%u=0x%llX", rl.root_slot,
                              static_cast<unsigned long long>(bvhRootVa(st, rl.root_slot)));
            }
            else
            {
                std::snprintf(buf, sizeof(buf), " p%u=0x%llX[0x%llX]", rl.root_slot,
                              static_cast<unsigned long long>(bvhRootVa(st, rl.root_slot)),
                              static_cast<unsigned long long>(range));
            }
            roots += buf;
        }
        std::string cs;
        for (const uint32_t v : consts)
        {
            std::snprintf(buf, sizeof(buf), " %X", v);
            cs += buf;
        }
        AME_LOG_INFO("d3d12_xs",
                     "AME_BVH_CHECK: #%llu %s vq %llu piece %u %s %u,%u,%u%s barrier-before %s leaves %u roots%s "
                     "consts%s ops-before [%s]",
                     static_cast<unsigned long long>(seq), kBvhKernels[role].name,
                     static_cast<unsigned long long>(vq_id), piece_index,
                     c.op == Cmd::Kind::execute_indirect ? "indirect" : "groups", c.xyz[0], c.xyz[1], c.xyz[2],
                     thread_dims ? " (threads)" : "", barrier_before_dispatch ? "yes" : "NO", bvh_leaves, roots.c_str(),
                     cs.c_str(), ops_before_dispatch.c_str());
    }

    void Translation::mark(const Cmd& c)
    {
        if (!mark_queue || marks.size() >= 0xFFFF)
        {
            return;
        }
        GpuMark m{c.op, static_cast<uint32_t>(programs.size()), std::exchange(mark_args, {})};
        m.piece_index = piece_index;
        m.open_queries = open_queries;
        if (c.op == Cmd::Kind::execute_indirect)
        {
            m.indirect_args = c.b;
            m.indirect_count = c.size;
            m.indirect_stride = reinterpret_cast<const CommandSignatureObj*>(c.a)->byte_stride;
            m.args = {c.count, 0, 0};
            m.indirect_snapshot = std::exchange(mark_snapshot, 0u);
        }
        marks.push_back(m);
        vk.writeMarker(cb, *mark_queue, (mark_tag << 16) | static_cast<uint32_t>(marks.size()));
    }

    void Translation::profileMark(const Cmd& c, const ExecState& st)
    {
        GpuProfileWork w{.op = static_cast<uint8_t>(c.op)};
        bool draw = c.op == Cmd::Kind::draw || c.op == Cmd::Kind::draw_indexed || c.op == Cmd::Kind::dispatch_mesh;
        w.compute = c.op == Cmd::Kind::dispatch;
        if (c.op == Cmd::Kind::execute_indirect)
        {
            const auto* sig = reinterpret_cast<const CommandSignatureObj*>(c.a);
            const uint32_t type = sig->arguments.empty() ? 0u : sig->arguments[0].type;
            w.compute = type == kIndirectArgumentDispatch || type == kIndirectArgumentXboxDispatchX ||
                        type == kIndirectArgumentXboxDispatchSingle;
            draw = !w.compute;
            w.indirect_args = c.b;
            w.indirect_count = c.count;
        }
        else if (w.compute || draw)
        {
            w.dims = mark_args;
        }
        if (w.compute && st.pso)
        {
            w.programs[0] = st.pso->code_hash;
        }
        else if (draw && st.gfx_pso && st.gfx_pso->graphics && !st.gfx_pso->graphics->shaders.empty())
        {
            const auto& shaders = st.gfx_pso->graphics->shaders;
            w.programs[0] = shaders.front() ? shaders.front()->code_hash : 0;
            if (shaders.size() > 1 && shaders.back() && shaders.back()->stage == VK_SHADER_STAGE_FRAGMENT_BIT)
            {
                w.programs[1] = shaders.back()->code_hash;
            }
        }
        gpuProfileMark(*profile, cb, w);
    }

    void Translation::maybeSplit()
    {
        if (!split_queue || split_draws == 0)
        {
            return;
        }
        if (++draws_since_split < split_draws)
        {
            return;
        }
        if (open_queries != 0)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "command list splitting deferred while %u query/queries are open", open_queries);
            return;
        }
        cut();
    }

    uint64_t Translation::submitPiece(VkQueueState& q)
    {
        // Make GPU writes visible to CPU reads of the guest pages once the fence/progress value is reached.
        fullBarrier(VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT);
        if (auto read_back = gpuProfileFinish(std::move(profile), cb))
        {
            completions.push_back(std::move(read_back));
        }
        vkEndCommandBuffer(cb);
        const VkCommandBuffer piece = cb;
        cb = VK_NULL_HANDLE;
        VkBackend& backend = vk;
        auto piece_arenas = std::exchange(arenas, {});
        arena = nullptr;
        data_arena = nullptr;
        bound_res_pool = 0;
        bound_smp_pool = 0;
        auto piece_completions = std::exchange(completions, {});
        auto piece_spills =
            std::make_shared<std::vector<std::unique_ptr<Device::SpillChunk>>>(std::exchange(spill_chunks, {}));
        auto piece_writes = std::exchange(segment_writes, {});
        auto keep = batch_keepalive;
        Device* dev_ptr = &dev;
        const uint64_t vq_pt = vq_submitted ? (vq_submitted->fetch_add(1, std::memory_order_relaxed) + 1) : 0;
        const std::pair<VkSemaphore, uint64_t> sig{vq_timeline, vq_pt};
        const std::span<const std::pair<VkSemaphore, uint64_t>> sigs =
            vq_timeline != VK_NULL_HANDLE ? std::span(&sig, 1)
                                          : std::span<const std::pair<VkSemaphore, uint64_t>>{};
        const uint64_t value =
            backend.submit(q, std::span(&piece, 1), waits, sigs,
                           [&backend, &q, piece, piece_arenas = std::move(piece_arenas), piece_spills, dev_ptr,
                            keep = std::move(keep)] {
                               backend.freeCommands(q, piece);
                               for (auto* a : piece_arenas)
                               {
                                   backend.releaseArena(a);
                               }
                               if (!piece_spills->empty())
                               {
                                   dev_ptr->releaseSpillChunks(std::move(*piece_spills));
                               }
                           });
        waits.clear();
        publishCrumb(q, mark_tag, value, programs, published_programs, marks, published_marks, !published);
        published = true;
        published_programs = programs.size();
        published_marks = marks.size();
        if (!piece_completions.empty())
        {
            enqueueCompletions(backend, q, value, std::move(piece_completions));
        }
        if (!piece_writes.empty() && vq_timeline != VK_NULL_HANDLE)
        {
            promoteWritesToSubmitted(backend, piece_writes, vq_timeline, vq_pt);
        }
        return value;
    }

    bool Translation::cut()
    {
        VkCommandBuffer next = vk.beginCommands(*split_queue);
        if (next == VK_NULL_HANDLE)
        {
            return false;
        }
        draws_since_split = 0;
        piece_work = 0;
        ++piece_index;
        submitPiece(*split_queue);
        // submit() subtracted only `piece` from recording, so `next` stayed counted throughout.
        cb = next;
        profile = gpuProfileBegin(vk, cb, split_queue->index);
        // As at the start of a list: the work after a memory wait reads what other queues wrote.
        recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        return true;
    }

    // Wait32/64BitValueX: evaluate guard rules 1-5 (pass, chain onto a known producer VQ's timeline semaphore,
    // or pause translation and park only this D3D12 VQ on its executor thread).
    void Translation::waitValue(const Cmd& c)
    {
        if (open_queries != 0)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "memory wait on 0x%llX inside a query ignored", static_cast<unsigned long long>(c.a));
            return;
        }
        const MemoryWait w{.va = c.a, .bytes = c.count, .func = c.index, .reference = c.b, .mask = c.size};
        const WaitResolution res = resolveMemoryWait(vk, vq_id, *split_queue, w);
        if (res.action == WaitResolution::Action::pass)
        {
            fullBarrier();
            return;
        }
        if (res.action == WaitResolution::Action::gpu_wait)
        {
            if (res.wait_semaphore == vq_timeline || res.wait_semaphore == split_queue->progress)
            {
                fullBarrier();
                return;
            }
            if (piece_work != 0 && !cut())
            {
                return;
            }
            waits.emplace_back(res.wait_semaphore, res.wait_value);
            return;
        }
        paused_wait = std::pair<MemoryWait, uint64_t>{w, res.own_entry_id};
    }

    std::optional<std::filesystem::path> traceWindowDir()
    {
        if (!trace_window_open.load(std::memory_order_relaxed))
        {
            return std::nullopt;
        }
        return traceDump().dir;
    }

    void Translation::noteRootCmd(const char* what, const Cmd& c)
    {
        static const bool enabled = [] {
            const char* v = std::getenv("AME_TRACE_ROOT_TABLES");
            return v && v[0] == '1';
        }();
        if (!enabled)
        {
            return;
        }
        char line[160];
        std::snprintf(line, sizeof(line), "%s %s idx %u a %llx b %llx count %u", c.graphics ? "gfx" : "cs", what,
                      c.index, static_cast<unsigned long long>(c.a), static_cast<unsigned long long>(c.b), c.count);
        recent_root_cmds.emplace_back(line);
        if (recent_root_cmds.size() > 24)
        {
            recent_root_cmds.pop_front();
        }
    }

    void Translation::fullBarrier(VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
    {
        endRendering();
        recordMemoryBarrier(cb, dst_stage, dst_access);
        attachments_written = false;
        copies_written = false;
    }

    void Translation::orderCopies()
    {
        if (std::exchange(copies_written, true))
        {
            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                                VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        }
    }

    // Highest FSSM user-data dword index referenced by a compute program's root layout. Dwords >= 16 live in
    // a GPU spill table passed in s[0:1] (xgs12_pc_xs.dll CComputeCommandList::CommitParameterSpill).
    uint32_t Translation::maxUserDataDword(const shader::NativeProgram& program) noexcept
    {
        uint32_t max_dw = 0;
        for (const auto& rl : program.root_layout)
        {
            if (rl.user_sgprs != 0)
            {
                max_dw = std::max(max_dw, rl.first_user_data_dword + rl.user_sgprs);
            }
        }
        return max_dw;
    }

    void Translation::dispatch(const ExecState& st, const Cmd& c)
    {
        PipelineStateObj* pso = st.pso;
        const VkShaderEXT shader = (pso && pso->compute_shader) ? pso->compute_shader->handle() : VK_NULL_HANDLE;
        const bool whiten = pso && pso->pipeline_layout != VK_NULL_HANDLE &&
                            whitenProgram(pso->program, shader == VK_NULL_HANDLE);
        if (shader == VK_NULL_HANDLE && !whiten)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "Dispatch skipped: pipeline %p has no translated shader", static_cast<void*>(pso));
            return;
        }
        if (c.op == Cmd::Kind::dispatch && (c.xyz[0] == 0u || c.xyz[1] == 0u || c.xyz[2] == 0u))
        {
            return;
        }
        if (!whiten && skipProgram(pso->program))
        {
            return;
        }
        const int bvh_role = whiten ? -1 : bvhBefore(st, c, pso->program);
        barrier_before_dispatch = barrier_since_dispatch;
        barrier_since_dispatch = false;
        ops_before_dispatch = std::move(ops_since_dispatch);
        ops_since_dispatch.clear();
        endRendering();
        const uint32_t max_dword = maxUserDataDword(pso->program);
        const bool has_spill = max_dword > kUserDataDwords;
        std::vector<uint32_t> full_user(std::max(max_dword, kUserDataDwords), 0u);
        userData(st, st.compute, pso->program, full_user.data(), static_cast<uint32_t>(full_user.size()));
        std::lock_guard il(dev.images->mutex());
        const bool any_bindless = pso->has_bindless_resources || pso->has_bindless_samplers;
        if (any_bindless && !prepareBindless(st, pso->has_bindless_resources, pso->has_bindless_samplers,
                                             pso->has_bindless_storage_images))
        {
            return;
        }
        uint64_t spill_va = 0;
        uint32_t spill_bytes = 0;
        if (has_spill)
        {
            spill_bytes = static_cast<uint32_t>((max_dword - kUserDataDwords) * sizeof(uint32_t));
            // Allocate from this submission's exclusive spill chunks AFTER prepareBindless() (which may cut())
            // and BEFORE writeSet() so writeAddressTable() imports any new chunk; retired only once the GPU
            // completes this submission (P9).
            if (const auto [spill_ptr, va] = allocateSpill(spill_bytes); spill_ptr != nullptr)
            {
                spill_va = va;
                std::memcpy(spill_ptr, full_user.data() + kUserDataDwords, spill_bytes);
                full_user[0] = static_cast<uint32_t>(spill_va);
                full_user[1] = static_cast<uint32_t>(spill_va >> 32);
            }
        }
        uint64_t trace_hash = 0;
        const std::optional<TraceDecision> trace = traceDispatch(pso->program, trace_hash);
        const std::optional<uint32_t> trace_ordinal =
            trace ? std::optional<uint32_t>(trace->ordinal) : std::nullopt;
        trace_dispatch = trace_ordinal.has_value();
        traced_images.clear();
        traced_buffers.clear();
        VkDeviceSize offset = 0;
        std::vector<RootRange> bvh_ranges;
        root_ranges = bvh_role >= 0 ? &bvh_ranges : nullptr;
        const bool set_written = writeSet(st, st.compute, pso->program, pso->plan, pso->set_layout_size,
                                          pso->set_layout_size, pso->binding_offsets, pso->binding_counts, offset);
        root_ranges = nullptr;
        if (bvh_role >= 0)
        {
            bvhAfter(bvh_role, st, c, pso->program, bvh_ranges);
        }
        trace_dispatch = false;
        if (!set_written)
        {
            return;
        }
        std::vector<const VkGuestImage*> trace_images;
        if (trace_ordinal)
        {
            trace_images = std::exchange(traced_images, {});
        }
        if (trace_ordinal)
        {
            std::string desc;
            for (const VkGuestImage* img : trace_images)
            {
                const bool w = std::find(written.begin(), written.end(), img) != written.end();
                char part[64];
                std::snprintf(part, sizeof(part), " %s %011llx %ux%u f%d", w ? "uav" : "srv",
                              static_cast<unsigned long long>(img->desc.va), img->desc.width, img->desc.height,
                              img->desc.format);
                desc += part;
            }
            AME_LOG_INFO("d3d12_xs", "trace: program %016llx #%u vq %llu %s %ux%ux%u args %llx barrier-before %s:%s",
                         static_cast<unsigned long long>(trace_hash), *trace_ordinal,
                         static_cast<unsigned long long>(vq_id),
                         c.op == Cmd::Kind::execute_indirect ? "indirect" : "direct", c.xyz[0], c.xyz[1], c.xyz[2],
                         static_cast<unsigned long long>(c.op == Cmd::Kind::execute_indirect ? c.b : 0u),
                         barrier_before_dispatch ? "yes" : "no", desc.c_str());
            if (!trace->dump)
            {
                trace_images.clear();
            }
            else if (trace->all)
            {
                // Only screen-sized outputs: a frame has thousands of small ones.
                std::erase_if(trace_images, [&](const VkGuestImage* img) {
                    return img->desc.width < 1280u || img->desc.height < 720u ||
                           std::find(written.begin(), written.end(), img) == written.end();
                });
            }
        }
        if (whiten)
        {
            const std::vector<VkGuestImage*> targets = written;
            flushPending();
            const float v = whitePrograms().value;
            const VkClearColorValue color{{v, v, v, v}};
            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            for (VkGuestImage* img : targets)
            {
                if (img->aspects != VK_IMAGE_ASPECT_COLOR_BIT || img->desc.block_compressed)
                {
                    continue;
                }
                const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0,
                                                    VK_REMAINING_ARRAY_LAYERS};
                vkCmdClearColorImage(cb, img->image, VK_IMAGE_LAYOUT_GENERAL, &color, 1, &range);
            }
            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
            static std::atomic<bool> logged{false};
            logOnce(logged, "AME_WHITE_PROGRAMS: first dispatch cleared instead of run (%zu images)", targets.size());
            return;
        }
        flushPending();
        if (spill_va != 0)
        {
            if (auto r = vk.resolve(spill_va, spill_bytes))
            {
                vkCmdUpdateBuffer(cb, r->buffer, r->offset, spill_bytes, full_user.data() + kUserDataDwords);
                recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
            }
        }
        if (any_bindless)
        {
            const std::array<uint32_t, kComputeSets> buf_indices{
                0u, pso->has_bindless_resources ? res_pool_buf_index : 0u,
                pso->has_bindless_samplers ? smp_pool_buf_index : 0u};
            const std::array<VkDeviceSize, kComputeSets> buf_offsets{offset, 0u, 0u};
            vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pso->pipeline_layout, 0,
                                                  kComputeSets, buf_indices.data(), buf_offsets.data());
        }
        else
        {
            const uint32_t buffer_index = 0;
            vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pso->pipeline_layout, 0, 1,
                                                  &buffer_index, &offset);
        }

        std::array<uint32_t, kComputePushDwords> push_data{};
        std::copy_n(full_user.data(), kUserDataDwords, push_data.data());
        uint32_t gx = 0;
        uint32_t gy = 0;
        uint32_t gz = 0;
        if (c.op == Cmd::Kind::dispatch && (c.index & kDispatchFlagUseThreadDimensions) != 0u)
        {
            const uint32_t lx = std::max<uint32_t>(1u, pso->program.threadgroup_size[0]);
            const uint32_t ly = std::max<uint32_t>(1u, pso->program.threadgroup_size[1]);
            const uint32_t lz = std::max<uint32_t>(1u, pso->program.threadgroup_size[2]);
            gx = 1u + (c.xyz[0] - 1u) / lx;
            gy = 1u + (c.xyz[1] - 1u) / ly;
            gz = 1u + (c.xyz[2] - 1u) / lz;
            push_data[shader::kComputeDispatchLimitOffsetDwords + 0u] = c.xyz[0];
            push_data[shader::kComputeDispatchLimitOffsetDwords + 1u] = c.xyz[1];
            push_data[shader::kComputeDispatchLimitOffsetDwords + 2u] = c.xyz[2];
        }
        else
        {
            gx = c.xyz[0];
            gy = c.xyz[1];
            gz = c.xyz[2];
            push_data[shader::kComputeDispatchLimitOffsetDwords + 0u] = 0xFFFFFFFFu;
            push_data[shader::kComputeDispatchLimitOffsetDwords + 1u] = 0xFFFFFFFFu;
            push_data[shader::kComputeDispatchLimitOffsetDwords + 2u] = 0xFFFFFFFFu;
        }

        vkCmdPushConstants(cb, pso->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           kComputePushDwords * sizeof(uint32_t), push_data.data());
        const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
        vk.vkCmdBindShadersEXT(cb, 1, &stage, &shader);
        if (c.op == Cmd::Kind::execute_indirect)
        {
            if (auto args = vk.resolve(c.b, sizeof(DispatchArguments)))
            {
                vkCmdDispatchIndirect(cb, args->buffer, args->offset);
            }
        }
        else
        {
            mark_args = {gx, gy, gz};
            vkCmdDispatch(cb, gx, gy, gz);
        }
        if (trace && trace->dump && !trace->all)
        {
            // Buffers stay in guest memory, so their contents can be read once the submission has completed.
            std::vector<std::pair<uint64_t, uint64_t>> ranges = std::exchange(traced_buffers, {});
            if (c.op == Cmd::Kind::execute_indirect)
            {
                ranges.emplace_back(c.b, sizeof(DispatchArguments));
            }
            std::sort(ranges.begin(), ranges.end());
            ranges.erase(std::unique(ranges.begin(), ranges.end()), ranges.end());
            char name[96];
            std::snprintf(name, sizeof(name), "%016llx_n%03u_buffers.txt", static_cast<unsigned long long>(trace_hash),
                          *trace_ordinal);
            completions.push_back([ranges, path = traceDump().dir / name] {
                std::error_code ec;
                std::filesystem::create_directories(path.parent_path(), ec);
                FILE* f = std::fopen(path.string().c_str(), "w");
                if (!f)
                {
                    return;
                }
                for (const auto& [va, bytes] : ranges)
                {
                    std::vector<uint32_t> words(std::min<uint64_t>(bytes, 64u * 1024u) / 4u);
                    const bool ok = platform::vmRead(va, words.data(), words.size() * 4u);
                    std::fprintf(f, "buffer %llx bytes %llu%s\n", static_cast<unsigned long long>(va),
                                 static_cast<unsigned long long>(bytes), ok ? "" : " (unreadable)");
                    for (size_t i = 0; ok && i < words.size(); ++i)
                    {
                        std::fprintf(f, "%08x%c", words[i], (i % 8u) == 7u ? '\n' : ' ');
                    }
                    std::fprintf(f, "\n");
                }
                std::fclose(f);
            });
        }
        std::sort(trace_images.begin(), trace_images.end());
        trace_images.erase(std::unique(trace_images.begin(), trace_images.end()), trace_images.end());
        for (const VkGuestImage* img : trace_images)
        {
            const VkImageDesc& d = img->desc;
            if (d.type != VK_IMAGE_TYPE_2D || d.samples != VK_SAMPLE_COUNT_1_BIT || !frameDumpSupported(d.format))
            {
                continue;
            }
            for (uint32_t mip = 0; mip < std::max(1u, d.mips); ++mip)
            {
                const uint32_t mw = std::max(1u, d.width >> mip);
                const uint32_t mh = std::max(1u, d.height >> mip);
                std::shared_ptr<ImageReadback> rb = recordReadback(vk, cb, img->image, d.format, mw, mh, mip);
                if (!rb)
                {
                    continue;
                }
                char name[128];
                std::snprintf(name, sizeof(name), "%016llx_n%03u_%s_%011llx_%ux%u_f%d_m%u.png",
                              static_cast<unsigned long long>(trace_hash), *trace_ordinal,
                              std::find(written.begin(), written.end(), img) != written.end() ? "uav" : "srv",
                              static_cast<unsigned long long>(d.va), d.width, d.height, d.format, mip);
                completions.push_back([rb, path = traceDump().dir / name] {
                    std::error_code ec;
                    std::filesystem::create_directories(path.parent_path(), ec);
                    // The raw texels too: an 8-bit PNG of HDR colour loses the dark range.
                    if (const uint32_t bpp = vkFormatBytes(rb->format); bpp != 0u && rb->mapped)
                    {
                        std::filesystem::path raw = path;
                        raw.replace_extension(".bin");
                        if (FILE* f = std::fopen(raw.string().c_str(), "wb"))
                        {
                            std::fwrite(rb->mapped, 1, size_t{rb->width} * rb->height * bpp, f);
                            std::fclose(f);
                        }
                    }
                    writeDump(path, finishReadback(*rb), "traced dispatch image");
                });
            }
        }
    }

    void Translation::writeValue(const Cmd& c)
    {
        auto dst = vk.resolve(c.a, c.count);
        fullBarrier(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const bool timestamp = (c.index & (kWriteValueGpuTimestamp | kWriteValueSystemTimestamp)) != 0;
        uint64_t entry_id = 0;
        if (!timestamp)
        {
            if (batch_write_ids && !batch_write_ids->empty())
            {
                entry_id = batch_write_ids->front();
                batch_write_ids->pop_front();
            }
            else
            {
                entry_id = noteSnapshottedWrite(vq_id, c.a, c.b, c.count);
            }
            noteTranslatedWrite(entry_id, c.a, dst.has_value());
            segment_writes.emplace_back(entry_id, c.a);
        }
        uint32_t q = 0;
        VkQueryPool pool = timestamp ? timestampPool(dev, q) : VK_NULL_HANDLE;
        if (pool != VK_NULL_HANDLE)
        {
            vkCmdResetQueryPool(cb, pool, q, 1);
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, pool, q);
        }
        if (!dst)
        {
            // Memory the GPU cannot import (e.g. ordinary title heap without host-pointer import): the CPU
            // stores the value once the submission has completed, which is when the GPU write would land.
            VkDevice device = vk.device();
            const uint64_t va = c.a;
            const uint32_t bytes = c.count;
            const uint64_t value = c.b;
            completions.emplace_back([device, pool, q, va, bytes, value, entry_id] {
                uint64_t v = value;
                if (pool != VK_NULL_HANDLE)
                {
                    vkGetQueryPoolResults(device, pool, q, 1, sizeof(v), &v, sizeof(v), VK_QUERY_RESULT_64_BIT);
                }
                std::memcpy(reinterpret_cast<void*>(va), &v, bytes);
                if (entry_id != 0)
                {
                    noteCpuWriteLanded(entry_id, va);
                }
                else
                {
                    notifyMemoryWaiters();
                }
            });
            return;
        }
        if (pool != VK_NULL_HANDLE)
        {
            vkCmdCopyQueryPoolResults(cb, pool, q, 1, dst->buffer, dst->offset, c.count,
                                      (c.count == 8 ? VK_QUERY_RESULT_64_BIT : 0) | VK_QUERY_RESULT_WAIT_BIT);
        }
        else if (c.count == 4)
        {
            vkCmdFillBuffer(cb, dst->buffer, dst->offset, 4, static_cast<uint32_t>(c.b));
        }
        else
        {
            vkCmdUpdateBuffer(cb, dst->buffer, dst->offset, 8, &c.b);
        }
        recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_HOST_BIT,
                            VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT);
    }

    void Translation::query(const Cmd& c)
    {
        auto* heap = reinterpret_cast<QueryHeapObj*>(c.a);
        endRendering();
        if (!heap || heap->pool == VK_NULL_HANDLE || c.index >= heap->desc.count)
        {
            return;
        }
        if (c.count == kQueryTypeTimestamp)
        {
            if (c.op == Cmd::Kind::end_query)
            {
                vkCmdResetQueryPool(cb, heap->pool, c.index, 1);
                vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, heap->pool, c.index);
                if (c.index < heap->written.size())
                {
                    heap->written[c.index] = 1u;
                }
            }
            return;
        }
        if (c.op == Cmd::Kind::begin_query)
        {
            vkCmdResetQueryPool(cb, heap->pool, c.index, 1);
            vkCmdBeginQuery(cb, heap->pool, c.index, c.count == kQueryTypeOcclusion ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
            ++open_queries;
        }
        else
        {
            vkCmdEndQuery(cb, heap->pool, c.index);
            if (c.index < heap->written.size())
            {
                heap->written[c.index] = 1u;
            }
            open_queries -= open_queries != 0 ? 1 : 0;
        }
    }

    void Translation::resolveQuery(const Cmd& c)
    {
        auto* heap = reinterpret_cast<QueryHeapObj*>(c.a);
        const uint32_t type = c.xyz[0];
        const uint64_t stride = type == kQueryTypePipelineStatistics ? 11 * 8 : 8;

        if (!heap || heap->pool == VK_NULL_HANDLE || c.index > heap->desc.count ||
            c.count > heap->desc.count - c.index)
        {
            return;
        }

        auto dst = vk.resolve(c.b, stride * c.count);
        if (!dst)
        {
            return;
        }

        fullBarrier(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        // Only copy slots that have had EndQuery recorded: vkCmdCopyQueryPoolResults with WAIT_BIT hangs
        // forever on an unwritten query slot, whereas xgs12_pc_xs.dll ResolveQueryData never waits (C7).
        uint32_t i = 0;
        while (i < c.count)
        {
            while (i < c.count && (c.index + i >= heap->written.size() || heap->written[c.index + i] == 0u))
            {
                ++i;
            }
            const uint32_t run_start = i;
            while (i < c.count && c.index + i < heap->written.size() && heap->written[c.index + i] != 0u)
            {
                ++i;
            }
            if (i > run_start)
            {
                vkCmdCopyQueryPoolResults(cb, heap->pool, c.index + run_start, i - run_start, dst->buffer,
                                          dst->offset + uint64_t(run_start) * stride, stride,
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            }
        }
        if (type == kQueryTypeBinaryOcclusion)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "binary occlusion queries resolve to sample counts (%s)", "non-zero = visible");
        }
    }

    void Translation::copy(const Cmd& c)
    {
        auto dst = vk.resolve(c.a, c.size);
        auto src = vk.resolve(c.b, c.size);
        if (!dst || !src)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "copy of 0x%llX bytes skipped: range not GPU-visible",
                    static_cast<unsigned long long>(c.size));
            return;
        }
        endRendering();
        orderCopies();
        VkBufferCopy region{src->offset, dst->offset, c.size};
        vkCmdCopyBuffer(cb, src->buffer, dst->buffer, 1, &region);
    }

    // CopyTextureRegion between a texture's shadow image and buffer memory (placed footprints, linear rows)
    // or another texture.
    void Translation::copyTexture(const TextureCopyPayload& p)
    {
        // xgs12_pc_xs.dll C9: an empty source box is a no-op.
        if (p.has_box && (p.src_box.right <= p.src_box.left || p.src_box.bottom <= p.src_box.top ||
                          p.src_box.back <= p.src_box.front))
        {
            return;
        }
        endRendering();
        std::lock_guard il(dev.images->mutex());
        struct Endpoint
        {
            VkGuestImage* image{nullptr};
            uint32_t mip{0};
            uint32_t layer{0};
            VkImageAspectFlags aspect{VK_IMAGE_ASPECT_COLOR_BIT};
            std::optional<VkGpuRange> buffer{};
            SubresourceFootprint footprint{};
        };
        auto open = [&](const TextureCopyPayload::Side& s, bool source) {
            Endpoint e{};
            if (s.location.type == kTextureCopyPlacedFootprint)
            {
                e.footprint = s.location.placed_footprint.footprint;
                // C9: placed-footprint size is format-aware (block rows for BC) and row_pitch must be 256-aligned.
                constexpr uint32_t kTextureDataPitchAlignment = 256u;
                if (e.footprint.row_pitch == 0 || (e.footprint.row_pitch % kTextureDataPitchAlignment) != 0)
                {
                    return e;
                }
                const bool bc = (dxgiFormat(e.footprint.format).flags & kFormatBlockCompressed) != 0;
                const uint32_t rows =
                    bc ? (std::max(1u, e.footprint.height) + 3u) / 4u : std::max(1u, e.footprint.height);
                const uint64_t bytes = uint64_t(e.footprint.row_pitch) * rows * std::max(1u, e.footprint.depth);
                e.buffer = vk.resolve(s.va + s.location.placed_footprint.offset, bytes);
                return e;
            }
            if (s.resource.dimension == kResourceDimensionBuffer)
            {
                return e;
            }
            VkImageDesc want{};
            if (s.resource.dimension != 0 && s.resource.dimension != kResourceDimensionBuffer && s.resource.width != 0)
            {
                want = dev.imageDescFromResource(s.va, s.resource, nullptr, false);
            }
            else
            {
                want = dev.imageDescAt(s.va, nullptr);
            }
            e.image = dev.images->acquire(want, source ? ImageRole::sampled : ImageRole::storage);
            if (e.image)
            {
                const uint32_t mips = std::max<uint32_t>(1, s.resource.mip_levels);
                const uint32_t layers = s.resource.dimension == kResourceDimensionTexture3D
                                            ? 1u
                                            : std::max<uint32_t>(1, s.resource.depth_or_array_size);
                const uint32_t plane_stride = mips * layers;
                const uint32_t plane = s.location.subresource_index / plane_stride;
                const uint32_t in_plane = s.location.subresource_index % plane_stride;
                e.mip = in_plane % mips;
                e.layer = in_plane / mips;
                const bool has_stencil = (e.image->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0;
                const uint32_t max_planes = has_stencil ? 2u : 1u;
                if (plane >= max_planes || e.mip >= e.image->desc.mips || e.layer >= e.image->desc.layers)
                {
                    e.image = nullptr;
                    return e;
                }
                e.aspect = plane == 1u ? VK_IMAGE_ASPECT_STENCIL_BIT
                                       : (e.image->aspects & ~VkImageAspectFlags(VK_IMAGE_ASPECT_STENCIL_BIT));
                if (dev.images->needsPrepare(*e.image, source))
                {
                    // As in flushPending: earlier work may still use the image or write its guest memory.
                    recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
                    dev.images->prepare(cb, *e.image, source, &completions);
                }
            }
            return e;
        };
        const Endpoint src = open(p.src, true);
        const Endpoint dst = open(p.dst, false);

        recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        copies_written = true;

        auto extent_of = [](const Endpoint& e) {
            if (e.image)
            {
                return VkExtent3D{std::max(1u, e.image->desc.width >> e.mip),
                                  std::max(1u, e.image->desc.height >> e.mip),
                                  std::max(1u, e.image->desc.depth >> e.mip)};
            }
            return VkExtent3D{e.footprint.width, e.footprint.height, std::max(1u, e.footprint.depth)};
        };

        const VkExtent3D src_max = extent_of(src);
        const VkExtent3D dst_max = extent_of(dst);
        VkExtent3D extent = src_max;
        VkOffset3D src_offset{0, 0, 0};

        if (p.has_box)
        {
            if (p.src_box.right <= p.src_box.left || p.src_box.bottom <= p.src_box.top ||
                p.src_box.back < p.src_box.front)
            {
                return;
            }
            src_offset = {static_cast<int32_t>(p.src_box.left), static_cast<int32_t>(p.src_box.top),
                          static_cast<int32_t>(p.src_box.front)};
            extent = {p.src_box.right - p.src_box.left, p.src_box.bottom - p.src_box.top,
                      std::max(1u, p.src_box.back - p.src_box.front)};
        }

        const VkOffset3D dst_offset{static_cast<int32_t>(p.dst_xyz[0]), static_cast<int32_t>(p.dst_xyz[1]),
                                    static_cast<int32_t>(p.dst_xyz[2])};

        const bool src_oob = src_offset.x < 0 || src_offset.y < 0 || src_offset.z < 0 ||
                             static_cast<uint32_t>(src_offset.x) >= src_max.width ||
                             static_cast<uint32_t>(src_offset.y) >= src_max.height ||
                             static_cast<uint32_t>(src_offset.z) >= src_max.depth;
        const bool dst_oob = dst_offset.x < 0 || dst_offset.y < 0 || dst_offset.z < 0 ||
                             static_cast<uint32_t>(dst_offset.x) >= dst_max.width ||
                             static_cast<uint32_t>(dst_offset.y) >= dst_max.height ||
                             static_cast<uint32_t>(dst_offset.z) >= dst_max.depth;
        if (src_oob || dst_oob)
        {
            return;
        }

        extent.width = std::min({extent.width, src_max.width - static_cast<uint32_t>(src_offset.x),
                                 dst_max.width - static_cast<uint32_t>(dst_offset.x)});
        extent.height = std::min({extent.height, src_max.height - static_cast<uint32_t>(src_offset.y),
                                  dst_max.height - static_cast<uint32_t>(dst_offset.y)});
        extent.depth = std::min({extent.depth, src_max.depth - static_cast<uint32_t>(src_offset.z),
                                 dst_max.depth - static_cast<uint32_t>(dst_offset.z)});
        if (extent.width == 0 || extent.height == 0 || extent.depth == 0)
        {
            return;
        }
        // RGB9E5 substitutes hold B10G11R11 bits; whatever reaches another image or memory must be RGB9E5 again.
        // Copies between two substitutes, or between two other images, move bits unchanged.
        auto trace_copy = [&](const char* what, const Endpoint& e, bool converted) {
            if (rgb9e5Trace() && e.image &&
                (e.image->rgb9e5_as_b10g11r11 || e.image->desc.format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32))
            {
                AME_LOG_INFO("d3d12_xs", "rgb9e5: %s 0x%llX (format %d%s) mip %u %ux%u%s", what,
                             static_cast<unsigned long long>(e.image->desc.va), static_cast<int>(e.image->desc.format),
                             e.image->rgb9e5_as_b10g11r11 ? " substitute" : "", e.mip, extent.width, extent.height,
                             converted ? ", converted" : "");
            }
        };
        auto convert_dst = [&](const Endpoint& e, bool to_rgb9e5) {
            const VkImageSubresourceLayers sub{e.aspect, e.mip, e.layer, 1};
            return dev.images->convertRgb9e5(cb, *e.image, sub, dst_offset, extent, to_rgb9e5, completions);
        };
        auto row_length = [](const Endpoint& e) {
            const uint32_t bpp = dxgiFormat(e.footprint.format).bytes;
            const bool bc = (dxgiFormat(e.footprint.format).flags & kFormatBlockCompressed) != 0;
            return bpp ? e.footprint.row_pitch / bpp * (bc ? 4u : 1u) : 0u;
        };
        if (src.image && dst.image)
        {
            VkImageCopy region{};
            region.srcSubresource = {src.aspect, src.mip, src.layer, 1};
            region.dstSubresource = {dst.aspect, dst.mip, dst.layer, 1};
            region.srcOffset = src_offset;
            region.dstOffset = dst_offset;
            region.extent = extent;
            vkCmdCopyImage(cb, src.image->image, VK_IMAGE_LAYOUT_GENERAL, dst.image->image, VK_IMAGE_LAYOUT_GENERAL, 1,
                           &region);
            const bool convert = src.image->rgb9e5_as_b10g11r11 != dst.image->rgb9e5_as_b10g11r11;
            const bool converted = convert && convert_dst(dst, src.image->rgb9e5_as_b10g11r11);
            trace_copy("copy from image", src, converted);
            trace_copy("copy to image", dst, converted);
            dst.image->loaded = dst.image->gpu_written = true;
            touched.push_back(dst.image);
        }
        else if (src.image && dst.buffer)
        {
            VkBufferImageCopy region{};
            region.bufferOffset = dst.buffer->offset;
            region.bufferRowLength = row_length(dst);
            region.imageSubresource = {src.aspect, src.mip, src.layer, 1};
            region.imageOffset = src_offset;
            region.imageExtent = extent;
            bool converted = false;
            if (src.image->rgb9e5_as_b10g11r11)
            {
                const VkImageSubresourceLayers sub{src.aspect, src.mip, src.layer, 1};
                converted = dev.images->convertRgb9e5(cb, *src.image, sub, src_offset, extent, true, completions,
                                                      dst.buffer->address, dst.footprint.row_pitch);
            }
            if (!converted)
            {
                vkCmdCopyImageToBuffer(cb, src.image->image, VK_IMAGE_LAYOUT_GENERAL, dst.buffer->buffer, 1, &region);
            }
            trace_copy("readback to memory", src, converted);
        }
        else if (src.buffer && dst.image)
        {
            if (trace_draws)
            {
                AME_LOG_INFO("d3d12_xs",
                             "frame dump: copy buffer 0x%llX -> image %011llx %ux%u mip %u at (%d,%d) %ux%u (%s)",
                             static_cast<unsigned long long>(p.src.va),
                             static_cast<unsigned long long>(dst.image->desc.va), dst.image->desc.width,
                             dst.image->desc.height, dst.mip, dst_offset.x, dst_offset.y, extent.width, extent.height,
                             dst.image->gpu_written ? "GPU-written"
                             : dst.image->loaded    ? "uploaded"
                                                    : "not loaded");
            }
            VkBufferImageCopy region{};
            VkDeviceSize box_offset = 0;
            if (p.has_box)
            {
                // Account for non-zero source box origin in buffer-to-image copies (P8).
                const DxgiFormatInfo& fi = dxgiFormat(src.footprint.format);
                const bool bc = (fi.flags & kFormatBlockCompressed) != 0;
                const uint32_t bw = bc ? 4u : 1u;
                const uint32_t bpp = fi.bytes;
                const uint32_t rows_per_slice =
                    bc ? (std::max(1u, src.footprint.height) + 3u) / 4u : std::max(1u, src.footprint.height);
                const uint64_t slice_bytes = uint64_t(src.footprint.row_pitch) * rows_per_slice;
                box_offset = uint64_t(src_offset.z) * slice_bytes +
                             uint64_t(src_offset.y / bw) * src.footprint.row_pitch +
                             uint64_t(src_offset.x / bw) * bpp;
            }
            region.bufferOffset = src.buffer->offset + box_offset;
            region.bufferRowLength = row_length(src);
            region.imageSubresource = {dst.aspect, dst.mip, dst.layer, 1};
            region.imageOffset = dst_offset;
            region.imageExtent = extent;
            vkCmdCopyBufferToImage(cb, src.buffer->buffer, dst.image->image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
            const bool converted = dst.image->rgb9e5_as_b10g11r11 && convert_dst(dst, false);
            trace_copy("copy from memory", dst, converted);
            dst.image->loaded = dst.image->gpu_written = true;
            touched.push_back(dst.image);
        }
        else
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "CopyTextureRegion between these locations is not supported (%s)",
                    "buffer to buffer or unresolved memory");
        }
    }

    size_t Translation::runStream(const CommandListStream& stream, bool minimal_state, bool is_start, ExecState& st,
                                  size_t start_cmd)
    {
        if (start_cmd == 0 && is_start && !minimal_state)
        {
            st = {};
        }
        for (size_t ci = start_cmd; ci < stream.commands.size(); ++ci)
        {
            const Cmd& c = stream.commands[ci];
            runOne(c, stream, st);
            if (paused_wait)
            {
                endRendering();
                return ci + 1;
            }
            // Proposal §3 Rule 3: cut after BottomOfPipe writes to non-monotonically watched addresses so
            // segment completion matches the intermediate value landing.
            if (c.op == Cmd::Kind::write_value && open_queries == 0 && ci + 1 < stream.commands.size() &&
                isWatchedNonMonotonic(c.a))
            {
                cut();
            }
        }
        endRendering();
        return stream.commands.size();
    }

    void Translation::runOne(const Cmd& c, const CommandListStream& list, ExecState& st)
    {
        if (bvhCheckEnabled() && c.op != Cmd::Kind::dispatch && ops_since_dispatch.size() < 96)
        {
            // What the title recorded between two dispatches, for AME_BVH_CHECK (how the build stages are ordered).
            ops_since_dispatch += std::to_string(static_cast<int>(c.op));
            ops_since_dispatch += ' ';
        }
        switch (c.op)
        {
        case Cmd::Kind::set_pipeline: {
            auto* pso = reinterpret_cast<PipelineStateObj*>(c.a);
            (pso && pso->graphics ? st.gfx_pso : st.pso) = pso;
            break;
        }
        case Cmd::Kind::clear_state:
            // xgs12_pc_xs.dll D3d12GraphicsCommandList_ClearState (0x180088440): resets render targets,
            // default graphics state and PSO, but preserves root signatures, root tables and heaps (C12).
            st.gfx = {};
            st.pso = nullptr;
            st.gfx_pso = nullptr;
            break;
        case Cmd::Kind::set_root_signature: {
            noteRootCmd("signature", c);
            // xgs12_pc_xs.dll: NULL root signature is an error (does not wipe graphics state, C12), and
            // re-setting the same root signature keeps existing root arguments intact (C8).
            if (c.a == 0)
            {
                break;
            }
            RootState& r = st.roots(c.graphics);
            auto* next_rs = reinterpret_cast<RootSignatureObj*>(c.a);
            if (r.root_signature.get() != next_rs)
            {
                r.root_signature = next_rs;
                r.params.clear();
            }
            break;
        }
        case Cmd::Kind::set_root_table:
            noteRootCmd("table", c);
            if (c.index <= kRootParameterMaxIndex)
            {
                st.roots(c.graphics).param(c.index).table = c.a;
            }
            break;
        case Cmd::Kind::set_root_va:
            noteRootCmd("va", c);
            if (c.index <= kRootParameterMaxIndex)
            {
                st.roots(c.graphics).param(c.index).va = c.a;
            }
            break;
        case Cmd::Kind::set_descriptor_heaps:
            st.resource_heap = c.a;
            st.sampler_heap = c.b;
            break;
        case Cmd::Kind::set_root_constants: {
            noteRootCmd("constants", c);
            if (c.index <= kRootParameterMaxIndex)
            {
                auto& p = st.roots(c.graphics).param(c.index);
                for (uint32_t k = 0; k < c.count && c.b + k < p.constants.size(); ++k)
                {
                    p.constants[c.b + k] = list.constants[c.constants_offset + k];
                }
            }
            break;
        }
        case Cmd::Kind::dispatch: dispatch(st, c); break;
        case Cmd::Kind::copy_buffer: copy(c); break;
        case Cmd::Kind::barrier:
            fullBarrier();
            barrier_since_dispatch = true;
            break;
        case Cmd::Kind::set_topology: st.gfx.topology = c.index; break;
        case Cmd::Kind::set_viewports: st.gfx.viewports = payload<Viewport>(list, c, c.count); break;
        case Cmd::Kind::set_scissors: st.gfx.scissors = payload<Rect>(list, c, c.count); break;
        case Cmd::Kind::set_blend_factor:
            std::memcpy(st.gfx.blend_factor, list.data.data() + c.data_offset, sizeof(st.gfx.blend_factor));
            break;
        case Cmd::Kind::set_stencil_ref: st.gfx.stencil_ref = c.index; break;
        case Cmd::Kind::set_depth_bounds:
            std::memcpy(st.gfx.depth_bounds, list.data.data() + c.data_offset, sizeof(st.gfx.depth_bounds));
            break;
        case Cmd::Kind::set_index_buffer: st.gfx.index_buffer = payload<IndexBufferView>(list, c, 1)[0]; break;
        case Cmd::Kind::set_vertex_buffers: {
            const auto views = payload<VertexBufferView>(list, c, c.count);
            std::copy(views.begin(), views.end(), st.gfx.vertex_buffers.begin() + c.index);
            break;
        }
        case Cmd::Kind::set_render_targets: {
            auto views = payload<TargetViewDescriptor>(list, c, c.count + 1);
            st.gfx.dsv = views.back();
            views.pop_back();
            st.gfx.rtvs = std::move(views);
            break;
        }
        case Cmd::Kind::clear_rtv:
            ++dev.clears;
            clearRtv(c, list);
            break;
        case Cmd::Kind::clear_dsv:
            ++dev.clears;
            clearDsv(c, list);
            break;
        case Cmd::Kind::clear_uav:
            ++dev.clears;
            clearUav(c, list);
            break;
        case Cmd::Kind::draw:
        case Cmd::Kind::draw_indexed:
        case Cmd::Kind::dispatch_mesh: draw(st, c, &list); break;
        case Cmd::Kind::execute_indirect: executeIndirect(st, c); break;
        case Cmd::Kind::write_value: writeValue(c); break;
        case Cmd::Kind::begin_query:
        case Cmd::Kind::end_query: query(c); break;
        case Cmd::Kind::resolve_query: resolveQuery(c); break;
        case Cmd::Kind::copy_texture: copyTexture(payload<TextureCopyPayload>(list, c, 1)[0]); break;
        case Cmd::Kind::blit_texture: {
            endRendering();
            copies_written = true;
            const bool has_gfx = !split_queue || split_queue->has_graphics;
            const TextureBlitResult r =
                executeTextureBlit(dev, cb, has_gfx, payload<TextureBlitPayload>(list, c, 1)[0], completions);
            if (r.dst_image)
            {
                touched.push_back(r.dst_image);
            }
            if (r.rebound_descriptors && arena)
            {
                bindDescriptorBuffers();
            }
            break;
        }
        case Cmd::Kind::wait_value: waitValue(c); break;
        }
        switch (c.op)
        {
        case Cmd::Kind::dispatch:
        case Cmd::Kind::copy_buffer:
        case Cmd::Kind::clear_rtv:
        case Cmd::Kind::clear_dsv:
        case Cmd::Kind::clear_uav:
        case Cmd::Kind::draw:
        case Cmd::Kind::draw_indexed:
        case Cmd::Kind::dispatch_mesh:
        case Cmd::Kind::execute_indirect:
        case Cmd::Kind::write_value:
        case Cmd::Kind::resolve_query:
        case Cmd::Kind::copy_texture:
        case Cmd::Kind::blit_texture:
            ++piece_work;
            if (profile)
            {
                profileMark(c, st);
            }
            mark(c);
            break;
        default: break;
        }
        switch (c.op)
        {
        case Cmd::Kind::dispatch:
        case Cmd::Kind::draw:
        case Cmd::Kind::draw_indexed:
        case Cmd::Kind::dispatch_mesh:
        case Cmd::Kind::execute_indirect: maybeSplit(); break;
        default: break;
        }
    }
} // namespace ame::xbox::d3d12
