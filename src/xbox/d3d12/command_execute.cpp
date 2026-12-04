// Command stream translation: compute dispatch, copies, queries, memory waits, piece splitting, and dispatch loop.

#include "xbox/d3d12/command_execute_internal.hpp"
#include "common/config.hpp"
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
        // AME_BVH_CHECK_DIR, or nullptr when unset.
        const char* bvhCheckDir()
        {
            const std::string& dir = ame::config().debug.bvh_check_dir;
            return dir.empty() ? nullptr : dir.c_str();
        }

        // AME_SKIP_PROGRAMS=<code hash>[,...]: dispatches of these programs are dropped, to see past a kernel that
        // hangs the GPU. Whatever they would have written stays as it was. AME_TRACE_PROGRAMS=<code hash>[,...]:
        // the first dispatch of each is logged.
        bool skipProgram(const shader::NativeProgram& program)
        {
            const HashList& skipped = ame::config().debug.skip_programs;
            const HashList& traced = ame::config().debug.trace_programs;
            if (skipped.hashes.empty() && traced.hashes.empty())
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
        // from 0) also dump those images once their submission has completed (nothing waits for it, so the frame keeps
        // its timing), and the first kTracedBufferBytes of their buffers as they were right before and after it.
        // With a clock program, the window is instead every traced dispatch translated after the clock program's
        // first-th dispatch and up to its (last+1)-th, i.e. about one frame per step when the clock runs once a
        // frame; "all" then logs and dumps (written images only) just there.
        // AME_TRACE_DUMP=<dir>,snap[,<frames>]: the window is instead the frame an F9 snapshot (AME_PRESENT_DUMP
        // ...,snap) dumps and the frames-1 before it; the snapshot is put off until they have been traced.
        constexpr uint64_t kTracedBufferBytes = 64u * 1024u;

        const TraceDumpSpec& traceDump()
        {
            return ame::config().debug.trace_dump;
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
            const HashList& traced = ame::config().debug.trace_programs;
            const bool all = traced.has("all");
            if (traced.hashes.empty() && !all)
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
            const TraceDumpSpec& td = traceDump();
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
            // A snapshot's traced frames open the window for ExecuteIndirect draws as a clock window does.
            const bool in_snap_window = td.snap && passDumps().trace_frames.load(std::memory_order_relaxed) != 0u;
            trace_window_open.store(in_clock_window || in_snap_window, std::memory_order_relaxed);
            if (!listed && !(all && in_clock_window))
            {
                return std::nullopt;
            }
            TraceDecision d{};
            d.ordinal = it->second.next++;
            d.all = !listed;
            if (td.snap)
            {
                d.dump = passDumps().trace_frames.load(std::memory_order_relaxed) != 0u;
            }
            else
            {
                d.dump = !td.dir.empty() &&
                         (td.clock != 0 ? in_clock_window : (d.ordinal >= td.first && d.ordinal <= td.last));
            }
            return d;
        }

        // AME_WHITE_PROGRAMS=refused|<code hash>[,...]: instead of running, the dispatch clears the storage images
        // it would write to AME_WHITE_VALUE (default 1.0), e.g. a fully lit shadow mask for ray-traced shadow
        // kernels the driver cannot compile. "refused" covers every compute program without a translated shader.
        bool whitenProgram(const shader::NativeProgram& program, bool refused)
        {
            const HashList& w = ame::config().debug.white_programs;
            if (refused)
            {
                return w.has("refused");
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
                it->second = w.contains(shader::programCodeHash(program.code));
            }
            return it->second;
        }
    } // namespace

    namespace
    {
        // AME_BVH_CHECK=1: XboxBvhBuilder.dll's build chain, named after the DLL's PSO names (the offsets are DXBC
        // container file offsets in the DLL; RVA = offset + 0xC00): InitHeaders, LoadTriangles, CalculateMortonCodes,
        // RearrangeTriangles, BuildSplits (Karras), ResetCounters, FindTreelets (treelet restructure) and "XDXR
        // Construct", the bottom-up BVH4 build that climbs the parent links with atomic counters. The DLL's refit
        // (0x4BAE0) only runs for PERFORM_UPDATE builds and is not traced here. Every dispatch of these programs is
        // logged with its roots, constants, bound root ranges and whether a title barrier came before it; before each
        // FindTreelets and Construct the work recorded so far is submitted and waited for, and the counters and the
        // tree they climb are checked on the CPU (bvh_check.hpp). Waiting serializes the queue, which may itself
        // hide an ordering bug: a hang that goes away with the check is evidence of one.
        enum BvhRole : int
        {
            bvh_rearrange = 0,
            bvh_splits,
            bvh_reset_counters,
            bvh_treelets,
            bvh_construct,
            bvh_morton,
            bvh_init_headers,
            bvh_load_triangles,
        };
        struct BvhKernel
        {
            uint64_t hash;
            const char* name;
        };
        constexpr std::array<BvhKernel, 8> kBvhKernels{{
            {0xd8792f38aaef7c46ull, "RearrangeTriangles@0xA3B80"},
            {0x18942cbd3b151ba6ull, "BuildSplits@0x5D1D0"},
            {0x9c2d654fed8c2ebfull, "ResetCounters@0xB76E0"},
            {0xc2e2ab4c037cd6faull, "FindTreelets@0xAE100"},
            {0xe71051496ceed11aull, "Construct@0x53FD0"},
            {0x74e87a3c4ceadc90ull, "CalculateMortonCodes@0x8D9E0"},
            {0x2ea7c08fc1d7ed38ull, "InitHeaders@0xB6250"},
            {0x8e0919dff78de947ull, "LoadTriangles@0x802D0"},
        }};
        constexpr uint32_t kBvhTracedDispatches = 600;
        constexpr uint32_t kBvhReportedChecks = 64;
        constexpr uint32_t kBvhMaxLeaves = 1u << 24;

        bool bvhCheckEnabled()
        {
            return ame::config().debug.bvh_check;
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
            // Karras builds checked before they ran: their parent VA -> the leaf count and key order they saw.
            struct Build
            {
                uint64_t seq{0};
                uint64_t header{0};
                uint32_t snapshot{0}; // VkBackend::snapshotIndirect slot of header dwords 0-3 as the build read them
                std::vector<uint32_t> keys{}; // as the build read them
                // The 64-byte primitive records the leaves kernel read from the parent array's memory before the
                // build reused it (three vertices, a fourth, flags, an active word).
                std::vector<uint32_t> records{};
            };
            std::unordered_map<uint64_t, Build> builds;
            // Morton key kernels checked before they ran: header VA -> their input records and how many were inactive.
            struct KeyInput
            {
                uint64_t records{0};
                uint32_t stride{0};
                uint32_t count{0};
                uint32_t inactive{0};
                uint64_t seq{0};
                std::array<float, 6> bounds{}; // u4: the bounds the keys are quantized in, when they were made
            };
            std::unordered_map<uint64_t, KeyInput> key_inputs;
            // init@0xB6250 checked before it ran: header VA -> the flags it copied into the header, and where from.
            struct InitFlags
            {
                uint32_t flags{0};
                uint64_t entry{0};
                uint64_t seq{0};
            };
            std::unordered_map<uint64_t, InitFlags> init_flags;
            uint32_t inits_logged{0};
            uint64_t last_init_list{0};
            uint32_t last_init_count{0};
            uint64_t last_init_vq{0};
            uint64_t last_init_seq{0};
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
            if (role == bvh_construct)
            {
                return bvhRead32(bvhRootVa(st, 0) + 12u); // u0 header dword 3
            }
            const auto c = bvhConstants(st, program);
            // The Karras build has three root constants (header VA, then the selector); the others five.
            const size_t sel = role == bvh_splits ? 2u : 4u;
            if (c.size() <= sel)
            {
                return 0;
            }
            // cb0 qword 0: header VA; the selector: -1 = count in the header, -2 = per-instance table (not decoded),
            // else an index into the 28-byte records at header + 80.
            const uint64_t header = (uint64_t{c[0]} | uint64_t{c[1]} << 32) & ((uint64_t{1} << 48) - 1u);
            if (c[sel] == 0xFFFFFFFFu)
            {
                return bvhRead32(header + 12u);
            }
            if (c[sel] == 0xFFFFFFFEu)
            {
                return 0;
            }
            return bvhRead32(header + 80u + uint64_t{c[sel]} * 28u);
        }
    } // namespace

    int Translation::bvhBefore(const ExecState& st, const Cmd& c, const shader::NativeProgram& program)
    {
        bvh_leaves = 0;
        // A compute-to-compute barrier before every BVH builder kernel (AME_BVH_SERIALIZE=0 turns it off). The
        // title records the build stages back to back with no barrier between them (AME_BVH_CHECK shows
        // "barrier-before NO"), so without one the Karras build races the fill that initializes its children
        // and Construct climbs a corrupt tree forever. Where the console gets this ordering from is open.
        const bool serialize = ame::config().debug.bvh_serialize;
        // AME_SERIALIZE_DISPATCHES=1: the same barrier before every dispatch, to tell missing ordering between
        // dispatches the title records without barriers from bad data.
        const bool serialize_all = ame::config().debug.serialize_dispatches;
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
        if (role != bvh_treelets && role != bvh_construct && role != bvh_splits && role != bvh_morton && role != bvh_init_headers &&
            role != bvh_load_triangles)
        {
            return role;
        }
        if (role == bvh_splits)
        {
            // No CPU wait here (the queue may hold a memory wait another queue must release): a GPU copy of header
            // dwords 0-3, ordered after the work before the build, which Construct's check reads back.
            const auto consts = bvhConstants(st, program);
            const uint64_t header =
                consts.size() >= 2 ? (uint64_t{consts[0]} | uint64_t{consts[1]} << 32) & ((uint64_t{1} << 48) - 1u) : 0;
            const auto src = header != 0 ? vk.resolve(header, 16) : std::nullopt;
            uint32_t slot = 0;
            if (src)
            {
                endRendering();
                recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                slot = vk.snapshotIndirect(cb, src->buffer, src->offset);
            }
            BvhState& s = bvhState();
            std::lock_guard lock(s.mutex);
            s.builds[bvhRootVa(st, 0)] = {s.seq, header, slot};
            if (s.builds.size() > 4096)
            {
                s.builds.clear();
            }
        }
        if (!split_queue || !cut())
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
        if (role == bvh_load_triangles)
        {
            // Right after init@0xB6250 on this queue: did its header stores land? (dword 15 = 0x007F7F7F)
            BvhState& s = bvhState();
            std::lock_guard lock(s.mutex);
            if (s.last_init_list != 0 && s.last_init_vq == vq_id)
            {
                const auto words = bvhRead(s.last_init_list, uint64_t{std::min(s.last_init_count, 4096u)} * 10u);
                uint32_t missing = 0;
                uint32_t first = UINT32_MAX;
                for (size_t i = 0; i + 10 <= words.size(); i += 10)
                {
                    const uint64_t header =
                        (uint64_t{words[i]} | uint64_t{words[i + 1]} << 32) & ((uint64_t{1} << 48) - 1u);
                    if (header != 0 && bvhRead32(header + 60u) != 0x007F7F7Fu)
                    {
                        first = std::min(first, static_cast<uint32_t>(i / 10));
                        ++missing;
                    }
                }
                if (missing != 0)
                {
                    AME_LOG_WARN("d3d12_xs",
                                 "AME_BVH_CHECK: %s (vq %llu): %u of %u headers of list 0x%llX (first entry %u) lack "
                                 "init@0xB6250's marker right after it ran, %llu BVH dispatches later",
                                 kBvhKernels[role].name, static_cast<unsigned long long>(vq_id), missing,
                                 s.last_init_count, static_cast<unsigned long long>(s.last_init_list), first,
                                 static_cast<unsigned long long>(s.seq - s.last_init_seq));
                }
                s.last_init_list = 0;
            }
            return role;
        }
        if (role == bvh_init_headers)
        {
            // u0: the title's build list, 40 bytes per BLAS: dwords 0-1 the header VA, 4 the header's first dword
            // (its flags; bit 31 = 64-byte primitive records). Root constant 0 is the entry count.
            const auto c = bvhConstants(st, program);
            const uint32_t count = c.empty() ? 0u : c[0];
            const uint64_t list = bvhRootVa(st, 0);
            const auto words = bvhRead(list, uint64_t{std::min(count, 4096u)} * 10u);
            uint32_t compact = 0;
            uint32_t other = 0;
            for (size_t i = 0; i + 10 <= words.size(); i += 10)
            {
                ++((words[i + 4] >> 31) != 0 ? compact : other);
            }
            BvhState& s = bvhState();
            std::lock_guard lock(s.mutex);
            s.last_init_list = list;
            s.last_init_count = count;
            s.last_init_vq = vq_id;
            s.last_init_seq = s.seq;
            for (size_t i = 0; i + 10 <= words.size(); i += 10)
            {
                const uint64_t header = (uint64_t{words[i]} | uint64_t{words[i + 1]} << 32) & ((uint64_t{1} << 48) - 1u);
                s.init_flags[header] = {words[i + 4], list + i * 4u, s.seq};
            }
            if (s.init_flags.size() > 65536)
            {
                s.init_flags.clear();
            }
            if (s.inits_logged < 64)
            {
                ++s.inits_logged;
                AME_LOG_INFO("d3d12_xs", "AME_BVH_CHECK: %s (vq %llu): list 0x%llX, %u BLASes, %u with bit 31 of flags, %u without",
                             kBvhKernels[role].name, static_cast<unsigned long long>(vq_id),
                             static_cast<unsigned long long>(list), count, compact, other);
            }
            return role;
        }
        if (role == bvh_morton)
        {
            // The Morton key kernel gives a primitive the key 0xFFFFFFFF when dword 15 of its input record is 0,
            // and the Karras build cannot link a key with bit 31 set inside its leaf count. Count those records
            // now, as the kernel will read them, and again when the build is checked.
            const auto c = bvhConstants(st, program);
            if (c.size() >= 4)
            {
                const uint64_t header = (uint64_t{c[0]} | uint64_t{c[1]} << 32) & ((uint64_t{1} << 48) - 1u);
                const uint64_t records = (uint64_t{c[2]} | uint64_t{c[3]} << 32) & ((uint64_t{1} << 48) - 1u);
                const uint32_t count = bvhRead32(header + 12u);
                const uint32_t stride = static_cast<int32_t>(bvhRead32(header)) < 0 ? 64u : 128u;
                auto s_init_lookup = [&](uint64_t h) {
                    BvhState& bs = bvhState();
                    std::lock_guard lock(bs.mutex);
                    const auto it = bs.init_flags.find(h);
                    return it != bs.init_flags.end() ? it->second : BvhState::InitFlags{};
                };
                uint32_t inactive = 0;
                uint32_t nonfinite_active = 0;
                uint32_t nonfinite_inactive = 0;
                for (uint32_t i = 0; i < count && i < kBvhMaxLeaves; ++i)
                {
                    const auto r = bvhRead(records + uint64_t{i} * stride, 16);
                    if (r.size() != 16)
                    {
                        break;
                    }
                    const bool off = r[15] == 0;
                    inactive += off ? 1u : 0u;
                    bool nonfinite = false;
                    for (size_t w = 0; w < 12; ++w)
                    {
                        nonfinite |= (r[w] & 0x7F800000u) == 0x7F800000u;
                    }
                    if (nonfinite)
                    {
                        ++(off ? nonfinite_inactive : nonfinite_active);
                    }
                }
                if (inactive != 0)
                {
                    const auto it = s_init_lookup(header);
                    AME_LOG_WARN("d3d12_xs",
                                 "AME_BVH_CHECK: %s (vq %llu): header 0x%llX dword 0 = %08X now, the build list entry "
                                 "0x%llX gave %08X and holds %08X now; %u of %u records inactive at stride %u",
                                 kBvhKernels[role].name, static_cast<unsigned long long>(vq_id),
                                 static_cast<unsigned long long>(header), bvhRead32(header),
                                 static_cast<unsigned long long>(it.entry), it.flags,
                                 it.entry != 0 ? bvhRead32(it.entry + 16u) : 0u, inactive, count, stride);
                }
                if (nonfinite_active != 0 || nonfinite_inactive != 0)
                {
                    AME_LOG_WARN("d3d12_xs",
                                 "AME_BVH_CHECK: %s (vq %llu): header 0x%llX: %u active and %u inactive of %u records "
                                 "have a non-finite dword among the first 12",
                                 kBvhKernels[role].name, static_cast<unsigned long long>(vq_id),
                                 static_cast<unsigned long long>(header), nonfinite_active, nonfinite_inactive, count);
                    const char* dump_dir = bvhCheckDir();
                    if (dump_dir && stride == 128u)
                    {
                        char path[512];
                        std::snprintf(path, sizeof(path), "%s/keyrec_%llx_%u.bin", dump_dir,
                                      static_cast<unsigned long long>(header), count);
                        if (FILE* f = std::fopen(path, "wb"))
                        {
                            const auto raw = bvhRead(records, uint64_t{count} * stride / 4u);
                            const auto bounds = bvhRead(bvhRootVa(st, 4), 6);
                            const auto hdr = bvhRead(header, 32);
                            const uint32_t head[4] = {count, stride, static_cast<uint32_t>(raw.size()), 0};
                            std::fwrite(head, sizeof(head), 1, f);
                            std::fwrite(hdr.data(), 4, hdr.size(), f);
                            std::fwrite(bounds.data(), 4, bounds.size(), f);
                            std::fwrite(raw.data(), 4, raw.size(), f);
                            std::fclose(f);
                        }
                    }
                }
                BvhState& s = bvhState();
                std::lock_guard lock(s.mutex);
                std::array<float, 6> bounds{};
                if (const auto b = bvhRead(bvhRootVa(st, 4), 6); b.size() == 6)
                {
                    std::memcpy(bounds.data(), b.data(), sizeof(bounds));
                }
                s.key_inputs[header] = {records, stride, count, inactive, s.seq, bounds};
                if (s.key_inputs.size() > 4096)
                {
                    s.key_inputs.clear();
                }
            }
            return role;
        }
        const uint32_t leaves = bvhLeafCount(role, st, program);
        bvh_leaves = leaves;
        if (role == bvh_splits)
        {
            const auto c = bvhConstants(st, program);
            const uint64_t header =
                c.size() >= 2 ? (uint64_t{c[0]} | uint64_t{c[1]} << 32) & ((uint64_t{1} << 48) - 1u) : 0;
            BvhState& s = bvhState();
            std::lock_guard lock(s.mutex);
            if (const auto k = s.key_inputs.find(header); k != s.key_inputs.end())
            {
                uint32_t inactive = 0;
                for (uint32_t i = 0; i < k->second.count; ++i)
                {
                    inactive += bvhRead32(k->second.records + uint64_t{i} * k->second.stride + 60u) == 0 ? 1u : 0u;
                }
                if (k->second.inactive != 0 || inactive != 0)
                {
                    const auto& b = k->second.bounds;
                    AME_LOG_WARN("d3d12_xs",
                                 "AME_BVH_CHECK: header 0x%llX: %u of %u key-kernel input records (0x%llX, stride %u) "
                                 "inactive when the keys were made, %u now at the build (%u leaves), %llu dispatches "
                                 "later; key bounds (%g %g %g)-(%g %g %g)",
                                 static_cast<unsigned long long>(header), k->second.inactive, k->second.count,
                                 static_cast<unsigned long long>(k->second.records), k->second.stride, inactive,
                                 leaves, static_cast<unsigned long long>(s.seq - k->second.seq), b[0], b[1], b[2], b[3],
                                 b[4], b[5]);
                }
            }
        }
        if (leaves == 0 || leaves > kBvhMaxLeaves)
        {
            AME_LOG_WARN("d3d12_xs", "AME_BVH_CHECK: %s: leaf count %u not checked", kBvhKernels[role].name, leaves);
            return role;
        }
        if (role == bvh_splits)
        {
            // The Karras build links every leaf only when its keys (u2) are sorted.
            const auto keys = bvhRead(bvhRootVa(st, 2), leaves);
            uint32_t unsorted = 0;
            uint32_t first = UINT32_MAX;
            for (size_t i = 1; i < keys.size(); ++i)
            {
                if (keys[i] < keys[i - 1])
                {
                    first = std::min(first, static_cast<uint32_t>(i));
                    ++unsorted;
                }
            }
            {
                BvhState& s = bvhState();
                std::lock_guard lock(s.mutex);
                if (auto it = s.builds.find(bvhRootVa(st, 0)); it != s.builds.end())
                {
                    it->second.keys = keys;
                    it->second.records = bvhRead(bvhRootVa(st, 0), uint64_t{leaves} * 16u);
                }
            }
            const auto sentinels =
                static_cast<uint32_t>(std::count_if(keys.begin(), keys.end(), [](uint32_t k) { return (k >> 31) != 0; }));
            if (sentinels != 0)
            {
                AME_LOG_WARN("d3d12_xs", "AME_BVH_CHECK: %s (vq %llu): %u of %u keys have bit 31 set, parent 0x%llX",
                             kBvhKernels[role].name, static_cast<unsigned long long>(vq_id), sentinels, leaves,
                             static_cast<unsigned long long>(bvhRootVa(st, 0)));
                const char* dump_dir = bvhCheckDir();
                if (dump_dir)
                {
                    char path[512];
                    std::snprintf(path, sizeof(path), "%s/keys_%llx_%u.bin", dump_dir,
                                  static_cast<unsigned long long>(bvhRootVa(st, 0)), leaves);
                    if (FILE* f = std::fopen(path, "wb"))
                    {
                        const uint32_t head[4] = {leaves, bvh_check::internalCount(leaves),
                                                  static_cast<uint32_t>(keys.size()), 0};
                        std::fwrite(head, sizeof(head), 1, f);
                        std::fwrite(keys.data(), 4, keys.size(), f);
                        std::fclose(f);
                    }
                }
            }
            if (unsorted != 0 || keys.empty())
            {
                AME_LOG_WARN("d3d12_xs",
                             "AME_BVH_CHECK: %s (vq %llu): %u of %u keys out of order (first at %u%s), keys 0x%llX, "
                             "parent 0x%llX",
                             kBvhKernels[role].name, static_cast<unsigned long long>(vq_id), unsorted, leaves, first,
                             keys.empty() ? ", unreadable" : "", static_cast<unsigned long long>(bvhRootVa(st, 2)),
                             static_cast<unsigned long long>(bvhRootVa(st, 0)));
            }
            return role;
        }
        // Construct: u1 counters, u2 parent, u3 children. FindTreelets: u0 parent, u1 children, u2 counters.
        const bool construct = role == bvh_construct;
        const uint64_t counters_va = bvhRootVa(st, construct ? 1u : 2u);
        const uint64_t parent_va = bvhRootVa(st, construct ? 2u : 0u);
        const uint64_t children_va = bvhRootVa(st, construct ? 3u : 1u);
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
        // A climb from a leaf that never reaches the root, or over counters that are not zero, hangs the GPU; skip it
        // so the run goes on and the report says what the tree looked like. One-leaf trees are laid out differently.
        bvh_skip = leaves > 1 && (r.stuck_leaves != 0 || r.nonzero_counters != 0);
        {
            const auto b = s.builds.find(parent_va);
            const auto snap = b != s.builds.end() ? vk.indirectSnapshot(b->second.snapshot) : std::nullopt;
            const std::array<uint32_t, 4> built = snap.value_or(std::array<uint32_t, 4>{});
            const bool known = snap.has_value();
            const bool changed = known && built[3] != leaves;
            if (bvh_skip || changed)
            {
                const auto now = known ? bvhRead(b->second.header, 4) : std::vector<uint32_t>{};
                char seen[192] = "its build's header was not captured (AME_GPU_MARKERS=1 needed)";
                if (!known && b != s.builds.end() && b->second.snapshot != 0)
                {
                    std::snprintf(seen, sizeof(seen), "its build's header copy has not run");
                }
                if (known && now.size() == 4)
                {
                    std::snprintf(seen, sizeof(seen),
                                  "header 0x%llX dwords 0-3 at its build %08X %08X %08X %08X, now %08X %08X %08X %08X, "
                                  "%llu dispatches ago",
                                  static_cast<unsigned long long>(b->second.header), built[0], built[1], built[2],
                                  built[3], now[0], now[1], now[2], now[3],
                                  static_cast<unsigned long long>(s.seq - b->second.seq));
                }
                AME_LOG_WARN("d3d12_xs", "AME_BVH_CHECK: %s (vq %llu)%s: %s; %s", kBvhKernels[role].name,
                             static_cast<unsigned long long>(vq_id),
                             bvh_skip ? " skipped, it would not finish" : " leaf count changed since its build",
                             bvh_check::describe(r).c_str(), seen);
                // AME_BVH_CHECK_DIR: the build's keys and the tree as read now, for an offline rebuild.
                const char* dump_dir = bvhCheckDir();
                if (dump_dir && b != s.builds.end() && !b->second.keys.empty())
                {
                    char path[512];
                    std::snprintf(path, sizeof(path), "%s/bvh_%llx_%u.bin", dump_dir,
                                  static_cast<unsigned long long>(parent_va), leaves);
                    if (FILE* f = std::fopen(path, "wb"))
                    {
                        const uint32_t head[4] = {leaves, internal, static_cast<uint32_t>(b->second.keys.size()),
                                                  static_cast<uint32_t>(b->second.records.size())};
                        std::fwrite(head, sizeof(head), 1, f);
                        std::fwrite(b->second.keys.data(), 4, b->second.keys.size(), f);
                        std::fwrite(b->second.records.data(), 4, b->second.records.size(), f);
                        std::fwrite(parent.data(), 4, parent.size(), f);
                        std::fwrite(children.data(), 4, children.size(), f);
                        std::fclose(f);
                        AME_LOG_WARN("d3d12_xs", "AME_BVH_CHECK:   keys and tree written to %s", path);
                    }
                }
            }
        }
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
        if (role == bvh_init_headers && bvhCheckEnabled())
        {
            // After writeSet: the newest address table is the one this dispatch reads its raw addresses through.
            const uint32_t count = consts.empty() ? 0u : consts[0];
            const uint64_t list = bvhRootVa(st, 0);
            const auto words = bvhRead(list, uint64_t{std::min(count, 4096u)} * 10u);
            uint32_t uncovered = 0;
            uint64_t first_uncovered = 0;
            for (size_t i = 0; i + 10 <= words.size(); i += 10)
            {
                const uint64_t header = (uint64_t{words[i]} | uint64_t{words[i + 1]} << 32) & ((uint64_t{1} << 48) - 1u);
                if (header != 0 && !vk.addressTableCovers(header, 64))
                {
                    first_uncovered = first_uncovered ? first_uncovered : header;
                    ++uncovered;
                }
            }
            if (uncovered != 0)
            {
                // The D3D12 buffer that holds it, if any, and whether its import failed.
                uint64_t buf_va = 0;
                uint64_t buf_size = 0;
                bool buf_failed = false;
                {
                    std::lock_guard dl(dev.mutex);
                    for (const auto& [va, r] : dev.buffers)
                    {
                        if (va <= first_uncovered && first_uncovered < va + r.size)
                        {
                            buf_va = va;
                            buf_size = r.size;
                            buf_failed = r.import_failed;
                        }
                    }
                }
                const bool resolvable = vk.resolve(first_uncovered, 64).has_value();
                AME_LOG_WARN("d3d12_xs",
                             "AME_BVH_CHECK: %s (vq %llu): list 0x%llX: %u of %u headers are outside the newest address "
                             "table (first 0x%llX: buffer 0x%llX+0x%llX%s, %s); its stores to them would be dropped",
                             kBvhKernels[role].name, static_cast<unsigned long long>(vq_id),
                             static_cast<unsigned long long>(list), uncovered, count,
                             static_cast<unsigned long long>(first_uncovered), static_cast<unsigned long long>(buf_va),
                             static_cast<unsigned long long>(buf_size), buf_failed ? " whose import failed" : "",
                             resolvable ? "importable now" : "not importable");
            }
        }
        const bool thread_dims = c.op == Cmd::Kind::dispatch && (c.index & kDispatchFlagUseThreadDimensions) != 0u;
        BvhState& s = bvhState();
        std::lock_guard lock(s.mutex);
        const uint64_t seq = ++s.seq;
        if (role == bvh_reset_counters && consts.size() >= 3)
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
        m.open_queries = openQueryCount();
        if (c.op == Cmd::Kind::execute_indirect)
        {
            m.indirect_args = c.b;
            m.indirect_count = c.size;
            m.indirect_stride = reinterpret_cast<const CommandSignatureObj*>(c.a)->byte_stride;
            m.args = {c.count, 0, 0};
            m.indirect_snapshot = std::exchange(mark_snapshot, 0u);
        }
        m.bvh_roots = std::exchange(mark_bvh_roots, {});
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
            if (bvhRole(st.pso->program) >= 0)
            {
                uint64_t lo = UINT64_MAX;
                uint64_t hi = 0;
                for (uint32_t i = 0; i < 4; ++i)
                {
                    if (const uint64_t va = bvhRootVa(st, i); va != 0)
                    {
                        lo = std::min(lo, va);
                        hi = std::max(hi, va);
                    }
                }
                // Roots in different heaps (the finished tree lives apart from the scratch) would span them all.
                if (hi != 0 && hi - lo < (uint64_t{64} << 20))
                {
                    w.bvh_scratch = {lo, hi};
                }
            }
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
        cut();
    }

    // The readbacks of frame and trace dumps hold host memory until their submission completes, one per draw and
    // target: a whole G-buffer pass of them ran a title out of memory. Past AME_PRESENT_DUMP_READBACK_MIB the work so
    // far is submitted and waited for, and the draw readbacks are written and released.
    void Translation::boundReadbacks()
    {
        const uint64_t cap = ame::config().present.dump_readback_mib << 20;
        if (readback_bytes == 0 || readback_bytes < cap || !split_queue)
        {
            return;
        }
        VkQueueState& q = *split_queue;
        if (!cut())
        {
            return;
        }
        if (!vk.waitSubmitted(q, 10'000'000'000ull))
        {
            AME_LOG_WARN("d3d12_xs", "frame dump: a submission holding %llu MiB of readbacks did not complete in 10 s",
                         static_cast<unsigned long long>(readback_bytes >> 20));
            readback_bytes = 0;
            return;
        }
        if (!draw_readbacks.empty() && passDumps().armed.load(std::memory_order_acquire))
        {
            if (!dump_submission)
            {
                dump_submission = passDumps().submission.fetch_add(1);
            }
            writeDrawDumps(dump_dir, dump_frame, *dump_submission, draw_readbacks);
        }
        draw_readbacks.clear();
        readback_bytes = 0;
    }

    uint64_t Translation::submitPiece(VkQueueState& q)
    {
        // Query segments end with their command buffer: sum them into the heaps, and give the pools back once the
        // piece completes. Open queries go on in new segments (cut(), runStream()).
        flushQueries();
        predicate_buffer = VK_NULL_HANDLE;
        for (uint32_t s = 0; s < query_streams.size(); ++s)
        {
            if (const VkQueryPool pool = std::exchange(query_streams[s].pool, VK_NULL_HANDLE); pool != VK_NULL_HANDLE)
            {
                completions.push_back([d = &dev, s, pool] {
                    std::lock_guard lock(d->query_mutex);
                    d->query_segment_pools[s].push_back(pool);
                });
            }
        }
        // Make GPU writes visible to CPU reads of the guest pages once the fence/progress value is reached.
        fullBarrier(VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT);
        if (auto read_back = gpuProfileFinish(std::move(profile), cb))
        {
            completions.push_back(std::move(read_back));
        }
        vkEndCommandBuffer(cb);
        for (const auto& fn : std::exchange(before_submission, {}))
        {
            fn();
        }
        const VkCommandBuffer piece = cb;
        cb = VK_NULL_HANDLE;
        VkBackend& backend = vk;
        auto piece_arenas = std::exchange(arenas, {});
        // Noted after the submit, where the vector has moved into the completion.
        std::vector<VkDescriptorArena*> audited_arenas;
        if (backend.descriptorAudit())
        {
            audited_arenas = piece_arenas;
        }
        arena = nullptr;
        data_arena = nullptr;
        preprocess_arena = nullptr;
        bound_res_pool = 0;
        bound_smp_pool = 0;
        auto piece_completions = std::exchange(completions, {});
        readback_bytes = 0;
        for (const auto& rb : draw_readbacks)
        {
            readback_bytes += rb->bytes;
        }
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
        if (!audited_arenas.empty())
        {
            backend.noteArenasSubmitted(audited_arenas, q, value);
        }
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
        openQuerySegments();
        if (exec_state && exec_state->predicate_va != 0)
        {
            reducePredicate();
        }
        return true;
    }

    // Wait32/64BitValueX: evaluate guard rules 1-5 (pass, chain onto a known producer VQ's timeline semaphore,
    // or pause translation and park only this D3D12 VQ on its executor thread).
    void Translation::waitValue(const Cmd& c)
    {
        sync_interval = VkImageCache::newSyncInterval();
        const MemoryWait w{.va = c.a, .bytes = c.count, .func = c.index, .reference = c.b, .mask = c.size};
        const WaitResolution res = resolveMemoryWait(vk, vq_id, *split_queue, w);
        if (res.action == WaitResolution::Action::pass)
        {
            if (res.memory_passed && dev.images)
            {
                // The title may have written what follows and then the value: the guest writes the translation
                // reads must be as new as its start, not only as its ExecuteCommandLists.
                // Descriptor heap writes too: the heaps are scanned again by the next sync of each.
                if (dev.images->harvestSinceTranslationStart() && dev.bindless)
                {
                    bindless_sync_token = dev.bindless->nextSyncToken();
                }
            }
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
        const bool enabled = ame::config().debug.trace_root_tables;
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
        VkShaderEXT shader = (pso && pso->compute_shader) ? pso->compute_shader->handle() : VK_NULL_HANDLE;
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
        if (std::exchange(bvh_skip, false))
        {
            return;
        }
        if (mark_queue && !whiten && bvhRole(pso->program) >= 0)
        {
            for (uint32_t i = 0; i < mark_bvh_roots.size(); ++i)
            {
                mark_bvh_roots[i] = bvhRootVa(st, i);
            }
        }
        barrier_before_dispatch = barrier_since_dispatch;
        barrier_since_dispatch = false;
        ops_before_dispatch = std::move(ops_since_dispatch);
        ops_since_dispatch.clear();
        endRendering();
        const uint32_t max_dword = maxUserDataDword(pso->program);
        const bool has_spill = max_dword > kUserDataDwords;
        std::vector<uint32_t> full_user(std::max(max_dword, kUserDataDwords), 0u);
        userData(st, st.compute, pso->program, full_user.data(), static_cast<uint32_t>(full_user.size()));
        const ImageLockSite lock_site(GpuProfileCpu::image_held_dispatch);
        std::unique_lock il(dev.images->mutex());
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
            // completes this submission (P9). Nothing cuts between here and the dispatch, and no work in flight
            // uses these bytes, so the host write is all the dispatch needs: vkQueueSubmit2 of this piece makes it
            // visible, as it does every other guest write the GPU reads.
            if (const auto [spill_ptr, va] = allocateSpill(spill_bytes); spill_ptr != nullptr)
            {
                spill_va = va;
                std::memcpy(spill_ptr, full_user.data() + kUserDataDwords, spill_bytes);
                full_user[0] = static_cast<uint32_t>(spill_va);
                full_user[1] = static_cast<uint32_t>(spill_va >> 32);
            }
        }
        if (log_draws)
        {
            // Names the program whose storage images the next "storage image" lines list.
            AME_LOG_INFO("d3d12_xs", "draw log: dispatch CS %016llx %s %ux%ux%u",
                         static_cast<unsigned long long>(shader::programCodeHash(pso->program.code)),
                         c.op == Cmd::Kind::dispatch ? "direct" : "indirect", c.xyz[0], c.xyz[1], c.xyz[2]);
        }
        uint64_t trace_hash = 0;
        const std::optional<TraceDecision> trace = traceDispatch(pso->program, trace_hash);
        const std::optional<uint32_t> trace_ordinal =
            trace ? std::optional<uint32_t>(trace->ordinal) : std::nullopt;
        trace_dispatch = trace_ordinal.has_value();
        traced_images.clear();
        traced_buffers.clear();
        VkDeviceSize offset = 0;
        std::vector<RootRange> dispatch_roots;
        root_ranges = bvh_role >= 0 || trace_ordinal ? &dispatch_roots : nullptr;
        class_bindings = pso->class_bindings;
        image_classes = {};
        const bool set_written = writeSet(st, st.compute, pso->program, pso->plan, pso->set_layout_size,
                                          pso->set_layout_size, pso->binding_offsets, pso->binding_counts, offset);
        class_bindings = 0;
        root_ranges = nullptr;
        if (bvh_role >= 0)
        {
            bvhAfter(bvh_role, st, c, pso->program, dispatch_roots);
        }
        trace_dispatch = false;
        if (!set_written)
        {
            return;
        }
        if (!image_classes.empty())
        {
            const std::shared_ptr<ShaderVariant> variant = computeShaderVariant(dev, *pso, image_classes);
            // Debug traces and BVH bookkeeping above ran for this dispatch already: those wait here instead.
            if (!variant->build->ready() && variant_pause_ok && bvh_role < 0 && !trace_ordinal)
            {
                pending.clear();
                written.clear();
                paused_compile = variant->build;
                return;
            }
            shader = variant->build->get();
            if (shader == VK_NULL_HANDLE)
            {
                static std::atomic<bool> logged{false};
                logOnce(logged, "Dispatch skipped: CS %016llx has no variant for its image classes",
                        static_cast<unsigned long long>(pso->code_hash));
                return;
            }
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
            // Where its buffers are: root descriptors (bound to the end of their allocation) and V#s.
            for (const RootRange& r : dispatch_roots)
            {
                char part[64];
                std::snprintf(part, sizeof(part), " root%u %011llx+%llx", r.user_data_dword,
                              static_cast<unsigned long long>(r.va), static_cast<unsigned long long>(r.range));
                desc += part;
            }
            for (const BufferDescriptor& bd : traced_buffers)
            {
                char part[64];
                std::snprintf(part, sizeof(part), " buf %011llx+%llx f%u s%u", static_cast<unsigned long long>(bd.va),
                              static_cast<unsigned long long>(bd.bytes), bd.format, bd.stride);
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
            const float v = ame::config().debug.white_value;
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
                dev.images->referenced(cb, *img);
            }
            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
            static std::atomic<bool> logged{false};
            logOnce(logged, "AME_WHITE_PROGRAMS: first dispatch cleared instead of run (%zu images)", targets.size());
            return;
        }
        flushPending();
        // The rest records the dispatch and the traced copies: the images it uses were taken, and stay alive until
        // its submission (retired ones go after the next frame's marks), and their handles and descriptions do not
        // change.
        il.unlock();
        std::optional<GeneratedIndirect> generated;
        if (c.op == Cmd::Kind::execute_indirect &&
            needsGeneratedCommands(*reinterpret_cast<const CommandSignatureObj*>(c.a), c))
        {
            // Recorded before the program's descriptor offsets and push constants: the expansion binds its own.
            generated = prepareGeneratedCommands(st, c, true);
            if (!generated)
            {
                return;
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

        if (c.op == Cmd::Kind::dispatch)
        {
            // The console takes any count (a 72512x1x1 DispatchX is fine); the device's limits may be lower.
            const std::array<uint32_t, 3>& limit = vk.maxComputeWorkGroupCount();
            if (gx > limit[0] || gy > limit[1] || gz > limit[2])
            {
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true))
                {
                    AME_LOG_WARN("d3d12_xs", "Dispatch skipped: %ux%ux%u groups exceed the device's limits %ux%ux%u",
                                 gx, gy, gz, limit[0], limit[1], limit[2]);
                }
                return;
            }
        }
        vkCmdPushConstants(cb, pso->pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           kComputePushDwords * sizeof(uint32_t), push_data.data());
        const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
        vk.vkCmdBindShadersEXT(cb, 1, &stage, &shader);
        // Traced buffers are copied right before and after the dispatch: buffers a frame reuses (argument and
        // culling rings) hold other contents by the time the submission completes.
        struct TracedBuffer
        {
            uint64_t va{0};
            uint64_t bytes{0};
            std::shared_ptr<ImageReadback> before{};
            std::shared_ptr<ImageReadback> after{};
        };
        std::vector<TracedBuffer> buffer_dumps;
        if (trace && trace->dump && !trace->all)
        {
            std::vector<std::pair<uint64_t, uint64_t>> ranges;
            for (const BufferDescriptor& bd : std::exchange(traced_buffers, {}))
            {
                ranges.emplace_back(bd.va, bd.bytes);
            }
            if (c.op == Cmd::Kind::execute_indirect)
            {
                ranges.emplace_back(c.b, sizeof(DispatchArguments));
            }
            std::sort(ranges.begin(), ranges.end());
            ranges.erase(std::unique(ranges.begin(), ranges.end()), ranges.end());
            for (const auto& [va, bytes] : ranges)
            {
                TracedBuffer& t = buffer_dumps.emplace_back(TracedBuffer{va, bytes});
                const uint64_t copied = std::min<uint64_t>(bytes, kTracedBufferBytes) & ~uint64_t{3};
                if (auto r = vk.resolve(va, copied); r && copied != 0)
                {
                    t.before = recordBufferReadback(vk, cb, r->buffer, r->offset, copied);
                    readback_bytes += t.before ? t.before->bytes : 0u;
                }
            }
        }
        if (generated)
        {
            const Predicated predicated{*this};
            executeGeneratedCommands(*generated, std::span(&shader, 1), VK_SHADER_STAGE_COMPUTE_BIT);
        }
        else if (c.op == Cmd::Kind::execute_indirect)
        {
            if (auto args = vk.resolve(c.b, sizeof(DispatchArguments)))
            {
                const Predicated predicated{*this};
                vkCmdDispatchIndirect(cb, args->buffer, args->offset);
            }
        }
        else
        {
            mark_args = {gx, gy, gz};
            const Predicated predicated{*this};
            vkCmdDispatch(cb, gx, gy, gz);
        }
        if (!buffer_dumps.empty())
        {
            for (TracedBuffer& t : buffer_dumps)
            {
                if (!t.before)
                {
                    continue;
                }
                if (auto r = vk.resolve(t.va, t.before->width))
                {
                    t.after = recordBufferReadback(vk, cb, r->buffer, r->offset, t.before->width);
                    readback_bytes += t.after ? t.after->bytes : 0u;
                }
            }
            char name[96];
            std::snprintf(name, sizeof(name), "%016llx_n%03u_buffers.txt", static_cast<unsigned long long>(trace_hash),
                          *trace_ordinal);
            completions.push_back([buffer_dumps, path = std::filesystem::path(traceDump().dir) / name] {
                std::error_code ec;
                std::filesystem::create_directories(path.parent_path(), ec);
                FILE* f = std::fopen(path.string().c_str(), "w");
                if (!f)
                {
                    return;
                }
                for (const TracedBuffer& t : buffer_dumps)
                {
                    std::fprintf(f, "buffer %llx bytes %llu%s\n", static_cast<unsigned long long>(t.va),
                                 static_cast<unsigned long long>(t.bytes), t.before ? "" : " (not copied)");
                    for (const auto& [rb, when] : {std::pair{t.before.get(), "before"}, {t.after.get(), "after"}})
                    {
                        if (!rb || !rb->mapped)
                        {
                            continue;
                        }
                        std::fprintf(f, "%s\n", when);
                        const auto* words = static_cast<const uint32_t*>(rb->mapped);
                        for (size_t i = 0; i < rb->width / 4u; ++i)
                        {
                            std::fprintf(f, "%08x%c", words[i], (i % 8u) == 7u ? '\n' : ' ');
                        }
                        std::fprintf(f, "\n");
                    }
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
                readback_bytes += rb->bytes;
                char name[128];
                std::snprintf(name, sizeof(name), "%016llx_n%03u_%s_%011llx_%ux%u_f%d_m%u.png",
                              static_cast<unsigned long long>(trace_hash), *trace_ordinal,
                              std::find(written.begin(), written.end(), img) != written.end() ? "uav" : "srv",
                              static_cast<unsigned long long>(d.va), d.width, d.height, d.format, mip);
                completions.push_back([rb, path = std::filesystem::path(traceDump().dir) / name] {
                    std::error_code ec;
                    std::filesystem::create_directories(path.parent_path(), ec);
                    writeRawTexels(path, *rb);
                    writeDump(path, finishReadback(*rb), "traced dispatch image");
                });
            }
        }
    }

    void Translation::writeValue(const Cmd& c)
    {
        auto dst = vk.resolve(c.a, c.count);
        const auto point = static_cast<WriteValuePoint>(c.xyz[0]);
        const bool timestamp = (c.index & (kWriteValueGpuTimestamp | kWriteValueSystemTimestamp)) != 0;
        // A 32-bit value at the top of the pipe or the end of a shader stage is a buffer marker at that stage: like
        // the console's WRITE_DATA / end-of-shader RELEASE_MEM it waits for nothing else and leaves rendering open.
        // The submission's closing host barrier (submitPiece) makes it visible to guest memory readers.
        VkPipelineStageFlags2 marker_stage = VK_PIPELINE_STAGE_2_NONE;
        switch (point)
        {
        case WriteValuePoint::top_of_pipe: marker_stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT; break;
        case WriteValuePoint::bottom_of_compute_shader: marker_stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT; break;
        case WriteValuePoint::bottom_of_pixel_shader: marker_stage = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT; break;
        case WriteValuePoint::bottom_of_pipe: break;
        }
        const bool marker =
            dst && c.count == 4 && marker_stage != VK_PIPELINE_STAGE_2_NONE &&
            vk.writeBufferMarker2(cb, marker_stage, dst->buffer, dst->offset, static_cast<uint32_t>(c.b));
        if (!marker && (dst || point == WriteValuePoint::bottom_of_pipe))
        {
            switch (point)
            {
            case WriteValuePoint::bottom_of_pipe:
                // RELEASE_MEM at end of pipe: after all preceding work.
                fullBarrier(VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                break;
            case WriteValuePoint::top_of_pipe:
                // No dependency on preceding work. The CP executes WRITE_DATA packets in order, so this write still
                // lands after earlier transfer writes (an earlier write to the same word).
                endRendering();
                orderCopies();
                break;
            case WriteValuePoint::bottom_of_compute_shader:
            case WriteValuePoint::bottom_of_pixel_shader: {
                // CS_DONE / PS_DONE: after the preceding shader waves of that stage (and, as above, earlier transfer
                // writes), not after colour / depth output.
                endRendering();
                VkMemoryBarrier2 mb{};
                mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                mb.srcStageMask = marker_stage | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
                mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
                mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                VkDependencyInfo di{};
                di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                di.memoryBarrierCount = 1;
                di.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(cb, &di);
                copies_written = true;
                break;
            }
            }
        }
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
        if (marker)
        {
            return;
        }
        uint32_t q = 0;
        VkQueryPool pool = timestamp ? timestampPool(dev, q) : VK_NULL_HANDLE;
        if (pool != VK_NULL_HANDLE)
        {
            vkCmdResetQueryPool(cb, pool, q, 1);
            vkCmdWriteTimestamp2(cb,
                                 point == WriteValuePoint::top_of_pipe ? VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT
                                                                       : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 pool, q);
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
        if (point == WriteValuePoint::bottom_of_pipe)
        {
            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_HOST_BIT,
                                VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT);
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
        if (log_draws)
        {
            AME_LOG_INFO("d3d12_xs", "draw log: copy memory %011llx -> %011llx +%llx",
                         static_cast<unsigned long long>(c.b), static_cast<unsigned long long>(c.a),
                         static_cast<unsigned long long>(c.size));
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
        const ImageLockSite lock_site(GpuProfileCpu::image_held_copy);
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
            }
            return e;
        };
        auto prepare = [&](const Endpoint& e, uint32_t overwritten_levels) {
            if (e.image && dev.images->needsPrepare(*e.image, true))
            {
                // As in flushPending: earlier work may still use the image or write its guest memory.
                recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
                dev.images->prepare(cb, *e.image, true, &completions, overwritten_levels);
            }
        };
        Endpoint src = open(p.src, true);
        Endpoint dst = open(p.dst, false);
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
        prepare(src, 0);
        // The destination's previous contents are loaded unless the copy overwrites its whole level: every texel
        // of the level's only layer and its only aspect, from a source that resolved.
        const bool whole_level = dst.image && (src.image || src.buffer) &&
                                 dst.image->aspects == VK_IMAGE_ASPECT_COLOR_BIT && dst.image->desc.layers == 1u &&
                                 dst_offset.x == 0 && dst_offset.y == 0 && dst_offset.z == 0 &&
                                 extent.width == dst_max.width && extent.height == dst_max.height &&
                                 extent.depth == dst_max.depth;
        prepare(dst, whole_level ? 1u << dst.mip : 0u);
        // Shader stores to a depth/stencil endpoint's planes are newer than it: the copy goes through what holds
        // the newest data and may be copied on this queue (VkImageCache::copyThrough).
        auto through = [&](Endpoint& e, bool write, bool to_plane) {
            if (!e.image)
            {
                return;
            }
            VkGuestImage& img =
                dev.images->copyThrough(cb, *e.image, e.aspect, queueHasGraphics(), write, to_plane, completions,
                                        queuePoint());
            if (&img != e.image)
            {
                e.image = &img;
                e.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
            }
        };
        through(dst, true, false);
        through(src, false, dst.image && dst.image->plane_of);
        for (const Endpoint* e : {&src, &dst})
        {
            if (e->image)
            {
                dev.images->referenced(cb, *e->image);
            }
        }

        recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
        copies_written = true;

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
            if (log_draws)
            {
                AME_LOG_INFO("d3d12_xs", "draw log: copy image %011llx f%d -> %011llx f%d mip %u layer %u %ux%u",
                             static_cast<unsigned long long>(src.image->desc.va), src.image->desc.format,
                             static_cast<unsigned long long>(dst.image->desc.va), dst.image->desc.format, dst.mip,
                             dst.layer, extent.width, extent.height);
            }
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
            dev.images->copied(*dst.image, queuePoint(), &completions);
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
            dev.images->copied(*dst.image, queuePoint(), &completions);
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
        exec_state = &st;
        if (start_cmd == 0 && is_start && !minimal_state)
        {
            dropOpenQueries(st);
            st = {};
        }
        // A list resumed after a memory wait inside a query counts on in new segments, and under SetPredication
        // reads its predicate again.
        openQuerySegments();
        if (st.predicate_va != 0 && predicate_buffer == VK_NULL_HANDLE)
        {
            reducePredicate();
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
            if (paused_compile)
            {
                endRendering();
                return ci;
            }
            // Proposal §3 Rule 3: cut after value writes to non-monotonically watched addresses so segment
            // completion matches the intermediate value landing, and after writes other queues wait on so their
            // waits chain onto the submitted write instead of parking until the rest of the batch is translated.
            if (c.op == Cmd::Kind::write_value && (ci + 1 < stream.commands.size() || lists_follow) &&
                cutsAfterWrite(c.a, vq_id))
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
        if (st.predicate_va != 0)
        {
            switch (c.op)
            {
            case Cmd::Kind::copy_buffer:
            case Cmd::Kind::copy_texture:
            case Cmd::Kind::blit_texture:
            case Cmd::Kind::clear_rtv:
            case Cmd::Kind::clear_dsv:
            case Cmd::Kind::clear_uav: {
                // D3D12 predicates copies and clears too; conditional rendering covers draws and dispatches only.
                static std::atomic<bool> logged{false};
                logOnce(logged, "command kind %u under SetPredication runs unpredicated", static_cast<unsigned>(c.op));
                break;
            }
            default: break;
            }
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
            const TextureBlitResult r =
                executeTextureBlit(dev, cb, queueHasGraphics(), payload<TextureBlitPayload>(list, c, 1)[0],
                                   completions, queuePoint());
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
        case Cmd::Kind::set_predication: setPredication(c, st); break;
        case Cmd::Kind::build_as: buildAccelerationStructures(c, list); break;
        case Cmd::Kind::copy_as: copyAccelerationStructure(c); break;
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
        case Cmd::Kind::build_as:
        case Cmd::Kind::copy_as:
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
        case Cmd::Kind::execute_indirect:
            boundReadbacks();
            maybeSplit();
            break;
        default: break;
        }
    }
} // namespace ame::xbox::d3d12
