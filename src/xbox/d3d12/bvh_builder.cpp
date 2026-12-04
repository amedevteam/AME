// HLE of XboxBvhBuilder.dll: logging of the builder calls, call-through to the DLL the title shipped, and the
// native builder (native_rt.cpp) behind AME_RT_NATIVE.

#include "xbox/d3d12/bvh_builder.hpp"

#include "common/config.hpp"
#include "common/log.hpp"
#include "shader/xdxr.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/native_rt.hpp"
#include "xbox/hle_modules.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace ame::xbox::d3d12::bvh_builder
{
    Settings settings() noexcept
    {
        Settings out{};
        out.native = config().vk.rt_native;
        if (const uint32_t n = config().debug.bvh_log; n != 0u)
        {
            out.log = true;
            out.log_details = n > 1u ? n : 32u;
        }
        return out;
    }

    namespace
    {
        namespace x = shader::xdxr;

        // The exports in ordinal order (MSVC numbers them by sorted decorated name).
        enum Export : uint32_t
        {
            kCtor,
            kDtor,
            kBuild,
            kBuildBatched2X,
            kCopy,
            kCpuValidateResultX,
            kPrebuildInfo,
            kRehydrateBatched2X,
            kRehydrateBatchedX,
            kRehydrateX,
            kSet64BitMortonCodes,
            kValidateRehydrateDesc,
            kExportCount,
        };

        constexpr std::array<const char*, kExportCount> kExportNames{{
            "??0XboxBvhBuilder@@QEAA@PEAUID3D12Device11@@_N@Z",
            "??1XboxBvhBuilder@@QEAA@XZ",
            "?BuildRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_"
            "RAYTRACING_ACCELERATION_STRUCTURE_DESC@@IPEBUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC@@@Z",
            "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12"
            "XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z",
            "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_"
            "RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z",
            "?CpuValidateResultX@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@PEBUD3D12_BUILD_RAYTRACING_"
            "ACCELERATION_STRUCTURE_DESC@@@Z",
            "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_"
            "STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z",
            "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D"
            "12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z",
            "?RehydrateRaytracingAccelerationStructureBatchedX@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D1"
            "2_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@@Z",
            "?RehydrateRaytracingAccelerationStructureX@XboxBvhBuilder@@QEAAJPEAUID3D12Device11@@PEBUD3D12_BUILD_RAYTRACING_"
            "ACCELERATION_STRUCTURE_DESC@@@Z",
            "?Set64BitMortonCodes@XboxBvhBuilder@@QEAAX_N@Z",
            "?ValidateRehydrateAccelerationStructureBuildDesc@XboxBvhBuilder@@QEAAJPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_"
            "STRUCTURE_DESC@@@Z",
        }};

        // The XboxBvhBuilder object the title allocates (0x18 bytes); the shipped DLL keeps its three pointers there.
        struct BuilderObject
        {
            uint64_t words[3];
        };

        using CtorFn = BuilderObject*(AME_WINABI*)(BuilderObject*, void*, bool);
        using DtorFn = void(AME_WINABI*)(BuilderObject*);
        using BuildFn = void(AME_WINABI*)(BuilderObject*, void*, const BuildRaytracingAccelerationStructureDesc*,
                                          uint32_t, const RaytracingPostbuildInfoDesc*);
        using Batched2XFn = void(AME_WINABI*)(BuilderObject*, void*, uint32_t,
                                              const BuildRaytracingAccelerationStructureBatchedDesc2*);
        using CopyFn = void(AME_WINABI*)(BuilderObject*, void*, GpuVa, GpuVa, uint32_t);
        using CpuValidateFn = void(AME_WINABI*)(BuilderObject*, void*, const BuildRaytracingAccelerationStructureDesc*);
        using PrebuildFn = void(AME_WINABI*)(BuilderObject*, const BuildRaytracingAccelerationStructureInputs*,
                                             const XdxrStreamDesc*, RaytracingPrebuildInfo*);
        using Rehydrate2XFn = Hresult(AME_WINABI*)(BuilderObject*, void*, uint32_t,
                                                   const BuildRaytracingAccelerationStructureDesc*, const uint64_t*);
        using RehydrateXBatchedFn = Hresult(AME_WINABI*)(BuilderObject*, void*, uint32_t,
                                                         const BuildRaytracingAccelerationStructureDesc*);
        using RehydrateXFn = Hresult(AME_WINABI*)(BuilderObject*, void*, const BuildRaytracingAccelerationStructureDesc*);
        using Set64Fn = void(AME_WINABI*)(BuilderObject*, bool);
        using ValidateFn = Hresult(AME_WINABI*)(BuilderObject*, const BuildRaytracingAccelerationStructureDesc*);
        using LoadLibraryExWFn = uint64_t(AME_WINABI*)(const char16_t* name, uint64_t file, uint32_t flags);

        // The shipped DLL's export `e`, loading the package copy under its alias on first use; 0 when unavailable.
        uint64_t original(Export e)
        {
            static const std::array<uint64_t, kExportCount> fns = [] {
                std::array<uint64_t, kExportCount> out{};
                const auto& env = environment();
                if (!env.resolve_guest_export)
                {
                    return out;
                }
                if (!env.resolve_guest_export(kOriginalAlias, kExportNames[kCtor]))
                {
                    const uint64_t load = env.resolve_guest_export("kernelbase.dll", "LoadLibraryExW");
                    std::u16string name;
                    for (const char* c = kOriginalAlias; *c; ++c) name.push_back(static_cast<char16_t>(*c));
                    if (load)
                    {
                        callGuest(reinterpret_cast<LoadLibraryExWFn>(load), name.c_str(), uint64_t{0}, 0u);
                    }
                }
                for (uint32_t i = 0; i < kExportCount; ++i)
                {
                    out[i] = env.resolve_guest_export(kOriginalAlias, kExportNames[i]);
                }
                if (!out[kCtor])
                {
                    AME_LOG_ERROR("bvh", "the shipped %s is not loadable as %s: builder calls are dropped", kDllName,
                                  kOriginalAlias);
                }
                return out;
            }();
            return fns[e];
        }

        template <class Fn, class... A>
        auto callOriginal(Export e, A... args)
        {
            const auto fn = reinterpret_cast<Fn>(original(e));
            using R = decltype(fn(args...));
            if (!fn)
            {
                return R{};
            }
            return callGuest(fn, args...);
        }

        // Decided when the title constructs its builder: from then on every call is native or every call goes to
        // the shipped DLL, whose objects the native path never creates.
        std::atomic<bool> g_native{false};

        bool native() noexcept
        {
            return g_native.load(std::memory_order_relaxed);
        }

        // ---- AME_BVH_LOG ----

        struct Counters
        {
            uint64_t calls[kExportCount]{};
            uint64_t blas_builds{0};
            uint64_t blas_updates{0};
            uint64_t blas_triangles{0};
            uint64_t blas_procedural{0}; // AABB geometries
            // Triangles of builds and rehydrates in geometries flagged OPAQUE, and TLAS instances forcing the
            // opacity either way: a lifted traversal's any-hit code runs for each non-opaque candidate.
            uint64_t opaque_triangles{0};
            uint64_t instances_force_opaque{0};
            uint64_t instances_force_non_opaque{0};
            uint64_t tlas_builds{0};
            uint64_t tlas_instances{0};
            uint64_t rehydrates{0};
            uint64_t rehydrate_triangles{0};
            uint64_t copies_compact{0};
            uint64_t copies_other{0};
            uint64_t postbuild[5]{}; // compacted, visualization, serialization, current size, other
            uint64_t instances_unbuilt_blas{0}; // TLAS instances whose BLAS no intercepted call produced
            uint64_t unbuilt_blas_with_header{0}; // distinct such BLASes with an XDXR bottom-level header there
        };

        struct LogState
        {
            std::mutex mutex{};
            Counters total{};
            Counters since{};
            std::chrono::steady_clock::time_point last_summary{std::chrono::steady_clock::now()};
            // Destinations of builds, rehydrates and copies: the BLASes the builder knows.
            std::unordered_set<uint64_t> produced{};
            std::unordered_set<uint64_t> unbuilt{};
        };

        LogState& logState()
        {
            static LogState s;
            return s;
        }

        void add(Counters& to, const Counters& from)
        {
            for (uint32_t i = 0; i < kExportCount; ++i) to.calls[i] += from.calls[i];
            to.blas_builds += from.blas_builds;
            to.blas_updates += from.blas_updates;
            to.blas_triangles += from.blas_triangles;
            to.blas_procedural += from.blas_procedural;
            to.opaque_triangles += from.opaque_triangles;
            to.instances_force_opaque += from.instances_force_opaque;
            to.instances_force_non_opaque += from.instances_force_non_opaque;
            to.tlas_builds += from.tlas_builds;
            to.tlas_instances += from.tlas_instances;
            to.rehydrates += from.rehydrates;
            to.rehydrate_triangles += from.rehydrate_triangles;
            to.copies_compact += from.copies_compact;
            to.copies_other += from.copies_other;
            for (uint32_t i = 0; i < 5; ++i) to.postbuild[i] += from.postbuild[i];
            to.instances_unbuilt_blas += from.instances_unbuilt_blas;
            to.unbuilt_blas_with_header += from.unbuilt_blas_with_header;
        }

        std::string describe(const Counters& c)
        {
            char buf[768];
            std::snprintf(buf, sizeof(buf),
                          "BLAS builds %" PRIu64 " (updates %" PRIu64 ", %" PRIu64 " triangles, %" PRIu64
                          " AABB geometries), TLAS builds %" PRIu64 " (%" PRIu64 " instances, %" PRIu64
                          " over a BLAS no call built; %" PRIu64 " such BLASes hold an XDXR BLAS header; %" PRIu64
                          " force opaque, %" PRIu64 " force non-opaque), rehydrates %" PRIu64 " (%" PRIu64
                          " triangles; %" PRIu64 " triangles of builds and rehydrates opaque), copies COMPACT %" PRIu64
                          " other %" PRIu64 ", postbuild compacted %" PRIu64 " serialization %" PRIu64
                          " current %" PRIu64 " other %" PRIu64 ", prebuild %" PRIu64,
                          c.blas_builds, c.blas_updates, c.blas_triangles, c.blas_procedural, c.tlas_builds,
                          c.tlas_instances, c.instances_unbuilt_blas, c.unbuilt_blas_with_header,
                          c.instances_force_opaque, c.instances_force_non_opaque, c.rehydrates, c.rehydrate_triangles,
                          c.opaque_triangles, c.copies_compact, c.copies_other, c.postbuild[0], c.postbuild[2],
                          c.postbuild[3], c.postbuild[1] + c.postbuild[4], c.calls[kPrebuildInfo]);
            return buf;
        }

        // Called with the state locked after a call's counters went into `since`.
        void maybeSummarizeLocked(LogState& s, bool force)
        {
            const auto now = std::chrono::steady_clock::now();
            if (!force && now - s.last_summary < std::chrono::seconds(10))
            {
                return;
            }
            const double secs = std::chrono::duration<double>(now - s.last_summary).count();
            s.last_summary = now;
            add(s.total, s.since);
            AME_LOG_INFO("bvh", "last %.1f s: %s", secs, describe(s.since).c_str());
            AME_LOG_INFO("bvh", "total: %s", describe(s.total).c_str());
            s.since = Counters{};
            if (native())
            {
                // As executed, which lags the calls above by the submissions in flight.
                const native_rt::ExecStats e = native_rt::takeStats();
                AME_LOG_INFO("bvh",
                             "native last %.1f s: BLAS full builds %" PRIu64 " (%" PRIu64 " triangles), refits %" PRIu64
                             " (%" PRIu64 " triangles), PERFORM_UPDATE built in full %" PRIu64 ", TLAS builds %" PRIu64
                             " (%" PRIu64 " instances), COMPACT copies %" PRIu64 ", structures created %" PRIu64,
                             secs, e.blas_builds, e.blas_build_triangles, e.blas_refits, e.blas_refit_triangles,
                             e.update_fallbacks, e.tlas_builds, e.tlas_instances, e.compact_copies, e.structures_created);
            }
        }

        bool detailed(Export e)
        {
            const Settings& st = settings();
            return st.log && logState().since.calls[e] + logState().total.calls[e] <= st.log_details;
        }

        const char* flagNames(uint32_t flags, char* buf, size_t size)
        {
            buf[0] = '\0';
            const std::pair<uint32_t, const char*> names[] = {
                {kRaytracingBuildFlagAllowUpdate, "update"},       {kRaytracingBuildFlagAllowCompaction, "compact"},
                {kRaytracingBuildFlagPreferFastTrace, "trace"},    {kRaytracingBuildFlagPreferFastBuild, "build"},
                {kRaytracingBuildFlagMinimizeMemory, "minmem"},    {kRaytracingBuildFlagPerformUpdate, "PERFORM_UPDATE"},
                {kRaytracingBuildFlagXboxDehydrate, "dehydrate"},
            };
            size_t at = 0;
            for (const auto& [bit, name] : names)
            {
                if ((flags & bit) != 0 && at < size)
                {
                    at += static_cast<size_t>(std::snprintf(buf + at, size - at, "%s%s", at ? "|" : "", name));
                }
            }
            return buf;
        }

        const RaytracingGeometryDesc* geometryAt(const BuildRaytracingAccelerationStructureInputs& in, uint32_t i)
        {
            if (in.descs_layout == kElementsLayoutArrayOfPointers)
            {
                return reinterpret_cast<const RaytracingGeometryDesc* const*>(in.descs)[i];
            }
            return reinterpret_cast<const RaytracingGeometryDesc*>(in.descs) + i;
        }

        // Triangles and AABB geometries of a BLAS's inputs.
        std::pair<uint64_t, uint64_t> countPrimitives(const BuildRaytracingAccelerationStructureInputs& in)
        {
            uint64_t tris = 0, aabbs = 0;
            for (uint32_t i = 0; in.descs != 0 && i < in.num_descs; ++i)
            {
                const RaytracingGeometryDesc* g = geometryAt(in, i);
                if (g->type == kRaytracingGeometryTypeTriangles)
                {
                    tris += native_rt::triangleCount(*g);
                }
                else
                {
                    ++aabbs;
                }
            }
            return {tris, aabbs};
        }

        uint64_t opaqueTriangles(const BuildRaytracingAccelerationStructureInputs& in)
        {
            uint64_t tris = 0;
            for (uint32_t i = 0; in.descs != 0 && i < in.num_descs; ++i)
            {
                const RaytracingGeometryDesc* g = geometryAt(in, i);
                if (g->type == kRaytracingGeometryTypeTriangles && (g->flags & kRaytracingGeometryFlagOpaque) != 0)
                {
                    tris += native_rt::triangleCount(*g);
                }
            }
            return tris;
        }

        // Indexed geometries whose index data, as the CPU sees it now, names vertices past VertexCount: their
        // triangles come out inactive natively (native_as.comp). The desc is printed as given.
        void logIndicesPastVertexCount(const BuildRaytracingAccelerationStructureDesc& d)
        {
            const auto& in = d.inputs;
            std::vector<uint32_t> indices;
            for (uint32_t i = 0; in.descs != 0 && i < in.num_descs; ++i)
            {
                const RaytracingGeometryDesc& g = *geometryAt(in, i);
                const auto& t = g.triangles;
                const uint32_t tris = native_rt::triangleCount(g);
                if (native_rt::indexEncoding(t.index_format) == native_rt::IndexEncoding::none || tris == 0 ||
                    !native_rt::triangleIndices(t, tris, indices))
                {
                    continue;
                }
                uint32_t past = 0, highest = 0;
                for (const uint32_t index : indices)
                {
                    past += index >= t.vertex_count ? 1u : 0u;
                    highest = std::max(highest, index);
                }
                if (past != 0)
                {
                    AME_LOG_WARN("bvh",
                                 "  BLAS 0x%" PRIX64 " geometry %u: %u of %zu indices past VertexCount %u (highest %u; "
                                 "formats index %u vertex %u, IndexCount %u, index buffer 0x%" PRIX64
                                 ", vertices 0x%" PRIX64 " stride 0x%" PRIX64 ")",
                                 d.dest_acceleration_structure_data, i, past, indices.size(), t.vertex_count, highest,
                                 t.index_format, t.vertex_format, t.index_count, t.index_buffer,
                                 t.vertex_buffer.start_address, t.vertex_buffer.stride_in_bytes);
                }
            }
        }

        // The XDXR header flags at a guest address, if the memory is mapped.
        std::optional<uint32_t> headerFlags(uint64_t va)
        {
            if (va == 0 || !xmemRangeMapped(va, sizeof(x::XboxBvh4Header)))
            {
                return std::nullopt;
            }
            x::XboxBvh4Header h{};
            std::memcpy(&h, reinterpret_cast<const void*>(va), sizeof(h));
            return h.flags;
        }

        // TLAS instances as the CPU wrote them before the build (the title fills a mapped buffer right before it).
        void countInstances(LogState& s, const BuildRaytracingAccelerationStructureInputs& in, uint64_t& unbuilt)
        {
            const uint64_t bytes = uint64_t{in.num_descs} * sizeof(RaytracingInstanceDesc);
            if (in.descs == 0 || in.descs_layout != kElementsLayoutArray || !xmemRangeMapped(in.descs, bytes))
            {
                return;
            }
            const auto* inst = reinterpret_cast<const RaytracingInstanceDesc*>(in.descs);
            for (uint32_t i = 0; i < in.num_descs; ++i)
            {
                const uint32_t flags = inst[i].contribution_to_hit_group_and_flags >> 24;
                s.since.instances_force_opaque += (flags & kRaytracingInstanceFlagForceOpaque) != 0 ? 1u : 0u;
                s.since.instances_force_non_opaque += (flags & kRaytracingInstanceFlagForceNonOpaque) != 0 ? 1u : 0u;
                const uint64_t blas = inst[i].acceleration_structure;
                if (blas == 0 || s.produced.contains(blas))
                {
                    continue;
                }
                ++unbuilt;
                if (s.unbuilt.insert(blas).second)
                {
                    const auto flags = headerFlags(blas);
                    if (flags && (*flags & x::kHeaderBottomLevel) != 0)
                    {
                        ++s.since.unbuilt_blas_with_header;
                    }
                    if (s.unbuilt.size() <= 16u)
                    {
                        AME_LOG_INFO("bvh", "TLAS instance %u references BLAS 0x%" PRIX64
                                            " that no builder call produced (header flags %s0x%08X)",
                                     i, blas, flags ? "" : "unmapped ", flags.value_or(0u));
                    }
                }
            }
        }

        void logBuild(const BuildRaytracingAccelerationStructureDesc& d, uint32_t num_post,
                      const RaytracingPostbuildInfoDesc* post, bool detail)
        {
            LogState& s = logState();
            const auto& in = d.inputs;
            const bool blas = in.type == kRaytracingTypeBottomLevel;
            const bool update = (in.flags & kRaytracingBuildFlagPerformUpdate) != 0;
            uint64_t prims = 0, aabbs = 0, unbuilt = 0;
            if (blas)
            {
                std::tie(prims, aabbs) = countPrimitives(in);
                ++s.since.blas_builds;
                s.since.blas_updates += update ? 1u : 0u;
                s.since.blas_triangles += prims;
                s.since.blas_procedural += aabbs;
                s.since.opaque_triangles += opaqueTriangles(in);
                s.produced.insert(d.dest_acceleration_structure_data);
                s.unbuilt.erase(d.dest_acceleration_structure_data);
            }
            else
            {
                prims = in.num_descs;
                ++s.since.tlas_builds;
                s.since.tlas_instances += prims;
                countInstances(s, in, unbuilt);
                s.since.instances_unbuilt_blas += unbuilt;
            }
            for (uint32_t i = 0; post && i < num_post; ++i)
            {
                ++s.since.postbuild[std::min<uint32_t>(post[i].info_type, 4u)];
            }
            if (detail)
            {
                char flags[96];
                AME_LOG_INFO("bvh",
                             "  %s dst 0x%" PRIX64 " src 0x%" PRIX64 " flags 0x%X (%s) descs %u (%s) %s %" PRIu64
                             "%s postbuild %u%s",
                             blas ? "BLAS" : "TLAS", d.dest_acceleration_structure_data,
                             d.source_acceleration_structure_data, in.flags, flagNames(in.flags, flags, sizeof(flags)),
                             in.num_descs, in.descs_layout == kElementsLayoutArray ? "array" : "pointers",
                             blas ? "triangles" : "instances", prims,
                             aabbs ? " +AABB geometries" : (unbuilt ? " (some over unbuilt BLASes)" : ""), num_post,
                             num_post && post ? (post[0].info_type == kRaytracingPostbuildCompactedSize ? " (compacted)"
                                                                                                     : " (other)")
                                              : "");
                if (blas)
                {
                    logIndicesPastVertexCount(d);
                }
            }
        }

        // ---- Native builds (AME_RT_NATIVE=1 on a device with ray queries) ----

        CommandListObj* commandList(void* list)
        {
            auto* cl = guestCast<CommandListObj>(list);
            if (!cl || cl->g.unknown.function_table != reinterpret_cast<uint64_t>(commandListTable()))
            {
                AME_LOG_WARN("bvh", "builder call with %p, which is not a d3d12_xs command list", list);
                return nullptr;
            }
            return cl;
        }

        // Appends one structure of a build or rehydrate call; the CPU-side geometry and postbuild descs are copied
        // now, since they point into the caller's memory.
        void addRecord(native_rt::AsBuildBatch& batch, const BuildRaytracingAccelerationStructureDesc& d, uint32_t flags,
                       GpuVa source, uint32_t num_post, const RaytracingPostbuildInfoDesc* post,
                       uint64_t capacity = native_rt::kSizedByPrebuild)
        {
            const auto& in = d.inputs;
            native_rt::AsBuildRecord r{};
            r.dest = d.dest_acceleration_structure_data;
            r.source = source;
            r.capacity = capacity;
            r.type = in.type;
            r.flags = flags;
            r.count = in.num_descs;
            r.first_geometry = static_cast<uint32_t>(batch.geometries.size());
            r.first_postbuild = static_cast<uint32_t>(batch.postbuild.size());
            r.num_postbuild = post ? num_post : 0u;
            if (in.type == kRaytracingTypeTopLevel)
            {
                r.instances = in.descs;
                if (in.descs_layout != kElementsLayoutArray && in.num_descs != 0)
                {
                    static std::atomic<bool> once{false};
                    if (!once.exchange(true))
                    {
                        AME_LOG_WARN("bvh", "TLAS instance descs as an array of pointers are not built natively");
                    }
                    r.count = 0;
                }
            }
            else
            {
                for (uint32_t i = 0; in.descs != 0 && i < in.num_descs; ++i)
                {
                    batch.geometries.push_back(*geometryAt(in, i));
                }
                if (in.descs == 0)
                {
                    r.count = 0;
                }
            }
            for (uint32_t i = 0; i < r.num_postbuild; ++i)
            {
                batch.postbuild.push_back(post[i]);
            }
            batch.records.push_back(r);
        }

        void recordNative(void* list, const native_rt::AsBuildBatch& batch)
        {
            CommandListObj* cl = commandList(list);
            if (cl && !batch.records.empty() && !native_rt::recordBuild(*cl, batch))
            {
                AME_LOG_WARN("bvh", "acceleration structure build on a closed command list: dropped");
            }
        }

        // Bytes of the dehydrated blob of rehydrate desc `i` (XdxrBvhGetSizeBytes), which the title loaded and
        // allocated at its size, read on the CPU before the GPU rewrites it; 0 when the header is not readable.
        uint64_t blobBytes(const BuildRaytracingAccelerationStructureDesc& d, const uint64_t* cpu_src, uint32_t i)
        {
            uint64_t va = cpu_src ? cpu_src[i] : 0u;
            if (va == 0)
            {
                va = d.source_acceleration_structure_data != 0 ? d.source_acceleration_structure_data
                                                               : d.dest_acceleration_structure_data;
            }
            if (va == 0 || !xmemRangeMapped(va, sizeof(x::XboxBvh4Header)))
            {
                return 0;
            }
            x::XboxBvh4Header h{};
            std::memcpy(&h, reinterpret_cast<const void*>(va), sizeof(h));
            if ((h.flags & x::kHeaderBottomLevel) == 0)
            {
                return 0;
            }
            return (uint64_t{h.totalSizeIn64BNodes} + 1u) * 64u;
        }

        void nativeRehydrate(void* list, uint32_t count, const BuildRaytracingAccelerationStructureDesc* descs,
                             const uint64_t* cpu_src)
        {
            // The geometry descs that come with a dehydrated BLAS describe it in full: build it from them. The
            // console's tree is often smaller than our shadow tables (several triangles per leaf), so the builds
            // learn the blob's size and keep the tables elsewhere when they do not fit.
            native_rt::AsBuildBatch batch;
            uint64_t relocated = 0;
            for (uint32_t i = 0; descs && i < count; ++i)
            {
                const auto& in = descs[i].inputs;
                const uint32_t flags = in.flags & ~(kRaytracingBuildFlagXboxDehydrate | kRaytracingBuildFlagPerformUpdate);
                const uint64_t capacity = blobBytes(descs[i], cpu_src, i);
                uint64_t tris = 0;
                for (uint32_t g = 0; in.descs != 0 && g < in.num_descs; ++g)
                {
                    tris += native_rt::triangleCount(*geometryAt(in, g));
                }
                if (const uint64_t bytes = native_rt::blasShadowBytes(in.num_descs, tris); bytes > capacity)
                {
                    relocated += (bytes + kRaytracingAccelerationStructureByteAlignment - 1u) &
                                 ~uint64_t{kRaytracingAccelerationStructureByteAlignment - 1u};
                }
                addRecord(batch, descs[i], flags, 0u, 0u, nullptr, capacity);
            }
            if (CommandListObj* cl = commandList(list); cl && cl->dev)
            {
                native_rt::reserveShadowSpace(*cl->dev, relocated);
            }
            recordNative(list, batch);
        }

        // ---- Export handlers ----

        BuilderObject* AME_WINABI builderCtor(BuilderObject* self, void* device, bool no_lbvh)
        {
            const auto* dev = guestCast<Device>(device);
            const bool is_native = settings().native && dev && native_rt::available(*dev);
            g_native.store(is_native, std::memory_order_relaxed);
            if (settings().native && !is_native)
            {
                AME_LOG_WARN("bvh", "AME_RT_NATIVE=1 but the device has no ray queries: the shipped %s builds",
                             kDllName);
            }
            if (settings().log)
            {
                std::lock_guard lock(logState().mutex);
                ++logState().since.calls[kCtor];
                AME_LOG_INFO("bvh", "XboxBvhBuilder(%p, %d): %s", device, no_lbvh ? 1 : 0,
                             is_native ? "native" : "calls go to the shipped DLL");
            }
            if (is_native)
            {
                *self = BuilderObject{};
                return self;
            }
            return callOriginal<CtorFn>(kCtor, self, device, no_lbvh);
        }

        void AME_WINABI builderDtor(BuilderObject* self)
        {
            if (settings().log)
            {
                std::lock_guard lock(logState().mutex);
                ++logState().since.calls[kDtor];
                maybeSummarizeLocked(logState(), true);
            }
            if (!native())
            {
                callOriginal<DtorFn>(kDtor, self);
            }
        }

        void AME_WINABI builderBatched2X(BuilderObject* self, void* list, uint32_t count,
                                         const BuildRaytracingAccelerationStructureBatchedDesc2* descs)
        {
            if (settings().log)
            {
                std::lock_guard lock(logState().mutex);
                const bool detail = detailed(kBuildBatched2X);
                ++logState().since.calls[kBuildBatched2X];
                if (detail)
                {
                    AME_LOG_INFO("bvh", "BuildRaytracingAccelerationStructureBatched2X(%u)", count);
                }
                for (uint32_t i = 0; descs && i < count; ++i)
                {
                    logBuild(descs[i].desc, descs[i].num_postbuild_info_descs,
                             reinterpret_cast<const RaytracingPostbuildInfoDesc*>(descs[i].postbuild_info_descs), detail);
                }
                maybeSummarizeLocked(logState(), false);
            }
            if (!native())
            {
                callOriginal<Batched2XFn>(kBuildBatched2X, self, list, count, descs);
                return;
            }
            native_rt::AsBuildBatch batch;
            for (uint32_t i = 0; descs && i < count; ++i)
            {
                const auto& d = descs[i].desc;
                addRecord(batch, d, d.inputs.flags, d.source_acceleration_structure_data,
                          descs[i].num_postbuild_info_descs,
                          reinterpret_cast<const RaytracingPostbuildInfoDesc*>(descs[i].postbuild_info_descs));
            }
            recordNative(list, batch);
        }

        void AME_WINABI builderBuild(BuilderObject* self, void* list, const BuildRaytracingAccelerationStructureDesc* desc,
                                     uint32_t num_post, const RaytracingPostbuildInfoDesc* post)
        {
            if (settings().log && desc)
            {
                std::lock_guard lock(logState().mutex);
                const bool detail = detailed(kBuild);
                ++logState().since.calls[kBuild];
                if (detail)
                {
                    AME_LOG_INFO("bvh", "BuildRaytracingAccelerationStructure");
                }
                logBuild(*desc, num_post, post, detail);
                maybeSummarizeLocked(logState(), false);
            }
            if (!native())
            {
                callOriginal<BuildFn>(kBuild, self, list, desc, num_post, post);
                return;
            }
            native_rt::AsBuildBatch batch;
            if (desc)
            {
                addRecord(batch, *desc, desc->inputs.flags, desc->source_acceleration_structure_data, num_post, post);
            }
            recordNative(list, batch);
        }

        void AME_WINABI builderCopy(BuilderObject* self, void* list, GpuVa dst, GpuVa src, uint32_t mode)
        {
            if (settings().log)
            {
                std::lock_guard lock(logState().mutex);
                LogState& s = logState();
                if (detailed(kCopy))
                {
                    AME_LOG_INFO("bvh", "CopyRaytracingAccelerationStructure(dst 0x%" PRIX64 ", src 0x%" PRIX64 ", mode %u)",
                                 dst, src, mode);
                }
                ++s.since.calls[kCopy];
                if (mode == kRaytracingCopyModeCompact)
                {
                    ++s.since.copies_compact;
                    s.produced.insert(dst);
                    s.unbuilt.erase(dst);
                }
                else
                {
                    ++s.since.copies_other;
                }
                maybeSummarizeLocked(s, false);
            }
            if (!native())
            {
                callOriginal<CopyFn>(kCopy, self, list, dst, src, mode);
                return;
            }
            if (CommandListObj* cl = commandList(list); cl && !native_rt::recordCopy(*cl, dst, src, mode))
            {
                AME_LOG_WARN("bvh", "acceleration structure copy on a closed command list: dropped");
            }
        }

        void AME_WINABI builderCpuValidateResultX(BuilderObject* self, void* list,
                                                  const BuildRaytracingAccelerationStructureDesc* desc)
        {
            if (settings().log)
            {
                std::lock_guard lock(logState().mutex);
                ++logState().since.calls[kCpuValidateResultX];
            }
            if (!native())
            {
                callOriginal<CpuValidateFn>(kCpuValidateResultX, self, list, desc);
            }
        }

        void AME_WINABI builderPrebuildInfo(BuilderObject* self, const BuildRaytracingAccelerationStructureInputs* in,
                                            const XdxrStreamDesc* stream, RaytracingPrebuildInfo* out)
        {
            if (!native())
            {
                callOriginal<PrebuildFn>(kPrebuildInfo, self, in, stream, out);
            }
            else if (in && out)
            {
                // The title places structures at the sizes reported here: our shadow tables. Scratch is ours on the
                // host side, so a token size keeps the title's allocations valid.
                const bool blas = in->type == kRaytracingTypeBottomLevel;
                uint64_t tris = 0;
                for (uint32_t i = 0; blas && in->descs != 0 && i < in->num_descs; ++i)
                {
                    tris += native_rt::triangleCount(*geometryAt(*in, i));
                }
                constexpr uint64_t kTokenScratch = 256;
                out->result_data_max_size_in_bytes =
                    blas ? native_rt::blasShadowBytes(in->num_descs, tris) : native_rt::tlasShadowBytes(in->num_descs);
                out->scratch_data_size_in_bytes = kTokenScratch;
                out->update_scratch_data_size_in_bytes =
                    (in->flags & kRaytracingBuildFlagAllowUpdate) != 0 ? kTokenScratch : 0u;
            }
            if (settings().log && in && out)
            {
                std::lock_guard lock(logState().mutex);
                const bool detail = detailed(kPrebuildInfo);
                ++logState().since.calls[kPrebuildInfo];
                if (detail)
                {
                    const bool blas = in->type == kRaytracingTypeBottomLevel;
                    const uint64_t prims = blas ? countPrimitives(*in).first : in->num_descs;
                    char flags[96];
                    AME_LOG_INFO("bvh",
                                 "PrebuildInfo(%s flags 0x%X (%s) descs %u, %" PRIu64 " %s%s) -> result %" PRIu64
                                 " scratch %" PRIu64 " update %" PRIu64,
                                 blas ? "BLAS" : "TLAS", in->flags, flagNames(in->flags, flags, sizeof(flags)),
                                 in->num_descs, prims, blas ? "triangles" : "instances", stream ? ", stream desc" : "",
                                 out->result_data_max_size_in_bytes, out->scratch_data_size_in_bytes,
                                 out->update_scratch_data_size_in_bytes);
                }
            }
        }

        void logRehydrate(const char* which, uint32_t count, const BuildRaytracingAccelerationStructureDesc* descs,
                          const uint64_t* cpu_src)
        {
            std::lock_guard lock(logState().mutex);
            LogState& s = logState();
            const bool detail = detailed(kRehydrateBatched2X);
            ++s.since.calls[kRehydrateBatched2X];
            if (detail)
            {
                AME_LOG_INFO("bvh", "%s(%u)", which, count);
            }
            for (uint32_t i = 0; descs && i < count; ++i)
            {
                const auto& d = descs[i];
                const uint64_t tris = countPrimitives(d.inputs).first;
                ++s.since.rehydrates;
                s.since.rehydrate_triangles += tris;
                s.since.opaque_triangles += opaqueTriangles(d.inputs);
                s.produced.insert(d.dest_acceleration_structure_data);
                s.unbuilt.erase(d.dest_acceleration_structure_data);
                if (detail)
                {
                    const uint64_t header = cpu_src ? cpu_src[i] : d.source_acceleration_structure_data;
                    const auto flags = header ? headerFlags(header) : std::nullopt;
                    char names[96];
                    AME_LOG_INFO("bvh",
                                 "  dst 0x%" PRIX64 " blob 0x%" PRIX64 " (cpu 0x%" PRIX64 ", header flags 0x%08X, %" PRIu64
                                 " bytes) flags 0x%X (%s) geometries %u triangles %" PRIu64,
                                 d.dest_acceleration_structure_data, d.source_acceleration_structure_data,
                                 cpu_src ? cpu_src[i] : 0u, flags.value_or(0u), blobBytes(d, cpu_src, i),
                                 d.inputs.flags, flagNames(d.inputs.flags, names, sizeof(names)), d.inputs.num_descs,
                                 tris);
                    logIndicesPastVertexCount(d);
                }
            }
            maybeSummarizeLocked(s, false);
        }

        Hresult AME_WINABI builderRehydrateBatched2X(BuilderObject* self, void* list, uint32_t count,
                                                     const BuildRaytracingAccelerationStructureDesc* descs,
                                                     const uint64_t* cpu_src)
        {
            if (settings().log)
            {
                logRehydrate("RehydrateRaytracingAccelerationStructureBatched2X", count, descs, cpu_src);
            }
            if (!native())
            {
                return callOriginal<Rehydrate2XFn>(kRehydrateBatched2X, self, list, count, descs, cpu_src);
            }
            nativeRehydrate(list, count, descs, cpu_src);
            return kHrOk;
        }

        Hresult AME_WINABI builderRehydrateBatchedX(BuilderObject* self, void* list, uint32_t count,
                                                    const BuildRaytracingAccelerationStructureDesc* descs)
        {
            if (settings().log)
            {
                logRehydrate("RehydrateRaytracingAccelerationStructureBatchedX", count, descs, nullptr);
            }
            if (!native())
            {
                return callOriginal<RehydrateXBatchedFn>(kRehydrateBatchedX, self, list, count, descs);
            }
            nativeRehydrate(list, count, descs, nullptr);
            return kHrOk;
        }

        Hresult AME_WINABI builderRehydrateX(BuilderObject* self, void* device,
                                             const BuildRaytracingAccelerationStructureDesc* desc)
        {
            if (settings().log)
            {
                logRehydrate("RehydrateRaytracingAccelerationStructureX", 1u, desc, nullptr);
            }
            if (!native())
            {
                return callOriginal<RehydrateXFn>(kRehydrateX, self, device, desc);
            }
            // CPU rehydration into memory the GPU reads later: the title has not been seen calling it.
            AME_LOG_WARN("bvh", "RehydrateRaytracingAccelerationStructureX is not built natively");
            return kHrNotImpl;
        }

        void AME_WINABI builderSet64BitMortonCodes(BuilderObject* self, bool on)
        {
            if (!native())
            {
                callOriginal<Set64Fn>(kSet64BitMortonCodes, self, on);
            }
        }

        Hresult AME_WINABI builderValidateRehydrateDesc(BuilderObject* self,
                                                        const BuildRaytracingAccelerationStructureDesc* desc)
        {
            // Native rehydration builds from the descs, so there is no blob for them to mismatch.
            const Hresult hr = native() ? kHrOk : callOriginal<ValidateFn>(kValidateRehydrateDesc, self, desc);
            if (settings().log)
            {
                std::lock_guard lock(logState().mutex);
                ++logState().since.calls[kValidateRehydrateDesc];
                if (detailed(kValidateRehydrateDesc))
                {
                    AME_LOG_INFO("bvh", "ValidateRehydrateAccelerationStructureBuildDesc -> 0x%08X",
                                 static_cast<uint32_t>(hr));
                }
            }
            return hr;
        }
    } // namespace
} // namespace ame::xbox::d3d12::bvh_builder

namespace ame::xbox
{
    void registerBvhBuilderExports(HleRegistry& reg)
    {
        namespace b = d3d12::bvh_builder;
        const b::Settings& st = b::settings();
        if (!st.intercept())
        {
            return;
        }
        const std::array<uint64_t, b::kExportCount> handlers{{
            entryAddr<&b::builderCtor>(),
            entryAddr<&b::builderDtor>(),
            entryAddr<&b::builderBuild>(),
            entryAddr<&b::builderBatched2X>(),
            entryAddr<&b::builderCopy>(),
            entryAddr<&b::builderCpuValidateResultX>(),
            entryAddr<&b::builderPrebuildInfo>(),
            entryAddr<&b::builderRehydrateBatched2X>(),
            entryAddr<&b::builderRehydrateBatchedX>(),
            entryAddr<&b::builderRehydrateX>(),
            entryAddr<&b::builderSet64BitMortonCodes>(),
            entryAddr<&b::builderValidateRehydrateDesc>(),
        }};
        for (uint32_t i = 0; i < b::kExportCount; ++i)
        {
            reg.registerExport(b::kDllName, b::kExportNames[i], handlers[i], static_cast<uint16_t>(i + 1u));
        }
        reg.keepPackageOriginal(b::kDllName, b::kOriginalAlias);
        AME_LOG_INFO("bvh", "Registered HLE %s (%s%s)", b::kDllName, st.native ? "AME_RT_NATIVE=1" : "call-through",
                     st.log ? ", AME_BVH_LOG" : "");
    }
} // namespace ame::xbox
