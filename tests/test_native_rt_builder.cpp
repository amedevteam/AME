// The HLE XboxBvhBuilder.dll (d3d12/bvh_builder.cpp, native_rt.cpp) with AME_RT_NATIVE=1: the hooked exports build
// the synthetic scenes of the ray tracing differential test (apps/dev/rt_scene) through a d3d12_xs command list.
// Checked: PrebuildInfo sizes, the shadow tables in the guest buffers against rt::writeShadow, the compacted-size
// postbuild value, native ray queries against the brute-force reference, a BLAS update (PERFORM_UPDATE over moved
// vertices), a COMPACT copy, the acceleration structure table lifted programs read, and rehydration of dehydrated
// blobs smaller than the shadow tables (the title's memory around and inside them must stay untouched), and index
// buffers naming vertices past VertexCount (inactive triangles, no read outside the vertex range), and the title's
// packed index streams and quantized positions.
// --bench [frames] instead times a gameplay frame's builds (see bench()).

#include "apps/dev/rt_scene.hpp"
#include "nt/memory_space.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/xdxr.hpp"
#include "shader/xdxr_shadow.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/gpu_profile.hpp"
#include "xbox/d3d12/native_rt.hpp"
#include "xbox/hle_registry.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace
{
    namespace d3d = ame::xbox::d3d12;
    namespace slots = ame::xbox::d3d12::slots;
    namespace rt = ame::dev::rt;
    namespace x = ame::shader::xdxr;
    namespace shadow = ame::shader::xdxr_shadow;
    using ame::xbox::Hresult;
    using ame::xbox::kHrOk;

    int g_failures = 0;

#define CHECK(expr)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(expr))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #expr);                       \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
    alignas(4) constexpr unsigned char kTraceSpirv[] = {
#embed "native_rt_trace.spv"
    };
#pragma clang diagnostic pop

    template <typename Fn>
    Fn vtableFn(void* obj, uint32_t slot) noexcept
    {
        const auto* vtbl = *reinterpret_cast<const uint64_t* const*>(obj);
        return reinterpret_cast<Fn>(vtbl[slot]);
    }

    template <class I>
    ame::xbox::Guid iidOf() noexcept
    {
        ame::xbox::Guid g{};
        static_assert(sizeof(g) == sizeof(I::kIid));
        std::memcpy(&g, I::kIid, sizeof(g));
        return g;
    }

    // The builder exports by ordinal (the order of their decorated names).
    struct BuilderObject
    {
        uint64_t words[3];
    };
    using CtorFn = BuilderObject*(AME_WINABI*)(BuilderObject*, void*, bool);
    using DtorFn = void(AME_WINABI*)(BuilderObject*);
    using Batched2XFn = void(AME_WINABI*)(BuilderObject*, void*, uint32_t,
                                          const d3d::BuildRaytracingAccelerationStructureBatchedDesc2*);
    using CopyFn = void(AME_WINABI*)(BuilderObject*, void*, uint64_t, uint64_t, uint32_t);
    using PrebuildFn = void(AME_WINABI*)(BuilderObject*, const d3d::BuildRaytracingAccelerationStructureInputs*,
                                         const d3d::XdxrStreamDesc*, d3d::RaytracingPrebuildInfo*);
    using Set64Fn = void(AME_WINABI*)(BuilderObject*, bool);
    using Rehydrate2XFn = Hresult(AME_WINABI*)(BuilderObject*, void*, uint32_t,
                                               const d3d::BuildRaytracingAccelerationStructureDesc*, const uint64_t*);

    struct Builder
    {
        CtorFn ctor{};
        DtorFn dtor{};
        Batched2XFn batched{};
        CopyFn copy{};
        PrebuildFn prebuild{};
        Set64Fn set64{};
        Rehydrate2XFn rehydrate{};
    };

    Builder resolveBuilder(const ame::xbox::HleRegistry& reg)
    {
        auto get = [&](uint16_t ordinal) {
            ame::pe::ImportSymbol s{};
            s.by_ordinal = true;
            s.ordinal = ordinal;
            return reg.resolve("XboxBvhBuilder.dll", s);
        };
        Builder b{};
        b.ctor = reinterpret_cast<CtorFn>(get(1));
        b.dtor = reinterpret_cast<DtorFn>(get(2));
        b.batched = reinterpret_cast<Batched2XFn>(get(4));
        b.copy = reinterpret_cast<CopyFn>(get(5));
        b.prebuild = reinterpret_cast<PrebuildFn>(get(7));
        b.set64 = reinterpret_cast<Set64Fn>(get(11));
        b.rehydrate = reinterpret_cast<Rehydrate2XFn>(get(8));
        return b;
    }

    using FnCreateQueue = Hresult(AME_WINABI*)(void*, const d3d::CommandQueueDesc*, const ame::xbox::Guid*, void**);
    using FnCreateAlloc = Hresult(AME_WINABI*)(void*, uint32_t, const ame::xbox::Guid*, void**);
    using FnCreateList = Hresult(AME_WINABI*)(void*, uint32_t, uint32_t, void*, void*, const ame::xbox::Guid*, void**);
    using FnCreateCommitted = Hresult(AME_WINABI*)(void*, const d3d::HeapProperties*, uint32_t, const d3d::ResourceDesc*,
                                                   uint32_t, const void*, const ame::xbox::Guid*, void**);
    using FnMap = Hresult(AME_WINABI*)(void*, uint32_t, const void*, void**);
    using FnGpuVa = uint64_t(AME_WINABI*)(void*);
    using FnClose = Hresult(AME_WINABI*)(void*);
    using FnReset = Hresult(AME_WINABI*)(void*, void*, void*);
    using FnExec = void(AME_WINABI*)(void*, uint32_t, void* const*);
    using FnRelease = uint32_t(AME_WINABI*)(void*);

    // A mapped upload-heap buffer (UMA: the GPU VA is the CPU address).
    struct GuestBuffer
    {
        void* res{nullptr};
        uint8_t* cpu{nullptr};
        uint64_t va{0};
        uint64_t size{0};
    };

    struct Fixture
    {
        d3d::Device* dev{nullptr};
        void* queue{nullptr};
        void* alloc{nullptr};
        void* list{nullptr};
        std::vector<GuestBuffer> buffers{};

        GuestBuffer buffer(uint64_t bytes)
        {
            d3d::HeapProperties hp{2u, 0, 0, 1, 1};
            d3d::ResourceDesc rd{};
            rd.dimension = d3d::kResourceDimensionBuffer;
            rd.width = bytes;
            rd.height = 1;
            rd.depth_or_array_size = 1;
            rd.mip_levels = 1;
            rd.sample = {1, 0};
            rd.layout = 1;
            GuestBuffer b{};
            b.size = bytes;
            const auto iid = iidOf<slots::ID3D12Resource>();
            CHECK(vtableFn<FnCreateCommitted>(dev, slots::ID3D12Device::CreateCommittedResource)(
                      dev, &hp, 0, &rd, 0, nullptr, &iid, &b.res) == kHrOk);
            CHECK(vtableFn<FnMap>(b.res, slots::ID3D12Resource::Map)(b.res, 0, nullptr,
                                                                    reinterpret_cast<void**>(&b.cpu)) == kHrOk);
            b.va = vtableFn<FnGpuVa>(b.res, slots::ID3D12Resource::GetGPUVirtualAddress)(b.res);
            std::memset(b.cpu, 0, bytes);
            buffers.push_back(b);
            return b;
        }

        void submit()
        {
            CHECK(vtableFn<FnClose>(list, slots::ID3D12GraphicsCommandList::Close)(list) == kHrOk);
            vtableFn<FnExec>(queue, slots::ID3D12CommandQueue::ExecuteCommandLists)(queue, 1, &list);
            dev->vk->waitIdle();
            CHECK(vtableFn<FnReset>(list, slots::ID3D12GraphicsCommandList::Reset)(list, alloc, nullptr) == kHrOk);
        }
    };

    // The scene's inputs and structures in guest memory, built through the hooked exports.
    struct BuiltScene
    {
        GuestBuffer inputs{};    // per mesh: float3 vertices, then u32 indices
        GuestBuffer instances{}; // D3D12_RAYTRACING_INSTANCE_DESC per instance
        GuestBuffer as{};        // BLASes, then the TLAS, 256-byte aligned
        GuestBuffer post{};      // COMPACTED_SIZE per structure (none for rehydrated BLASes)
        std::vector<uint64_t> vertex_off{}, index_off{}, blas_off{}, blas_bytes{};
        std::vector<uint64_t> blas_shadow{}; // where each BLAS's shadow tables are, when not at its VA
        uint64_t tlas_off{0}, tlas_bytes{0};
    };

    constexpr uint32_t kFormatR32G32B32Float = 6;
    constexpr uint32_t kFormatR32Uint = 42;

    std::vector<d3d::RaytracingGeometryDesc> geometryDescs(const rt::Scene& scene, const BuiltScene& s, size_t mesh)
    {
        const ame::dev::DiffAccelMesh& m = scene.meshes[mesh];
        std::vector<d3d::RaytracingGeometryDesc> out;
        for (size_t g = 0; g + 1u < m.first_tri.size(); ++g)
        {
            d3d::RaytracingGeometryDesc d{};
            d.type = d3d::kRaytracingGeometryTypeTriangles;
            d.flags = m.opaque[g] ? d3d::kRaytracingGeometryFlagOpaque : 0u;
            auto& t = d.triangles;
            t.index_format = kFormatR32Uint;
            t.vertex_format = kFormatR32G32B32Float;
            t.index_count = (m.first_tri[g + 1u] - m.first_tri[g]) * 3u;
            t.vertex_count = static_cast<uint32_t>(m.vertices.size());
            t.index_buffer = s.inputs.va + s.index_off[mesh] + uint64_t{m.first_tri[g]} * 12u;
            t.vertex_buffer.start_address = s.inputs.va + s.vertex_off[mesh];
            t.vertex_buffer.stride_in_bytes = 12;
            out.push_back(d);
        }
        return out;
    }

    constexpr uint64_t align256(uint64_t v) noexcept
    {
        return (v + 255u) & ~uint64_t{255};
    }

    // Writes the scene's vertices and indices and the instance descs, and lays the structures out by PrebuildInfo.
    BuiltScene layOut(Fixture& f, const Builder& b, BuilderObject& obj, const rt::Scene& scene)
    {
        BuiltScene s{};
        uint64_t in_bytes = 0;
        for (const auto& m : scene.meshes)
        {
            s.vertex_off.push_back(in_bytes);
            in_bytes += m.vertices.size() * 12u;
            s.index_off.push_back(in_bytes);
            in_bytes = align256(in_bytes + m.indices.size() * 4u);
        }
        s.inputs = f.buffer(in_bytes);
        for (size_t mi = 0; mi < scene.meshes.size(); ++mi)
        {
            const auto& m = scene.meshes[mi];
            std::memcpy(s.inputs.cpu + s.vertex_off[mi], m.vertices.data(), m.vertices.size() * 12u);
            std::memcpy(s.inputs.cpu + s.index_off[mi], m.indices.data(), m.indices.size() * 4u);
        }
        uint64_t as_bytes = 0;
        for (size_t mi = 0; mi < scene.meshes.size(); ++mi)
        {
            const auto geos = geometryDescs(scene, s, mi);
            d3d::BuildRaytracingAccelerationStructureInputs in{};
            in.type = d3d::kRaytracingTypeBottomLevel;
            in.flags = d3d::kRaytracingBuildFlagAllowUpdate | d3d::kRaytracingBuildFlagPreferFastTrace;
            in.num_descs = static_cast<uint32_t>(geos.size());
            in.descs_layout = d3d::kElementsLayoutArray;
            in.descs = reinterpret_cast<uint64_t>(geos.data());
            d3d::RaytracingPrebuildInfo info{};
            b.prebuild(&obj, &in, nullptr, &info);
            const uint64_t tris = scene.meshes[mi].indices.size() / 3u;
            CHECK(info.result_data_max_size_in_bytes == d3d::native_rt::blasShadowBytes(in.num_descs, tris));
            CHECK(info.update_scratch_data_size_in_bytes != 0u);
            s.blas_off.push_back(as_bytes);
            s.blas_bytes.push_back(info.result_data_max_size_in_bytes);
            as_bytes = align256(as_bytes + info.result_data_max_size_in_bytes);
        }
        d3d::BuildRaytracingAccelerationStructureInputs tin{};
        tin.type = d3d::kRaytracingTypeTopLevel;
        tin.num_descs = static_cast<uint32_t>(scene.instances.size());
        d3d::RaytracingPrebuildInfo tinfo{};
        b.prebuild(&obj, &tin, nullptr, &tinfo);
        CHECK(tinfo.result_data_max_size_in_bytes == d3d::native_rt::tlasShadowBytes(tin.num_descs));
        s.tlas_off = as_bytes;
        s.tlas_bytes = tinfo.result_data_max_size_in_bytes;
        s.as = f.buffer(as_bytes + s.tlas_bytes);
        s.post = f.buffer((scene.meshes.size() + 1u) * 8u);
        s.instances = f.buffer(scene.instances.size() * sizeof(d3d::RaytracingInstanceDesc));
        for (size_t i = 0; i < scene.instances.size(); ++i)
        {
            const auto& in = scene.instances[i];
            d3d::RaytracingInstanceDesc d{};
            std::memcpy(d.transform, in.transform.data(), sizeof(d.transform));
            d.instance_id_and_mask = (in.custom_index & 0xFFFFFFu) | (uint32_t{in.mask} << 24);
            d.contribution_to_hit_group_and_flags = (in.flags & 0xFFu) << 24;
            d.acceleration_structure = s.as.va + s.blas_off[in.mesh];
            std::memcpy(s.instances.cpu + i * sizeof(d), &d, sizeof(d));
        }
        return s;
    }

    // Records the title's sequence: one batch of BLAS builds (updates of themselves, as the title records them),
    // then the TLAS between Set64BitMortonCodes calls.
    void recordBuilds(Fixture& f, const Builder& b, BuilderObject& obj, const rt::Scene& scene, BuiltScene& s)
    {
        std::vector<std::vector<d3d::RaytracingGeometryDesc>> geos;
        std::vector<d3d::RaytracingPostbuildInfoDesc> post(scene.meshes.size() + 1u);
        std::vector<d3d::BuildRaytracingAccelerationStructureBatchedDesc2> batch;
        for (size_t mi = 0; mi < scene.meshes.size(); ++mi)
        {
            geos.push_back(geometryDescs(scene, s, mi));
            post[mi] = {s.post.va + mi * 8u, d3d::kRaytracingPostbuildCompactedSize, 0u};
            d3d::BuildRaytracingAccelerationStructureBatchedDesc2 d{};
            d.desc.dest_acceleration_structure_data = s.as.va + s.blas_off[mi];
            d.desc.source_acceleration_structure_data = d.desc.dest_acceleration_structure_data;
            d.desc.inputs.type = d3d::kRaytracingTypeBottomLevel;
            d.desc.inputs.flags = d3d::kRaytracingBuildFlagAllowUpdate | d3d::kRaytracingBuildFlagPreferFastTrace |
                                  d3d::kRaytracingBuildFlagPerformUpdate;
            d.desc.inputs.num_descs = static_cast<uint32_t>(geos.back().size());
            d.desc.inputs.descs_layout = d3d::kElementsLayoutArray;
            d.desc.inputs.descs = reinterpret_cast<uint64_t>(geos.back().data());
            d.num_postbuild_info_descs = 1;
            d.postbuild_info_descs = reinterpret_cast<uint64_t>(&post[mi]);
            batch.push_back(d);
        }
        b.batched(&obj, f.list, static_cast<uint32_t>(batch.size()), batch.data());
        // The descs are copied at record time: clobbering them now must not matter.
        for (auto& g : geos) std::memset(static_cast<void*>(g.data()), 0xCD, g.size() * sizeof(g[0]));

        post.back() = {s.post.va + scene.meshes.size() * 8u, d3d::kRaytracingPostbuildCompactedSize, 0u};
        d3d::BuildRaytracingAccelerationStructureBatchedDesc2 t{};
        t.desc.dest_acceleration_structure_data = s.as.va + s.tlas_off;
        t.desc.inputs.type = d3d::kRaytracingTypeTopLevel;
        t.desc.inputs.flags = d3d::kRaytracingBuildFlagPreferFastTrace;
        t.desc.inputs.num_descs = static_cast<uint32_t>(scene.instances.size());
        t.desc.inputs.descs_layout = d3d::kElementsLayoutArray;
        t.desc.inputs.descs = s.instances.va;
        t.num_postbuild_info_descs = 1;
        t.postbuild_info_descs = reinterpret_cast<uint64_t>(&post.back());
        b.set64(&obj, true);
        b.batched(&obj, f.list, 1, &t);
        b.set64(&obj, false);
    }

    uint32_t wordAt(const uint8_t* p) noexcept
    {
        uint32_t w;
        std::memcpy(&w, p, sizeof(w));
        return w;
    }

    // The shadow tables in guest memory against rt::writeShadow, and the compacted sizes the builds reported.
    void checkShadow(const rt::Scene& scene, const BuiltScene& s, const char* label)
    {
        auto blasShadow = [&](size_t mi) {
            return s.blas_shadow.empty() ? s.as.va + s.blas_off[mi] : s.blas_shadow[mi];
        };
        const rt::GuestBvh ref = rt::writeShadow(scene, 0x1'0000'0000ull);
        uint32_t bad = 0;
        auto report = [&](const char* what, uint64_t off, uint32_t got, uint32_t want) {
            if (bad++ < 8)
            {
                std::fprintf(stderr, "  %s: %s +0x%llx: 0x%08X, expected 0x%08X\n", label, what,
                             static_cast<unsigned long long>(off), got, want);
            }
        };
        for (size_t mi = 0; mi < scene.meshes.size(); ++mi)
        {
            for (uint64_t off = 0; off < s.blas_bytes[mi]; off += 4u)
            {
                // UMA: the GPU VA of guest memory is its CPU address.
                const uint32_t got = wordAt(reinterpret_cast<const uint8_t*>(blasShadow(mi)) + off);
                const uint32_t want = ref.read(ref.blas_va[mi] + off);
                if (got != want) report("BLAS", off, got, want);
            }
            if (s.post.cpu)
            {
                uint64_t compacted;
                std::memcpy(&compacted, s.post.cpu + mi * 8u, 8u);
                CHECK(compacted == s.blas_bytes[mi]);
            }
        }
        constexpr uint64_t kBlasPointer = offsetof(x::XboxBvh4Instance, AccelerationStructure256BAligned);
        constexpr uint64_t kWorldToObject = offsetof(x::XboxBvh4Instance, WorldToObject);
        for (uint64_t off = 0; off < s.tlas_bytes; off += 4u)
        {
            const uint32_t got = wordAt(s.as.cpu + s.tlas_off + off);
            uint32_t want = ref.read(ref.tlas_va + off);
            const uint64_t node_off = (off - shadow::kHeaderBytes) % shadow::kInstanceBytes;
            if (off >= shadow::kHeaderBytes && node_off == kBlasPointer)
            {
                const auto& in = scene.instances[(off - shadow::kHeaderBytes) / shadow::kInstanceBytes];
                want = static_cast<uint32_t>(blasShadow(in.mesh) >> 8);
            }
            else if (off >= shadow::kHeaderBytes && node_off >= kWorldToObject && node_off < kWorldToObject + 48u)
            {
                // The inverse is computed on the GPU: allow rounding differences.
                const float a = std::bit_cast<float>(got);
                const float e = std::bit_cast<float>(want);
                if (std::fabs(a - e) <= 1e-5f * std::max(1.0f, std::fabs(e))) continue;
            }
            if (got != want) report("TLAS", off, got, want);
        }
        if (s.post.cpu)
        {
            uint64_t compacted;
            std::memcpy(&compacted, s.post.cpu + scene.meshes.size() * 8u, 8u);
            CHECK(compacted == s.tlas_bytes);
        }
        if (bad != 0u) std::fprintf(stderr, "[FAIL] %s: %u shadow table words differ\n", label, bad);
        CHECK(bad == 0u);
    }

    struct RayIn
    {
        float origin_tmin[4];
        float dir_tmax[4];
        uint32_t mask[4];
    };
    struct HitOut
    {
        uint32_t status;
        float t;
        uint32_t instance_index;
        uint32_t geometry_index;
        uint32_t primitive_index;
        uint32_t custom_index;
        float bary[2];
    };
    static_assert(sizeof(RayIn) == 48 && sizeof(HitOut) == 32);

    // native_rt_trace.comp's push constants.
    struct TraceParams
    {
        uint64_t tlas;
        uint64_t rays;
        uint64_t hits;
        uint32_t count;
        uint32_t pad;
    };

    // Ray queries against the native TLAS, outside the d3d12_xs path (its own pipeline and command buffer).
    std::vector<HitOut> traceNative(Fixture& f, uint64_t tlas, const std::vector<rt::Ray>& rays)
    {
        d3d::VkBackend& vk = *f.dev->vk;
        const VkDevice device = vk.device();
        GuestBuffer in = f.buffer(rays.size() * sizeof(RayIn));
        GuestBuffer out = f.buffer(rays.size() * sizeof(HitOut));
        for (size_t i = 0; i < rays.size(); ++i)
        {
            const rt::Ray& r = rays[i];
            const RayIn v{{r.origin[0], r.origin[1], r.origin[2], r.tmin},
                          {r.dir[0], r.dir[1], r.dir[2], r.tmax},
                          {r.mask, 0u, 0u, 0u}};
            std::memcpy(in.cpu + i * sizeof(v), &v, sizeof(v));
        }
        const auto rin = vk.resolve(in.va, in.size);
        const auto rout = vk.resolve(out.va, out.size);
        CHECK(rin && rout);
        if (!rin || !rout) return {};

        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = sizeof(kTraceSpirv);
        smci.pCode = reinterpret_cast<const uint32_t*>(kTraceSpirv);
        VkShaderModule module = VK_NULL_HANDLE;
        CHECK(vkCreateShaderModule(device, &smci, nullptr, &module) == VK_SUCCESS);
        const VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(TraceParams)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &range;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        CHECK(vkCreatePipelineLayout(device, &plci, nullptr, &layout) == VK_SUCCESS);
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = module;
        cpci.stage.pName = "main";
        cpci.layout = layout;
        VkPipeline pipeline = VK_NULL_HANDLE;
        CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline) == VK_SUCCESS);

        d3d::VkQueueState& q = vk.universalQueue();
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = q.family;
        VkCommandPool pool = VK_NULL_HANDLE;
        CHECK(vkCreateCommandPool(device, &pci, nullptr, &pool) == VK_SUCCESS);
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        VkCommandBuffer cb = VK_NULL_HANDLE;
        CHECK(vkAllocateCommandBuffers(device, &cbai, &cb) == VK_SUCCESS);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb, &bi);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        const TraceParams params{tlas, rin->address, rout->address, static_cast<uint32_t>(rays.size()), 0u};
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
        vkCmdDispatch(cb, static_cast<uint32_t>((rays.size() + 63u) / 64u), 1, 1);
        vkEndCommandBuffer(cb);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        {
            std::lock_guard lock(q.submit_mutex);
            CHECK(vkQueueSubmit(q.queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS);
        }
        vk.waitIdle();
        std::vector<HitOut> hits(rays.size());
        std::memcpy(hits.data(), out.cpu, hits.size() * sizeof(HitOut));
        vkDestroyCommandPool(device, pool, nullptr);
        vkDestroyPipeline(device, pipeline, nullptr);
        vkDestroyPipelineLayout(device, layout, nullptr);
        vkDestroyShaderModule(device, module, nullptr);
        return hits;
    }

    std::vector<rt::Ray> makeRays(uint32_t count)
    {
        std::vector<rt::Ray> rays;
        std::mt19937 rng(91);
        std::uniform_real_distribution<float> pos(-3.0f, 3.0f);
        std::uniform_real_distribution<float> dir(-1.0f, 1.0f);
        for (uint32_t i = 0; i < count; ++i)
        {
            rt::Ray r{};
            r.origin = {pos(rng), pos(rng), pos(rng)};
            r.dir = {dir(rng), dir(rng), dir(rng)};
            r.tmin = (i % 7u == 0u) ? 0.5f : 0.0f;
            r.tmax = (i % 5u == 0u) ? 2.0f : 1000.0f;
            r.mask = (i % 11u == 0u) ? 0x0Fu : 0xFFu;
            rays.push_back(r);
        }
        return rays;
    }

    // Native hits against brute force: the same triangle and T away from edges and ties (vendors break those their
    // own way).
    void checkTraces(Fixture& f, const rt::Scene& scene, uint64_t tlas_va, const char* label)
    {
        const uint64_t tlas = d3d::native_rt::deviceAddressAt(*f.dev, tlas_va);
        CHECK(tlas != 0u);
        if (tlas == 0u) return;
        const std::vector<rt::Ray> rays = makeRays(4096);
        const std::vector<HitOut> hits = traceNative(f, tlas, rays);
        if (hits.size() != rays.size()) return;
        const rt::BruteForce brute(scene);
        uint32_t hit_count = 0, edge = 0, differ = 0;
        for (size_t i = 0; i < rays.size(); ++i)
        {
            const rt::Hit a = brute.trace(rays[i]);
            const HitOut& h = hits[i];
            hit_count += a.hit;
            if (a.tie || a.near_edge)
            {
                ++edge;
                continue;
            }
            bool same = (h.status != 0u) == a.hit;
            if (same && a.hit)
            {
                same = h.instance_index == a.instance && h.geometry_index == a.geometry &&
                       h.primitive_index == a.primitive &&
                       h.custom_index == scene.instances[a.instance].custom_index &&
                       std::fabs(h.t - a.t) <= 1e-4f * std::max(1.0f, a.t);
            }
            if (!same && differ++ < 5u)
            {
                std::fprintf(stderr, "  %s ray %zu: brute %d i%u g%u p%u t%g, native %u i%u g%u p%u t%g\n", label, i,
                             a.hit, a.instance, a.geometry, a.primitive, static_cast<double>(a.t), h.status,
                             h.instance_index, h.geometry_index, h.primitive_index, static_cast<double>(h.t));
            }
        }
        std::printf("[INFO] %s: %zu rays, %u hits, %u near an edge or tie, %u different\n", label, rays.size(),
                    hit_count, edge, differ);
        CHECK(differ == 0u);
        CHECK(hit_count * 2u > rays.size());
    }

    // A mesh of `tris` triangles (a strip of quads), 12-byte vertices and 16- or 32-bit indices.
    struct BenchMesh
    {
        GuestBuffer vertices{};
        GuestBuffer indices{};
        uint32_t tris{0};
        uint32_t vertex_count{0};
        bool index16{false};
    };

    BenchMesh benchMesh(Fixture& f, uint32_t tris, float z)
    {
        BenchMesh m{};
        m.tris = tris;
        const uint32_t quads = (tris + 1u) / 2u;
        m.vertex_count = (quads + 1u) * 2u;
        m.index16 = m.vertex_count <= 0x10000u;
        m.vertices = f.buffer(uint64_t{m.vertex_count} * 12u);
        m.indices = f.buffer(align256(uint64_t{tris} * 3u * (m.index16 ? 2u : 4u)));
        auto* v = reinterpret_cast<float*>(m.vertices.cpu);
        for (uint32_t i = 0; i < m.vertex_count; ++i)
        {
            v[i * 3u + 0u] = static_cast<float>(i / 2u) * 0.01f;
            v[i * 3u + 1u] = static_cast<float>(i % 2u);
            v[i * 3u + 2u] = z + 0.001f * static_cast<float>(i % 7u);
        }
        for (uint32_t t = 0; t < tris; ++t)
        {
            const uint32_t q = t / 2u;
            const uint32_t idx[2][3] = {{q * 2u, q * 2u + 1u, q * 2u + 2u}, {q * 2u + 1u, q * 2u + 3u, q * 2u + 2u}};
            for (uint32_t k = 0; k < 3u; ++k)
            {
                const uint32_t value = idx[t % 2u][k];
                if (m.index16)
                {
                    const uint16_t s = static_cast<uint16_t>(value);
                    std::memcpy(m.indices.cpu + (t * 3u + k) * 2u, &s, 2u);
                }
                else
                {
                    std::memcpy(m.indices.cpu + (t * 3u + k) * 4u, &value, 4u);
                }
            }
        }
        return m;
    }

    d3d::RaytracingGeometryDesc benchGeometry(const BenchMesh& m)
    {
        d3d::RaytracingGeometryDesc d{};
        d.type = d3d::kRaytracingGeometryTypeTriangles;
        d.flags = d3d::kRaytracingGeometryFlagOpaque;
        d.triangles.index_format = m.index16 ? 57u : kFormatR32Uint;
        d.triangles.vertex_format = kFormatR32G32B32Float;
        d.triangles.index_count = m.tris * 3u;
        d.triangles.vertex_count = m.vertex_count;
        d.triangles.index_buffer = m.indices.va;
        d.triangles.vertex_buffer.start_address = m.vertices.va;
        d.triangles.vertex_buffer.stride_in_bytes = 12;
        return d;
    }

    // --bench [frames]: per frame the build work of a gameplay frame of the title (scratch/runs/rt5, AME_BVH_LOG
    // summaries over its last 100 frames): about 21 BLAS builds of 169K triangles, 9 of them PERFORM_UPDATE refits of
    // ALLOW_UPDATE structures, 8 rehydrates of 15K triangles, 4 COMPACT copies, 5 TLAS builds of 3.2K instances.
    // Prints the wall time per frame (record, execute, wait); AME_GPU_PROFILE=<frames> adds the GPU breakdown.
    int bench(Fixture& f, const Builder& b, BuilderObject& obj, uint32_t frames)
    {
        struct Blas
        {
            BenchMesh mesh{};
            uint32_t flags{0};
            uint64_t va{0};
            uint64_t bytes{0};
            d3d::RaytracingGeometryDesc geo{};
        };
        constexpr uint32_t kRefitTris[] = {16000, 12000, 10000, 8000, 8000, 6000, 6000, 4000, 2000};
        constexpr uint32_t kBuildTris[] = {20000, 16000, 12000, 10000, 8000, 8000, 6000, 6000, 4000, 4000, 2000, 1000};
        constexpr uint32_t kRehydrateTris[] = {4000, 3000, 2000, 2000, 1500, 1200, 800, 500};
        constexpr uint32_t kTlasInstances[] = {2560, 256, 256, 64, 64};
        constexpr uint32_t kCompacted = 4;
        constexpr uint32_t kUpdate = d3d::kRaytracingBuildFlagAllowUpdate;
        constexpr uint32_t kCompact = d3d::kRaytracingBuildFlagAllowCompaction;

        std::vector<Blas> blases;
        auto add = [&](uint32_t tris, uint32_t flags) {
            Blas x{};
            x.mesh = benchMesh(f, tris, static_cast<float>(blases.size()));
            x.flags = flags;
            x.geo = benchGeometry(x.mesh);
            d3d::BuildRaytracingAccelerationStructureInputs in{};
            in.type = d3d::kRaytracingTypeBottomLevel;
            in.flags = flags;
            in.num_descs = 1;
            in.descs_layout = d3d::kElementsLayoutArray;
            in.descs = reinterpret_cast<uint64_t>(&x.geo);
            d3d::RaytracingPrebuildInfo info{};
            b.prebuild(&obj, &in, nullptr, &info);
            x.bytes = info.result_data_max_size_in_bytes;
            blases.push_back(x);
        };
        for (uint32_t t : kRefitTris) add(t, kUpdate | kCompact | d3d::kRaytracingBuildFlagPreferFastTrace);
        const size_t first_build = blases.size();
        for (uint32_t t : kBuildTris) add(t, kCompact | d3d::kRaytracingBuildFlagPreferFastBuild);
        const size_t first_rehydrate = blases.size();
        for (uint32_t t : kRehydrateTris)
            add(t, d3d::kRaytracingBuildFlagPreferFastTrace | d3d::kRaytracingBuildFlagMinimizeMemory);
        uint64_t as_bytes = 0;
        for (Blas& x : blases)
        {
            x.va = as_bytes;
            as_bytes = align256(as_bytes + x.bytes);
        }
        std::vector<uint64_t> compact_off;
        for (uint32_t i = 0; i < kCompacted; ++i)
        {
            compact_off.push_back(as_bytes);
            as_bytes = align256(as_bytes + blases[first_build + i].bytes);
        }
        std::vector<uint64_t> tlas_off;
        uint32_t instances_total = 0;
        for (uint32_t n : kTlasInstances)
        {
            tlas_off.push_back(as_bytes);
            as_bytes = align256(as_bytes + d3d::native_rt::tlasShadowBytes(n));
            instances_total += n;
        }
        const GuestBuffer as = f.buffer(as_bytes);
        const GuestBuffer post = f.buffer(blases.size() * 8u);
        for (Blas& x : blases) x.va += as.va;
        const GuestBuffer inst = f.buffer(uint64_t{instances_total} * sizeof(d3d::RaytracingInstanceDesc));
        for (uint32_t i = 0; i < instances_total; ++i)
        {
            d3d::RaytracingInstanceDesc d{};
            const float t[12] = {1, 0, 0, static_cast<float>(i % 64u), 0, 1, 0, static_cast<float>(i / 64u),
                                 0, 0, 1, 0};
            std::memcpy(d.transform, t, sizeof(t));
            d.instance_id_and_mask = i | (0xFFu << 24);
            d.acceleration_structure = blases[i % blases.size()].va;
            std::memcpy(inst.cpu + uint64_t{i} * sizeof(d), &d, sizeof(d));
        }

        auto blasDesc = [&](size_t i, uint32_t extra) {
            d3d::BuildRaytracingAccelerationStructureBatchedDesc2 d{};
            d.desc.dest_acceleration_structure_data = blases[i].va;
            d.desc.source_acceleration_structure_data = (extra & d3d::kRaytracingBuildFlagPerformUpdate) ? blases[i].va
                                                                                                         : 0u;
            d.desc.inputs.type = d3d::kRaytracingTypeBottomLevel;
            d.desc.inputs.flags = blases[i].flags | extra;
            d.desc.inputs.num_descs = 1;
            d.desc.inputs.descs_layout = d3d::kElementsLayoutArray;
            d.desc.inputs.descs = reinterpret_cast<uint64_t>(&blases[i].geo);
            return d;
        };
        std::vector<d3d::RaytracingPostbuildInfoDesc> postbuild(blases.size());
        for (size_t i = 0; i < blases.size(); ++i)
        {
            postbuild[i] = {post.va + i * 8u, d3d::kRaytracingPostbuildCompactedSize, 0u};
        }

        // The first frame builds everything once; later frames refit, rebuild and rehydrate.
        auto recordFrame = [&](bool first) {
            std::vector<d3d::BuildRaytracingAccelerationStructureBatchedDesc2> batch;
            for (size_t i = 0; i < first_build; ++i)
            {
                batch.push_back(blasDesc(i, first ? 0u : d3d::kRaytracingBuildFlagPerformUpdate));
            }
            for (size_t i = first_build; i < first_rehydrate; ++i)
            {
                auto d = blasDesc(i, 0u);
                d.num_postbuild_info_descs = 1;
                d.postbuild_info_descs = reinterpret_cast<uint64_t>(&postbuild[i]);
                batch.push_back(d);
            }
            b.batched(&obj, f.list, static_cast<uint32_t>(batch.size()), batch.data());
            batch.clear();
            for (size_t i = first_rehydrate; i < blases.size(); ++i) batch.push_back(blasDesc(i, 0u));
            b.batched(&obj, f.list, static_cast<uint32_t>(batch.size()), batch.data());
            for (uint32_t i = 0; i < kCompacted; ++i)
            {
                b.copy(&obj, f.list, as.va + compact_off[i], blases[first_build + i].va,
                       d3d::kRaytracingCopyModeCompact);
            }
            uint32_t first_instance = 0;
            for (size_t t = 0; t < tlas_off.size(); ++t)
            {
                d3d::BuildRaytracingAccelerationStructureBatchedDesc2 d{};
                d.desc.dest_acceleration_structure_data = as.va + tlas_off[t];
                d.desc.inputs.type = d3d::kRaytracingTypeTopLevel;
                d.desc.inputs.num_descs = kTlasInstances[t];
                d.desc.inputs.descs_layout = d3d::kElementsLayoutArray;
                d.desc.inputs.descs = inst.va + uint64_t{first_instance} * sizeof(d3d::RaytracingInstanceDesc);
                first_instance += kTlasInstances[t];
                b.set64(&obj, true);
                b.batched(&obj, f.list, 1, &d);
                b.set64(&obj, false);
            }
        };

        using Clock = std::chrono::steady_clock;
        recordFrame(true);
        f.submit();
        std::vector<double> ms;
        for (uint32_t i = 0; i < frames; ++i)
        {
            const auto t0 = Clock::now();
            recordFrame(false);
            f.submit();
            const auto t1 = Clock::now();
            ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            if (d3d::gpuProfileEnabled()) d3d::gpuProfilePresent(t1 - t0);
        }
        std::sort(ms.begin(), ms.end());
        double sum = 0;
        for (double v : ms) sum += v;
        uint64_t tris = 0;
        for (const Blas& x : blases) tris += x.mesh.tris;
        std::printf("[BENCH] %s: %u frames, per frame %zu BLAS (%" PRIu64 " triangles, %zu refits), %u COMPACT, %zu "
                    "TLAS (%u instances): mean %.3f ms, median %.3f ms, min %.3f ms, max %.3f ms\n",
                    f.dev->vk->deviceName().c_str(), frames, blases.size(), tris, first_build, kCompacted,
                    tlas_off.size(), instances_total, sum / static_cast<double>(ms.size()), ms[ms.size() / 2u],
                    ms.front(), ms.back());
        CHECK(d3d::native_rt::deviceAddressAt(*f.dev, as.va + tlas_off[0]) != 0u);
        return 0;
    }

    // Rehydration as the title does it: RehydrateRaytracingAccelerationStructureBatched2X in place over dehydrated
    // blobs it streamed in at their console size, then a TLAS over them. Mesh 0's blob holds its shadow tables; the
    // others are smaller (the console packs several triangles per leaf), so their tables must go elsewhere. Every
    // byte of the blob buffer but the tables written in place must stay as the title wrote it.
    void rehydrateScene(Fixture& f, const Builder& b, BuilderObject& obj, const rt::Scene& scene,
                        const BuiltScene& built)
    {
        constexpr uint32_t kHeaderDehydrated = 0x01000000u; // XboxBvh4Header_Flags_Dehydrated
        BuiltScene s{};
        s.inputs = built.inputs;
        s.vertex_off = built.vertex_off;
        s.index_off = built.index_off;
        std::vector<std::vector<d3d::RaytracingGeometryDesc>> geos;
        std::vector<uint64_t> capacity;
        uint64_t bytes = 0;
        for (size_t mi = 0; mi < scene.meshes.size(); ++mi)
        {
            geos.push_back(geometryDescs(scene, s, mi));
            const uint64_t tris = scene.meshes[mi].indices.size() / 3u;
            const uint64_t shadow_bytes = d3d::native_rt::blasShadowBytes(static_cast<uint32_t>(geos.back().size()), tris);
            const uint64_t cap = mi == 0 ? (shadow_bytes + 63u) & ~uint64_t{63}
                                         : std::max<uint64_t>(128u, (shadow_bytes / 2u) & ~uint64_t{63});
            s.blas_off.push_back(bytes);
            s.blas_bytes.push_back(shadow_bytes);
            capacity.push_back(cap);
            // Whatever the title keeps after a blob starts right at its end.
            bytes = align256(bytes + cap + 64u);
        }
        s.tlas_off = bytes;
        s.tlas_bytes = d3d::native_rt::tlasShadowBytes(scene.instances.size());
        s.as = f.buffer(s.tlas_off + s.tlas_bytes);
        std::memset(s.as.cpu, 0xA5, s.as.size);
        std::vector<uint64_t> cpu_src;
        std::vector<d3d::BuildRaytracingAccelerationStructureDesc> descs;
        for (size_t mi = 0; mi < scene.meshes.size(); ++mi)
        {
            x::XboxBvh4Header h{};
            h.flags = x::kVersion2403 | x::kHeaderBottomLevel | kHeaderDehydrated;
            h.totalSizeIn64BNodes = static_cast<uint32_t>(capacity[mi] / 64u - 1u);
            std::memcpy(s.as.cpu + s.blas_off[mi], &h, sizeof(h));
            cpu_src.push_back(reinterpret_cast<uint64_t>(s.as.cpu + s.blas_off[mi]));
            d3d::BuildRaytracingAccelerationStructureDesc d{};
            d.dest_acceleration_structure_data = s.as.va + s.blas_off[mi];
            d.source_acceleration_structure_data = d.dest_acceleration_structure_data;
            d.inputs.type = d3d::kRaytracingTypeBottomLevel;
            d.inputs.flags = d3d::kRaytracingBuildFlagXboxDehydrate | d3d::kRaytracingBuildFlagPreferFastTrace |
                             d3d::kRaytracingBuildFlagMinimizeMemory;
            d.inputs.num_descs = static_cast<uint32_t>(geos[mi].size());
            d.inputs.descs_layout = d3d::kElementsLayoutArray;
            d.inputs.descs = reinterpret_cast<uint64_t>(geos[mi].data());
            descs.push_back(d);
        }
        const std::vector<uint8_t> before(s.as.cpu, s.as.cpu + s.tlas_off);
        s.instances = f.buffer(scene.instances.size() * sizeof(d3d::RaytracingInstanceDesc));
        for (size_t i = 0; i < scene.instances.size(); ++i)
        {
            const auto& in = scene.instances[i];
            d3d::RaytracingInstanceDesc d{};
            std::memcpy(d.transform, in.transform.data(), sizeof(d.transform));
            d.instance_id_and_mask = (in.custom_index & 0xFFFFFFu) | (uint32_t{in.mask} << 24);
            d.contribution_to_hit_group_and_flags = (in.flags & 0xFFu) << 24;
            d.acceleration_structure = s.as.va + s.blas_off[in.mesh];
            std::memcpy(s.instances.cpu + i * sizeof(d), &d, sizeof(d));
        }

        CHECK(b.rehydrate(&obj, f.list, static_cast<uint32_t>(descs.size()), descs.data(), cpu_src.data()) == kHrOk);
        d3d::BuildRaytracingAccelerationStructureBatchedDesc2 t{};
        t.desc.dest_acceleration_structure_data = s.as.va + s.tlas_off;
        t.desc.inputs.type = d3d::kRaytracingTypeTopLevel;
        t.desc.inputs.num_descs = static_cast<uint32_t>(scene.instances.size());
        t.desc.inputs.descs_layout = d3d::kElementsLayoutArray;
        t.desc.inputs.descs = s.instances.va;
        b.batched(&obj, f.list, 1, &t);
        f.submit();

        for (size_t mi = 0; mi < scene.meshes.size(); ++mi)
        {
            const uint64_t va = s.as.va + s.blas_off[mi];
            const uint64_t at = d3d::native_rt::shadowAddressAt(*f.dev, va);
            const bool fits = s.blas_bytes[mi] <= capacity[mi];
            CHECK(fits ? at == va : at != 0u && at != va);
            s.blas_shadow.push_back(at);
        }
        uint64_t changed = 0;
        for (uint64_t off = 0; off < s.tlas_off; ++off)
        {
            bool tables = false;
            for (size_t mi = 0; mi < scene.meshes.size(); ++mi)
            {
                tables |= s.blas_shadow[mi] == s.as.va + s.blas_off[mi] && off >= s.blas_off[mi] &&
                          off < s.blas_off[mi] + s.blas_bytes[mi];
            }
            if (!tables && s.as.cpu[off] != before[off] && changed++ < 4u)
            {
                std::fprintf(stderr, "  rehydrate: the title's byte at +0x%llx changed (0x%02X -> 0x%02X)\n",
                             static_cast<unsigned long long>(off), before[off], s.as.cpu[off]);
            }
        }
        CHECK(changed == 0u);
        checkShadow(scene, s, "rehydrate");
        checkTraces(f, scene, s.as.va + s.tlas_off, "rehydrate");
    }

    // A BLAS whose index buffers name vertices past VertexCount (16- and 32-bit indices): only the range VertexCount
    // spans is resolved for the shadow pass, and a read past it may leave every mapping (a fatal MMU fault on NVIDIA,
    // rt3). Such triangles must come out inactive, the others as written.
    void outOfRangeIndices(Fixture& f, const Builder& b, BuilderObject& obj)
    {
        constexpr uint32_t kFormatR16Uint = 57;
        const float vertices[9] = {0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f};
        const uint32_t indices32[6] = {0u, 1u, 2u, 0u, 0x40000000u, 2u};
        const uint16_t indices16[6] = {2u, 1u, 0u, 0xFFFFu, 1u, 2u};
        const GuestBuffer in = f.buffer(256u);
        std::memcpy(in.cpu, vertices, sizeof(vertices));
        std::memcpy(in.cpu + 64u, indices32, sizeof(indices32));
        std::memcpy(in.cpu + 128u, indices16, sizeof(indices16));
        d3d::RaytracingGeometryDesc geos[2]{};
        for (uint32_t g = 0; g < 2u; ++g)
        {
            auto& t = geos[g].triangles;
            geos[g].type = d3d::kRaytracingGeometryTypeTriangles;
            geos[g].flags = d3d::kRaytracingGeometryFlagOpaque;
            t.index_format = g == 0 ? kFormatR32Uint : kFormatR16Uint;
            t.vertex_format = kFormatR32G32B32Float;
            t.index_count = 6u;
            t.vertex_count = 3u;
            t.index_buffer = in.va + (g == 0 ? 64u : 128u);
            t.vertex_buffer.start_address = in.va;
            t.vertex_buffer.stride_in_bytes = 12;
        }
        d3d::BuildRaytracingAccelerationStructureBatchedDesc2 d{};
        d.desc.inputs.type = d3d::kRaytracingTypeBottomLevel;
        d.desc.inputs.flags = d3d::kRaytracingBuildFlagPreferFastTrace;
        d.desc.inputs.num_descs = 2u;
        d.desc.inputs.descs_layout = d3d::kElementsLayoutArray;
        d.desc.inputs.descs = reinterpret_cast<uint64_t>(geos);
        d3d::RaytracingPrebuildInfo info{};
        b.prebuild(&obj, &d.desc.inputs, nullptr, &info);
        const GuestBuffer as = f.buffer(info.result_data_max_size_in_bytes);
        d.desc.dest_acceleration_structure_data = as.va;
        b.batched(&obj, f.list, 1, &d);
        f.submit();
        CHECK(!f.dev->vk->deviceLost());
        CHECK(d3d::native_rt::deviceAddressAt(*f.dev, as.va) != 0u);

        // Leaves in (geometry, primitive) order: geometry 0's first triangle, then geometry 1's.
        const uint8_t* leaves = as.cpu + d3d::native_rt::blasLeavesOffset(2u);
        for (uint32_t leaf = 0; leaf < 4u; ++leaf)
        {
            const bool valid = leaf == 0u || leaf == 2u;
            for (uint32_t k = 0; k < 9u; ++k)
            {
                const uint32_t got = wordAt(leaves + leaf * shadow::kLeafBytes + k * 4u);
                const uint32_t corner = leaf == 0u ? k / 3u : indices16[k / 3u];
                if (valid)
                {
                    CHECK(got == std::bit_cast<uint32_t>(vertices[corner * 3u + k % 3u]));
                }
                else
                {
                    CHECK(std::isnan(std::bit_cast<float>(got)));
                }
            }
        }
        std::printf("[INFO] out-of-range indices: %s\n", f.dev->vk->deviceLost() ? "device lost" : "inactive triangles");
    }

    // The title's geometry encodings (docs/native_raytracing.md "Title geometry encodings"): IndexFormat
    // R16_TYPELESS is a packed index stream (meshlets of 7-bit corners into a 16-bit index table) and VertexFormat
    // R32G32_FLOAT quantized positions scaled by a header before the vertices; StrideInBytes bit 15 reverses the
    // packed winding. The stream is laid out here from its parts, so the expected leaves do not go through the
    // decoder under test; the meshlet past 64Ki table entries, the gap between records and table, the bits
    // LoadTriangles ignores and the unaligned IndexBuffer are what the title's streams were read wrongly over.
    void titleEncodings(Fixture& f, const Builder& b, BuilderObject& obj)
    {
        constexpr uint32_t kFormatR16Typeless = 53;
        constexpr uint32_t kFormatQuantized = 16; // R32G32_FLOAT
        constexpr uint32_t kVertices = 300, kTris = 48, kGap = 3;
        constexpr uint32_t kStride = 12;
        constexpr uint32_t kMeshletFirst[3] = {0u, 100u, 0x10000u + 5u};
        constexpr uint32_t kTableEntries = 0x10000u + 5u + 128u;
        std::mt19937 rng(7);
        const auto random = [&](uint32_t n) { return static_cast<uint32_t>(rng() % n); };

        // Quantized vertices: 24-, 24- and 16-bit integers, small enough for the scaled sums to be exact.
        struct Q
        {
            uint32_t a, b, c;
        };
        std::vector<Q> q(kVertices);
        for (Q& v : q) v = {random(60000u), 256u + random(60000u), random(65536u)};
        const float offset[3] = {1.5f, -2.0f, 3.0f}, scale[3] = {0.25f, 0.5f, 1.0f / 1024.0f};
        constexpr uint32_t kPermutation = 1; // (y, z, x)
        const GuestBuffer vb = f.buffer(128u + kVertices * kStride);
        std::memcpy(vb.cpu + 96u, offset, sizeof(offset));
        std::memcpy(vb.cpu + 108u, &kPermutation, 4u);
        std::memcpy(vb.cpu + 112u, scale, sizeof(scale));
        for (uint32_t i = 0; i < kVertices; ++i)
        {
            const uint32_t w[2] = {(q[i].a << 8) | (q[i].b & 0xFFu), (q[i].b >> 8) | (q[i].c << 16)};
            std::memcpy(vb.cpu + 128u + i * kStride, w, sizeof(w));
        }

        // The packed stream at IndexBuffer & ~3.
        std::vector<uint16_t> table(kTableEntries);
        for (uint16_t& e : table) e = static_cast<uint16_t>(random(kVertices));
        std::vector<uint32_t> records(kTris);
        std::vector<uint32_t> corners(kTris * 3u); // table entries, in record order
        for (uint32_t t = 0; t < kTris; ++t)
        {
            const uint32_t m = t % 3u;
            uint32_t l[3];
            for (uint32_t& c : l) c = random(128u);
            records[t] = l[0] | (l[1] << 7) | (l[2] << 14) | (m << 21);
            for (uint32_t k = 0; k < 3u; ++k) corners[t * 3u + k] = kMeshletFirst[m] + l[k];
        }
        const uint32_t records_at = 12u + 3u * 16u;
        const uint32_t table_at = records_at + (kTris + kGap) * 4u;
        const GuestBuffer in = f.buffer(64u + table_at + kTableEntries * 2u);
        uint8_t* s = in.cpu + 64u;
        const uint32_t head[3] = {3u | 0x80000u, kTris + kGap, 0x80000007u};
        std::memcpy(s, head, sizeof(head));
        for (uint32_t m = 0; m < 3u; ++m)
        {
            const uint32_t h[4] = {((kMeshletFirst[m] >> 16) << 14) | 0x80000003u, (kMeshletFirst[m] & 0xFFFFu) | 0xABCD0000u,
                                   0xFFFFFFFFu, 0u};
            std::memcpy(s + 12u + m * 16u, h, sizeof(h));
        }
        std::memcpy(s + records_at, records.data(), records.size() * 4u);
        std::memcpy(s + table_at, table.data(), table.size() * 2u);

        d3d::RaytracingGeometryDesc geos[2]{};
        for (uint32_t g = 0; g < 2u; ++g)
        {
            auto& t = geos[g].triangles;
            geos[g].type = d3d::kRaytracingGeometryTypeTriangles;
            geos[g].flags = d3d::kRaytracingGeometryFlagOpaque;
            t.index_format = kFormatR16Typeless;
            t.vertex_format = kFormatQuantized;
            t.index_count = kTris * 3u;
            t.vertex_count = kVertices;
            t.index_buffer = in.va + 64u + 2u;
            t.vertex_buffer.start_address = vb.va + 128u;
            t.vertex_buffer.stride_in_bytes = kStride | (g == 1 ? 0x8000u : 0u);
        }
        std::vector<uint32_t> expect[2];
        for (uint32_t g = 0; g < 2u; ++g)
        {
            for (uint32_t t = 0; t < kTris; ++t)
            {
                for (uint32_t k = 0; k < 3u; ++k)
                {
                    expect[g].push_back(table[corners[t * 3u + (g == 1 ? 2u - k : k)]]);
                }
            }
            std::vector<uint32_t> got;
            CHECK(d3d::native_rt::triangleIndices(geos[g].triangles, kTris, got));
            CHECK(got == expect[g]);
        }

        d3d::BuildRaytracingAccelerationStructureBatchedDesc2 d{};
        d.desc.inputs.type = d3d::kRaytracingTypeBottomLevel;
        d.desc.inputs.flags = d3d::kRaytracingBuildFlagPreferFastTrace;
        d.desc.inputs.num_descs = 2u;
        d.desc.inputs.descs_layout = d3d::kElementsLayoutArray;
        d.desc.inputs.descs = reinterpret_cast<uint64_t>(geos);
        d3d::RaytracingPrebuildInfo info{};
        b.prebuild(&obj, &d.desc.inputs, nullptr, &info);
        CHECK(info.result_data_max_size_in_bytes == d3d::native_rt::blasShadowBytes(2u, 2u * kTris));
        const GuestBuffer as = f.buffer(info.result_data_max_size_in_bytes);
        d.desc.dest_acceleration_structure_data = as.va;
        b.batched(&obj, f.list, 1, &d);
        f.submit();
        CHECK(!f.dev->vk->deviceLost());
        CHECK(d3d::native_rt::deviceAddressAt(*f.dev, as.va) != 0u);

        const uint8_t* leaves = as.cpu + d3d::native_rt::blasLeavesOffset(2u);
        uint32_t mismatches = 0;
        for (uint32_t g = 0; g < 2u; ++g)
        {
            for (uint32_t t = 0; t < kTris; ++t)
            {
                for (uint32_t k = 0; k < 3u; ++k)
                {
                    const Q& v = q[expect[g][t * 3u + k]];
                    const float p[3] = {offset[0] + scale[0] * static_cast<float>(v.a),
                                        offset[1] + scale[1] * static_cast<float>(v.b),
                                        offset[2] + scale[2] * static_cast<float>(v.c)};
                    const float want[3] = {p[1], p[2], p[0]};
                    for (uint32_t c = 0; c < 3u; ++c)
                    {
                        const uint32_t got = wordAt(leaves + ((g * kTris + t) * shadow::kLeafBytes) + (k * 3u + c) * 4u);
                        mismatches += got != std::bit_cast<uint32_t>(want[c]) ? 1u : 0u;
                    }
                }
            }
        }
        CHECK(mismatches == 0u);
        std::printf("[INFO] title encodings: %u leaf coordinate mismatches\n", mismatches);
    }

    int run(uint32_t bench_frames)
    {
        // This test runs only on the GPU it is pointed at, so it never lands on a device in use elsewhere.
        if (!std::getenv("AME_VK_DEVICE"))
        {
            std::printf("[SKIP] set AME_VK_DEVICE to choose the GPU\n");
            return 77;
        }
        ame::nt::MemorySpace mem;
        ame::xbox::HleEnvironment env{};
        env.memory = &mem;
        ame::xbox::hleConfigure(std::move(env));

        d3d::XboxCreateDeviceParameters dev_params{};
        dev_params.version = 1u;
        const auto iid_dev = iidOf<slots::ID3D12Device11>();
        void* raw_dev = nullptr;
        if (d3d::d3d12XboxCreateDevice(nullptr, &dev_params, &iid_dev, &raw_dev) != kHrOk || !raw_dev)
        {
            std::printf("[SKIP] no usable Vulkan device\n");
            return 77;
        }
        Fixture f{};
        f.dev = static_cast<d3d::Device*>(raw_dev);
        if (!d3d::native_rt::available(*f.dev))
        {
            std::printf("[SKIP] %s: no ray queries (or AME_RT_NATIVE is not 1)\n", f.dev->vk->deviceName().c_str());
            return 77;
        }
        std::printf("[INFO] device: %s\n", f.dev->vk->deviceName().c_str());

        ame::xbox::HleRegistry reg;
        const Builder b = resolveBuilder(reg);
        CHECK(b.ctor && b.dtor && b.batched && b.copy && b.prebuild && b.set64);
        if (!b.ctor || !b.dtor || !b.batched || !b.copy || !b.prebuild || !b.set64) return 1;

        d3d::CommandQueueDesc qd{d3d::kCommandListTypeDirect, 0, 0, 0};
        const auto iid_q = iidOf<slots::ID3D12CommandQueue>();
        const auto iid_a = iidOf<slots::ID3D12CommandAllocator>();
        const auto iid_l = iidOf<slots::ID3D12GraphicsCommandList>();
        CHECK(vtableFn<FnCreateQueue>(f.dev, slots::ID3D12Device::CreateCommandQueue)(f.dev, &qd, &iid_q, &f.queue) ==
              kHrOk);
        CHECK(vtableFn<FnCreateAlloc>(f.dev, slots::ID3D12Device::CreateCommandAllocator)(
                  f.dev, d3d::kCommandListTypeDirect, &iid_a, &f.alloc) == kHrOk);
        CHECK(vtableFn<FnCreateList>(f.dev, slots::ID3D12Device::CreateCommandList)(
                  f.dev, 0, d3d::kCommandListTypeDirect, f.alloc, nullptr, &iid_l, &f.list) == kHrOk);

        BuilderObject obj{};
        CHECK(b.ctor(&obj, f.dev, false) == &obj);
        if (bench_frames != 0)
        {
            return bench(f, b, obj, bench_frames);
        }

        // 1) A full build (the BLAS records ask for an update of a structure that does not exist yet).
        rt::Scene scene = rt::makeScene(rt::SceneMode::clean);
        BuiltScene s = layOut(f, b, obj, scene);
        recordBuilds(f, b, obj, scene, s);
        f.submit();
        checkShadow(scene, s, "build");
        checkTraces(f, scene, s.as.va + s.tlas_off, "build");

        // The table lifted programs read maps the TLAS shadow range to the native structure.
        const std::vector<uint32_t> table = d3d::native_rt::asTableWords(*f.dev);
        namespace layout = ame::shader::address_table_layout;
        CHECK(table.size() >= layout::kHeaderWords + layout::kEntryWords && table[0] == 1u);
        if (table.size() >= layout::kHeaderWords + layout::kEntryWords)
        {
            const uint32_t* e = table.data() + layout::kHeaderWords;
            const uint64_t base = e[0] | uint64_t{e[1]} << 32;
            const uint64_t end = e[2] | uint64_t{e[3]} << 32;
            const uint64_t delta = e[4] | uint64_t{e[5]} << 32;
            CHECK(base == s.as.va + s.tlas_off);
            CHECK(end == base + s.tlas_bytes);
            CHECK(base + delta == d3d::native_rt::deviceAddressAt(*f.dev, base));
        }

        // 2) An update of every BLAS over moved vertices, and a TLAS rebuild.
        const uint64_t blas0 = d3d::native_rt::deviceAddressAt(*f.dev, s.as.va + s.blas_off[0]);
        for (size_t mi = 0; mi < scene.meshes.size(); ++mi)
        {
            for (auto& v : scene.meshes[mi].vertices)
            {
                v[0] += 0.0371f;
                v[1] -= 0.0213f;
                v[2] += 0.0127f;
            }
            std::memcpy(s.inputs.cpu + s.vertex_off[mi], scene.meshes[mi].vertices.data(),
                        scene.meshes[mi].vertices.size() * 12u);
        }
        recordBuilds(f, b, obj, scene, s);
        f.submit();
        CHECK(d3d::native_rt::deviceAddressAt(*f.dev, s.as.va + s.blas_off[0]) == blas0); // updated in place
        checkShadow(scene, s, "update");
        checkTraces(f, scene, s.as.va + s.tlas_off, "update");

        // 3) COMPACT copy of the TLAS: a structure at the destination with the same shadow tables.
        const GuestBuffer compacted = f.buffer(s.tlas_bytes);
        b.copy(&obj, f.list, compacted.va, s.as.va + s.tlas_off, d3d::kRaytracingCopyModeCompact);
        f.submit();
        CHECK(std::memcmp(compacted.cpu, s.as.cpu + s.tlas_off, s.tlas_bytes) == 0);
        checkTraces(f, scene, compacted.va, "compact");
        CHECK(d3d::native_rt::asTableWords(*f.dev)[0] == 2u);

        // 4) The COMPACT destination shares the source's structure: updating the BLASes and rebuilding the TLAS
        // after compacting both must leave the copies' structures alone (a BLAS copy is then the update's source).
        // The TLAS copy is not traced after that: its BLASes changed under it, which DXR requires a rebuild for.
        const GuestBuffer blas_copy = f.buffer(s.blas_bytes[0]);
        b.copy(&obj, f.list, blas_copy.va, s.as.va + s.blas_off[0], d3d::kRaytracingCopyModeCompact);
        f.submit();
        const uint64_t tlas_copy_addr = d3d::native_rt::deviceAddressAt(*f.dev, compacted.va);
        const uint64_t blas_copy_addr = d3d::native_rt::deviceAddressAt(*f.dev, blas_copy.va);
        CHECK(blas_copy_addr == d3d::native_rt::deviceAddressAt(*f.dev, s.as.va + s.blas_off[0]));
        for (size_t mi = 0; mi < scene.meshes.size(); ++mi)
        {
            for (auto& v : scene.meshes[mi].vertices) v[2] += 0.25f;
            std::memcpy(s.inputs.cpu + s.vertex_off[mi], scene.meshes[mi].vertices.data(),
                        scene.meshes[mi].vertices.size() * 12u);
        }
        recordBuilds(f, b, obj, scene, s);
        f.submit();
        CHECK(d3d::native_rt::deviceAddressAt(*f.dev, compacted.va) == tlas_copy_addr);
        CHECK(d3d::native_rt::deviceAddressAt(*f.dev, blas_copy.va) == blas_copy_addr);
        CHECK(d3d::native_rt::deviceAddressAt(*f.dev, s.as.va + s.blas_off[0]) != blas_copy_addr);
        CHECK(d3d::native_rt::deviceAddressAt(*f.dev, s.as.va + s.tlas_off) != tlas_copy_addr);
        checkShadow(scene, s, "update after compact");
        checkTraces(f, scene, s.as.va + s.tlas_off, "update after compact");

        // 5) Rehydrated BLASes in blobs that do not all hold the shadow tables.
        CHECK(scene.meshes.size() >= 2u && b.rehydrate);
        if (b.rehydrate) rehydrateScene(f, b, obj, scene, s);

        // 6) Indices past VertexCount.
        outOfRangeIndices(f, b, obj);

        // 7) The title's packed indices and quantized positions.
        titleEncodings(f, b, obj);

        b.dtor(&obj);
        for (const GuestBuffer& g : f.buffers) vtableFn<FnRelease>(g.res, slots::IGraphicsUnknown::Release)(g.res);
        vtableFn<FnRelease>(f.list, slots::IGraphicsUnknown::Release)(f.list);
        vtableFn<FnRelease>(f.alloc, slots::IGraphicsUnknown::Release)(f.alloc);
        vtableFn<FnRelease>(f.queue, slots::IGraphicsUnknown::Release)(f.queue);
        return 0;
    }
} // namespace

int main(int argc, char** argv)
{
    uint32_t bench_frames = 0;
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0)
    {
        bench_frames = argc > 2 ? static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 10)) : 50u;
    }
    const int rc = run(bench_frames);
    if (rc != 0) return rc;
    if (g_failures != 0)
    {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("native_rt_builder: all checks passed\n");
    return 0;
}
