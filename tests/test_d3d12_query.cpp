// d3d12_xs queries end to end: fixtures/d3d12_query_win64.c nests occlusion queries the way GTA 6 does, nests a
// binary occlusion query, keeps a query open across a memory wait and resolves a slot that was never begun, around a
// pipeline statistics query (real VS + PS from AME_SHADERS_RPF), and predicates draws on 64-bit values. Vulkan allows
// one active query of a type at a time, so nested D3D12 queries are split into segments and summed. Skips (77)
// without archive or Vulkan.

#include "apps/dev/shader_archive.hpp"
#include "common/config.hpp"
#include "nt/runtime.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/hle_registry.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <filesystem>

#ifndef AME_D3D12_QUERY_EXE
#error "AME_D3D12_QUERY_EXE path must be defined"
#endif

namespace
{
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;
    constexpr const char* kVsName = "VS_TrailIntersect_FullScreen_071514dd_Wrapped";
    constexpr const char* kPsName = "PS_PuddleDetect_Zero_4b73ea93_Wrapped";

    struct Guid
    {
        uint8_t bytes[16];
    };

    // Mirrors fixture_context in d3d12_query_win64.c.
    struct FixtureContext
    {
        const void* vs;
        uint64_t vs_size;
        const void* ps;
        uint64_t ps_size;
        Guid iid_device, iid_queue, iid_allocator, iid_list, iid_heap, iid_root_signature, iid_pso, iid_resource;
        Guid iid_fence, iid_query_heap;
        uint32_t unknown_release;
        uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_heap, dev_create_root_signature;
        uint32_t dev_create_pipeline_state, dev_create_committed, dev_create_rtv, dev_create_fence;
        uint32_t dev_create_query_heap;
        uint32_t heap_cpu_start;
        uint32_t res_map, res_gpu_va;
        uint32_t list_close, list_clear_rtv, list_set_rts, list_viewports, list_scissors, list_topology, list_set_pso;
        uint32_t list_set_root_sig, list_draw, list_begin_query, list_end_query, list_resolve_query, list_wait32;
        uint32_t list_set_predication;
        uint32_t queue_execute, queue_signal;
        uint32_t fence_completed, fence_set_event;
        uint32_t blob_pointer, blob_size;
        uint64_t occlusion[6];
        uint64_t second_nested;
        uint64_t overlapping[2];
        uint64_t statistics[11];
        uint64_t predicated[4];
    };

    template <class I>
    Guid iid()
    {
        Guid g{};
        std::memcpy(g.bytes, I::kIid, 16);
        return g;
    }
} // namespace

int main()
{
    const std::string& rpf = ame::config().debug.shaders_rpf;
    if (rpf.empty() || !std::filesystem::exists(rpf))
    {
        std::printf("[SKIP] AME_SHADERS_RPF not set or missing\n");
        return kSkip;
    }
    std::string err;
    auto archive = ame::dev::readWholeFile(rpf, &err);
    auto vs = archive ? ame::dev::findNamedDxbc(*archive, kVsName) : std::nullopt;
    auto ps = archive ? ame::dev::findNamedDxbc(*archive, kPsName) : std::nullopt;
    if (!vs || !ps)
    {
        std::fprintf(stderr, "[FAIL] %s / %s not found in %s %s\n", kVsName, kPsName, rpf.c_str(), err.c_str());
        return 1;
    }
    archive.reset();

    ame::nt::WindowsRuntime rt;
    if (!rt.initialize())
    {
        std::fprintf(stderr, "[FAIL] windows_runtime::initialize failed\n");
        return 1;
    }
    ame::xbox::HleRegistry hle;
    auto* mod = rt.loader().loadModule(
        AME_D3D12_QUERY_EXE,
        [&](std::string_view dll, const ame::pe::ImportSymbol& sym) -> uint64_t { return hle.resolve(dll, sym); },
        &err);
    if (!mod || !mod->unresolved_imports.empty())
    {
        std::fprintf(stderr, "[FAIL] loading the fixture: %s\n", err.c_str());
        return 1;
    }
    ame::xbox::HleEnvironment env{};
    env.memory = &rt.memory();
    ame::xbox::hleConfigure(std::move(env));

    using L = slots::ID3D12GraphicsCommandList;
    using D = slots::ID3D12Device;
    FixtureContext ctx{};
    ctx.vs = vs->dxbc.data();
    ctx.vs_size = vs->dxbc.size();
    ctx.ps = ps->dxbc.data();
    ctx.ps_size = ps->dxbc.size();
    ctx.iid_device = iid<slots::ID3D12Device11>();
    ctx.iid_queue = iid<slots::ID3D12CommandQueue>();
    ctx.iid_allocator = iid<slots::ID3D12CommandAllocator>();
    ctx.iid_list = iid<slots::ID3D12GraphicsCommandList6>();
    ctx.iid_heap = iid<slots::ID3D12DescriptorHeap>();
    ctx.iid_root_signature = iid<slots::ID3D12RootSignature>();
    ctx.iid_pso = iid<slots::ID3D12PipelineState>();
    ctx.iid_resource = iid<slots::ID3D12Resource>();
    ctx.iid_fence = iid<slots::ID3D12Fence>();
    ctx.iid_query_heap = iid<slots::ID3D12QueryHeap>();
    ctx.unknown_release = slots::IGraphicsUnknown::Release;
    ctx.dev_create_queue = D::CreateCommandQueue;
    ctx.dev_create_allocator = D::CreateCommandAllocator;
    ctx.dev_create_list_x = D::CreateCommandListX;
    ctx.dev_create_heap = D::CreateDescriptorHeap;
    ctx.dev_create_root_signature = D::CreateRootSignature;
    ctx.dev_create_pipeline_state = slots::ID3D12Device2::CreatePipelineState;
    ctx.dev_create_committed = D::CreateCommittedResource;
    ctx.dev_create_rtv = D::CreateRenderTargetView;
    ctx.dev_create_fence = D::CreateFence;
    ctx.dev_create_query_heap = D::CreateQueryHeap;
    ctx.heap_cpu_start = slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart;
    ctx.res_map = slots::ID3D12Resource::Map;
    ctx.res_gpu_va = slots::ID3D12Resource::GetGPUVirtualAddress;
    ctx.list_close = L::Close;
    ctx.list_clear_rtv = L::ClearRenderTargetView;
    ctx.list_set_rts = L::OMSetRenderTargets;
    ctx.list_viewports = L::RSSetViewports;
    ctx.list_scissors = L::RSSetScissorRects;
    ctx.list_topology = L::IASetPrimitiveTopology;
    ctx.list_set_pso = L::SetPipelineState;
    ctx.list_set_root_sig = L::SetGraphicsRootSignature;
    ctx.list_draw = L::DrawInstanced;
    ctx.list_begin_query = L::BeginQuery;
    ctx.list_end_query = L::EndQuery;
    ctx.list_resolve_query = L::ResolveQueryData;
    ctx.list_wait32 = L::Wait32BitValueX;
    ctx.list_set_predication = L::SetPredication;
    ctx.queue_execute = slots::ID3D12CommandQueue::ExecuteCommandLists;
    ctx.queue_signal = slots::ID3D12CommandQueue::Signal;
    ctx.fence_completed = slots::ID3D12Fence::GetCompletedValue;
    ctx.fence_set_event = slots::ID3D12Fence::SetEventOnCompletion;
    ctx.blob_pointer = slots::ID3D10Blob::GetBufferPointer;
    ctx.blob_size = slots::ID3D10Blob::GetBufferSize;

    const uint64_t ret = rt.executeEntry(mod->entry_point_va, reinterpret_cast<uint64_t>(&ctx), 0, 0, 0);
    ame::xbox::hleShutdown();
    if (ret == 0x5C1F0000u)
    {
        std::printf("[SKIP] no Vulkan device with VK_EXT_shader_object/descriptor_buffer/external_memory_host\n");
        return kSkip;
    }
    if (ret != 0x600D0D12u)
    {
        std::fprintf(stderr, "[FAIL] d3d12_query_win64.exe returned 0x%08" PRIX64 "\n", ret);
        return 1;
    }

    struct Expect
    {
        const char* what;
        uint64_t got;
        uint64_t want;
    };
    const Expect expect[] = {
        {"slot 0 (outer occlusion: 32x32 + 16x16 + 8x8 + 4x4)", ctx.occlusion[0], 1360},
        {"slot 1 (nested occlusion: 16x16)", ctx.occlusion[1], 256},
        {"slot 10 (second nested occlusion: 4x4)", ctx.second_nested, 16},
        {"slot 11 (overlapping, ends first: 8x8 + 4x4)", ctx.overlapping[0], 80},
        {"slot 12 (overlapping, ends last: 4x4 + 2x2)", ctx.overlapping[1], 20},
        {"slot 2 (binary inside slot 3: 4x4)", ctx.occlusion[2], 1},
        {"slot 3 (occlusion around slot 2: 4x4)", ctx.occlusion[3], 16},
        {"slot 4 (never begun)", ctx.occlusion[4], 0},
        {"slot 5 (across a memory wait: 16x16 + 8x8)", ctx.occlusion[5], 320},
        {"pipeline statistics IAVertices (10 triangles)", ctx.statistics[0], 30},
        {"pipeline statistics IAPrimitives", ctx.statistics[1], 10},
        {"slot 6 (EQUAL_ZERO on 0: skipped)", ctx.predicated[0], 0},
        {"slot 7 (EQUAL_ZERO on 1 << 32: drawn)", ctx.predicated[1], 64},
        {"slot 8 (NOT_EQUAL_ZERO on 1 << 32: skipped)", ctx.predicated[2], 0},
        {"slot 9 (predication off: drawn)", ctx.predicated[3], 64},
    };
    int failed = 0;
    for (const Expect& e : expect)
    {
        const bool ok = e.got == e.want;
        std::printf("%s %s: %" PRIu64 " (want %" PRIu64 ")\n", ok ? "  ok " : "  BAD", e.what, e.got, e.want);
        failed += ok ? 0 : 1;
    }
    if (failed != 0)
    {
        std::fprintf(stderr, "[FAIL] %d query result(s) wrong\n", failed);
        return 1;
    }
    std::printf("[PASS] nested, binary, never-begun and memory-wait-spanning queries resolve like the console, and "
                "SetPredication skips draws on 64-bit predicates\n");
    return 0;
}
