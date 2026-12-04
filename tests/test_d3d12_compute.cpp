// d3d12_xs compute end to end: fixtures/d3d12_compute_win64.c runs against the HLE with one GTA 6 compute shader
// (AME_SHADERS_RPF). The written buffer must match the CPU expectation. Skips (77) without archive or Vulkan.

#include "apps/dev/shader_archive.hpp"
#include "common/config.hpp"
#include "nt/runtime.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/hle_registry.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

#ifndef AME_D3D12_COMPUTE_EXE
#error "AME_D3D12_COMPUTE_EXE path must be defined"
#endif

namespace
{
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;
    constexpr const char* kShaderName = "GpuParticleSort:CS_GpuSorting_Flip_c9a64187_Wrapped";
    constexpr const char* kConstantsShaderName = "meshlet_culling:CS_InitVisibleCount_3f428a84_Wrapped";

    struct Guid
    {
        uint8_t bytes[16];
    };

    // Mirrors FixtureContext in d3d12_compute_win64.c.
    struct FixtureContext
    {
        const void* shader;
        uint64_t shader_size;
        Guid iid_device, iid_queue, iid_allocator, iid_list, iid_heap, iid_root_signature, iid_pso, iid_resource,
            iid_fence, iid_deserializer;
        uint32_t element_count;
        uint32_t unknown_release;
        uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_heap, dev_increment;
        uint32_t dev_create_root_signature, dev_create_pso, dev_create_committed, dev_create_srv, dev_create_uav;
        uint32_t dev_create_fence, dev_hw_config;
        uint32_t heap_cpu_start, heap_gpu_start;
        uint32_t res_map, res_gpu_va;
        uint32_t list_close, list_dispatch, list_copy_buffer, list_barrier, list_set_pso, list_set_heaps;
        uint32_t list_set_root_sig, list_set_root_table;
        uint32_t queue_execute, queue_signal;
        uint32_t fence_completed, fence_set_event;
        uint32_t blob_pointer, blob_size;
        uint32_t deserializer_get;
        const void* constants_shader;
        uint64_t constants_shader_size;
        uint32_t list_set_root_constants, list_reset, allocator_reset;
        uint32_t hardware_version;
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
    auto shader = archive ? ame::dev::findNamedDxbc(*archive, kShaderName) : std::nullopt;
    auto constants_shader = archive ? ame::dev::findNamedDxbc(*archive, kConstantsShaderName) : std::nullopt;
    if (!shader || !constants_shader)
    {
        std::fprintf(stderr, "[FAIL] %s / %s not found in %s %s\n", kShaderName, kConstantsShaderName, rpf.c_str(),
                     err.c_str());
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
        AME_D3D12_COMPUTE_EXE,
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

    FixtureContext ctx{};
    ctx.shader = shader->dxbc.data();
    ctx.shader_size = shader->dxbc.size();
    ctx.iid_device = iid<slots::ID3D12Device11>();
    ctx.iid_queue = iid<slots::ID3D12CommandQueue>();
    ctx.iid_allocator = iid<slots::ID3D12CommandAllocator>();
    ctx.iid_list = iid<slots::ID3D12GraphicsCommandList6>();
    ctx.iid_heap = iid<slots::ID3D12DescriptorHeap>();
    ctx.iid_root_signature = iid<slots::ID3D12RootSignature>();
    ctx.iid_pso = iid<slots::ID3D12PipelineState>();
    ctx.iid_resource = iid<slots::ID3D12Resource>();
    ctx.iid_fence = iid<slots::ID3D12Fence>();
    ctx.iid_deserializer = iid<slots::ID3D12RootSignatureDeserializer>();
    ctx.element_count = 1000; // not a multiple of the 64-thread group, so the bounds check matters
    ctx.unknown_release = slots::IGraphicsUnknown::Release;
    ctx.dev_create_queue = slots::ID3D12Device::CreateCommandQueue;
    ctx.dev_create_allocator = slots::ID3D12Device::CreateCommandAllocator;
    ctx.dev_create_list_x = slots::ID3D12Device::CreateCommandListX;
    ctx.dev_create_heap = slots::ID3D12Device::CreateDescriptorHeap;
    ctx.dev_increment = slots::ID3D12Device::GetDescriptorHandleIncrementSize;
    ctx.dev_create_root_signature = slots::ID3D12Device::CreateRootSignature;
    ctx.dev_create_pso = slots::ID3D12Device::CreateComputePipelineState;
    ctx.dev_create_committed = slots::ID3D12Device::CreateCommittedResource;
    ctx.dev_create_srv = slots::ID3D12Device::CreateShaderResourceView;
    ctx.dev_create_uav = slots::ID3D12Device::CreateUnorderedAccessView;
    ctx.dev_create_fence = slots::ID3D12Device::CreateFence;
    ctx.dev_hw_config = slots::ID3D12Device::GetGpuHardwareConfigurationX;
    ctx.heap_cpu_start = slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart;
    ctx.heap_gpu_start = slots::ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart;
    ctx.res_map = slots::ID3D12Resource::Map;
    ctx.res_gpu_va = slots::ID3D12Resource::GetGPUVirtualAddress;
    ctx.list_close = slots::ID3D12GraphicsCommandList::Close;
    ctx.list_dispatch = slots::ID3D12GraphicsCommandList::Dispatch;
    ctx.list_copy_buffer = slots::ID3D12GraphicsCommandList::CopyBufferRegion;
    ctx.list_barrier = slots::ID3D12GraphicsCommandList::ResourceBarrier;
    ctx.list_set_pso = slots::ID3D12GraphicsCommandList::SetPipelineState;
    ctx.list_set_heaps = slots::ID3D12GraphicsCommandList::SetDescriptorHeaps;
    ctx.list_set_root_sig = slots::ID3D12GraphicsCommandList::SetComputeRootSignature;
    ctx.list_set_root_table = slots::ID3D12GraphicsCommandList::SetComputeRootDescriptorTable;
    ctx.queue_execute = slots::ID3D12CommandQueue::ExecuteCommandLists;
    ctx.queue_signal = slots::ID3D12CommandQueue::Signal;
    ctx.fence_completed = slots::ID3D12Fence::GetCompletedValue;
    ctx.fence_set_event = slots::ID3D12Fence::SetEventOnCompletion;
    ctx.blob_pointer = slots::ID3D10Blob::GetBufferPointer;
    ctx.blob_size = slots::ID3D10Blob::GetBufferSize;
    ctx.deserializer_get = slots::ID3D12RootSignatureDeserializer::GetRootSignature;
    ctx.constants_shader = constants_shader->dxbc.data();
    ctx.constants_shader_size = constants_shader->dxbc.size();
    ctx.list_set_root_constants = slots::ID3D12GraphicsCommandList::SetComputeRoot32BitConstants;
    ctx.list_reset = slots::ID3D12GraphicsCommandList::Reset;
    ctx.allocator_reset = slots::ID3D12CommandAllocator::Reset;

    const uint64_t ret = rt.executeEntry(mod->entry_point_va, reinterpret_cast<uint64_t>(&ctx), 0, 0, 0);
    ame::xbox::hleShutdown();

    if (ret == 0x5C1F0000u)
    {
        std::printf("[SKIP] no Vulkan device with VK_EXT_shader_object/descriptor_buffer/external_memory_host\n");
        return kSkip;
    }
    if (ret != 0x600D0D12u)
    {
        std::fprintf(stderr, "[FAIL] d3d12_compute_win64.exe returned 0x%08" PRIX64 "\n", ret);
        return 1;
    }
    if (ctx.hardware_version != 4u) // default console profile: Series S (Lockhart)
    {
        std::fprintf(stderr, "[FAIL] GetGpuHardwareConfigurationX reported version %u\n", ctx.hardware_version);
        return 1;
    }
    std::printf("[PASS] %s: %u elements copied through D3D12XboxCreateDevice -> Dispatch -> CopyBufferRegion -> "
                "fence on Vulkan; %s strided stores from root constants\n",
                kShaderName, ctx.element_count, kConstantsShaderName);
    return 0;
}
