// d3d12_xs value writes end to end: fixtures/d3d12_value_write_win64.c releases compute-queue waits with
// Write32/64BitValueTopOfPipeX, Write32BitValueBottomOfShaderX and Write32/64BitValueBottomOfPipe2X from other queues,
// holds a queue with WaitX until Signal2X, and checks a wait does not pass on stale memory that a producer point it
// already waits on will overwrite. Skips (77) without Vulkan.

#include "nt/runtime.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/hle_registry.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstring>

#ifndef AME_D3D12_VALUE_WRITE_EXE
#error "AME_D3D12_VALUE_WRITE_EXE path must be defined"
#endif

namespace
{
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;

    struct Guid
    {
        uint8_t bytes[16];
    };

    // Mirrors fixture_context in d3d12_value_write_win64.c.
    struct FixtureContext
    {
        Guid iid_device, iid_queue, iid_allocator, iid_list, iid_resource, iid_fence;
        uint32_t unknown_release;
        uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_committed, dev_create_fence;
        uint32_t res_map, res_gpu_va;
        uint32_t list_close, list_copy_buffer, list_wait32, list_wait64;
        uint32_t list_write32_top, list_write64_top, list_write32_bos, list_write32_bop2, list_write64_bop2;
        uint32_t queue_execute, queue_signal, queue_wait, queue_signal2x, queue_waitx;
        uint32_t fence_set_event, fence_get_completed;
        uint32_t failed_check;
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
    ame::nt::WindowsRuntime rt;
    if (!rt.initialize())
    {
        std::fprintf(stderr, "[FAIL] windows_runtime::initialize failed\n");
        return 1;
    }
    ame::xbox::HleRegistry hle;
    std::string err;
    auto* mod = rt.loader().loadModule(
        AME_D3D12_VALUE_WRITE_EXE,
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
    ctx.iid_device = iid<slots::ID3D12Device11>();
    ctx.iid_queue = iid<slots::ID3D12CommandQueue>();
    ctx.iid_allocator = iid<slots::ID3D12CommandAllocator>();
    ctx.iid_list = iid<slots::ID3D12GraphicsCommandList6>();
    ctx.iid_resource = iid<slots::ID3D12Resource>();
    ctx.iid_fence = iid<slots::ID3D12Fence>();
    ctx.unknown_release = slots::IGraphicsUnknown::Release;
    ctx.dev_create_queue = slots::ID3D12Device::CreateCommandQueue;
    ctx.dev_create_allocator = slots::ID3D12Device::CreateCommandAllocator;
    ctx.dev_create_list_x = slots::ID3D12Device::CreateCommandListX;
    ctx.dev_create_committed = slots::ID3D12Device::CreateCommittedResource;
    ctx.dev_create_fence = slots::ID3D12Device::CreateFence;
    ctx.res_map = slots::ID3D12Resource::Map;
    ctx.res_gpu_va = slots::ID3D12Resource::GetGPUVirtualAddress;
    ctx.list_close = slots::ID3D12GraphicsCommandList::Close;
    ctx.list_copy_buffer = slots::ID3D12GraphicsCommandList::CopyBufferRegion;
    ctx.list_wait32 = slots::ID3D12GraphicsCommandList::Wait32BitValueX;
    ctx.list_wait64 = slots::ID3D12GraphicsCommandList::Wait64BitValueX;
    ctx.list_write32_top = slots::ID3D12GraphicsCommandList::Write32BitValueTopOfPipeX;
    ctx.list_write64_top = slots::ID3D12GraphicsCommandList::Write64BitValueTopOfPipeX;
    ctx.list_write32_bos = slots::ID3D12GraphicsCommandList::Write32BitValueBottomOfShaderX;
    ctx.list_write32_bop2 = slots::ID3D12GraphicsCommandList6::Write32BitValueBottomOfPipe2X;
    ctx.list_write64_bop2 = slots::ID3D12GraphicsCommandList6::Write64BitValueBottomOfPipe2X;
    ctx.queue_execute = slots::ID3D12CommandQueue::ExecuteCommandLists;
    ctx.queue_signal = slots::ID3D12CommandQueue::Signal;
    ctx.queue_wait = slots::ID3D12CommandQueue::Wait;
    ctx.queue_signal2x = slots::ID3D12CommandQueue::Signal2X;
    ctx.queue_waitx = slots::ID3D12CommandQueue::WaitX;
    ctx.fence_set_event = slots::ID3D12Fence::SetEventOnCompletion;
    ctx.fence_get_completed = slots::ID3D12Fence::GetCompletedValue;

    const uint64_t ret = rt.executeEntry(mod->entry_point_va, reinterpret_cast<uint64_t>(&ctx), 0, 0, 0);
    ame::xbox::hleShutdown();

    if (ret == 0x5C1F0000u)
    {
        std::printf("[SKIP] no Vulkan device with VK_EXT_shader_object/descriptor_buffer/external_memory_host\n");
        return kSkip;
    }
    if (ret != 0x600D0D12u)
    {
        std::fprintf(stderr, "[FAIL] d3d12_value_write_win64.exe returned 0x%08" PRIX64 " (check %u)\n", ret,
                     ctx.failed_check);
        return 1;
    }
    std::printf("[PASS] value writes: TopOfPipe (32/64, timestamp), BottomOfShader (compute/pixel), BottomOfPipe2 "
                "(32 after a copy, 64 timestamp) release waits on other queues; WaitX/Signal2X; no pass on stale "
                "memory under a producer point already waited on\n");
    return 0;
}
