// d3d12_xs memory waits end to end: fixtures/d3d12_memory_wait_win64.c has a compute queue wait (Wait64BitValueX,
// Wait32BitValueX) for words a DIRECT queue writes bottom-of-pipe after producing data, submitted before the
// producer; a producer cuts its list right after a write another queue waits on. Skips (77) without Vulkan.

#include "common/types.hpp"
#include "nt/runtime.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/d3d12/memory_wait.hpp"
#include "xbox/hle_registry.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstring>

#ifndef AME_D3D12_MEMORY_WAIT_EXE
#error "AME_D3D12_MEMORY_WAIT_EXE path must be defined"
#endif

namespace
{
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;

    struct Guid
    {
        uint8_t bytes[16];
    };

    // Mirrors FixtureContext in d3d12_memory_wait_win64.c.
    struct FixtureContext
    {
        Guid iid_device, iid_queue, iid_allocator, iid_list, iid_resource, iid_fence;
        uint32_t unknown_release;
        uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_committed, dev_create_fence;
        uint32_t res_map, res_gpu_va;
        uint32_t list_close, list_reset, list_copy_buffer, list_write32_bop, list_write64_bop, list_wait32, list_wait64;
        uint32_t queue_execute, queue_signal, queue_wait;
        uint32_t fence_set_event, fence_get_completed, fence_signal;
        uint64_t(AME_WINABI* cuts_after_writes)();
        uint32_t failed_check;
    };

    uint64_t AME_WINABI cutsAfterWrites()
    {
        return ame::xbox::d3d12::memoryWaitCutsAfterWrites();
    }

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
        AME_D3D12_MEMORY_WAIT_EXE,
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
    ctx.list_reset = slots::ID3D12GraphicsCommandList::Reset;
    ctx.list_copy_buffer = slots::ID3D12GraphicsCommandList::CopyBufferRegion;
    ctx.list_write32_bop = slots::ID3D12GraphicsCommandList::Write32BitValueBottomOfPipeX;
    ctx.list_write64_bop = slots::ID3D12GraphicsCommandList::Write64BitValueBottomOfPipeX;
    ctx.list_wait32 = slots::ID3D12GraphicsCommandList::Wait32BitValueX;
    ctx.list_wait64 = slots::ID3D12GraphicsCommandList::Wait64BitValueX;
    ctx.queue_execute = slots::ID3D12CommandQueue::ExecuteCommandLists;
    ctx.queue_signal = slots::ID3D12CommandQueue::Signal;
    ctx.queue_wait = slots::ID3D12CommandQueue::Wait;
    ctx.fence_set_event = slots::ID3D12Fence::SetEventOnCompletion;
    ctx.fence_get_completed = slots::ID3D12Fence::GetCompletedValue;
    ctx.fence_signal = slots::ID3D12Fence::Signal;
    ctx.cuts_after_writes = cutsAfterWrites;

    const uint64_t ret = rt.executeEntry(mod->entry_point_va, reinterpret_cast<uint64_t>(&ctx), 0, 0, 0);
    ame::xbox::hleShutdown();

    if (ret == 0x5C1F0000u)
    {
        std::printf("[SKIP] no Vulkan device with VK_EXT_shader_object/descriptor_buffer/external_memory_host\n");
        return kSkip;
    }
    if (ret != 0x600D0D12u)
    {
        std::fprintf(stderr, "[FAIL] d3d12_memory_wait_win64.exe returned 0x%08" PRIX64 " (check %u)\n", ret,
                     ctx.failed_check);
        return 1;
    }
    std::printf("[PASS] memory waits: a compute list held until a DIRECT list's bottom-of-pipe write (64-bit >=, "
                "32-bit masked == in mid-list) reads the producer's data; an unsatisfied wait is released; the "
                "producer cuts after a write another queue waits on\n");
    return 0;
}
