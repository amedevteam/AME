// d3d12_xs UAV clears and texture CopyResource end to end: fixtures/d3d12_clear_copy_win64.c clears swizzled
// R32_UINT (to 0xFFFFFFFF, whole and rect), R16_UINT and R32_FLOAT textures, copies a cleared texture over one the
// GPU wrote with CopyResource, clears integer render targets and UAVs with float colours the console saturates and
// truncates per channel, and reads each back with CopyTextureRegion. Skips (77) without Vulkan.

#include "nt/runtime.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/hle_registry.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstring>

#ifndef AME_D3D12_CLEAR_COPY_EXE
#error "AME_D3D12_CLEAR_COPY_EXE path must be defined"
#endif

namespace
{
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;

    struct Guid
    {
        uint8_t bytes[16];
    };

    // Mirrors fixture_context in d3d12_clear_copy_win64.c.
    struct FixtureContext
    {
        Guid iid_device, iid_queue, iid_allocator, iid_list, iid_heap, iid_resource, iid_fence;
        uint32_t unknown_release;
        uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_heap, dev_increment;
        uint32_t dev_create_committed, dev_create_uav, dev_create_rtv, dev_create_fence;
        uint32_t heap_cpu_start, heap_gpu_start;
        uint32_t res_map;
        uint32_t list_close, list_reset, list_barrier, list_set_heaps, list_clear_uav_uint, list_clear_uav_float;
        uint32_t list_copy_texture, list_copy_resource, list_clear_rtv;
        uint32_t allocator_reset;
        uint32_t queue_execute, queue_signal;
        uint32_t fence_set_event;
        uint32_t failed_check;
        uint32_t observed[3];
    };

    template <class I>
    Guid iid()
    {
        Guid g{};
        std::memcpy(g.bytes, I::kIid, 16);
        return g;
    }

    const char* describe(uint32_t check)
    {
        switch (check)
        {
        case 5: return "whole R32_UINT clear";
        case 7: return "CopyResource of a cleared texture over a GPU-written one";
        case 9: return "R32_UINT rect clear";
        case 12: return "R16_UINT clear of 0xFFFFFFFF";
        case 15: return "R32_FLOAT float clear";
        default: break;
        }
        // kRtvCases / kUavFloatCases in the fixture, 4 checks each: create, submit, compare.
        if (check >= 200)
        {
            return check % 4 == 2 ? "ClearUnorderedAccessViewFloat of an integer UAV (kUavFloatCases[(check-200)/4])"
                                  : "integer UAV setup";
        }
        if (check >= 100)
        {
            return check % 4 == 2 ? "ClearRenderTargetView of an integer target (kRtvCases[(check-100)/4])"
                                  : "integer render target setup";
        }
        return "setup";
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
        AME_D3D12_CLEAR_COPY_EXE,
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
    FixtureContext ctx{};
    ctx.iid_device = iid<slots::ID3D12Device11>();
    ctx.iid_queue = iid<slots::ID3D12CommandQueue>();
    ctx.iid_allocator = iid<slots::ID3D12CommandAllocator>();
    ctx.iid_list = iid<slots::ID3D12GraphicsCommandList6>();
    ctx.iid_heap = iid<slots::ID3D12DescriptorHeap>();
    ctx.iid_resource = iid<slots::ID3D12Resource>();
    ctx.iid_fence = iid<slots::ID3D12Fence>();
    ctx.unknown_release = slots::IGraphicsUnknown::Release;
    ctx.dev_create_queue = slots::ID3D12Device::CreateCommandQueue;
    ctx.dev_create_allocator = slots::ID3D12Device::CreateCommandAllocator;
    ctx.dev_create_list_x = slots::ID3D12Device::CreateCommandListX;
    ctx.dev_create_heap = slots::ID3D12Device::CreateDescriptorHeap;
    ctx.dev_increment = slots::ID3D12Device::GetDescriptorHandleIncrementSize;
    ctx.dev_create_committed = slots::ID3D12Device::CreateCommittedResource;
    ctx.dev_create_uav = slots::ID3D12Device::CreateUnorderedAccessView;
    ctx.dev_create_rtv = slots::ID3D12Device::CreateRenderTargetView;
    ctx.dev_create_fence = slots::ID3D12Device::CreateFence;
    ctx.heap_cpu_start = slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart;
    ctx.heap_gpu_start = slots::ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart;
    ctx.res_map = slots::ID3D12Resource::Map;
    ctx.list_close = L::Close;
    ctx.list_reset = L::Reset;
    ctx.list_barrier = L::ResourceBarrier;
    ctx.list_set_heaps = L::SetDescriptorHeaps;
    ctx.list_clear_uav_uint = L::ClearUnorderedAccessViewUint;
    ctx.list_clear_uav_float = L::ClearUnorderedAccessViewFloat;
    ctx.list_copy_texture = L::CopyTextureRegion;
    ctx.list_copy_resource = L::CopyResource;
    ctx.list_clear_rtv = L::ClearRenderTargetView;
    ctx.allocator_reset = slots::ID3D12CommandAllocator::Reset;
    ctx.queue_execute = slots::ID3D12CommandQueue::ExecuteCommandLists;
    ctx.queue_signal = slots::ID3D12CommandQueue::Signal;
    ctx.fence_set_event = slots::ID3D12Fence::SetEventOnCompletion;

    const uint64_t ret = rt.executeEntry(mod->entry_point_va, reinterpret_cast<uint64_t>(&ctx), 0, 0, 0);
    ame::xbox::hleShutdown();

    if (ret == 0x5C1F0000u)
    {
        std::printf("[SKIP] no Vulkan device with VK_EXT_shader_object/descriptor_buffer/external_memory_host\n");
        return kSkip;
    }
    if (ret != 0x600D0D12u)
    {
        std::fprintf(stderr,
                     "[FAIL] d3d12_clear_copy_win64.exe returned 0x%08" PRIX64 ": %s (check %u), texel (%u, %u) read "
                     "0x%08X\n",
                     ret, describe(ctx.failed_check), ctx.failed_check, ctx.observed[0], ctx.observed[1],
                     ctx.observed[2]);
        return 1;
    }
    std::printf("[PASS] ClearUnorderedAccessViewUint (R32_UINT whole and rect, R16_UINT of 0xFFFFFFFF), "
                "ClearUnorderedAccessViewFloat (R32_FLOAT), float clears of integer render targets and UAVs "
                "(saturated, truncated, NaN as 0) and CopyResource over a GPU-written texture, read back with "
                "CopyTextureRegion\n");
    return 0;
}
