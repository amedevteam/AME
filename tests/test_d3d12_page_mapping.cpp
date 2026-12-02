// d3d12_xs GPU page mappings end to end: fixtures/d3d12_page_mapping_win64.c runs against the HLE xmem and
// d3d12_xs (RegisterPagePoolX, ClearPageMappingsX, CopyPageMappingsBatchX, CopyPageMappingsX). Remapped pages
// are checked from the CPU and through a GPU copy, and repeated remaps must rebind the GPU view of the pool rather
// than import its pages again. Skips (77) without Vulkan.

#include "nt/runtime.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/hle_registry.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstring>

#ifndef AME_D3D12_PAGE_MAPPING_EXE
#error "AME_D3D12_PAGE_MAPPING_EXE path must be defined"
#endif

namespace
{
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;
    constexpr uint64_t kRemaps = 32; // REMAPS in the fixture

    struct Guid
    {
        uint8_t bytes[16];
    };

    // Mirrors FixtureContext in d3d12_page_mapping_win64.c.
    struct FixtureContext
    {
        Guid iid_device, iid_queue, iid_allocator, iid_list, iid_resource, iid_fence;
        uint32_t unknown_release;
        uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_committed, dev_create_placed_x;
        uint32_t dev_create_fence, dev_register_pool, dev_unregister_pool;
        uint32_t res_map;
        uint32_t list_close, list_copy_buffer;
        uint32_t queue_execute, queue_signal, queue_copy_mappings, queue_clear_mappings, queue_copy_mappings_batch;
        uint32_t fence_set_event;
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
        AME_D3D12_PAGE_MAPPING_EXE,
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
    ctx.dev_create_placed_x = slots::ID3D12Device::CreatePlacedResourceX;
    ctx.dev_create_fence = slots::ID3D12Device::CreateFence;
    ctx.dev_register_pool = slots::ID3D12Device::RegisterPagePoolX;
    ctx.dev_unregister_pool = slots::ID3D12Device::UnregisterPagePoolX;
    ctx.res_map = slots::ID3D12Resource::Map;
    ctx.list_close = slots::ID3D12GraphicsCommandList::Close;
    ctx.list_copy_buffer = slots::ID3D12GraphicsCommandList::CopyBufferRegion;
    ctx.queue_execute = slots::ID3D12CommandQueue::ExecuteCommandLists;
    ctx.queue_signal = slots::ID3D12CommandQueue::Signal;
    ctx.queue_copy_mappings = slots::ID3D12CommandQueue::CopyPageMappingsX;
    ctx.queue_clear_mappings = slots::ID3D12CommandQueue::ClearPageMappingsX;
    ctx.queue_copy_mappings_batch = slots::ID3D12CommandQueue::CopyPageMappingsBatchX;
    ctx.fence_set_event = slots::ID3D12Fence::SetEventOnCompletion;

    using ame::xbox::d3d12::VkBackend;
    const ame::xbox::d3d12::VkImportCounters before = VkBackend::importCounters();
    const uint64_t ret = rt.executeEntry(mod->entry_point_va, reinterpret_cast<uint64_t>(&ctx), 0, 0, 0);
    ame::xbox::hleShutdown();
    const ame::xbox::d3d12::VkImportCounters after = VkBackend::importCounters();

    if (ret == 0x5C1F0000u)
    {
        std::printf("[SKIP] no Vulkan device with VK_EXT_shader_object/descriptor_buffer/external_memory_host\n");
        return kSkip;
    }
    if (ret != 0x600D0D12u)
    {
        std::fprintf(stderr, "[FAIL] d3d12_page_mapping_win64.exe returned 0x%08" PRIX64 " (check %u)\n", ret,
                     ctx.failed_check);
        return 1;
    }
    const uint64_t allocations = after.allocations - before.allocations;
    const uint64_t rebinds = after.remap_rebinds - before.remap_rebinds;
    const uint64_t hits = after.page_list_hits - before.page_list_hits;
    std::printf("imports: %llu allocations, %llu frees, %llu slabs, %llu views created, %llu retired, %llu remap "
                "rebinds, %llu page list hits, %llu page binds in %llu calls\n",
                static_cast<unsigned long long>(allocations),
                static_cast<unsigned long long>(after.frees - before.frees),
                static_cast<unsigned long long>(after.slabs - before.slabs),
                static_cast<unsigned long long>(after.views_created - before.views_created),
                static_cast<unsigned long long>(after.views_retired - before.views_retired),
                static_cast<unsigned long long>(rebinds), static_cast<unsigned long long>(hits),
                static_cast<unsigned long long>(after.binds - before.binds),
                static_cast<unsigned long long>(after.bind_calls - before.bind_calls));
    // A sparse view is rebound on every remap; where sparse buffers cannot bind imported memory (NVIDIA) the pool
    // range is a window of the backing slab when its pages are in order, and each other page order is imported once
    // and reused. Either way no import per remap.
    if (allocations >= kRemaps / 2)
    {
        std::fprintf(stderr, "[FAIL] remaps of a GPU-used page imported memory again instead of rebinding the view\n");
        return 1;
    }
    std::printf("[PASS] page pool + Clear/CopyPageMappings(Batch)X: incrementing, constant, null and skip ranges seen "
                "identically by the CPU and the GPU, remap after GPU use (page tables and XMemMapPhysicalPages), a "
                "65 MiB reverse-order range, repeated remaps without new imports\n");
    return 0;
}
