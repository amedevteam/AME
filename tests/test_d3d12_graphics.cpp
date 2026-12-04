// d3d12_xs graphics end to end: fixtures/d3d12_graphics_win64.c runs against the HLE with a GTA 6 VS and PS
// (AME_SHADERS_RPF). Pipeline state stream -> shader objects, RTV, clear, viewport, scissor, draw and copy.
// The scissored left half takes the PS red channel; the right half keeps the clear colour. With --dump-draws the
// submission is dumped per draw (AME_PRESENT_DUMP ...,passes,draws) under a readback cap of 0: every draw's target
// is written, and its readback released before the next draw records one. Skips (77) without archive or Vulkan.

#include "apps/dev/shader_archive.hpp"
#include "common/config.hpp"
#include "nt/runtime.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/d3d12/frame_dump.hpp"
#include "xbox/hle_registry.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <optional>

#ifndef AME_D3D12_GRAPHICS_EXE
#error "AME_D3D12_GRAPHICS_EXE path must be defined"
#endif
#ifndef AME_TEST_SCRATCH_DIR
#error "AME_TEST_SCRATCH_DIR path must be defined"
#endif

namespace
{
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;
    constexpr const char* kVsName = "VS_TrailIntersect_FullScreen_071514dd_Wrapped";
    constexpr const char* kPsName = "PS_PuddleDetect_Zero_4b73ea93_Wrapped";
    constexpr const char* kA8PsName = "PS_OutputZeroes_a250f417_Wrapped"; // exports RGBA (0, 0, 0, 0) including alpha
    constexpr const char* kRootVsName = "VS_ImGui_BANK_ONLY_522e5928_Wrapped"; // root SRV + root constant + table CBV
    constexpr uint32_t kClearRed = 0xFF0000FFu; // R8G8B8A8_UNORM (1, 0, 0, 1)

    struct Guid
    {
        uint8_t bytes[16];
    };

    // Mirrors FixtureContext in d3d12_graphics_win64.c.
    struct FixtureContext
    {
        const void* vs;
        uint64_t vs_size;
        const void* ps;
        uint64_t ps_size;
        Guid iid_device, iid_queue, iid_allocator, iid_list, iid_heap, iid_root_signature, iid_pso, iid_resource, iid_fence;
        uint32_t unknown_release;
        uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_heap, dev_increment;
        uint32_t dev_create_root_signature, dev_create_pipeline_state, dev_create_committed, dev_create_rtv;
        uint32_t dev_create_fence;
        uint32_t heap_cpu_start;
        uint32_t res_map;
        uint32_t list_close, list_clear_rtv, list_set_rts, list_viewports, list_scissors, list_topology, list_set_pso;
        uint32_t list_set_root_sig, list_draw, list_barrier, list_copy_texture;
        uint32_t queue_execute, queue_signal;
        uint32_t fence_completed, fence_set_event;
        uint32_t blob_pointer, blob_size;
        uint32_t width, height;
        const void* root_vs;
        uint64_t root_vs_size;
        const void* a8_ps;
        uint64_t a8_ps_size;
        uint32_t dev_create_cbv, heap_gpu_start, res_gpu_va;
        uint32_t list_set_heaps, list_set_root_table, list_set_root_srv, list_set_root_constant;
        uint32_t list_blend_factor;
        uint32_t left_pixel, right_pixel, root_pixel;
        uint32_t left_mismatches, right_mismatches, root_mismatches;
        uint32_t rect_pixel, rect_mismatches;
        uint32_t a8_tl, a8_tr, a8_br, a8_bl;
        uint32_t a8_mismatches;
    };

    template <class I>
    Guid iid()
    {
        Guid g{};
        std::memcpy(g.bytes, I::kIid, 16);
        return g;
    }
} // namespace

int main(int argc, char** argv)
{
    const bool dump_draws = argc > 1 && std::strcmp(argv[1], "--dump-draws") == 0;
    std::optional<ame::ConfigOverride> settings;
    if (dump_draws)
    {
        settings.emplace();
        (*settings)->present.dump_readback_mib = 0;
    }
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
    auto a8_ps = archive ? ame::dev::findNamedDxbc(*archive, kA8PsName) : std::nullopt;
    auto root_vs = archive ? ame::dev::findNamedDxbc(*archive, kRootVsName) : std::nullopt;
    if (!vs || !ps || !a8_ps || !root_vs)
    {
        std::fprintf(stderr, "[FAIL] %s / %s / %s / %s not found in %s %s\n", kVsName, kPsName, kA8PsName, kRootVsName,
                     rpf.c_str(), err.c_str());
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
        AME_D3D12_GRAPHICS_EXE,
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
    ctx.unknown_release = slots::IGraphicsUnknown::Release;
    ctx.dev_create_queue = slots::ID3D12Device::CreateCommandQueue;
    ctx.dev_create_allocator = slots::ID3D12Device::CreateCommandAllocator;
    ctx.dev_create_list_x = slots::ID3D12Device::CreateCommandListX;
    ctx.dev_create_heap = slots::ID3D12Device::CreateDescriptorHeap;
    ctx.dev_increment = slots::ID3D12Device::GetDescriptorHandleIncrementSize;
    ctx.dev_create_root_signature = slots::ID3D12Device::CreateRootSignature;
    ctx.dev_create_pipeline_state = slots::ID3D12Device2::CreatePipelineState;
    ctx.dev_create_committed = slots::ID3D12Device::CreateCommittedResource;
    ctx.dev_create_rtv = slots::ID3D12Device::CreateRenderTargetView;
    ctx.dev_create_fence = slots::ID3D12Device::CreateFence;
    ctx.heap_cpu_start = slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart;
    ctx.res_map = slots::ID3D12Resource::Map;
    ctx.list_close = L::Close;
    ctx.list_clear_rtv = L::ClearRenderTargetView;
    ctx.list_set_rts = L::OMSetRenderTargets;
    ctx.list_viewports = L::RSSetViewports;
    ctx.list_scissors = L::RSSetScissorRects;
    ctx.list_topology = L::IASetPrimitiveTopology;
    ctx.list_set_pso = L::SetPipelineState;
    ctx.list_set_root_sig = L::SetGraphicsRootSignature;
    ctx.list_draw = L::DrawInstanced;
    ctx.list_barrier = L::ResourceBarrier;
    ctx.list_copy_texture = L::CopyTextureRegion;
    ctx.queue_execute = slots::ID3D12CommandQueue::ExecuteCommandLists;
    ctx.queue_signal = slots::ID3D12CommandQueue::Signal;
    ctx.fence_completed = slots::ID3D12Fence::GetCompletedValue;
    ctx.fence_set_event = slots::ID3D12Fence::SetEventOnCompletion;
    ctx.blob_pointer = slots::ID3D10Blob::GetBufferPointer;
    ctx.blob_size = slots::ID3D10Blob::GetBufferSize;
    ctx.width = 64;
    ctx.height = 64;
    ctx.root_vs = root_vs->dxbc.data();
    ctx.root_vs_size = root_vs->dxbc.size();
    ctx.a8_ps = a8_ps->dxbc.data();
    ctx.a8_ps_size = a8_ps->dxbc.size();
    ctx.dev_create_cbv = slots::ID3D12Device::CreateConstantBufferView;
    ctx.heap_gpu_start = slots::ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart;
    ctx.res_gpu_va = slots::ID3D12Resource::GetGPUVirtualAddress;
    ctx.list_set_heaps = L::SetDescriptorHeaps;
    ctx.list_set_root_table = L::SetGraphicsRootDescriptorTable;
    ctx.list_set_root_srv = L::SetGraphicsRootShaderResourceView;
    ctx.list_set_root_constant = L::SetGraphicsRoot32BitConstant;
    ctx.list_blend_factor = L::OMSetBlendFactor;

    const std::filesystem::path dump_dir = AME_TEST_SCRATCH_DIR;
    if (dump_draws)
    {
        std::error_code ec;
        std::filesystem::remove_all(dump_dir, ec);
        auto& d = ame::xbox::d3d12::passDumps();
        std::lock_guard lock(d.mutex);
        d.dir = dump_dir;
        d.frame = 1;
        d.submission = 0;
        d.draws = true;
        d.draw_log = false;
        d.pass_targets.store(true, std::memory_order_relaxed);
        d.armed.store(true, std::memory_order_release);
        ame::xbox::d3d12::resetReadbackPeak();
    }
    const uint64_t ret = rt.executeEntry(mod->entry_point_va, reinterpret_cast<uint64_t>(&ctx), 0, 0, 0);
    ame::xbox::hleShutdown();

    if (ret == 0x5C1F0000u)
    {
        std::printf("[SKIP] no Vulkan device with VK_EXT_shader_object/descriptor_buffer/external_memory_host\n");
        return kSkip;
    }
    if (ret != 0x600D0D12u)
    {
        std::fprintf(stderr, "[FAIL] d3d12_graphics_win64.exe returned 0x%08" PRIX64 "\n", ret);
        return 1;
    }
    std::printf("left 0x%08X (%u mismatches), top right 0x%08X (%u mismatches), bottom right 0x%08X (%u mismatches), "
                "rectangle 0x%08X (%u mismatches), a8 (%u, %u, %u, %u; %u mismatches)\n",
                ctx.left_pixel, ctx.left_mismatches, ctx.right_pixel, ctx.right_mismatches, ctx.root_pixel,
                ctx.root_mismatches, ctx.rect_pixel, ctx.rect_mismatches, ctx.a8_tl, ctx.a8_tr, ctx.a8_br, ctx.a8_bl,
                ctx.a8_mismatches);
    if (ctx.right_pixel != kClearRed || ctx.right_mismatches != 0)
    {
        std::fprintf(stderr, "[FAIL] the unscissored half lost the clear colour\n");
        return 1;
    }
    if ((ctx.left_pixel & 0xFFu) != 0 || ctx.left_mismatches != 0)
    {
        std::fprintf(stderr, "[FAIL] the draw did not write red = 0 over the scissored half\n");
        return 1;
    }
    if ((ctx.root_pixel & 0xFFu) != 0 || ctx.root_mismatches != 0)
    {
        std::fprintf(stderr, "[FAIL] %s did not cover its quadrant: root SRV, root constant or table CBV lost\n",
                     kRootVsName);
        return 1;
    }
    if ((ctx.rect_pixel & 0xFFu) != 0 || ctx.rect_mismatches != 0)
    {
        std::fprintf(stderr, "[FAIL] the RECTLIST draw did not cover its whole rectangle\n");
        return 1;
    }
    auto nearByte = [](uint32_t got, uint32_t want) {
        return got + 1u >= want && want + 1u >= got;
    };
    if (!nearByte(ctx.a8_tl, 255u) || !nearByte(ctx.a8_tr, 128u) || !nearByte(ctx.a8_br, 96u) ||
        !nearByte(ctx.a8_bl, 143u) || ctx.a8_mismatches != 0)
    {
        std::fprintf(stderr,
                     "[FAIL] A8_UNORM clear/blend mismatch: got (%u, %u, %u, %u), want (255, 128, 96, 143) +/-1\n",
                     ctx.a8_tl, ctx.a8_tr, ctx.a8_br, ctx.a8_bl);
        return 1;
    }
    if (dump_draws)
    {
        // The fixture's one ExecuteCommandLists draws five times, each into one colour target.
        constexpr uint32_t kDraws = 5;
        uint32_t found = 0;
        for (uint32_t i = 0; i < kDraws; ++i)
        {
            char prefix[32];
            std::snprintf(prefix, sizeof(prefix), "frame000001_s000_d%03u_rt0_", i);
            std::error_code ec;
            for (const auto& e : std::filesystem::directory_iterator(dump_dir, ec))
            {
                if (e.path().filename().string().starts_with(prefix) && e.file_size(ec) > 0)
                {
                    ++found;
                    break;
                }
            }
        }
        const uint32_t peak = ame::xbox::d3d12::readbacksPeak();
        std::printf("per-draw dump: %u of %u draw targets written, at most %u readback(s) held at once\n", found,
                    kDraws, peak);
        if (found != kDraws)
        {
            std::fprintf(stderr, "[FAIL] per-draw dump: %u of %u draw targets in %s\n", found, kDraws,
                         dump_dir.string().c_str());
            return 1;
        }
        if (peak > 1)
        {
            std::fprintf(stderr, "[FAIL] per-draw dump held %u readbacks at once under a cap of 0\n", peak);
            return 1;
        }
    }
    std::printf("[PASS] %s + %s: Clear -> stream PSO -> DrawInstanced -> CopyTextureRegion on Vulkan; %s reads a "
                "root SRV, a root constant and a table CBV; RECTLIST draws whole rectangles; A8_UNORM clear and "
                "alpha-remapped blend match\n",
                kVsName, kPsName, kRootVsName);
    return 0;
}
