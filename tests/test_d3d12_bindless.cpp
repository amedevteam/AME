// d3d12_xs whole-heap bindless end-to-end test: exercises bindless SSBOs, typed/texel buffers, sampled images,
// storage images, and samplers at descriptor heap slots well past 256 (300, 1025, 3333, 5000, 7777, 8000), plus
// OOB null reads, live slot updates, CopyDescriptorsSimple from a CPU staging heap, and direct guest heap writes.
// Runs without external archives; skips (77) without a usable Vulkan device.

#include "nt/runtime.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/xbox_container.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/hle_registry.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <vector>
#include <zlib.h>

#ifndef AME_D3D12_BINDLESS_EXE
#error "AME_D3D12_BINDLESS_EXE path must be defined"
#endif

namespace
{
    namespace slots = ame::xbox::d3d12::slots;
    namespace root_entry = ame::shader::root_entry;

    constexpr int kSkip = 77;

    struct Guid
    {
        uint8_t bytes[16];
    };

    template <class I>
    Guid iid()
    {
        Guid g{};
        std::memcpy(g.bytes, I::kIid, 16);
        return g;
    }

    template <class T>
    void writeAt(std::vector<uint8_t>& buf, size_t off, const T& val)
    {
        if (buf.size() < off + sizeof(T))
        {
            buf.resize(off + sizeof(T), 0u);
        }
        std::memcpy(buf.data() + off, &val, sizeof(T));
    }

    // Builds a minimal Xbox DXBC container holding a single wave32 native compute program (XDAT -> XBCH -> FSSM).
    std::vector<uint8_t> buildXboxComputeDxbc(const std::vector<uint32_t>& code,
                                              const std::vector<ame::shader::RootLayoutEntry>& layout,
                                              uint32_t user_sgprs)
    {
        constexpr uint64_t kAbsent = 0xDEADBEEFDEADBEEFull;
        const size_t rec = 0x80;
        const size_t rec_total = 0x54 + 0x34;
        const size_t code_off = rec + rec_total;
        const size_t code_size = code.size() * sizeof(uint32_t);
        const size_t layout_off = code_off + code_size;
        const size_t layout_size = layout.size() * 20u;
        const size_t payload_size = layout_off + layout_size;

        std::vector<uint8_t> fssm(0x10 + payload_size, 0u);
        std::memcpy(fssm.data(), "FSSM", 4);
        writeAt<uint32_t>(fssm, 4, 0x101u);
        writeAt<uint64_t>(fssm, 8, payload_size);

        const size_t p = 0x10;
        for (size_t slot_off : {size_t{0x08}, size_t{0x10}, size_t{0x18}, size_t{0x20}, size_t{0x28}, size_t{0x30},
                                size_t{0x48}})
        {
            writeAt<uint64_t>(fssm, p + slot_off, kAbsent);
        }
        writeAt<uint64_t>(fssm, p + 0x60, rec); // CS slot

        writeAt<uint64_t>(fssm, p + rec + 0x00, code_off);
        writeAt<uint64_t>(fssm, p + rec + 0x08, code_size);
        writeAt<uint32_t>(fssm, p + rec + 0x14, 1u << 5); // wave32
        writeAt<uint64_t>(fssm, p + rec + 0x28, layout_off);
        writeAt<uint64_t>(fssm, p + rec + 0x30, 0u);
        writeAt<uint32_t>(fssm, p + rec + 0x38, static_cast<uint32_t>(layout.size()));
        writeAt<uint32_t>(fssm, p + rec + 0x3C, 0u);
        writeAt<uint32_t>(fssm, p + rec + 0x4C, 0u);
        writeAt<uint32_t>(fssm, p + rec + 0x50, (64u << 20) | 32u); // 64 SGPRs, 32 VGPRs

        const size_t cs_ext = p + rec + 0x54;
        writeAt<uint32_t>(fssm, cs_ext + 0x24, (user_sgprs & 0x1Fu) << 1); // COMPUTE_PGM_RSRC2
        writeAt<uint32_t>(fssm, cs_ext + 0x28, 1u);                        // threadgroup X = 1
        writeAt<uint32_t>(fssm, cs_ext + 0x2C, 1u);                        // threadgroup Y = 1
        writeAt<uint32_t>(fssm, cs_ext + 0x30, 1u);                        // threadgroup Z = 1

        std::memcpy(fssm.data() + p + code_off, code.data(), code_size);
        for (size_t i = 0; i < layout.size(); ++i)
        {
            const size_t e = p + layout_off + i * 20u;
            writeAt<uint32_t>(fssm, e + 0, layout[i].root_type);
            writeAt<uint32_t>(fssm, e + 4, layout[i].table_offset_dwords);
            writeAt<uint32_t>(fssm, e + 8, layout[i].user_sgprs);
            writeAt<uint32_t>(fssm, e + 12, layout[i].base_register);
            writeAt<uint8_t>(fssm, e + 16, layout[i].first_user_data_dword);
            writeAt<uint8_t>(fssm, e + 17, layout[i].root_slot);
        }

        uLongf packed_len = ::compressBound(static_cast<uLong>(fssm.size()));
        std::vector<uint8_t> packed(packed_len);
        ::compress(packed.data(), &packed_len, fssm.data(), static_cast<uLong>(fssm.size()));
        packed.resize(packed_len);

        std::vector<uint8_t> xbch(0x18 + packed.size(), 0u);
        std::memcpy(xbch.data(), "XBCH", 4);
        writeAt<uint32_t>(xbch, 4, 3u);
        writeAt<uint64_t>(xbch, 8, packed.size());
        writeAt<uint64_t>(xbch, 16, fssm.size());
        std::memcpy(xbch.data() + 0x18, packed.data(), packed.size());

        std::vector<uint8_t> dxil(0x30 + xbch.size(), 0u);
        std::memcpy(dxil.data() + 0x18, "XDAT", 4);
        writeAt<uint32_t>(dxil, 0x1C, 1u); // entry_count
        writeAt<uint32_t>(dxil, 0x24, 0x0Du);
        writeAt<uint32_t>(dxil, 0x28, 0x30u);
        writeAt<uint32_t>(dxil, 0x2C, static_cast<uint32_t>(xbch.size()));
        std::memcpy(dxil.data() + 0x30, xbch.data(), xbch.size());

        const size_t part_off = 36u;
        const size_t total = part_off + 8u + dxil.size();
        std::vector<uint8_t> dxbc(total, 0u);
        std::memcpy(dxbc.data(), "DXBC", 4);
        writeAt<uint32_t>(dxbc, 20, 1u);
        writeAt<uint32_t>(dxbc, 24, static_cast<uint32_t>(total));
        writeAt<uint32_t>(dxbc, 28, 1u);
        writeAt<uint32_t>(dxbc, 32, static_cast<uint32_t>(part_off));
        std::memcpy(dxbc.data() + part_off, "DXIL", 4);
        writeAt<uint32_t>(dxbc, part_off + 4, static_cast<uint32_t>(dxil.size()));
        std::memcpy(dxbc.data() + part_off + 8, dxil.data(), dxil.size());
        return dxbc;
    }

    // Mirrors FixtureContext in d3d12_bindless_win64.c.
    struct FixtureContext
    {
        const void* buf_shader;
        uint64_t buf_shader_size;
        const void* img_store_shader;
        uint64_t img_store_shader_size;
        const void* img_sample_shader;
        uint64_t img_sample_shader_size;
        Guid iid_device, iid_queue, iid_allocator, iid_list, iid_heap, iid_root_signature, iid_pso, iid_resource,
            iid_fence;
        uint32_t unknown_release;
        uint32_t dev_create_queue, dev_create_allocator, dev_create_list_x, dev_create_heap, dev_increment;
        uint32_t dev_create_root_signature, dev_create_pso, dev_create_committed, dev_create_srv, dev_create_uav;
        uint32_t dev_create_sampler, dev_copy_simple, dev_create_fence;
        uint32_t heap_cpu_start, heap_gpu_start;
        uint32_t res_map;
        uint32_t list_close, list_reset, list_dispatch, list_barrier, list_set_pso, list_set_heaps;
        uint32_t list_set_root_sig, list_set_root_constants;
        uint32_t allocator_reset;
        uint32_t queue_execute, queue_signal;
        uint32_t fence_set_event;
        uint32_t blob_pointer, blob_size;
        uint32_t failed_check;
        uint32_t observed[4];
    };
} // namespace

int main()
{
    using ame::shader::RootLayoutEntry;

    // 1. Bindless SSBO + typed/texel buffer shader: s0 = resource_heap, s4..s7 = {src_ssbo, src_typed, dst_ssbo, 0}.
    const std::vector<uint32_t> buf_code = {
        0x8F088504u,                 // s_lshl_b32 s8, s4, 5
        0x8F098505u,                 // s_lshl_b32 s9, s5, 5
        0x8F0A8506u,                 // s_lshl_b32 s10, s6, 5
        0xF4080400u, 0x10000000u,    // s_load_dwordx4 s[16:19], s[0:1], s8
        0xF4080500u, 0x12000000u,    // s_load_dwordx4 s[20:23], s[0:1], s9
        0xF4080600u, 0x14000000u,    // s_load_dwordx4 s[24:27], s[0:1], s10
        0xBF8CC07Fu,                 // s_waitcnt lgkmcnt(0)
        0x7E020280u,                 // v_mov_b32 v1, 0
        0x7E040284u,                 // v_mov_b32 v2, 4
        0xE0301000u, 0x80040301u,    // buffer_load_dword v3, v1, s[16:19], 0 offen
        0xE0002000u, 0x80050401u,    // buffer_load_format_x v4, v1, s[20:23], 0 idxen
        0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
        0xE0701000u, 0x80060301u,    // buffer_store_dword v3, v1, s[24:27], 0 offen
        0xE0701000u, 0x80060402u,    // buffer_store_dword v4, v2, s[24:27], 0 offen
        0xBF810000u,                 // s_endpgm
    };
    std::vector<RootLayoutEntry> buf_layout(2);
    buf_layout[0].root_type = root_entry::resource_heap;
    buf_layout[0].first_user_data_dword = 0u;
    buf_layout[0].user_sgprs = 1u;
    buf_layout[1].root_type = root_entry::constants;
    buf_layout[1].first_user_data_dword = 4u;
    buf_layout[1].user_sgprs = 4u;
    buf_layout[1].root_slot = 0u;

    // 2. Bindless RWTexture2D store shader: s0 = resource_heap, s4..s7 = {uav_img_slot, r0_f32, r1_f32, 0}.
    const std::vector<uint32_t> img_store_code = {
        0x8F088504u,                 // s_lshl_b32 s8, s4, 5
        0xF40C0400u, 0x10000000u,    // s_load_dwordx8 s[16:23], s[0:1], s8
        0xBF8CC07Fu,                 // s_waitcnt lgkmcnt(0)
        0x7E000280u,                 // v_mov_b32 v0, 0
        0x7E020280u,                 // v_mov_b32 v1, 0
        0x7E080205u,                 // v_mov_b32 v4, s5 (r0)
        0x7E0A02F0u,                 // v_mov_b32 v5, 0.5
        0x7E0C02FFu, 0x3E800000u,    // v_mov_b32 v6, 0.25
        0x7E0E02F2u,                 // v_mov_b32 v7, 1.0
        0xF0201F08u, 0x00040400u,    // image_store v[4:7], v[0:1], s[16:23] dmask:0xf dim:2D unorm
        0x7E000281u,                 // v_mov_b32 v0, 1
        0x7E080206u,                 // v_mov_b32 v4, s6 (r1)
        0x7E0A0280u,                 // v_mov_b32 v5, 0.0
        0x7E0C02FFu, 0x3F400000u,    // v_mov_b32 v6, 0.75
        0xF0201F08u, 0x00040400u,    // image_store v[4:7], v[0:1], s[16:23] dmask:0xf dim:2D unorm
        0xBF810000u,                 // s_endpgm
    };

    // 3. Bindless Texture2D + Sampler shader: s0 = resource_heap, s2 = sampler_heap,
    //    s4..s7 = {srv_img_slot, sampler_slot, out_buf_slot, u_f32}.
    const std::vector<uint32_t> img_sample_code = {
        0x8F088504u,                 // s_lshl_b32 s8, s4, 5
        0x8F098405u,                 // s_lshl_b32 s9, s5, 4
        0x8F0A8506u,                 // s_lshl_b32 s10, s6, 5
        0xF40C0400u, 0x10000000u,    // s_load_dwordx8 s[16:23], s[0:1], s8
        0xF4080601u, 0x12000000u,    // s_load_dwordx4 s[24:27], s[2:3], s9
        0xF4080700u, 0x14000000u,    // s_load_dwordx4 s[28:31], s[0:1], s10
        0xBF8CC07Fu,                 // s_waitcnt lgkmcnt(0)
        0x7E000207u,                 // v_mov_b32 v0, s7 (u_f32)
        0x7E0202F0u,                 // v_mov_b32 v1, 0.5
        0xF09C0F08u, 0x00C40400u,    // image_sample_lz v[4:7], v[0:1], s[16:23], s[24:27] dmask:0xf dim:2D
        0xBF8C3F70u,                 // s_waitcnt vmcnt(0)
        0x7E040280u,                 // v_mov_b32 v2, 0
        0xE0701000u, 0x80070402u,    // buffer_store_dword v4, v2, s[28:31], 0 offen offset:0
        0xE0701004u, 0x80070502u,    // buffer_store_dword v5, v2, s[28:31], 0 offen offset:4
        0xE0701008u, 0x80070602u,    // buffer_store_dword v6, v2, s[28:31], 0 offen offset:8
        0xE070100Cu, 0x80070702u,    // buffer_store_dword v7, v2, s[28:31], 0 offen offset:12
        0xBF810000u,                 // s_endpgm
    };
    std::vector<RootLayoutEntry> img_sample_layout(3);
    img_sample_layout[0].root_type = root_entry::resource_heap;
    img_sample_layout[0].first_user_data_dword = 0u;
    img_sample_layout[0].user_sgprs = 1u;
    img_sample_layout[1].root_type = root_entry::sampler_heap;
    img_sample_layout[1].first_user_data_dword = 2u;
    img_sample_layout[1].user_sgprs = 1u;
    img_sample_layout[2].root_type = root_entry::constants;
    img_sample_layout[2].first_user_data_dword = 4u;
    img_sample_layout[2].user_sgprs = 4u;
    img_sample_layout[2].root_slot = 0u;

    const auto buf_dxbc = buildXboxComputeDxbc(buf_code, buf_layout, 8u);
    const auto img_store_dxbc = buildXboxComputeDxbc(img_store_code, buf_layout, 8u);
    const auto img_sample_dxbc = buildXboxComputeDxbc(img_sample_code, img_sample_layout, 8u);

    ame::nt::WindowsRuntime rt;
    if (!rt.initialize())
    {
        std::fprintf(stderr, "[FAIL] windows_runtime::initialize failed\n");
        return 1;
    }
    ame::xbox::HleRegistry hle;
    std::string err;
    auto* mod = rt.loader().loadModule(
        AME_D3D12_BINDLESS_EXE,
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
    ctx.buf_shader = buf_dxbc.data();
    ctx.buf_shader_size = buf_dxbc.size();
    ctx.img_store_shader = img_store_dxbc.data();
    ctx.img_store_shader_size = img_store_dxbc.size();
    ctx.img_sample_shader = img_sample_dxbc.data();
    ctx.img_sample_shader_size = img_sample_dxbc.size();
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
    ctx.dev_create_pso = slots::ID3D12Device::CreateComputePipelineState;
    ctx.dev_create_committed = slots::ID3D12Device::CreateCommittedResource;
    ctx.dev_create_srv = slots::ID3D12Device::CreateShaderResourceView;
    ctx.dev_create_uav = slots::ID3D12Device::CreateUnorderedAccessView;
    ctx.dev_create_sampler = slots::ID3D12Device::CreateSampler;
    ctx.dev_copy_simple = slots::ID3D12Device::CopyDescriptorsSimple;
    ctx.dev_create_fence = slots::ID3D12Device::CreateFence;
    ctx.heap_cpu_start = slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart;
    ctx.heap_gpu_start = slots::ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart;
    ctx.res_map = slots::ID3D12Resource::Map;
    ctx.list_close = slots::ID3D12GraphicsCommandList::Close;
    ctx.list_reset = slots::ID3D12GraphicsCommandList::Reset;
    ctx.list_dispatch = slots::ID3D12GraphicsCommandList::Dispatch;
    ctx.list_barrier = slots::ID3D12GraphicsCommandList::ResourceBarrier;
    ctx.list_set_pso = slots::ID3D12GraphicsCommandList::SetPipelineState;
    ctx.list_set_heaps = slots::ID3D12GraphicsCommandList::SetDescriptorHeaps;
    ctx.list_set_root_sig = slots::ID3D12GraphicsCommandList::SetComputeRootSignature;
    ctx.list_set_root_constants = slots::ID3D12GraphicsCommandList::SetComputeRoot32BitConstants;
    ctx.allocator_reset = slots::ID3D12CommandAllocator::Reset;
    ctx.queue_execute = slots::ID3D12CommandQueue::ExecuteCommandLists;
    ctx.queue_signal = slots::ID3D12CommandQueue::Signal;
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
        std::fprintf(stderr,
                     "[FAIL] d3d12_bindless_win64.exe returned 0x%08" PRIX64
                     " (check %u, observed %08X %08X %08X %08X)\n",
                     ret, ctx.failed_check, ctx.observed[0], ctx.observed[1], ctx.observed[2], ctx.observed[3]);
        return 1;
    }
    std::printf("[PASS] whole-heap bindless: SSBO/typed/UAV-image/sampled-image/sampler slots 300..8000, OOB=0, "
                "live overwrite, CopyDescriptorsSimple, and direct guest heap writes\n");
    return 0;
}
