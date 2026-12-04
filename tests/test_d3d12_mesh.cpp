// d3d12_xs mesh shader end-to-end test:
// - Synthetic wave64 NGG MS + PS (PerVertexKHR / BaryCoordKHR):
//   1. Direct DispatchMesh(1, 1, 1) reading vertex positions from a Root SRV past 64 KiB (+128 KiB inside a 256 KiB
//      buffer), exporting pos0 + param0 -> PS interpolates param0 -> RTV readback verifies exact pixels.
//   2. Compute shader reading {1, 1, 1} via s_buffer_load_dwordx4 through an indexed bindless resource heap descriptor
//      and writing indirect dispatch arguments -> ExecuteIndirect(kIndirectArgumentDispatchMesh) -> RTV readback.
//   3. Depth-only DispatchMesh (MS without PS, D32_FLOAT DSV, 0 color attachments) -> DSV readback.
// - ExecuteIndirect and DispatchMesh semantics of xgs12_pc_xs.dll: command signature validation, per-command root
//   constants with a count buffer (compute and mesh), DISPATCHX per-record flags, DISPATCH_SINGLE signature flags,
//   DISPATCH_MESHX, one-dimensional direct DispatchMesh, flat mesh group ids, and 72512x1x1 launches.
// - Optional external DXBC smoke check when AME_TEST_MS_DXBC (+ optional AME_TEST_PS_DXBC) are set in the environment.
// Runs offline without external archives; skips (77) without a usable Vulkan + VK_EXT_mesh_shader device.

#include "check.hpp"
#include "nt/memory_space.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/xbox_container.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox_dxbc.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace
{
    namespace d3d = ame::xbox::d3d12;
    namespace slots = ame::xbox::d3d12::slots;
    namespace root_entry = ame::shader::root_entry;
    using ame::test::buildComputeDxbc;
    using ame::test::buildMeshDxbc;
    using ame::test::buildPixelDxbc;
    using ame::test::initFssmHeader;
    using ame::test::wrapDxbcParts;
    using ame::test::wrapFssmAsDxil;
    using ame::test::writeAt;
    using ame::test::writeRootLayout;
    using ame::test::writeUsedResources;

    constexpr int kSkip = 77;
    template <class I>
    ame::xbox::Guid iidOf()
    {
        ame::xbox::Guid g{};
        std::memcpy(&g, I::kIid, 16);
        return g;
    }

    template <class Fn>
    Fn vtableFn(void* obj, uint32_t slot)
    {
        auto** vtbl = *reinterpret_cast<void***>(obj);
        return reinterpret_cast<Fn>(vtbl[slot]);
    }

    constexpr uint32_t expInst(uint32_t target, uint32_t en, bool done, bool vm = false, bool compr = false)
    {
        return 0xF8000000u | (vm ? 1u << 12 : 0u) | (done ? 1u << 11 : 0u) | (compr ? 1u << 10 : 0u) | (target << 4) | en;
    }

    constexpr uint32_t vsrc4(uint32_t a, uint32_t b = 0, uint32_t c = 0, uint32_t d = 0)
    {
        return a | (b << 8) | (c << 16) | (d << 24);
    }

    constexpr uint32_t interpInst(uint32_t op, uint32_t vdst, uint32_t vsrc_reg, uint32_t attr, uint32_t chan)
    {
        return 0xC8000000u | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc_reg;
    }

    constexpr uint32_t vop1Inst(uint32_t op, uint32_t vdst, uint32_t src)
    {
        return 0x7E000000u | (vdst << 17) | (op << 9) | src;
    }

    // SOP2 (s_add_u32 = 0x00, s_lshl_b32 = 0x1E); ssrc 0x80 + n is the inline integer n.
    constexpr uint32_t sop2Inst(uint32_t op, uint32_t sdst, uint32_t ssrc0, uint32_t ssrc1)
    {
        return 0x80000000u | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0;
    }

    // A version 1.0 RTS0 root signature: parameter 0 = root UAV u0, then one root constants
    // parameter (b0, b1, ...) per entry of `constants`.
    std::vector<uint8_t> buildRootSignature(const std::vector<uint32_t>& constants)
    {
        const uint32_t n = 1u + static_cast<uint32_t>(constants.size());
        std::vector<uint8_t> rts(24u + n * 12u + n * 12u, 0u);
        writeAt<uint32_t>(rts, 0, 1u); // D3D_ROOT_SIGNATURE_VERSION_1_0
        writeAt<uint32_t>(rts, 4, n);
        writeAt<uint32_t>(rts, 8, 24u);
        writeAt<uint32_t>(rts, 16, 24u + n * 24u);
        for (uint32_t i = 0; i < n; ++i)
        {
            const size_t param = 24u + i * 12u;
            const size_t payload = 24u + n * 12u + i * 12u;
            writeAt<uint32_t>(rts, param + 0, i == 0 ? 4u /*UAV*/ : 1u /*32BIT_CONSTANTS*/);
            writeAt<uint32_t>(rts, param + 8, static_cast<uint32_t>(payload));
            writeAt<uint32_t>(rts, payload + 0, i == 0 ? 0u : i - 1u);
            if (i != 0)
            {
                writeAt<uint32_t>(rts, payload + 8, constants[i - 1]);
            }
        }
        return rts;
    }

    constexpr uint32_t sCbranchExecz(int16_t simm16)
    {
        return 0xBF880000u | static_cast<uint16_t>(simm16);
    }

    std::vector<uint8_t> readFileBytes(const char* path)
    {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f)
        {
            return {};
        }
        const auto sz = f.tellg();
        if (sz <= 0)
        {
            return {};
        }
        std::vector<uint8_t> out(static_cast<size_t>(sz));
        f.seekg(0);
        f.read(reinterpret_cast<char*>(out.data()), sz);
        return out;
    }

    struct MeshPsoStream
    {
        uint32_t root_type, pad0;
        void* root_signature;
        uint32_t ms_type, pad1;
        const void* ms;
        uint64_t ms_size;
        uint32_t ps_type, pad2;
        const void* ps;
        uint64_t ps_size;
        uint32_t raster_type;
        d3d::RasterizerDesc raster;
        uint32_t ds_type;
        d3d::DepthStencilDesc1 ds;
        uint32_t pad3;
        uint32_t rt_type;
        d3d::RtFormatArray rt;
        uint32_t dsv_type, dsv_format;
        uint32_t sample_type;
        d3d::SampleDesc sample;
        uint32_t pad4;
    };
} // namespace

int main()
{
    ame::nt::MemorySpace mem;
    ame::xbox::HleEnvironment env{};
    env.memory = &mem;
    ame::xbox::hleConfigure(std::move(env));

    d3d::XboxCreateDeviceParameters dev_params{};
    dev_params.version = 1u;
    const auto iid_dev = iidOf<slots::ID3D12Device11>();
    void* raw_dev = nullptr;
    if (d3d::d3d12XboxCreateDevice(nullptr, &dev_params, &iid_dev, &raw_dev) != ame::xbox::kHrOk || !raw_dev)
    {
        std::printf("[SKIP] no usable Vulkan device\n");
        ame::xbox::hleShutdown();
        return kSkip;
    }
    auto* dev = static_cast<d3d::Device*>(raw_dev);
    if (!dev->vk || !dev->vk->meshShaders())
    {
        std::printf("[SKIP] Vulkan device lacks VK_EXT_mesh_shader\n");
        ame::xbox::hleShutdown();
        return kSkip;
    }

    // --- Build synthetic MS (merged-stage user SGPRs start at s8: s[8:9] = root SRV, s[10:13] = color constants) ---
    // v5 carries (wg_id * 128 + local_index).
    const std::vector<uint32_t> ms_code = {
        // Build V# in s[16:19] from root SRV VA in s[8:9].
        0xBE900308u,                          // s_mov_b32 s16, s8
        0x8811FF09u, 0x00010000u,             // s_or_b32 s17, s9, 0x00010000
        0xBE9203C1u,                          // s_mov_b32 s18, -1
        0xBE9303FFu, 0x11014FACu,             // s_mov_b32 s19, 0x11014fac
        // v0 = v5 & 127 (local thread id 0..127)
        0x36000AFFu, 0x0000007Fu,             // v_and_b32 v0, 0x7f, v5
        // v1 = (v0 << 4) + 0x20000 (128 KiB offset — well past 64 KiB!)
        0x34020084u,                          // v_lshlrev_b32 v1, 4, v0
        0x4A0202FFu, 0x00020000u,             // v_add_nc_u32 v1, 0x20000, v1
        // Only lanes v0 < 3 load their vertex position from root SRV.
        0xBE9E047Eu,                          // s_mov_b64 s[30:31], exec
        0x7DA80083u,                          // v_cmpx_gt_u32 exec_lo, 3, v0
        sCbranchExecz(3),                     // skip load if no active lanes (3 dwords: 2 load + 1 waitcnt)
        0xE0381000u, 0x80040401u,             // buffer_load_dwordx4 v[4:7], v1, s[16:19], 0 offen
        0xBF8C3F70u,                          // s_waitcnt vmcnt(0)
        0xBEFE041Eu,                          // s_mov_b64 exec, s[30:31]
        // Output color from root constants s[10:13]
        vop1Inst(1, 8, 10),                   // v_mov_b32 v8, s10
        vop1Inst(1, 9, 11),                   // v_mov_b32 v9, s11
        vop1Inst(1, 10, 12),                  // v_mov_b32 v10, s12
        vop1Inst(1, 11, 13),                  // v_mov_b32 v11, s13
        // GS_ALLOC_REQ (3 vertices, 1 primitive) + barrier pattern matching GTA 6 NGG mesh shaders.
        0xBEFC03FFu, 0x00001003u,             // s_mov_b32 m0, 0x1003
        0xBF900009u,                          // s_sendmsg MSG_GS_ALLOC_REQ
        0xBF8C0000u,                          // s_waitcnt 0
        0xBF8A0000u,                          // s_barrier
        // Lane 0 exports primitive (0, 1, 2).
        0xBE9E047Eu,                          // s_mov_b64 s[30:31], exec
        0x7DA40080u,                          // v_cmpx_eq_u32 exec_lo, 0, v0
        sCbranchExecz(4),                     // skip 4 dwords (2 v_mov + 2 exp)
        vop1Inst(1, 2, 0xFFu), 0x00200400u,   // v_mov_b32 v2, (2<<20)|(1<<10)|0
        expInst(20, 0x1, true), vsrc4(2),     // exp prim v2 done
        0xBEFE041Eu,                          // s_mov_b64 exec, s[30:31]
        // Lanes 0..2 export pos0 and param0.
        0xBE9E047Eu,                          // s_mov_b64 s[30:31], exec
        0x7DA80083u,                          // v_cmpx_gt_u32 exec_lo, 3, v0
        sCbranchExecz(4),                     // skip 4 dwords (2 exp pos0 + 2 exp param0)
        expInst(12, 0xF, true), vsrc4(4, 5, 6, 7),    // exp pos0 v4..v7 done
        expInst(32, 0xF, false), vsrc4(8, 9, 10, 11), // exp param0 v8..v11
        0xBEFE041Eu,                          // s_mov_b64 exec, s[30:31]
        0xBF810000u,                          // s_endpgm
    };

    const std::vector<uint32_t> ms_depth_code = {
        0xBE900308u,
        0x8811FF09u, 0x00010000u,
        0xBE9203C1u,
        0xBE9303FFu, 0x11014FACu,
        0x36000AFFu, 0x0000007Fu,
        0x34020084u,
        0x4A0202FFu, 0x00020000u,
        0xBE9E047Eu,
        0x7DA80083u,
        sCbranchExecz(3),
        0xE0381000u, 0x80040401u,
        0xBF8C3F70u,
        0xBEFE041Eu,
        0xBEFC03FFu, 0x00001003u,
        0xBF900009u,
        0xBF8C0000u,
        0xBF8A0000u,
        0xBE9E047Eu,
        0x7DA40080u,
        sCbranchExecz(4),
        vop1Inst(1, 2, 0xFFu), 0x00200400u,
        expInst(20, 0x1, true), vsrc4(2),
        0xBEFE041Eu,
        0xBE9E047Eu,
        0x7DA80083u,
        sCbranchExecz(2),
        expInst(12, 0xF, true), vsrc4(4, 5, 6, 7),
        0xBEFE041Eu,
        0xBF810000u,
    };

    std::vector<ame::shader::RootLayoutEntry> ms_layout(2);
    ms_layout[0].root_type = root_entry::descriptor;
    ms_layout[0].first_user_data_dword = 0u;
    ms_layout[0].user_sgprs = 2u;
    ms_layout[0].root_slot = 0u;
    ms_layout[1].root_type = root_entry::constants;
    ms_layout[1].first_user_data_dword = 2u;
    ms_layout[1].user_sgprs = 4u;
    ms_layout[1].root_slot = 1u;

    std::vector<ame::shader::UsedResourceEntry> ms_used(1);
    ms_used[0].resource_type = 0u; // SRV
    ms_used[0].root_type = root_entry::descriptor;
    ms_used[0].root_slot = 0u;
    ms_used[0].first_user_data_dword = 0u;

    const auto ms_dxbc = buildMeshDxbc(ms_code, ms_layout, ms_used, true);
    const auto ms_depth_dxbc = buildMeshDxbc(ms_depth_code, ms_layout, ms_used, false);

    // --- Synthetic PS using BaryCoordKHR + PerVertexKHR (just like GTA 6's G-buffer pixel shaders) ---
    const std::vector<uint32_t> ps_code = {
        vop1Inst(1, 9, 0x100u + 0u),          // v_mov_b32 v9, v0 (forces PerVertexKHR + BaryCoordKHR)
        interpInst(0, 4, 0, 0, 0),            // v_interp_p1_f32 v4, v0, attr0.x
        interpInst(1, 4, 1, 0, 0),            // v_interp_p2_f32 v4, v1, attr0.x
        interpInst(0, 5, 0, 0, 1),            // attr0.y
        interpInst(1, 5, 1, 0, 1),
        interpInst(0, 6, 0, 0, 2),            // attr0.z
        interpInst(1, 6, 1, 0, 2),
        interpInst(0, 7, 0, 0, 3),            // attr0.w
        interpInst(1, 7, 1, 0, 3),
        0x5E080B04u,                          // v_cvt_pkrtz_f16_f32 v4, v4, v5
        0x5E0A0F06u,                          // v_cvt_pkrtz_f16_f32 v5, v6, v7
        expInst(0, 0xF, true, true, true), vsrc4(4, 5, 0, 0), // exp mrt0 compr: vsrc0=RG(v4), vsrc1=BA(v5)
        0xBF810000u,
    };
    const auto ps_dxbc = buildPixelDxbc(ps_code);

    // --- Synthetic CS: s_buffer_load_dwordx4 through an indexed bindless descriptor -> writes indirect mesh args ---
    const std::vector<uint32_t> cs_code = {
        0x8F088504u,                          // s_lshl_b32 s8, s4, 5
        0x8F098505u,                          // s_lshl_b32 s9, s5, 5
        0xBE810380u,                          // s_mov_b32 s1, 0
        0xF4080400u, 0x10000000u,             // s_load_dwordx4 s[16:19], s[0:1], s8 (bindless src V#)
        0xF4080600u, 0x12000000u,             // s_load_dwordx4 s[24:27], s[0:1], s9 (bindless dst V#)
        0xBF8CC07Fu,                          // s_waitcnt lgkmcnt(0)
        0xF4280508u, 0xFA000000u,             // s_buffer_load_dwordx4 s[20:23], s[16:19], 0x0
        0xBF8CC07Fu,                          // s_waitcnt lgkmcnt(0)
        0x7E020280u,                          // v_mov_b32 v1, 0
        0x7E040284u,                          // v_mov_b32 v2, 4
        0x7E060288u,                          // v_mov_b32 v3, 8
        0x7E080214u,                          // v_mov_b32 v4, s20
        0x7E0A0215u,                          // v_mov_b32 v5, s21
        0x7E0C0216u,                          // v_mov_b32 v6, s22
        0xE0701000u, 0x80060401u,             // buffer_store_dword v4, v1, s[24:27], 0 offen
        0xE0701000u, 0x80060502u,             // buffer_store_dword v5, v2, s[24:27], 0 offen
        0xE0701000u, 0x80060603u,             // buffer_store_dword v6, v3, s[24:27], 0 offen
        0xBF810000u,                          // s_endpgm
    };
    std::vector<ame::shader::RootLayoutEntry> cs_layout(2);
    cs_layout[0].root_type = root_entry::resource_heap;
    cs_layout[0].first_user_data_dword = 0u;
    cs_layout[0].user_sgprs = 1u;
    cs_layout[1].root_type = root_entry::constants;
    cs_layout[1].first_user_data_dword = 4u;
    cs_layout[1].user_sgprs = 2u;
    cs_layout[1].root_slot = 0u;
    const auto cs_dxbc = buildComputeDxbc(cs_code, cs_layout, 6u);

    // --- D3D12 COM calls ---
    using FnCreateQueue = ame::xbox::Hresult(AME_WINABI*)(void*, const d3d::CommandQueueDesc*, const ame::xbox::Guid*,
                                                          void**);
    using FnCreateAlloc = ame::xbox::Hresult(AME_WINABI*)(void*, uint32_t, const ame::xbox::Guid*, void**);
    using FnCreateList = ame::xbox::Hresult(AME_WINABI*)(void*, uint32_t, uint32_t, void*, void*,
                                                         const ame::xbox::Guid*, void**);
    using FnCreateHeap = ame::xbox::Hresult(AME_WINABI*)(void*, const d3d::DescriptorHeapDesc*, const ame::xbox::Guid*,
                                                         void**);
    using FnIncrement = uint32_t(AME_WINABI*)(void*, uint32_t);
    using FnCreateCommitted = ame::xbox::Hresult(AME_WINABI*)(void*, const d3d::HeapProperties*, uint32_t,
                                                              const d3d::ResourceDesc*, uint32_t, const void*,
                                                              const ame::xbox::Guid*, void**);
    using FnCreateRtv = void(AME_WINABI*)(void*, void*, const void*, d3d::CpuDescriptorHandle);
    using FnCreateDsv = void(AME_WINABI*)(void*, void*, const void*, d3d::CpuDescriptorHandle);
    using FnCreateSrv = void(AME_WINABI*)(void*, void*, const d3d::ShaderResourceViewDesc*, d3d::CpuDescriptorHandle);
    using FnCreateUav =
        void(AME_WINABI*)(void*, void*, void*, const d3d::UnorderedAccessViewDesc*, d3d::CpuDescriptorHandle);
    using FnCreatePsoStream = ame::xbox::Hresult(AME_WINABI*)(void*, const d3d::PipelineStateStreamDesc*,
                                                              const ame::xbox::Guid*, void**);
    using FnCreateComputePso = ame::xbox::Hresult(AME_WINABI*)(void*, const d3d::ComputePipelineStateDesc*,
                                                               const ame::xbox::Guid*, void**);
    using FnCreateCmdSig = ame::xbox::Hresult(AME_WINABI*)(void*, const d3d::CommandSignatureDesc*, void*,
                                                           const ame::xbox::Guid*, void**);
    using FnCreateFence = ame::xbox::Hresult(AME_WINABI*)(void*, uint64_t, uint32_t, const ame::xbox::Guid*, void**);
    using FnHeapCpu = d3d::CpuDescriptorHandle(AME_WINABI*)(void*);
    using FnMap = ame::xbox::Hresult(AME_WINABI*)(void*, uint32_t, const void*, void**);
    using FnUnmap = void(AME_WINABI*)(void*, uint32_t, const void*);
    using FnGpuVa = uint64_t(AME_WINABI*)(void*);
    using FnClose = ame::xbox::Hresult(AME_WINABI*)(void*);
    using FnResetList = ame::xbox::Hresult(AME_WINABI*)(void*, void*, void*);
    using FnResetAlloc = ame::xbox::Hresult(AME_WINABI*)(void*);
    using FnClearRtv = void(AME_WINABI*)(void*, d3d::CpuDescriptorHandle, const float*, uint32_t, const void*);
    using FnClearDsv = void(AME_WINABI*)(void*, d3d::CpuDescriptorHandle, uint32_t, float, uint8_t, uint32_t,
                                         const void*);
    using FnSetRts = void(AME_WINABI*)(void*, uint32_t, const d3d::CpuDescriptorHandle*, uint32_t,
                                       const d3d::CpuDescriptorHandle*);
    using FnSetVp = void(AME_WINABI*)(void*, uint32_t, const d3d::Viewport*);
    using FnSetSc = void(AME_WINABI*)(void*, uint32_t, const d3d::Rect*);
    using FnSetPso = void(AME_WINABI*)(void*, void*);
    using FnSetHeaps = void(AME_WINABI*)(void*, uint32_t, void* const*);
    using FnSetRootSrv = void(AME_WINABI*)(void*, uint32_t, uint64_t);
    using FnSetRootConsts = void(AME_WINABI*)(void*, uint32_t, uint32_t, const void*, uint32_t);
    using FnDispatchMesh = void(AME_WINABI*)(void*, uint32_t, uint32_t, uint32_t);
    using FnDispatch = void(AME_WINABI*)(void*, uint32_t, uint32_t, uint32_t);
    using FnExecIndirect = void(AME_WINABI*)(void*, void*, uint32_t, void*, uint64_t, void*, uint64_t);
    using FnBarrier = void(AME_WINABI*)(void*, uint32_t, const d3d::ResourceBarrier*);
    using FnCopyTex = void(AME_WINABI*)(void*, const d3d::TextureCopyLocation*, uint32_t, uint32_t, uint32_t,
                                        const d3d::TextureCopyLocation*, const d3d::Box*);
    using FnExec = void(AME_WINABI*)(void*, uint32_t, void* const*);
    using FnSignal = ame::xbox::Hresult(AME_WINABI*)(void*, void*, uint64_t);
    using FnFenceCompleted = uint64_t(AME_WINABI*)(void*);

    auto create_buf = [&](uint64_t bytes, uint32_t flags = 0u) -> void* {
        d3d::HeapProperties hp{2u, 0, 0, 1, 1};
        d3d::ResourceDesc rd{};
        rd.dimension = d3d::kResourceDimensionBuffer;
        rd.width = bytes;
        rd.height = 1;
        rd.depth_or_array_size = 1;
        rd.mip_levels = 1;
        rd.sample = {1, 0};
        rd.layout = 1;
        rd.flags = flags;
        void* res = nullptr;
        const auto iid = iidOf<slots::ID3D12Resource>();
        CHECK(vtableFn<FnCreateCommitted>(dev, slots::ID3D12Device::CreateCommittedResource)(
                  dev, &hp, 0, &rd, 0, nullptr, &iid, &res) == ame::xbox::kHrOk &&
              res != nullptr);
        return res;
    };

    auto create_tex = [&](uint32_t w, uint32_t h, uint32_t dxgi_fmt, uint32_t flags) -> void* {
        d3d::HeapProperties hp{1u, 0, 0, 1, 1};
        d3d::ResourceDesc rd{};
        rd.dimension = d3d::kResourceDimensionTexture2D;
        rd.width = w;
        rd.height = h;
        rd.depth_or_array_size = 1;
        rd.mip_levels = 1;
        rd.format = dxgi_fmt;
        rd.sample = {1, 0};
        rd.flags = flags;
        void* res = nullptr;
        const auto iid = iidOf<slots::ID3D12Resource>();
        CHECK(vtableFn<FnCreateCommitted>(dev, slots::ID3D12Device::CreateCommittedResource)(
                  dev, &hp, 0, &rd, 0, nullptr, &iid, &res) == ame::xbox::kHrOk &&
              res != nullptr);
        return res;
    };

    void* queue = nullptr;
    void* alloc = nullptr;
    void* list = nullptr;
    void* fence = nullptr;
    {
        d3d::CommandQueueDesc qd{d3d::kCommandListTypeDirect, 0, 0, 0};
        const auto iid_q = iidOf<slots::ID3D12CommandQueue>();
        const auto iid_a = iidOf<slots::ID3D12CommandAllocator>();
        const auto iid_l = iidOf<slots::ID3D12GraphicsCommandList6>();
        const auto iid_f = iidOf<slots::ID3D12Fence>();
        CHECK(vtableFn<FnCreateQueue>(dev, slots::ID3D12Device::CreateCommandQueue)(dev, &qd, &iid_q, &queue) ==
              ame::xbox::kHrOk);
        CHECK(vtableFn<FnCreateAlloc>(dev, slots::ID3D12Device::CreateCommandAllocator)(
                  dev, d3d::kCommandListTypeDirect, &iid_a, &alloc) == ame::xbox::kHrOk);
        CHECK(vtableFn<FnCreateList>(dev, slots::ID3D12Device::CreateCommandList)(
                  dev, 0, d3d::kCommandListTypeDirect, alloc, nullptr, &iid_l, &list) == ame::xbox::kHrOk);
        CHECK(vtableFn<FnCreateFence>(dev, slots::ID3D12Device::CreateFence)(dev, 0, 0, &iid_f, &fence) ==
              ame::xbox::kHrOk);
    }

    // Create descriptor heaps: RTV, DSV, shader-visible CBV_SRV_UAV.
    void* rtv_heap = nullptr;
    void* dsv_heap = nullptr;
    void* srv_heap = nullptr;
    {
        const auto iid_h = iidOf<slots::ID3D12DescriptorHeap>();
        d3d::DescriptorHeapDesc rtv_d{d3d::kDescriptorHeapTypeRtv, 4, 0, 0};
        d3d::DescriptorHeapDesc dsv_d{d3d::kDescriptorHeapTypeDsv, 4, 0, 0};
        d3d::DescriptorHeapDesc srv_d{d3d::kDescriptorHeapTypeCbvSrvUav, 1024, 1 /*SHADER_VISIBLE*/, 0};
        CHECK(vtableFn<FnCreateHeap>(dev, slots::ID3D12Device::CreateDescriptorHeap)(dev, &rtv_d, &iid_h, &rtv_heap) ==
              ame::xbox::kHrOk);
        CHECK(vtableFn<FnCreateHeap>(dev, slots::ID3D12Device::CreateDescriptorHeap)(dev, &dsv_d, &iid_h, &dsv_heap) ==
              ame::xbox::kHrOk);
        CHECK(vtableFn<FnCreateHeap>(dev, slots::ID3D12Device::CreateDescriptorHeap)(dev, &srv_d, &iid_h, &srv_heap) ==
              ame::xbox::kHrOk);
    }
    const uint32_t srv_inc = vtableFn<FnIncrement>(dev, slots::ID3D12Device::GetDescriptorHandleIncrementSize)(
        dev, d3d::kDescriptorHeapTypeCbvSrvUav);
    const d3d::CpuDescriptorHandle rtv_h =
        vtableFn<FnHeapCpu>(rtv_heap, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(rtv_heap);
    const d3d::CpuDescriptorHandle dsv_h =
        vtableFn<FnHeapCpu>(dsv_heap, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(dsv_heap);
    const d3d::CpuDescriptorHandle srv_h =
        vtableFn<FnHeapCpu>(srv_heap, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(srv_heap);

    constexpr uint32_t kW = 32;
    constexpr uint32_t kH = 32;
    constexpr uint32_t kPitch = 256;
    void* rt_tex = create_tex(kW, kH, 28u /*R8G8B8A8_UNORM*/, d3d::kResourceFlagAllowRenderTarget);
    void* ds_tex = create_tex(kW, kH, 40u /*D32_FLOAT*/, d3d::kResourceFlagAllowDepthStencil);
    void* readback_rt = create_buf(kPitch * kH);
    void* readback_ds = create_buf(kPitch * kH);
    vtableFn<FnCreateRtv>(dev, slots::ID3D12Device::CreateRenderTargetView)(dev, rt_tex, nullptr, rtv_h);
    vtableFn<FnCreateDsv>(dev, slots::ID3D12Device::CreateDepthStencilView)(dev, ds_tex, nullptr, dsv_h);

    // 256 KiB vertex buffer; 3 fullscreen-triangle vertices placed at +128 KiB (past 64 KiB!).
    void* vb = create_buf(256u * 1024u);
    {
        uint8_t* ptr = nullptr;
        CHECK(vtableFn<FnMap>(vb, slots::ID3D12Resource::Map)(vb, 0, nullptr, reinterpret_cast<void**>(&ptr)) ==
              ame::xbox::kHrOk);
        std::memset(ptr, 0, 256u * 1024u);
        const float verts[3][4] = {
            {-1.0f, -1.0f, 0.25f, 1.0f},
            {-1.0f, 3.0f, 0.25f, 1.0f},
            {3.0f, -1.0f, 0.25f, 1.0f},
        };
        std::memcpy(ptr + 0x20000u, verts, sizeof(verts));
        vtableFn<FnUnmap>(vb, slots::ID3D12Resource::Unmap)(vb, 0, nullptr);
    }
    const uint64_t vb_va = vtableFn<FnGpuVa>(vb, slots::ID3D12Resource::GetGPUVirtualAddress)(vb);

    // Bindless source buffer (holds {1, 1, 1, 0}) + indirect args buffer (initially {0, 0, 0, 0}).
    void* cs_in_buf = create_buf(256u);
    void* indirect_buf = create_buf(256u, d3d::kResourceFlagAllowUnorderedAccess);
    {
        uint32_t* p = nullptr;
        CHECK(vtableFn<FnMap>(cs_in_buf, slots::ID3D12Resource::Map)(cs_in_buf, 0, nullptr,
                                                                     reinterpret_cast<void**>(&p)) == ame::xbox::kHrOk);
        p[0] = 1u;
        p[1] = 1u;
        p[2] = 1u;
        p[3] = 0u;
        vtableFn<FnUnmap>(cs_in_buf, slots::ID3D12Resource::Unmap)(cs_in_buf, 0, nullptr);

        CHECK(vtableFn<FnMap>(indirect_buf, slots::ID3D12Resource::Map)(indirect_buf, 0, nullptr,
                                                                        reinterpret_cast<void**>(&p)) ==
              ame::xbox::kHrOk);
        std::memset(p, 0, 256u);
        vtableFn<FnUnmap>(indirect_buf, slots::ID3D12Resource::Unmap)(indirect_buf, 0, nullptr);
    }

    constexpr uint32_t kSrcSlot = 300u;
    constexpr uint32_t kDstSlot = 301u;
    {
        d3d::ShaderResourceViewDesc sd{};
        sd.format = 0u;
        sd.view_dimension = 1u; // BUFFER
        sd.shader_4_component_mapping = 0x1688u;
        sd.buffer.first_element = 0u;
        sd.buffer.num_elements = 16u;
        sd.buffer.structure_byte_stride = 4u;
        vtableFn<FnCreateSrv>(dev, slots::ID3D12Device::CreateShaderResourceView)(
            dev, cs_in_buf, &sd, d3d::CpuDescriptorHandle{srv_h.ptr + uint64_t(kSrcSlot) * srv_inc});

        d3d::UnorderedAccessViewDesc ud{};
        ud.format = 0u;
        ud.view_dimension = 1u; // BUFFER
        ud.buffer.first_element = 0u;
        ud.buffer.num_elements = 16u;
        ud.buffer.structure_byte_stride = 4u;
        vtableFn<FnCreateUav>(dev, slots::ID3D12Device::CreateUnorderedAccessView)(
            dev, indirect_buf, nullptr, &ud, d3d::CpuDescriptorHandle{srv_h.ptr + uint64_t(kDstSlot) * srv_inc});
    }

    // Create PSOs: MS+PS, depth-only MS, and CS.
    void* ms_ps_pso = nullptr;
    void* ms_depth_pso = nullptr;
    void* cs_pso = nullptr;
    void* cmd_sig = nullptr;
    {
        const auto iid_p = iidOf<slots::ID3D12PipelineState>();
        MeshPsoStream st{};
        st.root_type = d3d::kSubobjectRootSignature;
        st.ms_type = d3d::kSubobjectMs;
        st.ms = ms_dxbc.data();
        st.ms_size = ms_dxbc.size();
        st.ps_type = d3d::kSubobjectPs;
        st.ps = ps_dxbc.data();
        st.ps_size = ps_dxbc.size();
        st.raster_type = d3d::kSubobjectRasterizer;
        st.raster.fill_mode = 3u;
        st.raster.cull_mode = 1u; // NONE
        st.raster.depth_clip_enable = 1u;
        st.ds_type = d3d::kSubobjectDepthStencil1;
        st.ds.depth_enable = 0u;
        st.rt_type = d3d::kSubobjectRenderTargetFormats;
        st.rt.formats[0] = 28u;
        st.rt.num_render_targets = 1u;
        st.dsv_type = d3d::kSubobjectDepthStencilFormat;
        st.dsv_format = 0u;
        st.sample_type = d3d::kSubobjectSampleDesc;
        st.sample = {1u, 0u};
        d3d::PipelineStateStreamDesc sd{sizeof(st), &st};
        CHECK(vtableFn<FnCreatePsoStream>(dev, slots::ID3D12Device2::CreatePipelineState)(dev, &sd, &iid_p,
                                                                                          &ms_ps_pso) ==
                  ame::xbox::kHrOk &&
              ms_ps_pso != nullptr);

        MeshPsoStream dst = st;
        dst.ms = ms_depth_dxbc.data();
        dst.ms_size = ms_depth_dxbc.size();
        dst.ps = nullptr;
        dst.ps_size = 0;
        dst.ds.depth_enable = 1u;
        dst.ds.depth_write_mask = 1u;
        dst.ds.depth_func = 2u; // LESS
        dst.rt.formats[0] = 0u;
        dst.rt.num_render_targets = 0u;
        dst.dsv_format = 40u; // D32_FLOAT
        d3d::PipelineStateStreamDesc dsd{sizeof(dst), &dst};
        CHECK(vtableFn<FnCreatePsoStream>(dev, slots::ID3D12Device2::CreatePipelineState)(dev, &dsd, &iid_p,
                                                                                          &ms_depth_pso) ==
                  ame::xbox::kHrOk &&
              ms_depth_pso != nullptr);

        d3d::ComputePipelineStateDesc cd{};
        cd.cs.bytecode = reinterpret_cast<uint64_t>(cs_dxbc.data());
        cd.cs.length = cs_dxbc.size();
        CHECK(vtableFn<FnCreateComputePso>(dev, slots::ID3D12Device::CreateComputePipelineState)(dev, &cd, &iid_p,
                                                                                                 &cs_pso) ==
                  ame::xbox::kHrOk &&
              cs_pso != nullptr);

        d3d::IndirectArgumentDesc arg{};
        arg.type = d3d::kIndirectArgumentDispatchMesh;
        d3d::CommandSignatureDesc sig_desc{12u, 1u, &arg, 0u, 0u};
        const auto iid_csig = iidOf<slots::ID3D12CommandSignature>();
        CHECK(vtableFn<FnCreateCmdSig>(dev, slots::ID3D12Device::CreateCommandSignature)(dev, &sig_desc, nullptr,
                                                                                        &iid_csig, &cmd_sig) ==
                  ame::xbox::kHrOk &&
              cmd_sig != nullptr);
    }

    auto submit_and_wait = [&](uint64_t val) {
        CHECK(vtableFn<FnClose>(list, slots::ID3D12GraphicsCommandList::Close)(list) == ame::xbox::kHrOk);
        void* lists[1] = {list};
        vtableFn<FnExec>(queue, slots::ID3D12CommandQueue::ExecuteCommandLists)(queue, 1, lists);
        CHECK(vtableFn<FnSignal>(queue, slots::ID3D12CommandQueue::Signal)(queue, fence, val) == ame::xbox::kHrOk);
        while (vtableFn<FnFenceCompleted>(fence, slots::ID3D12Fence::GetCompletedValue)(fence) < val)
        {
            if (dev->vk->deviceLost())
            {
                break;
            }
        }
        CHECK(!dev->vk->deviceLost());
    };

    auto copy_tex_to_buf = [&](void* tex, void* buf, uint32_t fmt) {
        d3d::TextureCopyLocation dst{};
        dst.resource = reinterpret_cast<uint64_t>(buf);
        dst.type = d3d::kTextureCopyPlacedFootprint;
        dst.placed_footprint.footprint = {fmt, kW, kH, 1u, kPitch};
        d3d::TextureCopyLocation src{};
        src.resource = reinterpret_cast<uint64_t>(tex);
        src.type = d3d::kTextureCopySubresourceIndex;
        vtableFn<FnCopyTex>(list, slots::ID3D12GraphicsCommandList::CopyTextureRegion)(list, &dst, 0, 0, 0, &src,
                                                                                       nullptr);
    };

    const d3d::Viewport vp{0.0f, 0.0f, float(kW), float(kH), 0.0f, 1.0f};
    const d3d::Rect sc{0, 0, int32_t(kW), int32_t(kH)};
    const float clear_red[4] = {1.0f, 0.0f, 0.0f, 1.0f};

    // --- Test 1: Direct DispatchMesh(1, 1, 1) reading root SRV past 64 KiB -> green ---
    {
        vtableFn<FnClearRtv>(list, slots::ID3D12GraphicsCommandList::ClearRenderTargetView)(list, rtv_h, clear_red, 0,
                                                                                            nullptr);
        vtableFn<FnSetRts>(list, slots::ID3D12GraphicsCommandList::OMSetRenderTargets)(list, 1, &rtv_h, 0, nullptr);
        vtableFn<FnSetVp>(list, slots::ID3D12GraphicsCommandList::RSSetViewports)(list, 1, &vp);
        vtableFn<FnSetSc>(list, slots::ID3D12GraphicsCommandList::RSSetScissorRects)(list, 1, &sc);
        vtableFn<FnSetPso>(list, slots::ID3D12GraphicsCommandList::SetPipelineState)(list, ms_ps_pso);
        vtableFn<FnSetRootSrv>(list, slots::ID3D12GraphicsCommandList::SetGraphicsRootShaderResourceView)(list, 0,
                                                                                                          vb_va);
        const float green[4] = {0.0f, 1.0f, 0.0f, 1.0f};
        vtableFn<FnSetRootConsts>(list, slots::ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstants)(list, 1, 4,
                                                                                                        green, 0);
        vtableFn<FnDispatchMesh>(list, slots::ID3D12GraphicsCommandList6::DispatchMesh)(list, 1, 1, 1);
        copy_tex_to_buf(rt_tex, readback_rt, 28u);
        submit_and_wait(1);

        uint32_t* px = nullptr;
        CHECK(vtableFn<FnMap>(readback_rt, slots::ID3D12Resource::Map)(readback_rt, 0, nullptr,
                                                                       reinterpret_cast<void**>(&px)) ==
              ame::xbox::kHrOk);
        const uint32_t center = px[(kH / 2) * (kPitch / 4) + (kW / 2)];
        vtableFn<FnUnmap>(readback_rt, slots::ID3D12Resource::Unmap)(readback_rt, 0, nullptr);
        std::printf("Test 1 (Direct DispatchMesh + Root SRV @+128KiB): center=0x%08X (want 0xFF00FF00)\n", center);
        CHECK(center == 0xFF00FF00u);
    }

    // --- Test 2: CS bindless s_buffer_load -> indirect args -> ExecuteIndirect(DispatchMesh) -> blue ---
    {
        CHECK(vtableFn<FnResetAlloc>(alloc, slots::ID3D12CommandAllocator::Reset)(alloc) == ame::xbox::kHrOk);
        CHECK(vtableFn<FnResetList>(list, slots::ID3D12GraphicsCommandList::Reset)(list, alloc, nullptr) ==
              ame::xbox::kHrOk);

        void* heaps[1] = {srv_heap};
        vtableFn<FnSetHeaps>(list, slots::ID3D12GraphicsCommandList::SetDescriptorHeaps)(list, 1, heaps);
        vtableFn<FnSetPso>(list, slots::ID3D12GraphicsCommandList::SetPipelineState)(list, cs_pso);
        const uint32_t cs_slots[2] = {kSrcSlot, kDstSlot};
        vtableFn<FnSetRootConsts>(list, slots::ID3D12GraphicsCommandList::SetComputeRoot32BitConstants)(list, 0, 2,
                                                                                                       cs_slots, 0);
        vtableFn<FnDispatch>(list, slots::ID3D12GraphicsCommandList::Dispatch)(list, 1, 1, 1);
        d3d::ResourceBarrier uav_bar{};
        uav_bar.type = 2u; // UAV
        vtableFn<FnBarrier>(list, slots::ID3D12GraphicsCommandList::ResourceBarrier)(list, 1, &uav_bar);

        vtableFn<FnClearRtv>(list, slots::ID3D12GraphicsCommandList::ClearRenderTargetView)(list, rtv_h, clear_red, 0,
                                                                                            nullptr);
        vtableFn<FnSetRts>(list, slots::ID3D12GraphicsCommandList::OMSetRenderTargets)(list, 1, &rtv_h, 0, nullptr);
        vtableFn<FnSetVp>(list, slots::ID3D12GraphicsCommandList::RSSetViewports)(list, 1, &vp);
        vtableFn<FnSetSc>(list, slots::ID3D12GraphicsCommandList::RSSetScissorRects)(list, 1, &sc);
        vtableFn<FnSetPso>(list, slots::ID3D12GraphicsCommandList::SetPipelineState)(list, ms_ps_pso);
        vtableFn<FnSetRootSrv>(list, slots::ID3D12GraphicsCommandList::SetGraphicsRootShaderResourceView)(list, 0,
                                                                                                          vb_va);
        const float blue[4] = {0.0f, 0.0f, 1.0f, 1.0f};
        vtableFn<FnSetRootConsts>(list, slots::ID3D12GraphicsCommandList::SetGraphicsRoot32BitConstants)(list, 1, 4,
                                                                                                        blue, 0);
        vtableFn<FnExecIndirect>(list, slots::ID3D12GraphicsCommandList::ExecuteIndirect)(list, cmd_sig, 1,
                                                                                          indirect_buf, 0, nullptr, 0);
        copy_tex_to_buf(rt_tex, readback_rt, 28u);
        submit_and_wait(2);

        uint32_t* ind = nullptr;
        CHECK(vtableFn<FnMap>(indirect_buf, slots::ID3D12Resource::Map)(indirect_buf, 0, nullptr,
                                                                        reinterpret_cast<void**>(&ind)) ==
              ame::xbox::kHrOk);
        const uint32_t ind0 = ind[0], ind1 = ind[1], ind2 = ind[2];
        vtableFn<FnUnmap>(indirect_buf, slots::ID3D12Resource::Unmap)(indirect_buf, 0, nullptr);

        uint32_t* px = nullptr;
        CHECK(vtableFn<FnMap>(readback_rt, slots::ID3D12Resource::Map)(readback_rt, 0, nullptr,
                                                                       reinterpret_cast<void**>(&px)) ==
              ame::xbox::kHrOk);
        const uint32_t center = px[(kH / 2) * (kPitch / 4) + (kW / 2)];
        vtableFn<FnUnmap>(readback_rt, slots::ID3D12Resource::Unmap)(readback_rt, 0, nullptr);
        std::printf("Test 2 (Bindless s_buffer_load -> ExecuteIndirect DispatchMesh): args=(%u,%u,%u) center=0x%08X "
                    "(want 0xFFFF0000)\n",
                    ind0, ind1, ind2, center);
        CHECK(ind0 == 1u && ind1 == 1u && ind2 == 1u);
        CHECK(center == 0xFFFF0000u);
    }

    // --- Test 3: Depth-only DispatchMesh (MS with no PS, 0 RTVs, D32_FLOAT DSV) ---
    {
        CHECK(vtableFn<FnResetAlloc>(alloc, slots::ID3D12CommandAllocator::Reset)(alloc) == ame::xbox::kHrOk);
        CHECK(vtableFn<FnResetList>(list, slots::ID3D12GraphicsCommandList::Reset)(list, alloc, nullptr) ==
              ame::xbox::kHrOk);

        vtableFn<FnClearDsv>(list, slots::ID3D12GraphicsCommandList::ClearDepthStencilView)(list, dsv_h, 1u /*DEPTH*/,
                                                                                            1.0f, 0, 0, nullptr);
        vtableFn<FnSetRts>(list, slots::ID3D12GraphicsCommandList::OMSetRenderTargets)(list, 0, nullptr, 0, &dsv_h);
        vtableFn<FnSetVp>(list, slots::ID3D12GraphicsCommandList::RSSetViewports)(list, 1, &vp);
        vtableFn<FnSetSc>(list, slots::ID3D12GraphicsCommandList::RSSetScissorRects)(list, 1, &sc);
        vtableFn<FnSetPso>(list, slots::ID3D12GraphicsCommandList::SetPipelineState)(list, ms_depth_pso);
        vtableFn<FnSetRootSrv>(list, slots::ID3D12GraphicsCommandList::SetGraphicsRootShaderResourceView)(list, 0,
                                                                                                          vb_va);
        vtableFn<FnDispatchMesh>(list, slots::ID3D12GraphicsCommandList6::DispatchMesh)(list, 1, 1, 1);
        copy_tex_to_buf(ds_tex, readback_ds, 40u);
        submit_and_wait(3);

        float* dpx = nullptr;
        CHECK(vtableFn<FnMap>(readback_ds, slots::ID3D12Resource::Map)(readback_ds, 0, nullptr,
                                                                       reinterpret_cast<void**>(&dpx)) ==
              ame::xbox::kHrOk);
        const float depth = dpx[(kH / 2) * (kPitch / 4) + (kW / 2)];
        vtableFn<FnUnmap>(readback_ds, slots::ID3D12Resource::Unmap)(readback_ds, 0, nullptr);
        std::printf("Test 3 (Depth-only DispatchMesh, no PS): center depth=%.3f (want 0.250)\n", depth);
        CHECK(std::fabs(depth - 0.25f) < 1e-3f);
    }

    // ===== ExecuteIndirect / DispatchMesh semantics (xgs12_pc_xs.dll) =====
    // A compute program (wave32, user SGPRs s[0:1] = root UAV, s2 = root constant c, TGID x/y/z in s3..s5) stores
    // c + 1 at dword c * 1024 + z * 256 + y * 64 + x of the UAV: every launched group marks its own slot.
    constexpr uint32_t kOutDwords = 128u * 1024u;
    std::vector<ame::shader::RootLayoutEntry> mark_layout(2);
    mark_layout[0].root_type = root_entry::descriptor;
    mark_layout[0].first_user_data_dword = 0u;
    mark_layout[0].user_sgprs = 2u;
    mark_layout[0].root_slot = 0u;
    mark_layout[1].root_type = root_entry::constants;
    mark_layout[1].first_user_data_dword = 2u;
    mark_layout[1].user_sgprs = 1u;
    mark_layout[1].root_slot = 1u;
    std::vector<ame::shader::UsedResourceEntry> mark_used(1);
    mark_used[0].resource_type = 3u; // UAV
    mark_used[0].root_type = root_entry::descriptor;
    mark_used[0].root_slot = 0u;
    mark_used[0].first_user_data_dword = 0u;
    const std::vector<uint32_t> mark_cs_code = {
        0xBE900300u,                          // s_mov_b32 s16, s0
        0x8811FF01u, 0x00010000u,             // s_or_b32 s17, s1, 0x00010000
        0xBE9203C1u,                          // s_mov_b32 s18, -1
        0xBE9303FFu, 0x11014FACu,             // s_mov_b32 s19, 0x11014fac
        sop2Inst(0x1Eu, 6u, 4u, 0x86u),       // s_lshl_b32 s6, s4, 6
        sop2Inst(0x1Eu, 7u, 5u, 0x88u),       // s_lshl_b32 s7, s5, 8
        sop2Inst(0x1Eu, 8u, 2u, 0x8Au),       // s_lshl_b32 s8, s2, 10
        sop2Inst(0x00u, 6u, 6u, 3u),          // s_add_u32 s6, s6, s3
        sop2Inst(0x00u, 6u, 6u, 7u),          // s_add_u32 s6, s6, s7
        sop2Inst(0x00u, 6u, 6u, 8u),          // s_add_u32 s6, s6, s8
        sop2Inst(0x1Eu, 6u, 6u, 0x82u),       // s_lshl_b32 s6, s6, 2
        sop2Inst(0x00u, 7u, 2u, 0x81u),       // s_add_u32 s7, s2, 1
        vop1Inst(1, 1, 6),                    // v_mov_b32 v1, s6
        vop1Inst(1, 2, 7),                    // v_mov_b32 v2, s7
        0xE0701000u, 0x80040201u,             // buffer_store_dword v2, v1, s[16:19], 0 offen
        0xBF810000u,                          // s_endpgm
    };
    constexpr uint32_t kTgidXyz = 7u << 7;
    const auto mark_cs_dxbc = buildComputeDxbc(mark_cs_code, mark_layout, 3u, 1u, mark_used, kTgidXyz);
    const auto mark_cs4_dxbc = buildComputeDxbc(mark_cs_code, mark_layout, 3u, 4u, mark_used, kTgidXyz);

    // A mesh program (128 lanes, s[8:9] = root UAV) storing its group index + 1 at that dword, with no output.
    std::vector<ame::shader::RootLayoutEntry> mark_ms_layout(1, mark_layout[0]);
    const std::vector<uint32_t> mark_ms_code = {
        0xBE900308u,                          // s_mov_b32 s16, s8
        0x8811FF09u, 0x00010000u,             // s_or_b32 s17, s9, 0x00010000
        0xBE9203C1u,                          // s_mov_b32 s18, -1
        0xBE9303FFu, 0x11014FACu,             // s_mov_b32 s19, 0x11014fac
        0x2C000A87u,                          // v_lshrrev_b32 v0, 7, v5 (the group of lane v5)
        0x34020082u,                          // v_lshlrev_b32 v1, 2, v0
        0x4A040081u,                          // v_add_nc_u32 v2, 1, v0
        0xE0701000u, 0x80040201u,             // buffer_store_dword v2, v1, s[16:19], 0 offen
        0xBEFC0380u,                          // s_mov_b32 m0, 0
        0xBF900009u,                          // s_sendmsg MSG_GS_ALLOC_REQ (no vertices, no primitives)
        0xBF810000u,                          // s_endpgm
    };
    const auto mark_ms_dxbc = buildMeshDxbc(mark_ms_code, mark_ms_layout, mark_used, false);

    // Parameter 0 = root UAV, parameter 1 = 4 root constants (the colour of ms_ps_pso, the c of the mark programs).
    const std::vector<uint8_t> root_blob = buildRootSignature({4u});
    void* root_sig = nullptr;
    void* mark_cs_pso = nullptr;
    void* mark_cs4_pso = nullptr;
    void* mark_ms_pso = nullptr;
    {
        using FnCreateRoot = ame::xbox::Hresult(AME_WINABI*)(void*, uint32_t, const void*, size_t,
                                                             const ame::xbox::Guid*, void**);
        const auto iid_r = iidOf<slots::ID3D12RootSignature>();
        CHECK(vtableFn<FnCreateRoot>(dev, slots::ID3D12Device::CreateRootSignature)(
                  dev, 0, root_blob.data(), root_blob.size(), &iid_r, &root_sig) == ame::xbox::kHrOk);
        const auto iid_p = iidOf<slots::ID3D12PipelineState>();
        d3d::ComputePipelineStateDesc cd{};
        cd.cs.bytecode = reinterpret_cast<uint64_t>(mark_cs_dxbc.data());
        cd.cs.length = mark_cs_dxbc.size();
        CHECK(vtableFn<FnCreateComputePso>(dev, slots::ID3D12Device::CreateComputePipelineState)(dev, &cd, &iid_p,
                                                                                                 &mark_cs_pso) ==
              ame::xbox::kHrOk);
        cd.cs.bytecode = reinterpret_cast<uint64_t>(mark_cs4_dxbc.data());
        cd.cs.length = mark_cs4_dxbc.size();
        CHECK(vtableFn<FnCreateComputePso>(dev, slots::ID3D12Device::CreateComputePipelineState)(dev, &cd, &iid_p,
                                                                                                 &mark_cs4_pso) ==
              ame::xbox::kHrOk);
        MeshPsoStream mst{};
        mst.root_type = d3d::kSubobjectRootSignature;
        mst.ms_type = d3d::kSubobjectMs;
        mst.ms = mark_ms_dxbc.data();
        mst.ms_size = mark_ms_dxbc.size();
        mst.ps_type = d3d::kSubobjectPs;
        mst.raster_type = d3d::kSubobjectRasterizer;
        mst.raster.fill_mode = 3u;
        mst.raster.cull_mode = 1u;
        mst.raster.depth_clip_enable = 1u;
        mst.ds_type = d3d::kSubobjectDepthStencil1;
        mst.rt_type = d3d::kSubobjectRenderTargetFormats;
        mst.dsv_type = d3d::kSubobjectDepthStencilFormat;
        mst.dsv_format = 40u;
        mst.sample_type = d3d::kSubobjectSampleDesc;
        mst.sample = {1u, 0u};
        d3d::PipelineStateStreamDesc msd{sizeof(mst), &mst};
        CHECK(vtableFn<FnCreatePsoStream>(dev, slots::ID3D12Device2::CreatePipelineState)(dev, &msd, &iid_p,
                                                                                          &mark_ms_pso) ==
              ame::xbox::kHrOk);
    }
    auto create_sig = [&](uint32_t stride, std::vector<d3d::IndirectArgumentDesc> args, void* rs) -> void* {
        d3d::CommandSignatureDesc sd{stride, static_cast<uint32_t>(args.size()), args.data(), 0u, 0u};
        const auto iid_csig = iidOf<slots::ID3D12CommandSignature>();
        void* out = nullptr;
        if (vtableFn<FnCreateCmdSig>(dev, slots::ID3D12Device::CreateCommandSignature)(dev, &sd, rs, &iid_csig,
                                                                                      &out) != ame::xbox::kHrOk)
        {
            return nullptr;
        }
        return out;
    };
    const d3d::IndirectArgumentDesc arg_const1{d3d::kIndirectArgumentConstant, {1u, 0u, 1u}};
    const d3d::IndirectArgumentDesc arg_dispatch{d3d::kIndirectArgumentDispatch, {}};

    // --- Test 5: CCommandSignature::Initialize (0x180059A50) validation ---
    {
        const d3d::IndirectArgumentDesc single0{d3d::kIndirectArgumentXboxDispatchSingle, {0u}};
        CHECK(create_sig(16u, {arg_const1, arg_dispatch}, root_sig) != nullptr);
        CHECK(create_sig(12u, {arg_const1, arg_dispatch}, root_sig) == nullptr); // stride < 4 + 12
        CHECK(create_sig(16u, {arg_const1, arg_dispatch}, nullptr) == nullptr);  // root data without a root
        CHECK(create_sig(16u, {{d3d::kIndirectArgumentConstant, {1u, 0u, 0u}}, arg_dispatch}, root_sig) == nullptr);
        CHECK(create_sig(16u, {{d3d::kIndirectArgumentConstant, {5u, 0u, 1u}}, arg_dispatch}, root_sig) == nullptr);
        CHECK(create_sig(24u, {single0, arg_dispatch}, nullptr) == nullptr); // DISPATCH_SINGLE stands alone
        CHECK(create_sig(12u, {{d3d::kIndirectArgumentXboxDispatchSingle, {0x8000u | 0x20u}}}, nullptr) != nullptr);
        CHECK(create_sig(12u, {{d3d::kIndirectArgumentXboxDispatchSingle, {0x100u}}}, nullptr) == nullptr);
        CHECK(create_sig(20u, {{d3d::kIndirectArgumentXboxPadding, {6u}}, arg_dispatch}, nullptr) == nullptr);
        CHECK(create_sig(260u, {arg_dispatch}, nullptr) == nullptr);
        CHECK(create_sig(14u, {arg_dispatch}, nullptr) == nullptr);
        CHECK(create_sig(16u, {{d3d::kIndirectArgumentXboxDispatchX, {}}}, nullptr) != nullptr);
        CHECK(create_sig(12u, {{d3d::kIndirectArgumentXboxDispatchX, {}}}, nullptr) == nullptr); // 4 dwords
        CHECK(create_sig(16u, {{d3d::kIndirectArgumentXboxDispatchMeshX, {}}}, nullptr) != nullptr);
        std::printf("Test 5 (command signature validation): done\n");
    }

    void* out_buf = create_buf(kOutDwords * 4u, d3d::kResourceFlagAllowUnorderedAccess);
    const uint64_t out_va = vtableFn<FnGpuVa>(out_buf, slots::ID3D12Resource::GetGPUVirtualAddress)(out_buf);
    void* arg_buf = create_buf(4096u);
    uint64_t fence_value = 10;
    auto map_words = [&](void* res) {
        uint32_t* p = nullptr;
        CHECK(vtableFn<FnMap>(res, slots::ID3D12Resource::Map)(res, 0, nullptr, reinterpret_cast<void**>(&p)) ==
              ame::xbox::kHrOk);
        return p;
    };
    auto unmap = [&](void* res) { vtableFn<FnUnmap>(res, slots::ID3D12Resource::Unmap)(res, 0, nullptr); };
    // Clears the output, writes `args` at the start of the argument buffer, and opens the list.
    auto begin_case = [&](const std::vector<uint32_t>& args) {
        std::memset(map_words(out_buf), 0, kOutDwords * 4u);
        unmap(out_buf);
        uint32_t* a = map_words(arg_buf);
        std::memset(a, 0, 4096u);
        std::memcpy(a, args.data(), args.size() * 4u);
        unmap(arg_buf);
        CHECK(vtableFn<FnResetAlloc>(alloc, slots::ID3D12CommandAllocator::Reset)(alloc) == ame::xbox::kHrOk);
        CHECK(vtableFn<FnResetList>(list, slots::ID3D12GraphicsCommandList::Reset)(list, alloc, nullptr) ==
              ame::xbox::kHrOk);
    };
    auto bind_compute = [&](void* pso, uint32_t c) {
        vtableFn<FnSetPso>(list, slots::ID3D12GraphicsCommandList::SetPipelineState)(list, pso);
        vtableFn<FnSetRootSrv>(list, slots::ID3D12GraphicsCommandList::SetComputeRootUnorderedAccessView)(list, 0,
                                                                                                         out_va);
        vtableFn<FnSetRootConsts>(list, slots::ID3D12GraphicsCommandList::SetComputeRoot32BitConstants)(list, 1, 1,
                                                                                                       &c, 0);
    };
    // Dwords [first, first + n) hold `value` (i + 1 when value is 0), and no other dword is marked.
    struct Expect
    {
        uint32_t first;
        uint32_t n;
        uint32_t value;
    };
    auto check_marks = [&](const char* name, const std::vector<Expect>& expect) {
        const uint32_t* o = map_words(out_buf);
        uint32_t total = 0;
        for (uint32_t i = 0; i < kOutDwords; ++i)
        {
            total += o[i] != 0u ? 1u : 0u;
        }
        uint32_t want_total = 0;
        bool ok = true;
        for (const Expect& e : expect)
        {
            want_total += e.n;
            for (uint32_t i = 0; i < e.n; ++i)
            {
                const uint32_t want = e.value != 0u ? e.value : i + 1u;
                if (o[e.first + i] != want)
                {
                    if (ok)
                    {
                        std::fprintf(stderr, "  %s: dword %u = %u (want %u)\n", name, e.first + i, o[e.first + i],
                                     want);
                    }
                    ok = false;
                }
            }
        }
        unmap(out_buf);
        std::printf("%s: %u dwords marked (want %u)%s\n", name, total, want_total, ok ? "" : " MISMATCH");
        CHECK(ok && total == want_total);
    };
    const bool dgc = dev->vk->generatedCommands();
    if (!dgc)
    {
        std::printf("[SKIP] Tests 6-8, 12 and 13: no VK_EXT_device_generated_commands\n");
    }

    // --- Test 6: {root constant, Dispatch} per command, count buffer 3 of max 4 ---
    if (dgc)
    {
        void* sig = create_sig(16u, {arg_const1, arg_dispatch}, root_sig);
        CHECK(sig != nullptr);
        // Records {c, x, y, z}; the count (3) after them at byte 64.
        begin_case({0u, 1u, 2u, 2u, 1u, 2u, 2u, 2u, 2u, 3u, 2u, 2u, 3u, 4u, 2u, 2u, 3u});
        bind_compute(mark_cs_pso, 9u);
        vtableFn<FnExecIndirect>(list, slots::ID3D12GraphicsCommandList::ExecuteIndirect)(list, sig, 4u, arg_buf, 0,
                                                                                          arg_buf, 64u);
        submit_and_wait(++fence_value);
        std::vector<Expect> want;
        for (uint32_t c = 0; c < 3u; ++c)
        {
            for (uint32_t z = 0; z < 2u; ++z)
            {
                for (uint32_t y = 0; y < 2u; ++y)
                {
                    want.push_back({c * 1024u + z * 256u + y * 64u, c + 1u, c + 1u});
                }
            }
        }
        check_marks("Test 6 ({Constant, Dispatch} x count 3 of 4)", want);
    }

    // --- Test 7: DISPATCHX records carry their own flags (USE_THREAD_DIMENSIONS on the first only) ---
    if (dgc)
    {
        void* sig = create_sig(20u, {arg_const1, {d3d::kIndirectArgumentXboxDispatchX, {}}}, root_sig);
        CHECK(sig != nullptr);
        begin_case({0u, 10u, 1u, 1u, 0x20u, 1u, 5u, 1u, 1u, 0u});
        bind_compute(mark_cs4_pso, 9u);
        vtableFn<FnExecIndirect>(list, slots::ID3D12GraphicsCommandList::ExecuteIndirect)(list, sig, 2u, arg_buf, 0,
                                                                                          nullptr, 0);
        submit_and_wait(++fence_value);
        // 10 threads in groups of 4 = 3 groups; then 5 groups.
        check_marks("Test 7 (DispatchX per-record flags)", {{0u, 3u, 1u}, {1024u, 5u, 2u}});
    }

    // --- Test 8: DISPATCH_SINGLE takes its flags from the signature ---
    if (dgc)
    {
        void* sig = create_sig(12u, {{d3d::kIndirectArgumentXboxDispatchSingle, {0x20u}}}, nullptr);
        CHECK(sig != nullptr);
        begin_case({9u, 1u, 1u});
        bind_compute(mark_cs4_pso, 2u);
        vtableFn<FnExecIndirect>(list, slots::ID3D12GraphicsCommandList::ExecuteIndirect)(list, sig, 1u, arg_buf, 0,
                                                                                          nullptr, 0);
        submit_and_wait(++fence_value);
        check_marks("Test 8 (DispatchSingle USE_THREAD_DIMENSIONS)", {{2048u, 3u, 3u}});
    }

    // --- Test 9: a 72512x1x1 Dispatch (the console takes it) ---
    {
        begin_case({});
        bind_compute(mark_cs_pso, 0u);
        vtableFn<FnDispatch>(list, slots::ID3D12GraphicsCommandList::Dispatch)(list, 72512u, 1u, 1u);
        submit_and_wait(++fence_value);
        check_marks("Test 9 (Dispatch 72512x1x1)", {{0u, 72512u, 1u}});
    }

    auto bind_mesh = [&]() {
        vtableFn<FnClearDsv>(list, slots::ID3D12GraphicsCommandList::ClearDepthStencilView)(list, dsv_h, 1u, 1.0f, 0, 0,
                                                                                            nullptr);
        vtableFn<FnSetRts>(list, slots::ID3D12GraphicsCommandList::OMSetRenderTargets)(list, 0, nullptr, 0, &dsv_h);
        vtableFn<FnSetVp>(list, slots::ID3D12GraphicsCommandList::RSSetViewports)(list, 1, &vp);
        vtableFn<FnSetSc>(list, slots::ID3D12GraphicsCommandList::RSSetScissorRects)(list, 1, &sc);
        vtableFn<FnSetPso>(list, slots::ID3D12GraphicsCommandList::SetPipelineState)(list, mark_ms_pso);
        vtableFn<FnSetRootSrv>(list, slots::ID3D12GraphicsCommandList::SetGraphicsRootUnorderedAccessView)(list, 0,
                                                                                                          out_va);
    };

    // --- Test 10: direct DispatchMesh launches ThreadGroupCountX groups only (0x1800ABB30) ---
    {
        begin_case({});
        bind_mesh();
        vtableFn<FnDispatchMesh>(list, slots::ID3D12GraphicsCommandList6::DispatchMesh)(list, 3u, 2u, 1u);
        submit_and_wait(++fence_value);
        check_marks("Test 10 (DispatchMesh 3x2x1 -> 3 groups)", {{0u, 3u, 0u}});
    }

    // --- Test 11: indirect DispatchMesh y/z: every group gets its own flat index ---
    {
        begin_case({2u, 2u, 2u});
        bind_mesh();
        vtableFn<FnExecIndirect>(list, slots::ID3D12GraphicsCommandList::ExecuteIndirect)(list, cmd_sig, 1u, arg_buf,
                                                                                          0, nullptr, 0);
        submit_and_wait(++fence_value);
        check_marks("Test 11 (ExecuteIndirect DispatchMesh 2x2x2)", {{0u, 8u, 0u}});
    }

    // --- Test 12: DISPATCH_MESHX records {ThreadGroupCountX, Reserved0, PayloadAddr_39_36, PayloadAddr_35_4} ---
    if (dgc)
    {
        void* sig = create_sig(16u, {{d3d::kIndirectArgumentXboxDispatchMeshX, {}}}, nullptr);
        CHECK(sig != nullptr);
        // Two records, the count (1) at byte 32.
        begin_case({5u, 0u, 0u, 0u, 7u, 0u, 0u, 0u, 1u});
        bind_mesh();
        vtableFn<FnExecIndirect>(list, slots::ID3D12GraphicsCommandList::ExecuteIndirect)(list, sig, 2u, arg_buf, 0,
                                                                                          arg_buf, 32u);
        submit_and_wait(++fence_value);
        check_marks("Test 12 (ExecuteIndirect DispatchMeshX, count 1 of 2)", {{0u, 5u, 0u}});
    }

    // --- Test 13: {root constants, DispatchMesh} per command on the colour PSO, count buffer 1 of max 2, inside
    // an occlusion query that must count the generated draw's samples ---
    if (dgc)
    {
        using FnCreateQueryHeap = ame::xbox::Hresult(AME_WINABI*)(void*, const d3d::QueryHeapDesc*,
                                                                  const ame::xbox::Guid*, void**);
        using FnQuery = void(AME_WINABI*)(void*, void*, uint32_t, uint32_t);
        using FnResolveQuery = void(AME_WINABI*)(void*, void*, uint32_t, uint32_t, uint32_t, void*, uint64_t);
        void* query_heap = nullptr;
        const d3d::QueryHeapDesc qhd{0u /*OCCLUSION*/, 1u, 0u};
        const auto iid_qh = iidOf<slots::ID3D12QueryHeap>();
        CHECK(vtableFn<FnCreateQueryHeap>(dev, slots::ID3D12Device::CreateQueryHeap)(dev, &qhd, &iid_qh,
                                                                                    &query_heap) == ame::xbox::kHrOk);
        void* sig = create_sig(28u, {{d3d::kIndirectArgumentConstant, {1u, 0u, 4u}},
                                     {d3d::kIndirectArgumentDispatchMesh, {}}},
                               root_sig);
        CHECK(sig != nullptr);
        auto f = [](float v) {
            uint32_t u = 0;
            std::memcpy(&u, &v, 4);
            return u;
        };
        // Green then blue; the count (1) at byte 56.
        begin_case({f(0.0f), f(1.0f), f(0.0f), f(1.0f), 1u, 1u, 1u, f(0.0f), f(0.0f), f(1.0f), f(1.0f), 1u, 1u, 1u,
                    1u});
        vtableFn<FnClearRtv>(list, slots::ID3D12GraphicsCommandList::ClearRenderTargetView)(list, rtv_h, clear_red, 0,
                                                                                            nullptr);
        vtableFn<FnSetRts>(list, slots::ID3D12GraphicsCommandList::OMSetRenderTargets)(list, 1, &rtv_h, 0, nullptr);
        vtableFn<FnSetVp>(list, slots::ID3D12GraphicsCommandList::RSSetViewports)(list, 1, &vp);
        vtableFn<FnSetSc>(list, slots::ID3D12GraphicsCommandList::RSSetScissorRects)(list, 1, &sc);
        vtableFn<FnSetPso>(list, slots::ID3D12GraphicsCommandList::SetPipelineState)(list, ms_ps_pso);
        vtableFn<FnSetRootSrv>(list, slots::ID3D12GraphicsCommandList::SetGraphicsRootShaderResourceView)(list, 0,
                                                                                                          vb_va);
        vtableFn<FnQuery>(list, slots::ID3D12GraphicsCommandList::BeginQuery)(list, query_heap, 0u /*OCCLUSION*/, 0u);
        vtableFn<FnExecIndirect>(list, slots::ID3D12GraphicsCommandList::ExecuteIndirect)(list, sig, 2u, arg_buf, 0,
                                                                                          arg_buf, 56u);
        vtableFn<FnQuery>(list, slots::ID3D12GraphicsCommandList::EndQuery)(list, query_heap, 0u, 0u);
        vtableFn<FnResolveQuery>(list, slots::ID3D12GraphicsCommandList::ResolveQueryData)(list, query_heap, 0u, 0u,
                                                                                          1u, out_buf, 0u);
        copy_tex_to_buf(rt_tex, readback_rt, 28u);
        submit_and_wait(++fence_value);
        const uint32_t* px = map_words(readback_rt);
        const uint32_t center = px[(kH / 2) * (kPitch / 4) + (kW / 2)];
        unmap(readback_rt);
        const uint32_t* q = map_words(out_buf);
        const uint64_t samples = q[0] | (uint64_t{q[1]} << 32);
        unmap(out_buf);
        std::printf("Test 13 ({Constant x4, DispatchMesh} count 1 of 2): center=0x%08X (want 0xFF00FF00), occlusion "
                    "%llu samples (want %u)\n",
                    center, static_cast<unsigned long long>(samples), kW * kH);
        CHECK(center == 0xFF00FF00u);
        CHECK(samples == kW * kH);
    }

    // --- Test 14: DispatchMesh(72512, 1, 1): past RADV's 65535 X limit, run as an exact grid ---
    {
        begin_case({});
        bind_mesh();
        vtableFn<FnDispatchMesh>(list, slots::ID3D12GraphicsCommandList6::DispatchMesh)(list, 72512u, 1u, 1u);
        submit_and_wait(++fence_value);
        check_marks("Test 14 (DispatchMesh 72512x1x1)", {{0u, 72512u, 0u}});
    }

    // --- Optional Test 4: Smoke-test external DXBC MS (+ optional PS) under VVL ---
    if (const char* ext_ms_path = std::getenv("AME_TEST_MS_DXBC"); ext_ms_path && *ext_ms_path)
    {
        const auto ext_ms = readFileBytes(ext_ms_path);
        const char* ext_ps_path = std::getenv("AME_TEST_PS_DXBC");
        const auto ext_ps = (ext_ps_path && *ext_ps_path) ? readFileBytes(ext_ps_path) : std::vector<uint8_t>{};
        CHECK(!ext_ms.empty());
        if (!ext_ms.empty())
        {
            const auto iid_p = iidOf<slots::ID3D12PipelineState>();
            MeshPsoStream est{};
            est.root_type = d3d::kSubobjectRootSignature;
            est.ms_type = d3d::kSubobjectMs;
            est.ms = ext_ms.data();
            est.ms_size = ext_ms.size();
            est.ps_type = d3d::kSubobjectPs;
            est.ps = ext_ps.empty() ? nullptr : ext_ps.data();
            est.ps_size = ext_ps.size();
            est.raster_type = d3d::kSubobjectRasterizer;
            est.raster.fill_mode = 3u;
            est.raster.cull_mode = 1u;
            est.raster.depth_clip_enable = 1u;
            est.ds_type = d3d::kSubobjectDepthStencil1;
            est.ds.depth_enable = 0u;
            est.rt_type = d3d::kSubobjectRenderTargetFormats;
            est.rt.formats[0] = 28u;
            est.rt.num_render_targets = ext_ps.empty() ? 0u : 1u;
            est.dsv_type = d3d::kSubobjectDepthStencilFormat;
            est.dsv_format = ext_ps.empty() ? 40u : 0u;
            est.sample_type = d3d::kSubobjectSampleDesc;
            est.sample = {1u, 0u};
            void* ext_pso = nullptr;
            d3d::PipelineStateStreamDesc esd{sizeof(est), &est};
            CHECK(vtableFn<FnCreatePsoStream>(dev, slots::ID3D12Device2::CreatePipelineState)(dev, &esd, &iid_p,
                                                                                              &ext_pso) ==
                      ame::xbox::kHrOk &&
                  ext_pso != nullptr);
            if (ext_pso)
            {
                CHECK(vtableFn<FnResetAlloc>(alloc, slots::ID3D12CommandAllocator::Reset)(alloc) == ame::xbox::kHrOk);
                CHECK(vtableFn<FnResetList>(list, slots::ID3D12GraphicsCommandList::Reset)(list, alloc, nullptr) ==
                      ame::xbox::kHrOk);
                void* heaps[1] = {srv_heap};
                vtableFn<FnSetHeaps>(list, slots::ID3D12GraphicsCommandList::SetDescriptorHeaps)(list, 1, heaps);
                vtableFn<FnSetRts>(list, slots::ID3D12GraphicsCommandList::OMSetRenderTargets)(
                    list, ext_ps.empty() ? 0 : 1, ext_ps.empty() ? nullptr : &rtv_h, 0,
                    ext_ps.empty() ? &dsv_h : nullptr);
                vtableFn<FnSetVp>(list, slots::ID3D12GraphicsCommandList::RSSetViewports)(list, 1, &vp);
                vtableFn<FnSetSc>(list, slots::ID3D12GraphicsCommandList::RSSetScissorRects)(list, 1, &sc);
                vtableFn<FnSetPso>(list, slots::ID3D12GraphicsCommandList::SetPipelineState)(list, ext_pso);
                vtableFn<FnExecIndirect>(list, slots::ID3D12GraphicsCommandList::ExecuteIndirect)(
                    list, cmd_sig, 1, indirect_buf, 0, nullptr, 0);
                submit_and_wait(4);
                std::printf("Test 4 (External DXBC MS+PS ExecuteIndirect smoke): completed cleanly\n");
            }
        }
    }

    ame::xbox::hleShutdown();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] test_d3d12_mesh: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] d3d12_mesh: DispatchMesh (root SRV > 64 KiB, PerVertexKHR PS), bindless s_buffer_load -> "
                "ExecuteIndirect(DispatchMesh), and depth-only DispatchMesh all passed\n");
    return 0;
}
