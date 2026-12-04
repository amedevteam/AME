// Compute parameter spill end to end: a wave32 program whose root SRV, root UAV and root constants are user data
// dwords 16..23, which d3d12_xs puts in a spill table it passes in s[0:1] (xgs12_pc_xs.dll
// CComputeCommandList::CommitParameterSpill). Each of kDispatches back-to-back dispatches in one list, with no
// barrier between them, gets its own constant and output range, so each reads its own table: tables written on the
// host at translation, in chunks only their submission uses until it completes. The list runs several times so that
// later runs take chunks earlier ones released. Every output must hold the source plus its dispatch's constant (also
// with AME_SERIALIZE_DISPATCHES=1, as an A/B of the ordering between dispatches). Skips (77) without Vulkan.

#include "check.hpp"
#include "nt/memory_space.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox_dxbc.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace
{
    namespace d3d = ame::xbox::d3d12;
    namespace sh = ame::shader;
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;
    constexpr uint32_t kThreads = 32;
    // More tables than one spill chunk holds (64-byte slots in at least 64 KiB), so a list spans chunks.
    constexpr uint32_t kDispatches = 1500;
    constexpr uint32_t kRuns = 3;
    constexpr uint32_t kOutBytes = kThreads * 4;
    constexpr uint32_t kOut = 0x1000; // dispatch i writes kOut + i * kOutBytes
    constexpr uint32_t kBufferBytes = kOut + kDispatches * kOutBytes;
    constexpr uint32_t kRootSrv = 0, kRootUav = 1, kRootConstants = 2;

    // out[lane] = in[lane] + constant 0, all three from the spill table s[0:1] points to: the root SRV and UAV VAs
    // at +0 and +8 (user data 16, 18), the constants at +0x10 (user data 20..23).
    std::vector<uint32_t> program()
    {
        return {
            0x8703FF01u, 0x000000FFu, // s_and_b32 s3, s1, 0xff
            0xBE820300u,              // s_mov_b32 s2, s0
            0xF4080201u, 0xFA000010u, // s_load_dwordx4 s[8:11], s[2:3], 0x10 (spilled root constants)
            0xF4080401u, 0xFA000000u, // s_load_dwordx4 s[16:19], s[2:3], 0x0 (spilled root VAs 16, 18)
            0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
            0xBE8C0310u,              // s_mov_b32 s12, s16
            0x880DFF11u, 0x00010000u, // s_or_b32 s13, s17, 0x10000
            0xBE8E03C1u,              // s_mov_b32 s14, -1
            0xBE8F03FFu, 0x11014FACu, // s_mov_b32 s15, 0x11014fac
            0xBE840312u,              // s_mov_b32 s4, s18
            0x8805FF13u, 0x00010000u, // s_or_b32 s5, s19, 0x10000
            0xBE8603C1u,              // s_mov_b32 s6, -1
            0xBE87030Fu,              // s_mov_b32 s7, s15
            0x34020082u,              // v_lshlrev_b32 v1, 2, v0
            0xE0301000u, 0x80030201u, // buffer_load_dword v2, v1, s[12:15], 0 offen
            0xBF8C3F70u,              // s_waitcnt vmcnt(0)
            0x4A040408u,              // v_add_nc_u32 v2, s8, v2
            0xE0701000u, 0x80010201u, // buffer_store_dword v2, v1, s[4:7], 0 offen
            0xBF810000u,              // s_endpgm
        };
    }

    sh::RootLayoutEntry rootEntry(uint32_t type, uint8_t dword, uint32_t sgprs, uint8_t slot)
    {
        sh::RootLayoutEntry e{};
        e.root_type = type;
        e.first_user_data_dword = dword;
        e.user_sgprs = sgprs;
        e.root_slot = slot;
        return e;
    }

    std::vector<sh::RootLayoutEntry> rootLayout()
    {
        return {rootEntry(sh::root_entry::descriptor, 16, 2, kRootSrv),
                rootEntry(sh::root_entry::descriptor, 18, 2, kRootUav),
                rootEntry(sh::root_entry::constants, 20, 4, kRootConstants)};
    }

    std::vector<sh::UsedResourceEntry> usedResources()
    {
        std::vector<sh::UsedResourceEntry> used(2);
        used[0].root_type = static_cast<uint8_t>(sh::root_entry::descriptor);
        used[0].resource_type = 0; // SRV
        used[0].first_user_data_dword = 16;
        used[1].root_type = static_cast<uint8_t>(sh::root_entry::descriptor);
        used[1].resource_type = 3; // UAV
        used[1].first_user_data_dword = 18;
        return used;
    }

    uint32_t source(uint32_t lane) { return 0x10000000u + lane * 0x01010101u; }
    uint32_t constant(uint32_t run, uint32_t dispatch) { return (run + 1) * 0x100000u + dispatch * 7u + 1u; }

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

    using Hr = ame::xbox::Hresult;
    using Guid = ame::xbox::Guid;
    using FnCreateQueue = Hr(AME_WINABI*)(void*, const d3d::CommandQueueDesc*, const Guid*, void**);
    using FnCreateAlloc = Hr(AME_WINABI*)(void*, uint32_t, const Guid*, void**);
    using FnCreateList = Hr(AME_WINABI*)(void*, uint32_t, uint32_t, void*, void*, const Guid*, void**);
    using FnCreateCommitted = Hr(AME_WINABI*)(void*, const d3d::HeapProperties*, uint32_t, const d3d::ResourceDesc*,
                                              uint32_t, const void*, const Guid*, void**);
    using FnCreateComputePso = Hr(AME_WINABI*)(void*, const d3d::ComputePipelineStateDesc*, const Guid*, void**);
    using FnCreateFence = Hr(AME_WINABI*)(void*, uint64_t, uint32_t, const Guid*, void**);
    using FnMap = Hr(AME_WINABI*)(void*, uint32_t, const void*, void**);
    using FnGpuVa = uint64_t(AME_WINABI*)(void*);
    using FnClose = Hr(AME_WINABI*)(void*);
    using FnResetList = Hr(AME_WINABI*)(void*, void*, void*);
    using FnResetAlloc = Hr(AME_WINABI*)(void*);
    using FnSetPso = void(AME_WINABI*)(void*, void*);
    using FnSetRootVa = void(AME_WINABI*)(void*, uint32_t, uint64_t);
    using FnSetRootConsts = void(AME_WINABI*)(void*, uint32_t, uint32_t, const void*, uint32_t);
    using FnDispatch = void(AME_WINABI*)(void*, uint32_t, uint32_t, uint32_t);
    using FnExec = void(AME_WINABI*)(void*, uint32_t, void* const*);
    using FnSignal = Hr(AME_WINABI*)(void*, void*, uint64_t);
    using FnFenceCompleted = uint64_t(AME_WINABI*)(void*);
    using FnUnmap = void(AME_WINABI*)(void*, uint32_t, const void*);

    bool runOnDevice(d3d::Device* dev)
    {
        const auto iid_q = iidOf<slots::ID3D12CommandQueue>();
        const auto iid_a = iidOf<slots::ID3D12CommandAllocator>();
        const auto iid_l = iidOf<slots::ID3D12GraphicsCommandList>();
        const auto iid_f = iidOf<slots::ID3D12Fence>();
        const auto iid_r = iidOf<slots::ID3D12Resource>();
        const auto iid_p = iidOf<slots::ID3D12PipelineState>();
        void* queue = nullptr;
        void* alloc = nullptr;
        void* list = nullptr;
        void* fence = nullptr;
        void* buf = nullptr;
        void* pso = nullptr;
        const d3d::CommandQueueDesc qd{d3d::kCommandListTypeCompute, 0, 0, 0};
        REQUIRE(vtableFn<FnCreateQueue>(dev, slots::ID3D12Device::CreateCommandQueue)(dev, &qd, &iid_q, &queue) ==
                ame::xbox::kHrOk);
        REQUIRE(vtableFn<FnCreateAlloc>(dev, slots::ID3D12Device::CreateCommandAllocator)(
                    dev, d3d::kCommandListTypeCompute, &iid_a, &alloc) == ame::xbox::kHrOk);
        REQUIRE(vtableFn<FnCreateList>(dev, slots::ID3D12Device::CreateCommandList)(
                    dev, 0, d3d::kCommandListTypeCompute, alloc, nullptr, &iid_l, &list) == ame::xbox::kHrOk);
        REQUIRE(vtableFn<FnCreateFence>(dev, slots::ID3D12Device::CreateFence)(dev, 0, 0, &iid_f, &fence) ==
                ame::xbox::kHrOk);
        {
            d3d::HeapProperties hp{2u /* UPLOAD */, 0, 0, 1, 1};
            d3d::ResourceDesc rd{};
            rd.dimension = d3d::kResourceDimensionBuffer;
            rd.width = kBufferBytes;
            rd.height = 1;
            rd.depth_or_array_size = 1;
            rd.mip_levels = 1;
            rd.sample = {1, 0};
            rd.layout = 1;
            rd.flags = d3d::kResourceFlagAllowUnorderedAccess;
            REQUIRE(vtableFn<FnCreateCommitted>(dev, slots::ID3D12Device::CreateCommittedResource)(
                        dev, &hp, 0, &rd, 0, nullptr, &iid_r, &buf) == ame::xbox::kHrOk);
        }
        uint8_t* mapped = nullptr;
        REQUIRE(vtableFn<FnMap>(buf, slots::ID3D12Resource::Map)(buf, 0, nullptr,
                                                                 reinterpret_cast<void**>(&mapped)) ==
                ame::xbox::kHrOk);
        const uint64_t va = vtableFn<FnGpuVa>(buf, slots::ID3D12Resource::GetGPUVirtualAddress)(buf);
        const std::vector<uint8_t> dxbc =
            ame::test::buildComputeDxbc(program(), rootLayout(), 4u, kThreads, usedResources(), 0x80u);
        d3d::ComputePipelineStateDesc cd{};
        cd.cs.bytecode = reinterpret_cast<uint64_t>(dxbc.data());
        cd.cs.length = dxbc.size();
        REQUIRE(vtableFn<FnCreateComputePso>(dev, slots::ID3D12Device::CreateComputePipelineState)(dev, &cd, &iid_p,
                                                                                                   &pso) ==
                    ame::xbox::kHrOk &&
                pso != nullptr);

        for (uint32_t lane = 0; lane < kThreads; ++lane)
        {
            const uint32_t x = source(lane);
            std::memcpy(mapped + 4 * lane, &x, 4);
        }
        for (uint32_t run = 0; run < kRuns; ++run)
        {
            std::memset(mapped + kOut, 0, kBufferBytes - kOut);
            if (run != 0)
            {
                REQUIRE(vtableFn<FnResetAlloc>(alloc, slots::ID3D12CommandAllocator::Reset)(alloc) ==
                        ame::xbox::kHrOk);
                REQUIRE(vtableFn<FnResetList>(list, slots::ID3D12GraphicsCommandList::Reset)(list, alloc, nullptr) ==
                        ame::xbox::kHrOk);
            }
            vtableFn<FnSetPso>(list, slots::ID3D12GraphicsCommandList::SetPipelineState)(list, pso);
            vtableFn<FnSetRootVa>(list, slots::ID3D12GraphicsCommandList::SetComputeRootShaderResourceView)(
                list, kRootSrv, va);
            for (uint32_t i = 0; i < kDispatches; ++i)
            {
                vtableFn<FnSetRootVa>(list, slots::ID3D12GraphicsCommandList::SetComputeRootUnorderedAccessView)(
                    list, kRootUav, va + kOut + uint64_t{i} * kOutBytes);
                const uint32_t constants[4] = {constant(run, i), 0u, 0u, 0u};
                vtableFn<FnSetRootConsts>(list, slots::ID3D12GraphicsCommandList::SetComputeRoot32BitConstants)(
                    list, kRootConstants, 4, constants, 0);
                vtableFn<FnDispatch>(list, slots::ID3D12GraphicsCommandList::Dispatch)(list, 1, 1, 1);
            }
            REQUIRE(vtableFn<FnClose>(list, slots::ID3D12GraphicsCommandList::Close)(list) == ame::xbox::kHrOk);
            void* lists[1] = {list};
            vtableFn<FnExec>(queue, slots::ID3D12CommandQueue::ExecuteCommandLists)(queue, 1, lists);
            REQUIRE(vtableFn<FnSignal>(queue, slots::ID3D12CommandQueue::Signal)(queue, fence, run + 1) ==
                    ame::xbox::kHrOk);
            while (vtableFn<FnFenceCompleted>(fence, slots::ID3D12Fence::GetCompletedValue)(fence) < run + 1 &&
                   !dev->vk->deviceLost())
            {
            }
            REQUIRE(!dev->vk->deviceLost());
            uint32_t bad = 0;
            for (uint32_t i = 0; i < kDispatches; ++i)
            {
                for (uint32_t lane = 0; lane < kThreads; ++lane)
                {
                    uint32_t got = 0;
                    std::memcpy(&got, mapped + kOut + i * kOutBytes + 4 * lane, 4);
                    const uint32_t want = source(lane) + constant(run, i);
                    if (got != want && ++bad <= 8)
                    {
                        std::fprintf(stderr, "[FAIL] run %u dispatch %u lane %u: 0x%08X, want 0x%08X\n", run, i, lane,
                                     got, want);
                    }
                }
            }
            if (bad != 0)
            {
                std::fprintf(stderr, "[FAIL] run %u: %u words differ\n", run, bad);
                ++g_failures;
            }
            std::printf("  run %u: %u dispatches, %s\n", run, kDispatches, bad == 0 ? "outputs as expected" : "MISMATCH");
        }
        vtableFn<FnUnmap>(buf, slots::ID3D12Resource::Unmap)(buf, 0, nullptr);
        return true;
    }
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
    if (d3d::d3d12XboxCreateDevice(nullptr, &dev_params, &iid_dev, &raw_dev) != ame::xbox::kHrOk || !raw_dev ||
        !static_cast<d3d::Device*>(raw_dev)->vk)
    {
        std::printf("[SKIP] no usable Vulkan device\n");
        ame::xbox::hleShutdown();
        return kSkip;
    }
    std::printf("%s\n", static_cast<d3d::Device*>(raw_dev)->vk->deviceName().c_str());
    runOnDevice(static_cast<d3d::Device*>(raw_dev));

    ame::xbox::hleShutdown();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] test_d3d12_spill: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] d3d12_spill: %u back-to-back dispatches per list read their own spilled root SRV, UAV and "
                "constants, %u runs\n",
                kDispatches, kRuns);
    return 0;
}
