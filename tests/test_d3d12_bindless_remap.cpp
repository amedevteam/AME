// A bindless heap V# over physical pages the title maps and unmaps under it (the RAGE stream pool recycles memory
// that way), the descriptor written once and never again. A wave32 program reads the first dword per lane of both
// 64 KiB pages through the heap slot and stores them through a root UAV, dispatched after each mapping change:
// - page 0 mapped, page 1 not: the slot is bound up to the end of page 0, the reads in page 1 give 0;
// - page 1 mapped: the slot must be bound over both pages now (it stayed short until the title rewrote it);
// - both unmapped: the slot binds nothing, all reads give 0;
// - both mapped again to other pages: the slot must follow (it stayed null).
// Skips (77) without a usable Vulkan device.

#include "check.hpp"
#include "nt/memory_space.hpp"
#include "platform/native_exec.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox/hle_registry.hpp"
#include "xbox_dxbc.hpp"

#include <array>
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
    constexpr uint64_t kPage = 64 * 1024;
    constexpr uint32_t kHeapSlot = 300;
    constexpr uint32_t kHeapSlots = 512;
    constexpr uint32_t kOutBytes = 0x200;
    constexpr uint32_t kTailOut = 0x100; // where the page 1 reads go in the output

    // User data: s0 the resource heap, s[4:5] the root UAV, s8 the heap slot (root constant).
    constexpr uint32_t kUserSgprs = 9;
    constexpr uint32_t kRootConstants = 0, kRootUavParam = 1;

    // ---- GFX10.3 encodings (RDNA2 ISA 13.x), as in test_d3d12_ssbo_offsets.cpp. ----
    constexpr uint32_t kLit = 255, kNull = 125;
    constexpr uint32_t c(uint32_t k) { return 128u + k; }
    constexpr uint32_t sop2(uint32_t op, uint32_t sdst, uint32_t s0, uint32_t s1)
    {
        return 0x80000000u | (op << 23) | (sdst << 16) | (s1 << 8) | s0;
    }
    constexpr uint32_t vop1(uint32_t op, uint32_t vdst, uint32_t src0)
    {
        return 0x7E000000u | (vdst << 17) | (op << 9) | src0;
    }
    constexpr uint32_t vop2(uint32_t op, uint32_t vdst, uint32_t src0, uint32_t vsrc1)
    {
        return (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    }
    std::array<uint32_t, 2> smem(uint32_t op, uint32_t sdata, uint32_t sbase, uint32_t offset, uint32_t soffset = kNull)
    {
        return {0xF4000000u | (op << 18) | (sdata << 6) | (sbase >> 1), (soffset << 25) | offset};
    }
    std::array<uint32_t, 2> mubufOffen(uint32_t op, uint32_t vdata, uint32_t vaddr, uint32_t srsrc)
    {
        return {0xE0000000u | (op << 18) | (1u << 12), (c(0) << 24) | ((srsrc >> 2) << 16) | (vdata << 8) | vaddr};
    }
    std::array<uint32_t, 2> global(uint32_t op, uint32_t vaddr, uint32_t data, uint32_t saddr, uint32_t offset = 0)
    {
        return {0xDC000000u | (op << 18) | 0x8000u | offset, (saddr << 16) | (data << 8) | vaddr};
    }
    constexpr uint32_t kSLshl = 0x1E;
    constexpr uint32_t kVMov = 0x01, kVLshl = 0x1A, kVAdd = 0x25;
    constexpr uint32_t kSLoadX4 = 0x02;
    constexpr uint32_t kLoad = 0x0C, kStore = 0x1C;
    constexpr uint32_t kWaitLgkm = 0xBF8CC07Fu, kWaitVm = 0xBF8C3F70u, kEndpgm = 0xBF810000u;

    std::vector<uint32_t> program()
    {
        std::vector<uint32_t> p;
        auto put = [&](std::initializer_list<uint32_t> w) { p.insert(p.end(), w); };
        auto put2 = [&](const std::array<uint32_t, 2>& w) { p.insert(p.end(), w.begin(), w.end()); };
        put({sop2(kSLshl, 28, 8, c(5))});   // s28 = heap slot * 32
        put2(smem(kSLoadX4, 32, 0, 0, 28)); // s[32:35] = the heap V#
        put({kWaitLgkm});
        put({vop2(kVLshl, 1, c(2), 0)});                // v1 = 4 * lane
        put({vop2(kVAdd, 5, kLit, 1), uint32_t(kPage)}); // v5 = 64 KiB + 4 * lane
        put({vop1(kVMov, 12, c(0))});
        put2(mubufOffen(kLoad, 2, 1, 32)); // v2 = page 0 [4l]
        put2(mubufOffen(kLoad, 3, 5, 32)); // v3 = page 1 [4l]
        put({kWaitVm});
        put2(global(kStore, 1, 2, 4));           // out [4l] = v2
        put2(global(kStore, 1, 3, 4, kTailOut)); // out [0x100 + 4l] = v3
        put({kEndpgm});
        return p;
    }

    std::vector<sh::RootLayoutEntry> rootLayout()
    {
        auto entry = [](uint32_t type, uint8_t dword, uint32_t sgprs, uint8_t slot) {
            sh::RootLayoutEntry e{};
            e.root_type = type;
            e.first_user_data_dword = dword;
            e.user_sgprs = sgprs;
            e.root_slot = slot;
            return e;
        };
        return {entry(sh::root_entry::resource_heap, 0, 1, 0), entry(sh::root_entry::descriptor, 4, 2, kRootUavParam),
                entry(sh::root_entry::constants, 8, 1, kRootConstants)};
    }

    std::vector<sh::UsedResourceEntry> usedResources()
    {
        sh::UsedResourceEntry e{};
        e.resource_type = 3; // UAV
        e.root_type = static_cast<uint8_t>(sh::root_entry::descriptor);
        e.first_user_data_dword = 4;
        return {e};
    }

    template <class Ret, class... Args>
    Ret callWin64(uint64_t fn_va, Args... args) noexcept
    {
        using FnT = Ret(AME_WINABI*)(Args...);
        ame::platform::GuestExecScope scope{};
        return reinterpret_cast<FnT>(fn_va)(args...);
    }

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
    using FnCreateHeap = Hr(AME_WINABI*)(void*, const d3d::DescriptorHeapDesc*, const Guid*, void**);
    using FnIncrement = uint32_t(AME_WINABI*)(void*, uint32_t);
    using FnCreateCommitted = Hr(AME_WINABI*)(void*, const d3d::HeapProperties*, uint32_t, const d3d::ResourceDesc*,
                                              uint32_t, const void*, const Guid*, void**);
    using FnCopySimple =
        void(AME_WINABI*)(void*, uint32_t, d3d::CpuDescriptorHandle, d3d::CpuDescriptorHandle, uint32_t);
    using FnCreateComputePso = Hr(AME_WINABI*)(void*, const d3d::ComputePipelineStateDesc*, const Guid*, void**);
    using FnCreateFence = Hr(AME_WINABI*)(void*, uint64_t, uint32_t, const Guid*, void**);
    using FnHeapCpu = d3d::CpuDescriptorHandle(AME_WINABI*)(void*);
    using FnMap = Hr(AME_WINABI*)(void*, uint32_t, const void*, void**);
    using FnGpuVa = uint64_t(AME_WINABI*)(void*);
    using FnClose = Hr(AME_WINABI*)(void*);
    using FnResetList = Hr(AME_WINABI*)(void*, void*, void*);
    using FnResetAlloc = Hr(AME_WINABI*)(void*);
    using FnSetPso = void(AME_WINABI*)(void*, void*);
    using FnSetHeaps = void(AME_WINABI*)(void*, uint32_t, void* const*);
    using FnSetRootVa = void(AME_WINABI*)(void*, uint32_t, uint64_t);
    using FnSetRootConsts = void(AME_WINABI*)(void*, uint32_t, uint32_t, const void*, uint32_t);
    using FnDispatch = void(AME_WINABI*)(void*, uint32_t, uint32_t, uint32_t);
    using FnExec = void(AME_WINABI*)(void*, uint32_t, void* const*);
    using FnSignal = Hr(AME_WINABI*)(void*, void*, uint64_t);
    using FnFenceCompleted = uint64_t(AME_WINABI*)(void*);

    uint32_t patternWord(uint32_t page, uint32_t i) { return (i * 0x9E3779B1u) ^ (0x5A5A0F0Fu + page * 0x01010101u); }

    bool run(d3d::Device* dev, const ame::xbox::HleRegistry& reg)
    {
        const uint64_t alloc_pages =
            reg.resolve("xmem.dll", ame::pe::ImportSymbol{.name = "XMemAllocatePhysicalPages"});
        const uint64_t free_pages = reg.resolve("xmem.dll", ame::pe::ImportSymbol{.name = "XMemFreePhysicalPages"});
        const uint64_t map_pages = reg.resolve("xmem.dll", ame::pe::ImportSymbol{.name = "XMemMapPhysicalPages"});
        const uint64_t valloc = reg.resolve("xmem.dll", ame::pe::ImportSymbol{.name = "XMemVirtualAlloc"});
        REQUIRE(alloc_pages && free_pages && map_pages && valloc);
        constexpr uint32_t kMemReserve = 0x2000;
        constexpr uint32_t kMem64KPages = 0x20400000;
        constexpr uint32_t kPageReadWrite = 0x04;
        std::array<uint64_t, 4> frames{};
        uint64_t count = frames.size();
        REQUIRE(callWin64<int32_t>(alloc_pages, uint64_t{0}, &count, frames.data()) && count == frames.size());
        const uint64_t va = callWin64<uint64_t>(valloc, uint64_t{0}, 2 * kPage, kMemReserve | kMem64KPages,
                                                uint64_t{0}, kPageReadWrite);
        REQUIRE(va != 0);
        // Maps `pages` (0: unmap) at the two pages and fills each mapped one with its pattern.
        auto map = [&](std::array<uint64_t, 2> pages, std::array<uint32_t, 2> patterns) {
            const bool any = pages[0] != 0 || pages[1] != 0;
            if (!any)
            {
                return callWin64<uint64_t>(map_pages, va, uint64_t{2}, static_cast<const uint64_t*>(nullptr)) == va;
            }
            for (uint32_t i = 0; i < 2; ++i)
            {
                if (pages[i] != 0 && callWin64<uint64_t>(map_pages, va + i * kPage, uint64_t{1},
                                                         static_cast<const uint64_t*>(&pages[i])) != va + i * kPage)
                {
                    return false;
                }
                if (pages[i] != 0)
                {
                    auto* words = reinterpret_cast<uint32_t*>(va + i * kPage);
                    for (uint32_t k = 0; k < kPage / 4; ++k)
                    {
                        words[k] = patternWord(patterns[i], k);
                    }
                }
            }
            return true;
        };

        const auto iid_q = iidOf<slots::ID3D12CommandQueue>();
        const auto iid_a = iidOf<slots::ID3D12CommandAllocator>();
        const auto iid_l = iidOf<slots::ID3D12GraphicsCommandList>();
        const auto iid_f = iidOf<slots::ID3D12Fence>();
        const auto iid_h = iidOf<slots::ID3D12DescriptorHeap>();
        const auto iid_r = iidOf<slots::ID3D12Resource>();
        const auto iid_p = iidOf<slots::ID3D12PipelineState>();
        void* queue = nullptr;
        void* alloc = nullptr;
        void* list = nullptr;
        void* fence = nullptr;
        void* heap = nullptr;
        void* out = nullptr;
        const d3d::CommandQueueDesc qd{d3d::kCommandListTypeDirect, 0, 0, 0};
        REQUIRE(vtableFn<FnCreateQueue>(dev, slots::ID3D12Device::CreateCommandQueue)(dev, &qd, &iid_q, &queue) ==
                ame::xbox::kHrOk);
        REQUIRE(vtableFn<FnCreateAlloc>(dev, slots::ID3D12Device::CreateCommandAllocator)(
                    dev, d3d::kCommandListTypeDirect, &iid_a, &alloc) == ame::xbox::kHrOk);
        REQUIRE(vtableFn<FnCreateList>(dev, slots::ID3D12Device::CreateCommandList)(
                    dev, 0, d3d::kCommandListTypeDirect, alloc, nullptr, &iid_l, &list) == ame::xbox::kHrOk);
        REQUIRE(vtableFn<FnClose>(list, slots::ID3D12GraphicsCommandList::Close)(list) == ame::xbox::kHrOk);
        REQUIRE(vtableFn<FnCreateFence>(dev, slots::ID3D12Device::CreateFence)(dev, 0, 0, &iid_f, &fence) ==
                ame::xbox::kHrOk);
        const d3d::DescriptorHeapDesc hd{0u /* CBV_SRV_UAV */, kHeapSlots, 1u /* SHADER_VISIBLE */, 0u};
        REQUIRE(vtableFn<FnCreateHeap>(dev, slots::ID3D12Device::CreateDescriptorHeap)(dev, &hd, &iid_h, &heap) ==
                ame::xbox::kHrOk);
        {
            d3d::HeapProperties hp{2u /* UPLOAD */, 0, 0, 1, 1};
            d3d::ResourceDesc rd{};
            rd.dimension = d3d::kResourceDimensionBuffer;
            rd.width = kOutBytes;
            rd.height = 1;
            rd.depth_or_array_size = 1;
            rd.mip_levels = 1;
            rd.sample = {1, 0};
            rd.layout = 1;
            rd.flags = d3d::kResourceFlagAllowUnorderedAccess;
            REQUIRE(vtableFn<FnCreateCommitted>(dev, slots::ID3D12Device::CreateCommittedResource)(
                        dev, &hp, 0, &rd, 0, nullptr, &iid_r, &out) == ame::xbox::kHrOk);
        }
        uint32_t* results = nullptr;
        REQUIRE(vtableFn<FnMap>(out, slots::ID3D12Resource::Map)(out, 0, nullptr,
                                                                 reinterpret_cast<void**>(&results)) ==
                ame::xbox::kHrOk);
        const uint64_t out_va = vtableFn<FnGpuVa>(out, slots::ID3D12Resource::GetGPUVirtualAddress)(out);

        // The V# goes in once: a raw view of both pages, which no D3D12 resource covers (the slot is bound to what
        // is mapped).
        {
            const uint32_t inc =
                vtableFn<FnIncrement>(dev, slots::ID3D12Device::GetDescriptorHandleIncrementSize)(dev, 0);
            const d3d::CpuDescriptorHandle cpu =
                vtableFn<FnHeapCpu>(heap, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(heap);
            std::vector<uint32_t> staged(inc / 4u, 0u);
            d3d::encodeBufferDescriptor(staged.data(), va, static_cast<uint32_t>(2 * kPage), 0u, 0u, true);
            vtableFn<FnCopySimple>(dev, slots::ID3D12Device::CopyDescriptorsSimple)(
                dev, 1, d3d::CpuDescriptorHandle{cpu.ptr + uint64_t{kHeapSlot} * inc},
                d3d::CpuDescriptorHandle{reinterpret_cast<uint64_t>(staged.data())}, 0u);
        }

        const std::vector<uint8_t> dxbc =
            ame::test::buildComputeDxbc(program(), rootLayout(), kUserSgprs, kThreads, usedResources());
        void* pso = nullptr;
        d3d::ComputePipelineStateDesc cd{};
        cd.cs.bytecode = reinterpret_cast<uint64_t>(dxbc.data());
        cd.cs.length = dxbc.size();
        REQUIRE(vtableFn<FnCreateComputePso>(dev, slots::ID3D12Device::CreateComputePipelineState)(dev, &cd, &iid_p,
                                                                                                   &pso) ==
                    ame::xbox::kHrOk &&
                pso != nullptr);

        uint64_t fence_value = 0;
        // One dispatch; `want` holds the pattern each page's reads must give (-1: 0).
        auto dispatch = [&](const char* what, std::array<int, 2> want) {
            std::memset(results, 0xCD, kOutBytes);
            REQUIRE(vtableFn<FnResetAlloc>(alloc, slots::ID3D12CommandAllocator::Reset)(alloc) == ame::xbox::kHrOk);
            REQUIRE(vtableFn<FnResetList>(list, slots::ID3D12GraphicsCommandList::Reset)(list, alloc, nullptr) ==
                    ame::xbox::kHrOk);
            void* heaps[1] = {heap};
            vtableFn<FnSetHeaps>(list, slots::ID3D12GraphicsCommandList::SetDescriptorHeaps)(list, 1, heaps);
            vtableFn<FnSetPso>(list, slots::ID3D12GraphicsCommandList::SetPipelineState)(list, pso);
            const uint32_t heap_slot = kHeapSlot;
            vtableFn<FnSetRootConsts>(list, slots::ID3D12GraphicsCommandList::SetComputeRoot32BitConstants)(
                list, kRootConstants, 1, &heap_slot, 0);
            vtableFn<FnSetRootVa>(list, slots::ID3D12GraphicsCommandList::SetComputeRootUnorderedAccessView)(
                list, kRootUavParam, out_va);
            vtableFn<FnDispatch>(list, slots::ID3D12GraphicsCommandList::Dispatch)(list, 1, 1, 1);
            REQUIRE(vtableFn<FnClose>(list, slots::ID3D12GraphicsCommandList::Close)(list) == ame::xbox::kHrOk);
            void* lists[1] = {list};
            vtableFn<FnExec>(queue, slots::ID3D12CommandQueue::ExecuteCommandLists)(queue, 1, lists);
            ++fence_value;
            REQUIRE(vtableFn<FnSignal>(queue, slots::ID3D12CommandQueue::Signal)(queue, fence, fence_value) ==
                    ame::xbox::kHrOk);
            while (vtableFn<FnFenceCompleted>(fence, slots::ID3D12Fence::GetCompletedValue)(fence) < fence_value &&
                   !dev->vk->deviceLost())
            {
            }
            REQUIRE(!dev->vk->deviceLost());
            uint32_t bad = 0;
            for (uint32_t page = 0; page < 2; ++page)
            {
                for (uint32_t l = 0; l < kThreads; ++l)
                {
                    const uint32_t got = results[page * kTailOut / 4 + l];
                    const uint32_t expected = want[page] < 0 ? 0u : patternWord(static_cast<uint32_t>(want[page]), l);
                    if (got != expected && ++bad <= 4)
                    {
                        std::fprintf(stderr, "[FAIL] %s: page %u lane %u read 0x%08X, want 0x%08X\n", what, page, l,
                                     got, expected);
                    }
                }
            }
            if (bad != 0)
            {
                ++g_failures;
            }
            std::printf("  %s: %s\n", what, bad == 0 ? "as expected" : "MISMATCH");
            return true;
        };

        REQUIRE(map({frames[0], 0}, {0, 0}));
        REQUIRE(dispatch("page 0 mapped, page 1 not", {0, -1}));
        REQUIRE(map({0, frames[1]}, {0, 1}));
        REQUIRE(dispatch("page 1 mapped after the slot was bound short", {0, 1}));
        REQUIRE(map({0, 0}, {0, 0}));
        REQUIRE(dispatch("both pages unmapped", {-1, -1}));
        REQUIRE(map({frames[2], frames[3]}, {2, 3}));
        REQUIRE(dispatch("both pages mapped again to other pages", {2, 3}));

        REQUIRE(map({0, 0}, {0, 0}));
        callWin64<int32_t>(free_pages, uint64_t{frames.size()}, static_cast<const uint64_t*>(frames.data()));
        return true;
    }
} // namespace

int main()
{
    ame::nt::MemorySpace mem;
    ame::xbox::HleEnvironment env{};
    env.memory = &mem;
    ame::xbox::hleConfigure(std::move(env));
    ame::xbox::HleRegistry reg;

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
    run(static_cast<d3d::Device*>(raw_dev), reg);

    ame::xbox::hleShutdown();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] test_d3d12_bindless_remap: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] d3d12_bindless_remap: a heap V# followed the pages mapped and unmapped under it\n");
    return 0;
}
