// SRVs of a depth resource that allows unordered access read its R32_SFLOAT depth plane (VkImageCache::planeFor),
// a copy of the depth aspect the runtime fills before a read. The fill must hold the depth the reading queue sees at
// that point of the GPU timeline, wherever the plane was filled before. A DIRECT queue clears the depth; a COMPUTE
// queue reads it after a fence wait (through a descriptor table and through the bindless heap); the DIRECT queue
// clears it again and signals, then reads it in a submission held on the GPU (a host semaphore) until the COMPUTE
// queue's second read after the fence wait has finished. That read must see the second clear, although the plane
// fill the DIRECT queue recorded first has not run yet. Then the held DIRECT read sees the second clear as well.
// Last, the DIRECT queue clears the depth a third time in a held submission, and meanwhile a bindless dispatch on the
// COMPUTE queue that reads another texture has the plane filled there (a bindless heap sync fills every plane its
// slots view) from the depth before that clear; after the release, a read on the COMPUTE queue after a fence wait
// for the third clear must see it. Skips (77) without a usable Vulkan device, and the held parts when both queues
// share one VkQueue.

#include "check.hpp"
#include "nt/memory_space.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox_dxbc.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace
{
    namespace d3d = ame::xbox::d3d12;
    namespace sh = ame::shader;
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;
    constexpr uint32_t kSize = 8;   // the depth resource is kSize x kSize
    constexpr uint32_t kTexels = 4; // texels 0..3 of row 0 are read
    constexpr uint32_t kR32Typeless = 39, kD32Float = 40, kR32Float = 41;

    // Read points: the COMPUTE queue after the first clear, after the second clear, the held DIRECT read, the
    // COMPUTE dispatch of another texture (output not checked), and the COMPUTE queue after the third clear.
    constexpr uint32_t kPoints = 5;
    constexpr uint32_t kOtherPoint = 3;
    // Heap slots: the table of point i at 2i (SRV, raw buffer UAV); the bindless depth SRV, point i's bindless
    // output, and the other texture's SRV.
    constexpr uint32_t kBindlessSrv = 16, kBindlessOut = 17, kOtherSrv = 24;

    // ---- GFX10.3 encodings (RDNA2 ISA 13.x); SGPR n is n, inline integer k is 128 + k. ----
    constexpr uint32_t kNull = 125;
    constexpr uint32_t c(uint32_t k) { return 128u + k; }
    constexpr uint32_t vop1(uint32_t op, uint32_t vdst, uint32_t src0)
    {
        return 0x7E000000u | (vdst << 17) | (op << 9) | src0;
    }
    constexpr uint32_t vop2(uint32_t op, uint32_t vdst, uint32_t src0, uint32_t vsrc1)
    {
        return (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    }
    std::array<uint32_t, 2> smem(uint32_t op, uint32_t sdata, uint32_t sbase, uint32_t offset)
    {
        return {0xF4000000u | (op << 18) | (sdata << 6) | (sbase >> 1), (kNull << 25) | offset};
    }
    std::array<uint32_t, 2> mubufStore(uint32_t vdata, uint32_t vaddr, uint32_t srsrc)
    {
        return {0xE0000000u | (0x1Cu << 18) | (1u << 12), (c(0) << 24) | ((srsrc >> 2) << 16) | (vdata << 8) | vaddr};
    }
    // image_load vdata, v[vaddr:vaddr+1], s[srsrc:srsrc+7] dmask:0x1 dim:2D.
    std::array<uint32_t, 2> imageLoad(uint32_t vdata, uint32_t vaddr, uint32_t srsrc)
    {
        return {0xF0000000u | (1u << 12) | (1u << 8) | (1u << 3), ((srsrc >> 2) << 16) | (vdata << 8) | vaddr};
    }
    constexpr uint32_t kVMov = 0x01, kVLshl = 0x1A;
    constexpr uint32_t kSLoadX4 = 0x02, kSLoadX8 = 0x03;
    constexpr uint32_t kWaitLgkm = 0xBF8CC07Fu, kWaitVm = 0xBF8C3F70u, kEndpgm = 0xBF810000u;

    struct Code
    {
        std::vector<uint32_t> w;
        Code& operator<<(uint32_t x)
        {
            w.push_back(x);
            return *this;
        }
        Code& operator<<(const std::array<uint32_t, 2>& x)
        {
            w.insert(w.end(), x.begin(), x.end());
            return *this;
        }
    };

    // One wave32 lane per texel x: texel (x, 0) of the SRV in s[16:23] goes to dword x of the buffer in s[24:27].
    void copyTexels(Code& p)
    {
        p << vop1(kVMov, 1, c(0)) << imageLoad(8, 0, 16) << kWaitVm << vop2(kVLshl, 9, c(2), 0) // v9 = 4x
          << mubufStore(8, 9, 24) << kEndpgm;
    }

    // The table at user data 0: slot 0 the depth SRV, slot 1 the raw buffer UAV.
    std::vector<uint32_t> tableProgram()
    {
        Code p;
        p << smem(kSLoadX8, 16, 0, 0x00) << smem(kSLoadX4, 24, 0, 0x20) << kWaitLgkm;
        copyTexels(p);
        return p.w;
    }

    // s0 the resource heap, s4 the SRV's heap index, s5 the buffer UAV's (root constants).
    std::vector<uint32_t> bindlessProgram()
    {
        Code p;
        p << 0x8F088504u                 // s_lshl_b32 s8, s4, 5
          << 0x8F098505u                 // s_lshl_b32 s9, s5, 5
          << 0xF40C0400u << 0x10000000u  // s_load_dwordx8 s[16:23], s[0:1], s8
          << 0xF4080600u << 0x12000000u  // s_load_dwordx4 s[24:27], s[0:1], s9
          << kWaitLgkm;
        copyTexels(p);
        return p.w;
    }

    std::vector<sh::RootLayoutEntry> tableLayout()
    {
        sh::RootLayoutEntry e{};
        e.root_type = sh::root_entry::table;
        e.first_user_data_dword = 0;
        e.user_sgprs = 1;
        e.root_slot = 0;
        return {e};
    }

    std::vector<sh::UsedResourceEntry> tableUsed()
    {
        auto used = [](uint8_t type, uint32_t slot, uint8_t dwords) {
            sh::UsedResourceEntry e{};
            e.resource_type = type; // 0 SRV, 3 UAV
            e.root_type = static_cast<uint8_t>(sh::root_entry::table);
            e.table_offset_dwords = slot * 8u;
            e.descriptor_dwords = dwords;
            return e;
        };
        return {used(0, 0, 8), used(3, 1, 4)};
    }

    std::vector<sh::RootLayoutEntry> bindlessLayout()
    {
        std::vector<sh::RootLayoutEntry> l(2);
        l[0].root_type = sh::root_entry::resource_heap;
        l[0].first_user_data_dword = 0;
        l[0].user_sgprs = 1;
        l[1].root_type = sh::root_entry::constants;
        l[1].first_user_data_dword = 4;
        l[1].user_sgprs = 4;
        l[1].root_slot = 0;
        return l;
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
    using FnCreateSrv = void(AME_WINABI*)(void*, void*, const d3d::ShaderResourceViewDesc*, d3d::CpuDescriptorHandle);
    using FnCreateUav =
        void(AME_WINABI*)(void*, void*, void*, const d3d::UnorderedAccessViewDesc*, d3d::CpuDescriptorHandle);
    using FnCreateDsv = void(AME_WINABI*)(void*, void*, const d3d::DepthStencilViewDesc*, d3d::CpuDescriptorHandle);
    using FnCreateComputePso = Hr(AME_WINABI*)(void*, const d3d::ComputePipelineStateDesc*, const Guid*, void**);
    using FnCreateFence = Hr(AME_WINABI*)(void*, uint64_t, uint32_t, const Guid*, void**);
    using FnHeapCpu = d3d::CpuDescriptorHandle(AME_WINABI*)(void*);
    using FnHeapGpu = d3d::GpuDescriptorHandle(AME_WINABI*)(void*);
    using FnMap = Hr(AME_WINABI*)(void*, uint32_t, const void*, void**);
    using FnUnmap = void(AME_WINABI*)(void*, uint32_t, const void*);
    using FnClose = Hr(AME_WINABI*)(void*);
    using FnSetPso = void(AME_WINABI*)(void*, void*);
    using FnSetHeaps = void(AME_WINABI*)(void*, uint32_t, void* const*);
    using FnSetRootTable = void(AME_WINABI*)(void*, uint32_t, d3d::GpuDescriptorHandle);
    using FnSetRootConsts = void(AME_WINABI*)(void*, uint32_t, uint32_t, const void*, uint32_t);
    using FnDispatch = void(AME_WINABI*)(void*, uint32_t, uint32_t, uint32_t);
    using FnClearDsv = void(AME_WINABI*)(void*, d3d::CpuDescriptorHandle, uint32_t, float, uint8_t, uint32_t,
                                         const d3d::Rect*);
    using FnExec = void(AME_WINABI*)(void*, uint32_t, void* const*);
    using FnSignal = Hr(AME_WINABI*)(void*, void*, uint64_t);
    using FnWait = Hr(AME_WINABI*)(void*, void*, uint64_t);
    using FnFenceCompleted = uint64_t(AME_WINABI*)(void*);

    class Runner
    {
      public:
        explicit Runner(d3d::Device* dev) : dev_(dev) {}

        ~Runner()
        {
            for (uint32_t i = 0; i < gates_.size(); ++i)
            {
                release(i);
            }
            if (!gates_.empty())
            {
                dev_->vk->waitIdle();
            }
            for (const Gate& g : gates_)
            {
                vkDestroySemaphore(dev_->vk->device(), g.semaphore, nullptr);
            }
        }

        bool run()
        {
            REQUIRE(setUp());
            const auto* direct = static_cast<d3d::CommandQueueObj*>(direct_);
            const auto* compute = static_cast<d3d::CommandQueueObj*>(compute_);
            const bool shared = direct->queue == compute->queue;
            std::printf("  DIRECT on VkQueue %u, COMPUTE on VkQueue %u\n", direct->queue->index,
                        compute->queue->index);

            // The DIRECT queue clears the depth, the COMPUTE queue reads it after a fence wait.
            void* list = newList(d3d::kCommandListTypeDirect);
            clearDepth(list, 0.25f);
            REQUIRE(execute(direct_, list));
            REQUIRE(signal(direct_, f_direct_, 1));
            list = newList(d3d::kCommandListTypeCompute);
            read(list, 0);
            REQUIRE(wait(compute_, f_direct_, 1));
            REQUIRE(execute(compute_, list));
            REQUIRE(signal(compute_, f_compute_, 1));
            REQUIRE(cpuWait(f_compute_, 1, 5000));

            // The DIRECT queue clears it again and signals, then reads it in a submission held on the GPU.
            list = newList(d3d::kCommandListTypeDirect);
            clearDepth(list, 0.75f);
            REQUIRE(execute(direct_, list));
            REQUIRE(signal(direct_, f_direct_, 2));
            if (!shared)
            {
                REQUIRE(holdNextSubmission(direct_));
            }
            list = newList(d3d::kCommandListTypeDirect);
            read(list, 2);
            REQUIRE(execute(direct_, list));
            REQUIRE(signal(direct_, f_direct_, 3));
            REQUIRE(idle(direct_));

            // The COMPUTE queue reads it after waiting for the second clear, while that read is still held.
            list = newList(d3d::kCommandListTypeCompute);
            read(list, 1);
            REQUIRE(wait(compute_, f_direct_, 2));
            REQUIRE(execute(compute_, list));
            REQUIRE(signal(compute_, f_compute_, 2));
            const bool compute_done = cpuWait(f_compute_, 2, 5000);
            if (!shared)
            {
                release(0);
            }
            REQUIRE(compute_done);
            REQUIRE(cpuWait(f_direct_, 3, 5000));

            // The DIRECT queue clears it a third time in a held submission; meanwhile the COMPUTE queue dispatches a
            // program that reads another texture through the bindless heap.
            if (!shared)
            {
                REQUIRE(holdNextSubmission(direct_));
            }
            list = newList(d3d::kCommandListTypeDirect);
            clearDepth(list, 0.5f);
            REQUIRE(execute(direct_, list));
            REQUIRE(signal(direct_, f_direct_, 4));
            REQUIRE(idle(direct_));
            list = newList(d3d::kCommandListTypeCompute);
            readBindless(list, kOtherSrv, kOtherPoint);
            REQUIRE(execute(compute_, list));
            REQUIRE(signal(compute_, f_compute_, 3));
            const bool other_done = cpuWait(f_compute_, 3, 5000);
            if (!shared)
            {
                release(1);
            }
            REQUIRE(other_done);
            // A read after waiting for the third clear.
            list = newList(d3d::kCommandListTypeCompute);
            read(list, 4);
            REQUIRE(wait(compute_, f_direct_, 4));
            REQUIRE(execute(compute_, list));
            REQUIRE(signal(compute_, f_compute_, 4));
            REQUIRE(cpuWait(f_compute_, 4, 5000));

            expect("COMPUTE after the first clear", 0, 0.25f);
            expect("COMPUTE after the second clear", 1, 0.75f);
            expect("DIRECT after the second clear", 2, 0.75f);
            expect("COMPUTE after the third clear", 4, 0.5f);
            if (shared)
            {
                std::printf("  one VkQueue: the DIRECT read was not held\n");
            }
            return true;
        }

      private:
        d3d::Device* dev_;
        void* direct_{nullptr};
        void* compute_{nullptr};
        void* f_direct_{nullptr};
        void* f_compute_{nullptr};
        void* heap_{nullptr};
        void* dsv_heap_{nullptr};
        void* depth_{nullptr};
        void* table_pso_{nullptr};
        void* bindless_pso_{nullptr};
        std::array<std::array<void*, 2>, kPoints> outs_{}; // per point: table, bindless
        std::vector<std::vector<uint8_t>> dxbc_{};
        uint32_t inc_{0};
        d3d::CpuDescriptorHandle cpu_{};
        d3d::GpuDescriptorHandle gpu_{};
        d3d::CpuDescriptorHandle dsv_{};
        void* other_{nullptr};
        struct Gate
        {
            VkSemaphore semaphore{VK_NULL_HANDLE};
            bool released{false};
        };
        std::vector<Gate> gates_{};

        d3d::CpuDescriptorHandle slot(uint32_t i) const { return {cpu_.ptr + uint64_t{i} * inc_}; }

        void* createResource(const d3d::ResourceDesc& rd, uint32_t heap_type)
        {
            d3d::HeapProperties hp{heap_type, 0, 0, 1, 1};
            void* res = nullptr;
            const auto iid = iidOf<slots::ID3D12Resource>();
            CHECK(vtableFn<FnCreateCommitted>(dev_, slots::ID3D12Device::CreateCommittedResource)(
                      dev_, &hp, 0, &rd, 0, nullptr, &iid, &res) == ame::xbox::kHrOk &&
                  res != nullptr);
            return res;
        }

        void* outputBuffer(uint32_t at)
        {
            d3d::ResourceDesc rd{};
            rd.dimension = d3d::kResourceDimensionBuffer;
            rd.width = 256;
            rd.height = 1;
            rd.depth_or_array_size = 1;
            rd.mip_levels = 1;
            rd.sample = {1, 0};
            rd.layout = 1;
            rd.flags = d3d::kResourceFlagAllowUnorderedAccess;
            void* buf = createResource(rd, 2u /* UPLOAD */);
            if (!buf)
            {
                return nullptr;
            }
            uint8_t* p = nullptr;
            if (vtableFn<FnMap>(buf, slots::ID3D12Resource::Map)(buf, 0, nullptr, reinterpret_cast<void**>(&p)) ==
                ame::xbox::kHrOk)
            {
                std::memset(p, 0xCD, 256);
                vtableFn<FnUnmap>(buf, slots::ID3D12Resource::Unmap)(buf, 0, nullptr);
            }
            d3d::UnorderedAccessViewDesc ud{};
            ud.format = kR32Typeless;
            ud.view_dimension = 1u; // BUFFER
            ud.buffer.num_elements = 64u;
            ud.buffer.flags = d3d::kBufferViewFlagRaw;
            vtableFn<FnCreateUav>(dev_, slots::ID3D12Device::CreateUnorderedAccessView)(dev_, buf, nullptr, &ud,
                                                                                       slot(at));
            return buf;
        }

        void depthSrv(uint32_t at) { srv(depth_, at); }

        void srv(void* resource, uint32_t at)
        {
            d3d::ShaderResourceViewDesc sd{};
            sd.format = kR32Float;
            sd.view_dimension = 4u; // TEXTURE2D
            sd.shader_4_component_mapping = 0x1688u;
            sd.raw[1] = 1u; // MipLevels
            vtableFn<FnCreateSrv>(dev_, slots::ID3D12Device::CreateShaderResourceView)(dev_, resource, &sd, slot(at));
        }

        void* createPso(std::vector<uint8_t> dxbc)
        {
            dxbc_.push_back(std::move(dxbc));
            d3d::ComputePipelineStateDesc cd{};
            cd.cs.bytecode = reinterpret_cast<uint64_t>(dxbc_.back().data());
            cd.cs.length = dxbc_.back().size();
            void* pso = nullptr;
            const auto iid = iidOf<slots::ID3D12PipelineState>();
            CHECK(vtableFn<FnCreateComputePso>(dev_, slots::ID3D12Device::CreateComputePipelineState)(
                      dev_, &cd, &iid, &pso) == ame::xbox::kHrOk &&
                  pso != nullptr);
            return pso;
        }

        bool setUp()
        {
            const auto iid_q = iidOf<slots::ID3D12CommandQueue>();
            const auto iid_f = iidOf<slots::ID3D12Fence>();
            const auto iid_h = iidOf<slots::ID3D12DescriptorHeap>();
            const d3d::CommandQueueDesc dq{d3d::kCommandListTypeDirect, 0, 0, 0};
            const d3d::CommandQueueDesc cq{d3d::kCommandListTypeCompute, 0, 0, 0};
            auto create_queue = vtableFn<FnCreateQueue>(dev_, slots::ID3D12Device::CreateCommandQueue);
            REQUIRE(create_queue(dev_, &dq, &iid_q, &direct_) == ame::xbox::kHrOk);
            REQUIRE(create_queue(dev_, &cq, &iid_q, &compute_) == ame::xbox::kHrOk);
            auto create_fence = vtableFn<FnCreateFence>(dev_, slots::ID3D12Device::CreateFence);
            REQUIRE(create_fence(dev_, 0, 0, &iid_f, &f_direct_) == ame::xbox::kHrOk);
            REQUIRE(create_fence(dev_, 0, 0, &iid_f, &f_compute_) == ame::xbox::kHrOk);
            auto create_heap = vtableFn<FnCreateHeap>(dev_, slots::ID3D12Device::CreateDescriptorHeap);
            const d3d::DescriptorHeapDesc hd{d3d::kDescriptorHeapTypeCbvSrvUav, 64u, 1u /* SHADER_VISIBLE */, 0u};
            REQUIRE(create_heap(dev_, &hd, &iid_h, &heap_) == ame::xbox::kHrOk);
            const d3d::DescriptorHeapDesc dd{d3d::kDescriptorHeapTypeDsv, 1u, 0u, 0u};
            REQUIRE(create_heap(dev_, &dd, &iid_h, &dsv_heap_) == ame::xbox::kHrOk);
            inc_ = vtableFn<FnIncrement>(dev_, slots::ID3D12Device::GetDescriptorHandleIncrementSize)(
                dev_, d3d::kDescriptorHeapTypeCbvSrvUav);
            cpu_ = vtableFn<FnHeapCpu>(heap_, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(heap_);
            gpu_ = vtableFn<FnHeapGpu>(heap_, slots::ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart)(heap_);
            dsv_ = vtableFn<FnHeapCpu>(dsv_heap_,
                                       slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(dsv_heap_);

            // A depth target the title also stores to (the console's HiZ and depth pyramid inputs are such).
            d3d::ResourceDesc rd{};
            rd.dimension = d3d::kResourceDimensionTexture2D;
            rd.width = kSize;
            rd.height = kSize;
            rd.depth_or_array_size = 1;
            rd.mip_levels = 1;
            rd.format = kR32Typeless;
            rd.sample = {1, 0};
            rd.flags = d3d::kResourceFlagAllowDepthStencil | d3d::kResourceFlagAllowUnorderedAccess;
            depth_ = createResource(rd, 1u /* DEFAULT */);
            REQUIRE(depth_);
            d3d::DepthStencilViewDesc dsv{};
            dsv.format = kD32Float;
            dsv.view_dimension = 3u; // TEXTURE2D
            vtableFn<FnCreateDsv>(dev_, slots::ID3D12Device::CreateDepthStencilView)(dev_, depth_, &dsv, dsv_);

            for (uint32_t i = 0; i < kPoints; ++i)
            {
                depthSrv(2 * i);
                outs_[i][0] = outputBuffer(2 * i + 1);
                outs_[i][1] = outputBuffer(kBindlessOut + i);
                REQUIRE(outs_[i][0] && outs_[i][1]);
            }
            depthSrv(kBindlessSrv);
            // Another texture, which a dispatch reads through the bindless heap (its texels do not matter).
            rd.format = kR32Float;
            rd.flags = 0;
            other_ = createResource(rd, 1u /* DEFAULT */);
            REQUIRE(other_);
            srv(other_, kOtherSrv);
            table_pso_ = createPso(ame::test::buildComputeDxbc(tableProgram(), tableLayout(), 2u, kTexels,
                                                               tableUsed()));
            bindless_pso_ = createPso(ame::test::buildComputeDxbc(bindlessProgram(), bindlessLayout(), 8u, kTexels));
            REQUIRE(table_pso_ && bindless_pso_);
            return true;
        }

        void* newList(uint32_t type)
        {
            const auto iid_a = iidOf<slots::ID3D12CommandAllocator>();
            const auto iid_l = iidOf<slots::ID3D12GraphicsCommandList6>();
            void* alloc = nullptr;
            void* list = nullptr;
            CHECK(vtableFn<FnCreateAlloc>(dev_, slots::ID3D12Device::CreateCommandAllocator)(dev_, type, &iid_a,
                                                                                             &alloc) ==
                  ame::xbox::kHrOk);
            CHECK(vtableFn<FnCreateList>(dev_, slots::ID3D12Device::CreateCommandList)(dev_, 0, type, alloc, nullptr,
                                                                                       &iid_l, &list) ==
                  ame::xbox::kHrOk);
            return list;
        }

        void clearDepth(void* list, float depth)
        {
            vtableFn<FnClearDsv>(list, slots::ID3D12GraphicsCommandList::ClearDepthStencilView)(
                list, dsv_, d3d::kClearFlagDepth, depth, 0, 0, nullptr);
        }

        // Read point `point`: the table program, then the bindless program.
        void read(void* list, uint32_t point)
        {
            void* heaps[1] = {heap_};
            vtableFn<FnSetHeaps>(list, slots::ID3D12GraphicsCommandList::SetDescriptorHeaps)(list, 1, heaps);
            vtableFn<FnSetPso>(list, slots::ID3D12GraphicsCommandList::SetPipelineState)(list, table_pso_);
            vtableFn<FnSetRootTable>(list, slots::ID3D12GraphicsCommandList::SetComputeRootDescriptorTable)(
                list, 0, d3d::GpuDescriptorHandle{gpu_.ptr + uint64_t{2 * point} * inc_});
            vtableFn<FnDispatch>(list, slots::ID3D12GraphicsCommandList::Dispatch)(list, 1, 1, 1);
            readBindless(list, kBindlessSrv, point);
        }

        // The bindless program over the SRV at heap index `srv`, to point `point`'s bindless output.
        void readBindless(void* list, uint32_t srv, uint32_t point)
        {
            void* heaps[1] = {heap_};
            vtableFn<FnSetHeaps>(list, slots::ID3D12GraphicsCommandList::SetDescriptorHeaps)(list, 1, heaps);
            vtableFn<FnSetPso>(list, slots::ID3D12GraphicsCommandList::SetPipelineState)(list, bindless_pso_);
            const uint32_t consts[4] = {srv, kBindlessOut + point, 0, 0};
            vtableFn<FnSetRootConsts>(list, slots::ID3D12GraphicsCommandList::SetComputeRoot32BitConstants)(
                list, 0, 4, consts, 0);
            vtableFn<FnDispatch>(list, slots::ID3D12GraphicsCommandList::Dispatch)(list, 1, 1, 1);
        }

        bool execute(void* queue, void* list)
        {
            REQUIRE(vtableFn<FnClose>(list, slots::ID3D12GraphicsCommandList::Close)(list) == ame::xbox::kHrOk);
            void* lists[1] = {list};
            vtableFn<FnExec>(queue, slots::ID3D12CommandQueue::ExecuteCommandLists)(queue, 1, lists);
            return true;
        }

        bool signal(void* queue, void* fence, uint64_t value)
        {
            return vtableFn<FnSignal>(queue, slots::ID3D12CommandQueue::Signal)(queue, fence, value) ==
                   ame::xbox::kHrOk;
        }

        bool wait(void* queue, void* fence, uint64_t value)
        {
            return vtableFn<FnWait>(queue, slots::ID3D12CommandQueue::Wait)(queue, fence, value) == ame::xbox::kHrOk;
        }

        bool cpuWait(void* fence, uint64_t value, int timeout_ms)
        {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
            while (vtableFn<FnFenceCompleted>(fence, slots::ID3D12Fence::GetCompletedValue)(fence) < value)
            {
                if (dev_->vk->deviceLost() || std::chrono::steady_clock::now() > deadline)
                {
                    std::fprintf(stderr, "  fence did not reach %llu\n", static_cast<unsigned long long>(value));
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return true;
        }

        // Everything handed to `queue` was translated and submitted (its executor has nothing left).
        bool idle(void* queue)
        {
            auto& q = *static_cast<d3d::CommandQueueObj*>(queue);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            for (;;)
            {
                {
                    std::lock_guard lock(q.park_mutex);
                    if (!q.park_active && q.parked.empty())
                    {
                        return true;
                    }
                }
                if (std::chrono::steady_clock::now() > deadline)
                {
                    return false;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }

        // The next submission of `queue` waits on the GPU for a host semaphore that release(i) signals, i counting
        // the calls from 0.
        bool holdNextSubmission(void* queue)
        {
            REQUIRE(idle(queue));
            const VkSemaphore gate = dev_->vk->createTimeline(0);
            REQUIRE(gate != VK_NULL_HANDLE);
            gates_.push_back({gate});
            auto& q = *static_cast<d3d::CommandQueueObj*>(queue);
            std::lock_guard lock(q.queue->submit_mutex);
            q.waits.emplace_back(gate, 1u);
            return true;
        }

        void release(uint32_t i)
        {
            if (i >= gates_.size() || std::exchange(gates_[i].released, true))
            {
                return;
            }
            VkSemaphoreSignalInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
            si.semaphore = gates_[i].semaphore;
            si.value = 1;
            vkSignalSemaphore(dev_->vk->device(), &si);
        }

        void expect(const char* what, uint32_t point, float want)
        {
            static constexpr const char* kPaths[2] = {"table", "bindless"};
            for (uint32_t path = 0; path < 2; ++path)
            {
                void* buf = outs_[point][path];
                float got[kTexels]{};
                uint8_t* p = nullptr;
                if (vtableFn<FnMap>(buf, slots::ID3D12Resource::Map)(buf, 0, nullptr, reinterpret_cast<void**>(&p)) ==
                    ame::xbox::kHrOk)
                {
                    std::memcpy(got, p, sizeof(got));
                    vtableFn<FnUnmap>(buf, slots::ID3D12Resource::Unmap)(buf, 0, nullptr);
                }
                std::printf("  %-31s %-8s %g %g %g %g\n", what, kPaths[path], static_cast<double>(got[0]),
                            static_cast<double>(got[1]), static_cast<double>(got[2]), static_cast<double>(got[3]));
                for (float g : got)
                {
                    if (std::bit_cast<uint32_t>(g) != std::bit_cast<uint32_t>(want))
                    {
                        std::fprintf(stderr, "[FAIL] %s (%s): want %g\n", what, kPaths[path],
                                     static_cast<double>(want));
                        ++g_failures;
                        break;
                    }
                }
            }
        }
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
    if (d3d::d3d12XboxCreateDevice(nullptr, &dev_params, &iid_dev, &raw_dev) != ame::xbox::kHrOk || !raw_dev ||
        !static_cast<d3d::Device*>(raw_dev)->vk)
    {
        std::printf("[SKIP] no usable Vulkan device\n");
        ame::xbox::hleShutdown();
        return kSkip;
    }
    auto* dev = static_cast<d3d::Device*>(raw_dev);
    std::printf("%s:\n", dev->vk->deviceName().c_str());
    Runner(dev).run();

    ame::xbox::hleShutdown();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] test_d3d12_depth_plane: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] d3d12_depth_plane: depth plane reads see the depth of their point on each queue\n");
    return 0;
}
