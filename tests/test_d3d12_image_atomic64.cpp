// 64-bit image atomics through d3d12_xs: image_atomic_* with DMASK 0x3 (cmpswap 0xF) work on the whole 64-bit texel,
// low dword in the register of VDATA, high in the next. The alpha prepass programs keep a "max by key" with the key in
// the high dword (image_atomic_umax v[3:4], dmask:0x3) in R32G32_UINT / R32G32_FLOAT UAVs; translated as a 32-bit
// atomic on vdata alone, the key was ignored and the atomic ran on an R32G32 view declared R32ui.
// One wave32 dispatch:
// - umax over 8 lanes per texel of an R32G32_UINT UAV, keys (high dwords) ordered unlike the payloads: texels 0-1
//   start below every key with a low dword above every payload, texels 2-3 above every key.
// - The same umax on an R32G32_FLOAT UAV starting at zero, whose descriptor an image_get_resinfo also reads (the
//   64-bit atomic then binds a twin of it).
// - cmpswap with glc on an R32G32_UINT UAV from lanes 0-3, comparing equal on even texels and with only the high
//   dword different on odd ones; the old values go to a buffer.
// - A 32-bit umax (DMASK 0x1) on an R32_UINT UAV.
// CopyTextureRegion reads the images back, compared with the results computed here. The translations (emitter and
// TIR) validate, declare R64ui and fail without shaderImageInt64Atomics. Skips (77) without a usable Vulkan device.

#include "check.hpp"
#include "nt/memory_space.hpp"
#include "shader/compiler.hpp"
#include "shader/spirv_validate.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox_dxbc.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace
{
    namespace d3d = ame::xbox::d3d12;
    namespace sh = ame::shader;
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;
    constexpr uint32_t kTexels = 4; // texels the program works on
    // Images are kWidth x 1: as wide as a 256-byte row of R32_UINT, since a descriptor of a smaller image whose
    // memory the runtime does not know reads 256 bytes of it.
    constexpr uint32_t kWidth = 64;
    constexpr uint32_t kLanes = 32; // lane L works on texel L & 3
    constexpr uint32_t kPitch = kWidth * 8u;
    constexpr uint32_t kOutBytes = 256;
    constexpr uint32_t kResinfoAt = 0x40; // out buffer byte of the R32G32_FLOAT image's width

    // DXGI formats.
    constexpr uint32_t kR32G32Float = 16, kR32G32Uint = 17, kR32Uint = 42;

    // ---- GFX10.3 encodings (RDNA2 ISA 13.x); SGPR n is n, inline integer k is 128 + k, a literal is 255. ----
    constexpr uint32_t kLit = 255, kNull = 125;
    constexpr uint32_t c(uint32_t k) { return 128u + k; }
    constexpr uint32_t vgpr(uint32_t n) { return 256u + n; }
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
    // MIMG op vdata, v[vaddr...], s[srsrc:srsrc+7] dim:2D unorm, with `dmask` and `glc`.
    std::array<uint32_t, 2> mimg(uint32_t op, uint32_t vdata, uint32_t vaddr, uint32_t srsrc, uint32_t dmask,
                                 bool glc = false)
    {
        return {0xF0000000u | (op << 18) | (glc ? 1u << 13 : 0u) | (1u << 12) | (dmask << 8) | (1u << 3),
                ((srsrc >> 2) << 16) | (vdata << 8) | vaddr};
    }
    constexpr uint32_t kImageGetResinfo = 0x0E, kImageAtomicCmpswap = 0x10, kImageAtomicUmax = 0x17;
    constexpr uint32_t kVMov = 0x01, kVLshr = 0x16, kVLshl = 0x1A, kVAnd = 0x1B, kVXor = 0x1D, kVAdd = 0x25,
                       kVSub = 0x26;
    constexpr uint32_t kSLoadX4 = 0x02, kSLoadX8 = 0x03;
    constexpr uint32_t kWaitLgkm = 0xBF8CC07Fu, kWaitVm = 0xBF8C3F70u, kEndpgm = 0xBF810000u;
    constexpr uint32_t kSaveExec = 0xBE84047Eu, kRestoreExec = 0xBEFE0404u; // s[4:5] <-> exec
    constexpr uint32_t kCmpxLanesBelow4 = 0x7DA80084u;                      // v_cmpx_gt_u32 4, v0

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

    // The lane values: the key (high dword) and the payload (low dword).
    constexpr uint32_t keyOf(uint32_t lane) { return (lane >> 2) ^ 5u; }
    constexpr uint32_t payloadOf(uint32_t lane) { return 1000u - lane; }
    constexpr uint64_t pack(uint32_t lo, uint32_t hi) { return (uint64_t{hi} << 32) | lo; }

    constexpr std::array<uint64_t, kTexels> kUintInit = {pack(0xFFFFFFFFu, 3u), pack(0xFFFFFFFFu, 3u),
                                                         pack(5u, 0x100u), pack(5u, 0x100u)};
    constexpr uint64_t cmpswapInit(uint32_t x) { return pack(0x11110000u + x, 0x22220000u + x); }

    // Table at user data 0: slot 0 the R32G32_UINT UAV, 1 the R32G32_FLOAT UAV, 2 the cmpswap R32G32_UINT UAV, 3 the
    // R32_UINT UAV, 4 the raw buffer UAV.
    std::vector<uint32_t> program()
    {
        Code p;
        p << smem(kSLoadX8, 16, 0, 0x00) << smem(kSLoadX8, 24, 0, 0x20) << smem(kSLoadX8, 32, 0, 0x40)
          << smem(kSLoadX8, 40, 0, 0x60) << smem(kSLoadX4, 48, 0, 0x80) << kWaitLgkm;
        p << vop2(kVAnd, 1, c(3), 0) << vop1(kVMov, 2, c(0))      // v[1:2] = (L & 3, 0)
          << vop2(kVSub, 3, kLit, 0) << 1000u                     // v3 = payload
          << vop2(kVLshr, 4, c(2), 0) << vop2(kVXor, 4, c(5), 4); // v4 = key
        p << mimg(kImageAtomicUmax, 3, 1, 16, 0x3) << mimg(kImageAtomicUmax, 3, 1, 24, 0x3)
          << mimg(kImageAtomicUmax, 3, 1, 40, 0x1);
        p << mimg(kImageGetResinfo, 5, 2, 24, 0x1) << kWaitVm << vop1(kVMov, 6, kLit) << kResinfoAt
          << mubufStore(5, 6, 48);
        p << kSaveExec << kCmpxLanesBelow4;
        p << vop2(kVAdd, 8, kLit, 0) << 0xA0u << vop2(kVAdd, 9, kLit, 0) << 0xB0u // v[8:9] = new value
          << vop2(kVAdd, 10, kLit, 1) << 0x11110000u                            // v10 = compare low
          << vop2(kVAnd, 11, c(1), 1) << vop2(kVAdd, 11, vgpr(11), 1)            // v11 = compare high
          << vop2(kVAdd, 11, kLit, 11) << 0x22220000u;
        p << mimg(kImageAtomicCmpswap, 8, 1, 32, 0xF, true) << kWaitVm << vop2(kVLshl, 12, c(3), 0)
          << mubufStore(8, 12, 48) << vop2(kVAdd, 12, c(4), 12) << mubufStore(9, 12, 48);
        p << kRestoreExec << kEndpgm;
        return p.w;
    }

    sh::RootLayoutEntry tableEntry()
    {
        sh::RootLayoutEntry e{};
        e.root_type = sh::root_entry::table;
        e.first_user_data_dword = 0;
        e.user_sgprs = 1;
        e.root_slot = 0;
        return e;
    }

    sh::UsedResourceEntry usedEntry(uint32_t table_slot, uint8_t descriptor_dwords)
    {
        sh::UsedResourceEntry e{};
        e.resource_type = 3; // UAV
        e.root_type = static_cast<uint8_t>(sh::root_entry::table);
        e.table_offset_dwords = table_slot * 8u;
        e.descriptor_dwords = descriptor_dwords;
        return e;
    }

    std::vector<sh::UsedResourceEntry> used()
    {
        return {usedEntry(0, 8), usedEntry(1, 8), usedEntry(2, 8), usedEntry(3, 8), usedEntry(4, 4)};
    }

    sh::NativeProgram native()
    {
        sh::NativeProgram p{};
        p.stage = sh::HwStage::cs;
        p.wave32 = true;
        p.threadgroup_size = {kLanes, 1, 1};
        p.compute_pgm_rsrc2 = 2u << 1;
        p.root_layout = {tableEntry()};
        p.used_resources = used();
        p.code = program();
        return p;
    }

    // SPIR-V OpCapability and the capabilities 64-bit image atomics need.
    constexpr uint32_t kOpCapability = 17, kCapInt64Atomics = 12, kCapInt64ImageEXT = 5016;

    bool hasCapability(const std::vector<uint32_t>& words, uint32_t cap)
    {
        for (size_t i = 5; i < words.size();)
        {
            const uint32_t count = words[i] >> 16;
            if ((words[i] & 0xFFFFu) == kOpCapability && count == 2u && i + 1 < words.size() &&
                words[i + 1] == cap)
            {
                return true;
            }
            i += count != 0u ? count : 1u;
        }
        return false;
    }

    // Both translations validate and declare the 64-bit atomics' images R64ui; without the feature they fail.
    void checkTranslations()
    {
        for (const uint8_t ir : {sh::kShaderIrOff, sh::kShaderIrOn})
        {
            sh::TargetFeatures f = d3d::shaderFeaturesFor(d3d::ShaderTargetFacts::nvidia());
            f.compute_ir = ir;
            const char* name = ir == sh::kShaderIrOn ? "TIR" : "emitter";
            std::string err;
            const auto cs = sh::compileXboxCompute(native(), &err, f);
            if (!cs)
            {
                std::fprintf(stderr, "[FAIL] %s translation: %s\n", name, err.c_str());
                ++g_failures;
                continue;
            }
            CHECK(cs->spirv.tir == (ir == sh::kShaderIrOn));
            if (ir == sh::kShaderIrOn && !cs->spirv.tir)
            {
                std::fprintf(stderr, "  TIR declined: %s\n", cs->spirv.tir_decline.c_str());
            }
            uint32_t wide = 0;
            uint32_t narrow = 0;
            for (const auto& b : cs->plan.bindings)
            {
                wide += b.atomic64 ? 1u : 0u;
                narrow += b.atomic_image && !b.atomic64 ? 1u : 0u;
            }
            // Slots 0 and 2, and the twin of slot 1 (whose own binding answers image_get_resinfo); slot 3 is 32-bit.
            CHECK(wide == 3u);
            CHECK(narrow == 1u);
            CHECK(hasCapability(cs->spirv.words, kCapInt64ImageEXT));
            CHECK(hasCapability(cs->spirv.words, kCapInt64Atomics));
            if (const auto log = sh::validateSpirv(cs->spirv.words, "vulkan1.3"))
            {
                std::fprintf(stderr, "[FAIL] %s translation: spirv-val:\n%s\n", name, log->c_str());
                ++g_failures;
            }
            std::printf("  %s translation: %u R64ui binding(s), %zu SPIR-V words\n", name, wide,
                        cs->spirv.words.size());

            f.image_int64_atomics = false;
            err.clear();
            CHECK(!sh::compileXboxCompute(native(), &err, f).has_value());
            CHECK(err.find("VK_EXT_shader_image_atomic_int64") != std::string::npos);
        }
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
    using FnCreateUav =
        void(AME_WINABI*)(void*, void*, void*, const d3d::UnorderedAccessViewDesc*, d3d::CpuDescriptorHandle);
    using FnCreateComputePso = Hr(AME_WINABI*)(void*, const d3d::ComputePipelineStateDesc*, const Guid*, void**);
    using FnCreateFence = Hr(AME_WINABI*)(void*, uint64_t, uint32_t, const Guid*, void**);
    using FnHeapCpu = d3d::CpuDescriptorHandle(AME_WINABI*)(void*);
    using FnHeapGpu = d3d::GpuDescriptorHandle(AME_WINABI*)(void*);
    using FnMap = Hr(AME_WINABI*)(void*, uint32_t, const void*, void**);
    using FnUnmap = void(AME_WINABI*)(void*, uint32_t, const void*);
    using FnClose = Hr(AME_WINABI*)(void*);
    using FnResetList = Hr(AME_WINABI*)(void*, void*, void*);
    using FnResetAlloc = Hr(AME_WINABI*)(void*);
    using FnSetPso = void(AME_WINABI*)(void*, void*);
    using FnSetHeaps = void(AME_WINABI*)(void*, uint32_t, void* const*);
    using FnSetRootTable = void(AME_WINABI*)(void*, uint32_t, d3d::GpuDescriptorHandle);
    using FnDispatch = void(AME_WINABI*)(void*, uint32_t, uint32_t, uint32_t);
    using FnBarrier = void(AME_WINABI*)(void*, uint32_t, const d3d::ResourceBarrier*);
    using FnCopyTex = void(AME_WINABI*)(void*, const d3d::TextureCopyLocation*, uint32_t, uint32_t, uint32_t,
                                        const d3d::TextureCopyLocation*, const d3d::Box*);
    using FnExec = void(AME_WINABI*)(void*, uint32_t, void* const*);
    using FnSignal = Hr(AME_WINABI*)(void*, void*, uint64_t);
    using FnFenceCompleted = uint64_t(AME_WINABI*)(void*);

    class Runner
    {
    public:
        explicit Runner(d3d::Device* dev) : dev_(dev) {}

        bool run()
        {
            REQUIRE(setUp());
            return runDispatch();
        }

    private:
        d3d::Device* dev_;
        void* queue_{nullptr};
        void* alloc_{nullptr};
        void* list_{nullptr};
        void* fence_{nullptr};
        void* heap_{nullptr};
        uint64_t fence_value_{0};
        uint32_t inc_{0};
        d3d::CpuDescriptorHandle cpu_{};
        d3d::GpuDescriptorHandle gpu_{};

        void* createBuffer(uint32_t bytes, uint32_t heap_type, uint32_t flags = 0)
        {
            d3d::HeapProperties hp{heap_type, 0, 0, 1, 1};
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
            CHECK(vtableFn<FnCreateCommitted>(dev_, slots::ID3D12Device::CreateCommittedResource)(
                      dev_, &hp, 0, &rd, 0, nullptr, &iid, &res) == ame::xbox::kHrOk &&
                  res != nullptr);
            return res;
        }

        void* createTexture(uint32_t format)
        {
            d3d::HeapProperties hp{1u /* DEFAULT */, 0, 0, 1, 1};
            d3d::ResourceDesc rd{};
            rd.dimension = d3d::kResourceDimensionTexture2D;
            rd.width = kWidth;
            rd.height = 1;
            rd.depth_or_array_size = 1;
            rd.mip_levels = 1;
            rd.format = format;
            rd.sample = {1, 0};
            rd.flags = d3d::kResourceFlagAllowUnorderedAccess;
            void* res = nullptr;
            const auto iid = iidOf<slots::ID3D12Resource>();
            CHECK(vtableFn<FnCreateCommitted>(dev_, slots::ID3D12Device::CreateCommittedResource)(
                      dev_, &hp, 0, &rd, 0, nullptr, &iid, &res) == ame::xbox::kHrOk &&
                  res != nullptr);
            return res;
        }

        d3d::CpuDescriptorHandle slot(uint32_t i) const { return {cpu_.ptr + uint64_t{i} * inc_}; }

        void textureUav(void* tex, uint32_t format, uint32_t at)
        {
            d3d::UnorderedAccessViewDesc ud{};
            ud.format = format;
            ud.view_dimension = 4u; // TEXTURE2D
            vtableFn<FnCreateUav>(dev_, slots::ID3D12Device::CreateUnorderedAccessView)(dev_, tex, nullptr, &ud,
                                                                                       slot(at));
        }

        void rawBufferUav(void* buf, uint32_t at)
        {
            d3d::UnorderedAccessViewDesc ud{};
            ud.format = 39u;        // R32_TYPELESS
            ud.view_dimension = 1u; // BUFFER
            ud.buffer.num_elements = kOutBytes / 4u;
            ud.buffer.flags = d3d::kBufferViewFlagRaw;
            vtableFn<FnCreateUav>(dev_, slots::ID3D12Device::CreateUnorderedAccessView)(dev_, buf, nullptr, &ud,
                                                                                       slot(at));
        }

        void copy(void* tex, void* buf, uint32_t format, bool to_texture)
        {
            d3d::TextureCopyLocation b{};
            b.resource = reinterpret_cast<uint64_t>(buf);
            b.type = d3d::kTextureCopyPlacedFootprint;
            b.placed_footprint.footprint = {format, kWidth, 1u, 1u, kPitch};
            d3d::TextureCopyLocation t{};
            t.resource = reinterpret_cast<uint64_t>(tex);
            t.type = d3d::kTextureCopySubresourceIndex;
            vtableFn<FnCopyTex>(list_, slots::ID3D12GraphicsCommandList::CopyTextureRegion)(
                list_, to_texture ? &t : &b, 0, 0, 0, to_texture ? &b : &t, nullptr);
        }

        void uavBarrier()
        {
            d3d::ResourceBarrier bar{};
            bar.type = 2u; // UAV
            vtableFn<FnBarrier>(list_, slots::ID3D12GraphicsCommandList::ResourceBarrier)(list_, 1, &bar);
        }

        bool submit()
        {
            REQUIRE(vtableFn<FnClose>(list_, slots::ID3D12GraphicsCommandList::Close)(list_) == ame::xbox::kHrOk);
            void* lists[1] = {list_};
            vtableFn<FnExec>(queue_, slots::ID3D12CommandQueue::ExecuteCommandLists)(queue_, 1, lists);
            ++fence_value_;
            REQUIRE(vtableFn<FnSignal>(queue_, slots::ID3D12CommandQueue::Signal)(queue_, fence_, fence_value_) ==
                    ame::xbox::kHrOk);
            while (vtableFn<FnFenceCompleted>(fence_, slots::ID3D12Fence::GetCompletedValue)(fence_) <
                       fence_value_ &&
                   !dev_->vk->deviceLost())
            {
            }
            REQUIRE(!dev_->vk->deviceLost());
            REQUIRE(vtableFn<FnResetAlloc>(alloc_, slots::ID3D12CommandAllocator::Reset)(alloc_) ==
                    ame::xbox::kHrOk);
            REQUIRE(vtableFn<FnResetList>(list_, slots::ID3D12GraphicsCommandList::Reset)(list_, alloc_, nullptr) ==
                    ame::xbox::kHrOk);
            return true;
        }

        bool setUp()
        {
            const auto iid_q = iidOf<slots::ID3D12CommandQueue>();
            const auto iid_a = iidOf<slots::ID3D12CommandAllocator>();
            const auto iid_l = iidOf<slots::ID3D12GraphicsCommandList6>();
            const auto iid_f = iidOf<slots::ID3D12Fence>();
            const auto iid_h = iidOf<slots::ID3D12DescriptorHeap>();
            const d3d::CommandQueueDesc qd{d3d::kCommandListTypeDirect, 0, 0, 0};
            REQUIRE(vtableFn<FnCreateQueue>(dev_, slots::ID3D12Device::CreateCommandQueue)(dev_, &qd, &iid_q,
                                                                                           &queue_) ==
                    ame::xbox::kHrOk);
            REQUIRE(vtableFn<FnCreateAlloc>(dev_, slots::ID3D12Device::CreateCommandAllocator)(
                        dev_, d3d::kCommandListTypeDirect, &iid_a, &alloc_) == ame::xbox::kHrOk);
            REQUIRE(vtableFn<FnCreateList>(dev_, slots::ID3D12Device::CreateCommandList)(
                        dev_, 0, d3d::kCommandListTypeDirect, alloc_, nullptr, &iid_l, &list_) == ame::xbox::kHrOk);
            REQUIRE(vtableFn<FnCreateFence>(dev_, slots::ID3D12Device::CreateFence)(dev_, 0, 0, &iid_f, &fence_) ==
                    ame::xbox::kHrOk);
            const d3d::DescriptorHeapDesc hd{d3d::kDescriptorHeapTypeCbvSrvUav, 16u, 1u /* SHADER_VISIBLE */, 0u};
            REQUIRE(vtableFn<FnCreateHeap>(dev_, slots::ID3D12Device::CreateDescriptorHeap)(dev_, &hd, &iid_h,
                                                                                            &heap_) ==
                    ame::xbox::kHrOk);
            inc_ = vtableFn<FnIncrement>(dev_, slots::ID3D12Device::GetDescriptorHandleIncrementSize)(
                dev_, d3d::kDescriptorHeapTypeCbvSrvUav);
            cpu_ = vtableFn<FnHeapCpu>(heap_, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(heap_);
            gpu_ = vtableFn<FnHeapGpu>(heap_, slots::ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart)(heap_);
            return true;
        }

        template <class T>
        bool mapped(void* buf, const std::function<void(T*)>& fn)
        {
            T* p = nullptr;
            REQUIRE(vtableFn<FnMap>(buf, slots::ID3D12Resource::Map)(buf, 0, nullptr, reinterpret_cast<void**>(&p)) ==
                    ame::xbox::kHrOk);
            fn(p);
            vtableFn<FnUnmap>(buf, slots::ID3D12Resource::Unmap)(buf, 0, nullptr);
            return true;
        }

        void expect64(const char* what, const std::array<uint64_t, kTexels>& got,
                      const std::array<uint64_t, kTexels>& want)
        {
            std::printf("  %-26s", what);
            for (const uint64_t v : got)
            {
                std::printf(" %08X:%08X", static_cast<uint32_t>(v >> 32), static_cast<uint32_t>(v));
            }
            std::printf("\n");
            for (uint32_t x = 0; x < kTexels; ++x)
            {
                if (got[x] != want[x])
                {
                    std::fprintf(stderr, "[FAIL] %s texel %u: want %08X:%08X\n", what, x,
                                 static_cast<uint32_t>(want[x] >> 32), static_cast<uint32_t>(want[x]));
                    ++g_failures;
                }
            }
        }

        bool runDispatch()
        {
            struct Target
            {
                const char* what;
                uint32_t format;
                uint32_t bytes;
                std::array<uint64_t, kTexels> init;
                std::array<uint64_t, kTexels> want{};
                void* tex{nullptr};
                void* staging{nullptr};
            };
            std::array<Target, 4> targets = {{
                {"umax R32G32_UINT", kR32G32Uint, 8, kUintInit},
                {"umax R32G32_FLOAT", kR32G32Float, 8, {}},
                {"cmpswap R32G32_UINT", kR32G32Uint, 8,
                 {cmpswapInit(0), cmpswapInit(1), cmpswapInit(2), cmpswapInit(3)}},
                {"32-bit umax R32_UINT", kR32Uint, 4, {7, 7, 2000, 7}},
            }};
            for (uint32_t x = 0; x < kTexels; ++x)
            {
                uint64_t m0 = targets[0].init[x];
                uint64_t m1 = targets[1].init[x];
                uint32_t m3 = static_cast<uint32_t>(targets[3].init[x]);
                for (uint32_t lane = x; lane < kLanes; lane += kTexels)
                {
                    const uint64_t v = pack(payloadOf(lane), keyOf(lane));
                    m0 = std::max(m0, v);
                    m1 = std::max(m1, v);
                    m3 = std::max(m3, payloadOf(lane));
                }
                targets[0].want[x] = m0;
                targets[1].want[x] = m1;
                targets[3].want[x] = m3;
                // Lane x compares with the texel's value on even texels, with its high dword plus 1 on odd ones.
                targets[2].want[x] = (x & 1u) == 0u ? pack(0xA0u + x, 0xB0u + x) : targets[2].init[x];
            }

            for (uint32_t i = 0; i < targets.size(); ++i)
            {
                auto& t = targets[i];
                t.tex = createTexture(t.format);
                t.staging = createBuffer(kPitch, 2u /* UPLOAD */);
                REQUIRE(t.tex && t.staging);
                REQUIRE(mapped<uint8_t>(t.staging, [&](uint8_t* p) {
                    for (uint32_t x = 0; x < kTexels; ++x)
                    {
                        std::memcpy(p + x * t.bytes, &t.init[x], t.bytes);
                    }
                }));
                copy(t.tex, t.staging, t.format, true);
                textureUav(t.tex, t.format, i);
            }
            REQUIRE(submit()); // the uploads land before the dispatch
            void* out = createBuffer(kOutBytes, 2u /* UPLOAD */, d3d::kResourceFlagAllowUnorderedAccess);
            REQUIRE(out);
            REQUIRE(mapped<uint8_t>(out, [](uint8_t* p) { std::memset(p, 0, kOutBytes); }));
            rawBufferUav(out, 4);
            void* readbacks[4] = {};
            for (auto*& r : readbacks)
            {
                r = createBuffer(kPitch, 3u /* READBACK */);
                REQUIRE(r);
            }

            const auto dxbc = ame::test::buildComputeDxbc(program(), {tableEntry()}, 2u, kLanes, used());
            void* pso = nullptr;
            d3d::ComputePipelineStateDesc cd{};
            cd.cs.bytecode = reinterpret_cast<uint64_t>(dxbc.data());
            cd.cs.length = dxbc.size();
            const auto iid_p = iidOf<slots::ID3D12PipelineState>();
            REQUIRE(vtableFn<FnCreateComputePso>(dev_, slots::ID3D12Device::CreateComputePipelineState)(
                        dev_, &cd, &iid_p, &pso) == ame::xbox::kHrOk &&
                    pso != nullptr);

            void* heaps[1] = {heap_};
            vtableFn<FnSetHeaps>(list_, slots::ID3D12GraphicsCommandList::SetDescriptorHeaps)(list_, 1, heaps);
            vtableFn<FnSetPso>(list_, slots::ID3D12GraphicsCommandList::SetPipelineState)(list_, pso);
            vtableFn<FnSetRootTable>(list_, slots::ID3D12GraphicsCommandList::SetComputeRootDescriptorTable)(
                list_, 0, gpu_);
            vtableFn<FnDispatch>(list_, slots::ID3D12GraphicsCommandList::Dispatch)(list_, 1, 1, 1);
            uavBarrier();
            for (uint32_t i = 0; i < targets.size(); ++i)
            {
                copy(targets[i].tex, readbacks[i], targets[i].format, false);
            }
            REQUIRE(submit());

            for (uint32_t i = 0; i < targets.size(); ++i)
            {
                std::array<uint64_t, kTexels> got{};
                REQUIRE(mapped<uint8_t>(readbacks[i], [&](uint8_t* p) {
                    for (uint32_t x = 0; x < kTexels; ++x)
                    {
                        std::memcpy(&got[x], p + x * targets[i].bytes, targets[i].bytes);
                    }
                }));
                expect64(targets[i].what, got, targets[i].want);
            }
            std::array<uint64_t, kTexels> returned{};
            uint32_t width = 0;
            REQUIRE(mapped<uint8_t>(out, [&](uint8_t* p) {
                std::memcpy(returned.data(), p, sizeof(returned));
                std::memcpy(&width, p + kResinfoAt, 4);
            }));
            expect64("cmpswap returned", returned, targets[2].init);
            std::printf("  image_get_resinfo width    %u\n", width);
            CHECK(width == kWidth);
            return true;
        }
    };
} // namespace

int main()
{
    checkTranslations();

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
        return g_failures != 0 ? 1 : kSkip;
    }
    auto* dev = static_cast<d3d::Device*>(raw_dev);
    std::printf("%s:\n", dev->vk->deviceName().c_str());
    if (!dev->vk->shaderFeatures().image_int64_atomics)
    {
        std::printf("[SKIP] no shaderImageInt64Atomics\n");
        ame::xbox::hleShutdown();
        return g_failures != 0 ? 1 : kSkip;
    }
    Runner(dev).run();

    ame::xbox::hleShutdown();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] test_d3d12_image_atomic64: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] d3d12_image_atomic64: 64-bit image atomics act on whole R32G32 texels\n");
    return 0;
}
