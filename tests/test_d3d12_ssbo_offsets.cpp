// Storage buffers whose V# base or root VA is off the device's storage buffer offset alignment
// (TargetFeatures::ssbo_offset_entries; NVIDIA's minStorageBufferOffsetAlignment is 16, AME_VK_MIN_SSBO_ALIGN forces
// 16 or 64). Three wave32 programs run through d3d12_xs against one upload buffer holding a known pattern:
// - A: untyped loads and stores through descriptor table V#s (raw views at +4 and +8, structured views with 44- and
//   76-byte strides read by index with the stride from the V#), a heap V# (48-byte stride), root UAV and SRV
//   descriptors (+20, +36) through GLOBAL and s_load, s_buffer_load_dwordx2, a 32-bit buffer atomic, and the
//   out-of-bounds edges of raw and structured views (loads past NUM_RECORDS read 0, stores there are dropped);
// - B: a 64-bit buffer atomic and a 32-bit GLOBAL atomic on the same table and root buffers;
// - C: a 64-bit GLOBAL atomic on the root UAV, 8-byte aligned only counting from an aligned address (run only with
//   offset entries).
// The whole buffer must then hold exactly the expected bytes. The programs are also translated offline for the RTX
// with the feature on and off (spirv-val, the bindings that get offset entries, A through TIR). Skips (77) without a
// usable Vulkan device.

#include "check.hpp"
#include "nt/memory_space.hpp"
#include "shader/compiler.hpp"
#include "shader/spirv_validate.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/d3d12x_slots.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox_dxbc.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace
{
    namespace d3d = ame::xbox::d3d12;
    namespace sh = ame::shader;
    namespace slots = ame::xbox::d3d12::slots;

    constexpr int kSkip = 77;
    constexpr uint32_t kThreads = 32;
    constexpr uint32_t kBufferBytes = 64 * 1024;

    // Views of the one buffer (byte offsets from its start), all but h48 off a 16-byte boundary and all off a 64-byte
    // one. A structured view starts at first_element * stride.
    constexpr uint32_t kSrc = 0x0004;    // table +0: raw UAV
    constexpr uint32_t kSrcBytes = 1020; // 255 dwords
    constexpr uint32_t kDst = 0x2008;    // table +1: raw UAV
    constexpr uint32_t kDstBytes = 512;
    constexpr uint32_t kS44First = 281;  // table +2: structured UAV, stride 44, at 0x304C
    constexpr uint32_t kS76First = 217;  // table +3: structured SRV, stride 76, at 0x406C
    constexpr uint32_t kH48First = 427;  // heap kHeapSlot: structured UAV, stride 48, at 0x5010
    constexpr uint32_t kHRaw = 0x5804;   // heap kHeapSlot + 1: raw UAV
    constexpr uint32_t kHRawBytes = 256;
    constexpr uint32_t kS44 = kS44First * 44, kS76 = kS76First * 76, kH48 = kH48First * 48;
    constexpr uint32_t kRecords = 32; // elements of each structured view
    constexpr uint32_t kRootUav = 0x6014;
    constexpr uint32_t kRootSrv = 0x7024;
    constexpr uint32_t kTableSlot = 16;
    constexpr uint32_t kHeapSlot = 1000;
    constexpr uint32_t kHeapSlots = 1024;

    // User data: s0 resource heap, s2 the table, s[4:5] the root UAV, s[6:7] the root SRV, s8..s11 root constants.
    constexpr uint32_t kUserSgprs = 12;
    constexpr uint32_t kRootConstants = 0, kRootTable = 1, kRootUavParam = 2, kRootSrvParam = 3;

    // ---- GFX10.3 encodings (RDNA2 ISA 13.x); SGPR n is n, inline integer k is 128 + k, a literal is 255. ----
    constexpr uint32_t kLit = 255, kNull = 125;
    constexpr uint32_t c(uint32_t k) { return 128u + k; }
    constexpr uint32_t v(uint32_t n) { return 256u + n; }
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
    // s_load / s_buffer_load sdata, s[sbase:sbase+1 or +3], offset (soffset an SGPR or null).
    std::array<uint32_t, 2> smem(uint32_t op, uint32_t sdata, uint32_t sbase, uint32_t offset, uint32_t soffset = kNull)
    {
        return {0xF4000000u | (op << 18) | (sdata << 6) | (sbase >> 1), (soffset << 25) | offset};
    }
    // MUBUF op vdata, vaddr, s[srsrc:srsrc+3], 0 [offen|idxen] offset:offset.
    std::array<uint32_t, 2> mubuf(uint32_t op, uint32_t vdata, uint32_t vaddr, uint32_t srsrc, bool idxen,
                                  uint32_t offset = 0)
    {
        return {0xE0000000u | (op << 18) | (idxen ? 1u << 13 : 1u << 12) | offset,
                (c(0) << 24) | ((srsrc >> 2) << 16) | (vdata << 8) | vaddr};
    }
    // GLOBAL op with a 32-bit VGPR offset from s[saddr:saddr+1]; `data` is the store / atomic data, `vdst` the load
    // result.
    std::array<uint32_t, 2> global(uint32_t op, uint32_t vaddr, uint32_t data, uint32_t vdst, uint32_t saddr,
                                   uint32_t offset = 0)
    {
        return {0xDC000000u | (op << 18) | 0x8000u | offset, (vdst << 24) | (saddr << 16) | (data << 8) | vaddr};
    }
    constexpr uint32_t kSLshl = 0x1E;
    constexpr uint32_t kVMov = 0x01, kVLshl = 0x1A, kVAdd = 0x25;
    constexpr uint32_t kSLoadX2 = 0x01, kSLoadX4 = 0x02, kSBufferLoadX2 = 0x09;
    constexpr uint32_t kLoad = 0x0C, kStore = 0x1C, kStoreX2 = 0x1D, kAtomicAdd = 0x32, kAtomicAddX2 = 0x52;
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

    std::vector<uint32_t> programA()
    {
        Code p;
        p << smem(kSLoadX4, 12, 2, 0x00) << smem(kSLoadX4, 16, 2, 0x20) << smem(kSLoadX4, 20, 2, 0x40)
          << smem(kSLoadX4, 24, 2, 0x60)       // table V#s: src, dst, s44, s76
          << sop2(kSLshl, 28, 8, c(5))         // s28 = heap slot * 32
          << smem(kSLoadX4, 32, 0, 0, 28)      // heap V#s: h48, hraw
          << smem(kSLoadX4, 40, 0, 0x20, 28)
          << smem(kSBufferLoadX2, 36, 12, 0x10) // s[36:37] = src bytes 16..23
          << smem(kSLoadX2, 38, 6, 0x8)        // s[38:39] = root SRV bytes 8..15
          << kWaitLgkm;
        p << vop2(kVLshl, 1, c(2), 0)          // v1 = 4 * lane
          << vop1(kVMov, 12, c(0))             // v12 = 0
          << vop2(kVAdd, 5, c(30), 0)          // v5 = lane + 30
          << vop1(kVMov, 6, c(1))              // v6 = 1
          << vop1(kVMov, 7, kLit) << 0x100u;   // v7 = 0x100
        p << mubuf(kLoad, 2, 1, 12, false)            // v2 = src[4l]
          << mubuf(kLoad, 3, 1, 12, false, 1012)      // v3 = src[1012 + 4l]: lanes 2+ past NUM_RECORDS
          << mubuf(kLoad, 4, 0, 24, true, 8) << kWaitVm; // v4 = s76[l] + 8
        p << mubuf(kStore, 2, 1, 16, false)           // dst[4l] = v2
          << mubuf(kStore, 3, 1, 16, false, 128)      // dst[128 + 4l] = v3
          << mubuf(kStore, 2, 1, 16, false, 504)      // dst[504 + 4l] = v2: lanes 2+ past NUM_RECORDS
          << mubuf(kStore, 4, 0, 20, true, 4)         // s44[l] + 4 = v4
          << mubuf(kStore, 2, 5, 20, true, 40)        // s44[l + 30] + 40 = v2: lanes 2+ past the last record
          << mubuf(kStore, 2, 0, 32, true, 12)        // h48[l] + 12 = v2
          << mubuf(kStore, 2, 1, 40, false, 0x80)     // hraw[0x80 + 4l] = v2: lanes 0..31 end at 0x100
          << mubuf(kAtomicAdd, 6, 7, 16, false);      // dst[0x100] += 1
        p << vop1(kVMov, 10, 36) << vop1(kVMov, 11, 37)
          << mubuf(kStoreX2, 10, 12, 16, false, 0x180); // dst[0x180] = s[36:37]
        p << global(kStore, 1, 2, 0, 4)               // root UAV [4l] = v2
          << global(kLoad, 1, 0, 13, 6, 0x40) << kWaitVm // v13 = root SRV [0x40 + 4l]
          << global(kStore, 1, 13, 0, 4, 0x100)       // root UAV [0x100 + 4l] = v13
          << vop1(kVMov, 14, 38) << vop1(kVMov, 15, 39)
          << global(kStoreX2, 12, 14, 0, 4, 0x200)    // root UAV [0x200] = s[38:39]
          << kEndpgm;
        return p.w;
    }

    constexpr uint64_t kWideAdd = 0x180000000ull; // carries out of the low dword when added 32 times

    std::vector<uint32_t> programB()
    {
        Code p;
        p << smem(kSLoadX4, 16, 2, 0x20) << kWaitLgkm;
        p << vop1(kVMov, 6, kLit) << static_cast<uint32_t>(kWideAdd) << vop1(kVMov, 7, kLit)
          << static_cast<uint32_t>(kWideAdd >> 32) << vop1(kVMov, 8, kLit) << 0x108u << vop1(kVMov, 9, c(1))
          << vop1(kVMov, 12, c(0));
        p << mubuf(kAtomicAddX2, 6, 8, 16, false)   // dst[0x108] += kWideAdd
          << global(kAtomicAdd, 12, 9, 0, 4, 0x300) // root UAV [0x300] += 1
          << kEndpgm;
        return p.w;
    }

    // The root UAV VA is 4 bytes past an 8-byte boundary, the address of this 64-bit atomic on one. Bound at the
    // VA as is (no offset entries), the binding's 64-bit elements straddle it: only offset entries with an alignment
    // of 8 or more address it.
    std::vector<uint32_t> programC()
    {
        Code p;
        p << vop1(kVMov, 6, kLit) << static_cast<uint32_t>(kWideAdd) << vop1(kVMov, 7, kLit)
          << static_cast<uint32_t>(kWideAdd >> 32) << vop1(kVMov, 12, c(0));
        p << global(kAtomicAddX2, 12, 6, 0, 4, 0x30C) // root UAV [0x30C] += kWideAdd
          << kEndpgm;
        return p.w;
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
        return {entry(sh::root_entry::resource_heap, 0, 1, 0), entry(sh::root_entry::table, 2, 1, kRootTable),
                entry(sh::root_entry::descriptor, 4, 2, kRootUavParam),
                entry(sh::root_entry::descriptor, 6, 2, kRootSrvParam),
                entry(sh::root_entry::constants, 8, 4, kRootConstants)};
    }

    // The table's four V#s (32-byte slots) and the two root descriptors; the heap ones are indexed dynamically.
    std::vector<sh::UsedResourceEntry> usedResources()
    {
        auto entry = [](uint8_t type, uint32_t root, uint8_t dword, uint32_t table_dwords, uint32_t stride) {
            sh::UsedResourceEntry e{};
            e.resource_type = type; // 0 SRV, 3 UAV
            e.root_type = static_cast<uint8_t>(root);
            e.first_user_data_dword = dword;
            e.table_offset_dwords = table_dwords;
            e.stride = stride;
            e.descriptor_dwords = root == sh::root_entry::table ? 4 : 0;
            return e;
        };
        return {entry(3, sh::root_entry::table, 2, 0, 0), entry(3, sh::root_entry::table, 2, 8, 0),
                entry(3, sh::root_entry::table, 2, 16, 44), entry(0, sh::root_entry::table, 2, 24, 76),
                entry(3, sh::root_entry::descriptor, 4, 0, 0), entry(0, sh::root_entry::descriptor, 6, 0, 0)};
    }

    uint32_t patternWord(uint32_t i) { return (i * 0x9E3779B1u) ^ 0x5A5A0F0Fu; }

    struct Memory
    {
        std::vector<uint8_t> bytes = std::vector<uint8_t>(kBufferBytes);
        uint32_t load(uint32_t at) const
        {
            uint32_t x = 0;
            std::memcpy(&x, bytes.data() + at, 4);
            return x;
        }
        void store(uint32_t at, uint32_t x) { std::memcpy(bytes.data() + at, &x, 4); }
        uint64_t load64(uint32_t at) const { return load(at) | (uint64_t{load(at + 4)} << 32); }
        void store64(uint32_t at, uint64_t x)
        {
            store(at, static_cast<uint32_t>(x));
            store(at + 4, static_cast<uint32_t>(x >> 32));
        }
    };

    Memory initialMemory()
    {
        Memory m;
        for (uint32_t i = 0; i < kBufferBytes / 4; ++i)
        {
            m.store(4 * i, patternWord(i));
        }
        return m;
    }

    // What the hardware leaves: accesses wholly inside NUM_RECORDS (raw) or the records (structured) happen, others
    // read 0 and are dropped.
    Memory expectA()
    {
        const Memory in = initialMemory();
        Memory m = in;
        for (uint32_t l = 0; l < kThreads; ++l)
        {
            const uint32_t src = in.load(kSrc + 4 * l);
            m.store(kDst + 4 * l, src);
            m.store(kDst + 128 + 4 * l, 1012 + 4 * l + 4 <= kSrcBytes ? in.load(kSrc + 1012 + 4 * l) : 0u);
            if (504 + 4 * l + 4 <= kDstBytes)
            {
                m.store(kDst + 504 + 4 * l, src);
            }
            m.store(kS44 + 44 * l + 4, in.load(kS76 + 76 * l + 8));
            if (l + 30 < kRecords)
            {
                m.store(kS44 + 44 * (l + 30) + 40, src);
            }
            m.store(kH48 + 48 * l + 12, src);
            if (0x80 + 4 * l + 4 <= kHRawBytes)
            {
                m.store(kHRaw + 0x80 + 4 * l, src);
            }
            m.store(kRootUav + 4 * l, src);
            m.store(kRootUav + 0x100 + 4 * l, in.load(kRootSrv + 0x40 + 4 * l));
        }
        m.store(kDst + 0x100, in.load(kDst + 0x100) + kThreads);
        m.store(kDst + 0x180, in.load(kSrc + 0x10));
        m.store(kDst + 0x184, in.load(kSrc + 0x14));
        m.store(kRootUav + 0x200, in.load(kRootSrv + 8));
        m.store(kRootUav + 0x204, in.load(kRootSrv + 12));
        return m;
    }

    Memory expectB()
    {
        Memory m = initialMemory();
        m.store64(kDst + 0x108, m.load64(kDst + 0x108) + kThreads * kWideAdd);
        m.store(kRootUav + 0x300, m.load(kRootUav + 0x300) + kThreads);
        return m;
    }

    Memory expectC()
    {
        Memory m = initialMemory();
        m.store64(kRootUav + 0x30C, m.load64(kRootUav + 0x30C) + kThreads * kWideAdd);
        return m;
    }

    sh::NativeProgram nativeProgram(std::vector<uint32_t> code)
    {
        sh::NativeProgram p{};
        p.stage = sh::HwStage::cs;
        p.wave32 = true;
        p.threadgroup_size = {kThreads, 1, 1};
        p.compute_pgm_rsrc2 = kUserSgprs << 1;
        p.root_layout = rootLayout();
        p.used_resources = usedResources();
        p.code = std::move(code);
        return p;
    }

    // The RTX translation (emitter, and TIR when `tir`) with and without offset entries: valid SPIR-V, and with
    // them each of the `expected_entries` table, heap and root bindings has one.
    void checkTranslation(const char* name, const std::vector<uint32_t>& code, uint32_t expected_entries, bool tir)
    {
        for (const bool on : {false, true})
        {
            for (const bool ir : {false, true})
            {
                if (ir && !tir)
                {
                    continue;
                }
                sh::TargetFeatures f = d3d::shaderFeaturesFor(d3d::ShaderTargetFacts::nvidia());
                f.ssbo_offset_entries = on;
                f.compute_ir = ir ? sh::kShaderIrOn : sh::kShaderIrOff;
                std::string err;
                const auto compiled = sh::compileXboxCompute(nativeProgram(code), &err, f);
                if (!compiled)
                {
                    std::fprintf(stderr, "[FAIL] %s (offset entries %d, TIR %d): %s\n", name, on, ir, err.c_str());
                    ++g_failures;
                    continue;
                }
                if (const auto log = sh::validateSpirv(compiled->spirv.words, "vulkan1.3"))
                {
                    std::fprintf(stderr, "[FAIL] %s (offset entries %d, TIR %d): spirv-val:\n%s\n", name, on, ir,
                                 log->c_str());
                    ++g_failures;
                }
                if (ir && !compiled->spirv.tir)
                {
                    std::fprintf(stderr, "[FAIL] %s: not translated through TIR (%s)\n", name,
                                 compiled->spirv.tir_decline.c_str());
                    ++g_failures;
                }
                uint32_t with_entries = 0;
                for (const auto& b : compiled->plan.bindings)
                {
                    const bool from_descriptor =
                        (b.kind == sh::ResourceKind::ssbo_ro || b.kind == sh::ResourceKind::ssbo_rw) &&
                        !b.is_typed_buffer_table && !b.is_bindless_resource_indir && !b.is_address_table &&
                        !b.is_fallback;
                    CHECK(b.offset_entry == (on && from_descriptor));
                    if (b.offset_entry)
                    {
                        ++with_entries;
                        CHECK(b.is_array ? b.uses_heap_typed_table : b.typed_table_slot != UINT32_MAX);
                    }
                }
                if (with_entries != (on ? expected_entries : 0u))
                {
                    std::fprintf(stderr, "[FAIL] %s (offset entries %d, TIR %d): %u bindings with offset entries\n",
                                 name, on, ir, with_entries);
                    for (const auto& b : compiled->plan.bindings)
                    {
                        std::fprintf(stderr, "  binding %u kind %u stride %u dword %u offset %u root %d array %d "
                                     "fallback %d entry %d\n",
                                     b.binding, static_cast<unsigned>(b.kind), b.stride_bytes, b.user_data_dword,
                                     b.table_offset_bytes, b.is_root_descriptor, b.is_array, b.is_fallback,
                                     b.offset_entry);
                    }
                    ++g_failures;
                }
                CHECK(!on || compiled->plan.typedBufferTable() != nullptr);
            }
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
    using FnCreateSrv = void(AME_WINABI*)(void*, void*, const d3d::ShaderResourceViewDesc*, d3d::CpuDescriptorHandle);
    using FnCreateUav =
        void(AME_WINABI*)(void*, void*, void*, const d3d::UnorderedAccessViewDesc*, d3d::CpuDescriptorHandle);
    using FnCreateComputePso = Hr(AME_WINABI*)(void*, const d3d::ComputePipelineStateDesc*, const Guid*, void**);
    using FnCreateFence = Hr(AME_WINABI*)(void*, uint64_t, uint32_t, const Guid*, void**);
    using FnHeapCpu = d3d::CpuDescriptorHandle(AME_WINABI*)(void*);
    using FnHeapGpu = d3d::GpuDescriptorHandle(AME_WINABI*)(void*);
    using FnMap = Hr(AME_WINABI*)(void*, uint32_t, const void*, void**);
    using FnGpuVa = uint64_t(AME_WINABI*)(void*);
    using FnClose = Hr(AME_WINABI*)(void*);
    using FnResetList = Hr(AME_WINABI*)(void*, void*, void*);
    using FnResetAlloc = Hr(AME_WINABI*)(void*);
    using FnSetPso = void(AME_WINABI*)(void*, void*);
    using FnSetHeaps = void(AME_WINABI*)(void*, uint32_t, void* const*);
    using FnSetRootTable = void(AME_WINABI*)(void*, uint32_t, d3d::GpuDescriptorHandle);
    using FnSetRootVa = void(AME_WINABI*)(void*, uint32_t, uint64_t);
    using FnSetRootConsts = void(AME_WINABI*)(void*, uint32_t, uint32_t, const void*, uint32_t);
    using FnDispatch = void(AME_WINABI*)(void*, uint32_t, uint32_t, uint32_t);
    using FnExec = void(AME_WINABI*)(void*, uint32_t, void* const*);
    using FnSignal = Hr(AME_WINABI*)(void*, void*, uint64_t);
    using FnFenceCompleted = uint64_t(AME_WINABI*)(void*);
    using FnUnmap = void(AME_WINABI*)(void*, uint32_t, const void*);

    // Compares the buffer with the expectation, printing the first differing dwords.
    void checkBytes(const char* name, const uint8_t* got, const Memory& want)
    {
        uint32_t bad = 0;
        for (uint32_t at = 0; at < kBufferBytes; at += 4)
        {
            uint32_t x = 0;
            std::memcpy(&x, got + at, 4);
            if (x != want.load(at) && ++bad <= 16)
            {
                std::fprintf(stderr, "[FAIL] %s: +0x%04X = 0x%08X, want 0x%08X\n", name, at, x, want.load(at));
            }
        }
        if (bad != 0)
        {
            std::fprintf(stderr, "[FAIL] %s: %u dwords differ\n", name, bad);
            ++g_failures;
        }
    }

    // Runs both programs on the device against one buffer and compares it with the expectation after each.
    bool runOnDevice(d3d::Device* dev)
    {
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
        void* buf = nullptr;
        const d3d::CommandQueueDesc qd{d3d::kCommandListTypeDirect, 0, 0, 0};
        REQUIRE(vtableFn<FnCreateQueue>(dev, slots::ID3D12Device::CreateCommandQueue)(dev, &qd, &iid_q, &queue) ==
                ame::xbox::kHrOk);
        REQUIRE(vtableFn<FnCreateAlloc>(dev, slots::ID3D12Device::CreateCommandAllocator)(
                    dev, d3d::kCommandListTypeDirect, &iid_a, &alloc) == ame::xbox::kHrOk);
        REQUIRE(vtableFn<FnCreateList>(dev, slots::ID3D12Device::CreateCommandList)(
                    dev, 0, d3d::kCommandListTypeDirect, alloc, nullptr, &iid_l, &list) == ame::xbox::kHrOk);
        REQUIRE(vtableFn<FnCreateFence>(dev, slots::ID3D12Device::CreateFence)(dev, 0, 0, &iid_f, &fence) ==
                ame::xbox::kHrOk);
        const d3d::DescriptorHeapDesc hd{0u /* CBV_SRV_UAV */, kHeapSlots, 1u /* SHADER_VISIBLE */, 0u};
        REQUIRE(vtableFn<FnCreateHeap>(dev, slots::ID3D12Device::CreateDescriptorHeap)(dev, &hd, &iid_h, &heap) ==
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
        const uint64_t align = dev->vk->minStorageBufferAlignment();
        const bool offset_entries = dev->vk->shaderFeatures().ssbo_offset_entries;
        std::printf("%s: storage buffers bound at %llu-byte offsets, offset entries %s\n",
                    dev->vk->deviceName().c_str(), static_cast<unsigned long long>(align),
                    offset_entries ? "on" : "off");
        for (const auto& [what, at] : {std::pair{"src", kSrc}, {"dst", kDst}, {"s44", kS44}, {"s76", kS76},
                                       {"h48", kH48}, {"hraw", kHRaw}, {"root UAV", kRootUav}, {"root SRV", kRootSrv}})
        {
            std::printf("  %-8s at +0x%04X, %llu bytes past an aligned address\n", what, at,
                        static_cast<unsigned long long>((va + at) % align));
        }

        const uint32_t inc = vtableFn<FnIncrement>(dev, slots::ID3D12Device::GetDescriptorHandleIncrementSize)(dev, 0);
        const d3d::CpuDescriptorHandle cpu =
            vtableFn<FnHeapCpu>(heap, slots::ID3D12DescriptorHeap::GetCPUDescriptorHandleForHeapStart)(heap);
        const d3d::GpuDescriptorHandle gpu =
            vtableFn<FnHeapGpu>(heap, slots::ID3D12DescriptorHeap::GetGPUDescriptorHandleForHeapStart)(heap);
        auto at_slot = [&](uint32_t slot) { return d3d::CpuDescriptorHandle{cpu.ptr + uint64_t{slot} * inc}; };
        auto uav = [&](uint32_t slot, uint64_t first, uint32_t num, uint32_t stride) {
            d3d::UnorderedAccessViewDesc ud{};
            ud.format = stride ? 0u : 39u; // R32_TYPELESS for raw views
            ud.view_dimension = 1u;        // BUFFER
            ud.buffer.first_element = first;
            ud.buffer.num_elements = num;
            ud.buffer.structure_byte_stride = stride;
            ud.buffer.flags = stride ? 0u : d3d::kBufferViewFlagRaw;
            vtableFn<FnCreateUav>(dev, slots::ID3D12Device::CreateUnorderedAccessView)(dev, buf, nullptr, &ud,
                                                                                      at_slot(slot));
        };
        uav(kTableSlot + 0, kSrc / 4, kSrcBytes / 4, 0);
        uav(kTableSlot + 1, kDst / 4, kDstBytes / 4, 0);
        uav(kTableSlot + 2, kS44First, kRecords, 44);
        {
            d3d::ShaderResourceViewDesc sd{};
            sd.view_dimension = 1u; // BUFFER
            sd.shader_4_component_mapping = 0x1688u;
            sd.buffer.first_element = kS76First;
            sd.buffer.num_elements = kRecords;
            sd.buffer.structure_byte_stride = 76;
            vtableFn<FnCreateSrv>(dev, slots::ID3D12Device::CreateShaderResourceView)(dev, buf, &sd,
                                                                                     at_slot(kTableSlot + 3));
        }
        uav(kHeapSlot, kH48First, kRecords, 48);
        uav(kHeapSlot + 1, kHRaw / 4, kHRawBytes / 4, 0);

        struct Run
        {
            const char* name;
            std::vector<uint8_t> dxbc;
            Memory want;
            bool needs_offset_entries;
        };
        const Run runs[] = {
            {"program A (loads, stores, out of bounds, s_buffer_load, 32-bit atomic)",
             ame::test::buildComputeDxbc(programA(), rootLayout(), kUserSgprs, kThreads, usedResources()),
             expectA(), false},
            {"program B (64-bit buffer atomic, GLOBAL atomic)",
             ame::test::buildComputeDxbc(programB(), rootLayout(), kUserSgprs, kThreads, usedResources()),
             expectB(), false},
            {"program C (64-bit GLOBAL atomic off a 4-byte aligned root UAV)",
             ame::test::buildComputeDxbc(programC(), rootLayout(), kUserSgprs, kThreads, usedResources()),
             expectC(), true},
        };
        const Memory initial = initialMemory();
        uint64_t fence_value = 0;
        for (const Run& run : runs)
        {
            if (run.needs_offset_entries && !offset_entries)
            {
                // Its 64-bit element would be misaligned in the binding; the Radeon never finished the dispatch.
                std::printf("  %s: skipped without offset entries\n", run.name);
                continue;
            }
            void* pso = nullptr;
            d3d::ComputePipelineStateDesc cd{};
            cd.cs.bytecode = reinterpret_cast<uint64_t>(run.dxbc.data());
            cd.cs.length = run.dxbc.size();
            REQUIRE(vtableFn<FnCreateComputePso>(dev, slots::ID3D12Device::CreateComputePipelineState)(
                        dev, &cd, &iid_p, &pso) == ame::xbox::kHrOk &&
                    pso != nullptr);
            std::memcpy(mapped, initial.bytes.data(), kBufferBytes);

            if (fence_value != 0)
            {
                REQUIRE(vtableFn<FnResetAlloc>(alloc, slots::ID3D12CommandAllocator::Reset)(alloc) ==
                        ame::xbox::kHrOk);
                REQUIRE(vtableFn<FnResetList>(list, slots::ID3D12GraphicsCommandList::Reset)(list, alloc, nullptr) ==
                        ame::xbox::kHrOk);
            }
            void* heaps[1] = {heap};
            vtableFn<FnSetHeaps>(list, slots::ID3D12GraphicsCommandList::SetDescriptorHeaps)(list, 1, heaps);
            vtableFn<FnSetPso>(list, slots::ID3D12GraphicsCommandList::SetPipelineState)(list, pso);
            const uint32_t heap_slot = kHeapSlot;
            vtableFn<FnSetRootConsts>(list, slots::ID3D12GraphicsCommandList::SetComputeRoot32BitConstants)(
                list, kRootConstants, 1, &heap_slot, 0);
            vtableFn<FnSetRootTable>(list, slots::ID3D12GraphicsCommandList::SetComputeRootDescriptorTable)(
                list, kRootTable, d3d::GpuDescriptorHandle{gpu.ptr + uint64_t{kTableSlot} * inc});
            vtableFn<FnSetRootVa>(list, slots::ID3D12GraphicsCommandList::SetComputeRootUnorderedAccessView)(
                list, kRootUavParam, va + kRootUav);
            vtableFn<FnSetRootVa>(list, slots::ID3D12GraphicsCommandList::SetComputeRootShaderResourceView)(
                list, kRootSrvParam, va + kRootSrv);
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
            const int before = g_failures;
            checkBytes(run.name, mapped, run.want);
            std::printf("  %s: %s\n", run.name, g_failures == before ? "buffer as expected" : "MISMATCH");
        }
        vtableFn<FnUnmap>(buf, slots::ID3D12Resource::Unmap)(buf, 0, nullptr);
        return true;
    }
} // namespace

int main()
{
    // Offline: the RTX translation of both programs with and without offset entries. A reads through 4 table V#s,
    // 2 heap V#s (an array binding each) and 2 root descriptors; B through 1 table V# and the root UAV, C through
    // the root UAV.
    checkTranslation("program A", programA(), 8u, true);
    checkTranslation("program B", programB(), 2u, false);
    checkTranslation("program C", programC(), 1u, false);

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
    runOnDevice(static_cast<d3d::Device*>(raw_dev));

    ame::xbox::hleShutdown();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] test_d3d12_ssbo_offsets: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] d3d12_ssbo_offsets: misaligned table, heap and root storage buffers read and wrote the "
                "expected bytes\n");
    return 0;
}

