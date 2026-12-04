// Byte and short buffer stores from many lanes into adjacent bytes of the same dwords: buffer_store_{byte,short}
// [_d16_hi] to a resolved binding, global_store_* through raw addresses (PhysicalStorageBuffer), and 8- and 16-bit
// typed elements (runtime-format buffer_store_format_x through the emitter and TIR, static-format tbuffer_store).
// Each program is translated with native 8- and 16-bit stores (TargetFeatures::narrow_stores) and with the atomic
// and/or pair; both must leave exactly the expected bytes, with stores past NUM_RECORDS dropped. With native
// stores the module must hold no OpAtomicAnd / OpAtomicOr, and every module must pass spirv-val. Skips (77)
// without Vulkan.

#include "common/config.hpp"
#include "shader/compiler.hpp"
#include "shader/resource_tracker.hpp"
#include "shader/spirv_validate.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace
{
    using namespace ame;

    constexpr int kSkip = 77;
    constexpr size_t kBlock = 64 * 1024;
    constexpr uint32_t kGroups = 64;
    constexpr uint32_t kThreads = kGroups * 32; // element e of every thread is unique in [0, kThreads)
    constexpr uint8_t kFill = 0xAB;

    // Untyped layout: bytes at e, shorts at 0x1000 + 2e, an odd-address short pair at 0x2001 + 4e (low half of d)
    // and 0x2003 + 4e (high half, so it ends in the next dword), short_d16_hi at 0x5000 + 2e, byte_d16_hi at
    // 0x6000 + e.
    constexpr uint32_t kShorts = 0x1000;
    constexpr uint32_t kOddShorts = 0x2000;
    constexpr uint32_t kShortsHi = 0x5000;
    constexpr uint32_t kBytesHi = 0x6000;
    constexpr uint32_t kUntypedEnd = 0x7000;
    // Typed layout: r16f float(e) at 2e, r8 unorm (e & 255) / 255 at 0x1000 + e; only elements below kTypedRecords
    // are in bounds.
    constexpr uint32_t kTypedR8 = 0x1000;
    constexpr uint32_t kTypedRecords = 2000;
    constexpr uint32_t kTypedEnd = 0x1800;

    constexpr uint32_t kDataMul = 0x9E3779u;
    constexpr uint32_t kFmtR8Unorm = 1;
    constexpr uint32_t kFmtR16Float = 13;

    // Operand encodings: SGPR n is n, inline integer k is 128 + k, a literal follows the instruction.
    constexpr uint32_t kLit = 255;
    constexpr uint32_t c(uint32_t k) { return 128u + k; }
    constexpr uint32_t sop2(uint32_t op, uint32_t sdst, uint32_t s0, uint32_t s1)
    {
        return 0x80000000u | (op << 23) | (sdst << 16) | (s1 << 8) | s0;
    }
    constexpr uint32_t sopk(uint32_t op, uint32_t sdst, uint32_t imm)
    {
        return 0xB0000000u | (op << 23) | (sdst << 16) | imm;
    }
    constexpr uint32_t vop1(uint32_t op, uint32_t vdst, uint32_t src0)
    {
        return 0x7E000000u | (vdst << 17) | (op << 9) | src0;
    }
    constexpr uint32_t vop2(uint32_t op, uint32_t vdst, uint32_t src0, uint32_t vsrc1)
    {
        return (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
    }
    constexpr uint32_t v(uint32_t n) { return 256u + n; }
    constexpr uint32_t kSAdd = 0x00, kSAnd = 0x0E, kSLshl = 0x1E, kSLshr = 0x20, kSMovk = 0x00;
    constexpr uint32_t kVMulF32 = 0x08, kVMulU24 = 0x0B, kVLshl = 0x1A, kVAdd = 0x25;
    constexpr uint32_t kVCvtF32U32 = 0x06, kVCvtF32Ubyte0 = 0x11;
    constexpr uint32_t kStoreFormatX = 0x04, kStoreByte = 0x18, kStoreByteHi = 0x19, kStoreShort = 0x1A,
                       kStoreShortHi = 0x1B;

    // MUBUF / MTBUF with srsrc s[4r..4r+3]; soffset an SGPR or c(0).
    std::array<uint32_t, 2> mubuf(uint32_t op, uint32_t vdata, uint32_t vaddr, uint32_t r, uint32_t soffset, bool idxen,
                                  bool glc = false)
    {
        return {0xE0000000u | (op << 18) | (glc ? 1u << 14 : 0u) | (idxen ? 1u << 13 : 1u << 12),
                (soffset << 24) | (r << 16) | (vdata << 8) | vaddr};
    }
    std::array<uint32_t, 2> mtbufOffen(uint32_t fmt, uint32_t vdata, uint32_t vaddr, uint32_t r)
    {
        return {0xE8000000u | (fmt << 19) | (kStoreFormatX << 16) | (1u << 12),
                (c(0) << 24) | (r << 16) | (vdata << 8) | vaddr};
    }
    // global_* vdata, vaddr (32-bit offset), s[saddr:saddr+1]
    std::array<uint32_t, 2> global(uint32_t op, uint32_t vdata, uint32_t vaddr, uint32_t saddr)
    {
        return {0xDC000000u | (op << 18) | 0x8000u, (saddr << 16) | (vdata << 8) | vaddr};
    }
    std::array<uint32_t, 2> sLoadX4(uint32_t sdata, uint32_t offset)
    {
        return {0xF4080000u | (sdata << 6), 0xFA000000u | offset};
    }
    constexpr uint32_t kWaitLgkm = 0xBF8CC07Fu;
    constexpr uint32_t kEndpgm = 0xBF810000u;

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

    // v1 = e = 4 * lane + (tgid & 3) + 128 * (tgid >> 2): the four bytes of a dword come from four waves.
    // v2 = d = e * kDataMul, v3 = 2e, v4 = 4e. Uses s[tmp], s[tmp + 1].
    void elementAndData(Code& c_, uint32_t tgid, uint32_t tmp)
    {
        c_ << sop2(kSAnd, tmp, tgid, c(3)) << sop2(kSLshr, tmp + 1, tgid, c(2)) << sop2(kSLshl, tmp + 1, tmp + 1, c(7))
           << sop2(kSAdd, tmp, tmp, tmp + 1) << vop2(kVLshl, 1, c(2), 0) << vop2(kVAdd, 1, tmp, 1)
           << vop2(kVMulU24, 2, kLit, 1) << kDataMul << vop2(kVLshl, 3, c(1), 1) << vop2(kVLshl, 4, c(2), 1);
    }

    // buffer_store_* to the binding of the V# at table + 0; the first byte store is GLC (a coherent binding).
    std::vector<uint32_t> mubufProgram()
    {
        Code p;
        p << sLoadX4(8, 0x00) << kWaitLgkm;
        elementAndData(p, 2, 3);
        p << sopk(kSMovk, 12, kShorts) << sopk(kSMovk, 13, kOddShorts + 1) << sopk(kSMovk, 14, kOddShorts + 3)
          << sopk(kSMovk, 15, kShortsHi) << sopk(kSMovk, 16, kBytesHi);
        p << mubuf(kStoreByte, 2, 1, 2, c(0), false, true) << mubuf(kStoreShort, 2, 3, 2, 12, false)
          << mubuf(kStoreShort, 2, 4, 2, 13, false) << mubuf(kStoreShortHi, 2, 4, 2, 14, false)
          << mubuf(kStoreShortHi, 2, 3, 2, 15, false) << mubuf(kStoreByteHi, 2, 1, 2, 16, false) << kEndpgm;
        return p.w;
    }

    // global_store_* at s[0:1] + offset (raw addresses through the address table).
    std::vector<uint32_t> globalProgram()
    {
        Code p;
        elementAndData(p, 4, 5);
        p << vop2(kVAdd, 5, kLit, 3) << kShorts << vop2(kVAdd, 6, kLit, 4) << (kOddShorts + 1)
          << vop2(kVAdd, 7, kLit, 4) << (kOddShorts + 3) << vop2(kVAdd, 8, kLit, 3) << kShortsHi
          << vop2(kVAdd, 9, kLit, 1) << kBytesHi;
        p << global(kStoreByte, 2, 1, 0) << global(kStoreShort, 2, 5, 0) << global(kStoreShort, 2, 6, 0)
          << global(kStoreShortHi, 2, 7, 0) << global(kStoreShortHi, 2, 8, 0) << global(kStoreByteHi, 2, 9, 0)
          << kEndpgm;
        return p.w;
    }

    // r16f and r8 unorm through the V#s at table + 0x00 / + 0x10: buffer_store_format_x (format from the V#) by
    // element index, or tbuffer_store_format_x (format in the instruction) by byte offset.
    std::vector<uint32_t> typedProgram(bool static_format)
    {
        Code p;
        p << sLoadX4(8, 0x00) << sLoadX4(12, 0x10) << kWaitLgkm;
        elementAndData(p, 2, 3);
        p << vop1(kVCvtF32U32, 2, v(1)) << vop1(kVCvtF32Ubyte0, 5, v(1)) << vop2(kVMulF32, 5, kLit, 5) << 0x3B808081u;
        if (static_format)
        {
            p << mtbufOffen(kFmtR16Float, 2, 3, 2) << mtbufOffen(kFmtR8Unorm, 5, 1, 3);
        }
        else
        {
            p << mubuf(kStoreFormatX, 2, 1, 2, c(0), true) << mubuf(kStoreFormatX, 5, 1, 3, c(0), true);
        }
        p << kEndpgm;
        return p.w;
    }

    uint32_t dataOf(uint32_t e) { return e * kDataMul; }

    uint16_t halfOf(uint32_t e)
    {
        if (e == 0u)
        {
            return 0u;
        }
        const uint32_t exp = 31u - static_cast<uint32_t>(__builtin_clz(e));
        return static_cast<uint16_t>(((exp + 15u) << 10) | ((e << (10u - exp)) & 0x3FFu));
    }

    // The block after a run: kFill where nothing is stored.
    std::vector<uint8_t> expectUntyped(bool narrow)
    {
        std::vector<uint8_t> m(kUntypedEnd, kFill);
        auto put = [&](uint32_t at, uint32_t val, uint32_t bytes) {
            for (uint32_t b = 0; b < bytes; ++b)
            {
                m[at + b] = static_cast<uint8_t>(val >> (8u * b));
            }
        };
        for (uint32_t e = 0; e < kThreads; ++e)
        {
            const uint32_t d = dataOf(e);
            put(e, d, 1);
            put(kShorts + 2u * e, d, 2);
            put(kOddShorts + 4u * e + 1u, d, 2);
            // The hardware's unaligned mode writes both bytes; the atomic pair only reaches the bytes of its own
            // dword, so its high byte (in the next dword) is not modelled.
            put(kOddShorts + 4u * e + 3u, d >> 16, narrow ? 2u : 1u);
            put(kShortsHi + 2u * e, d >> 16, 2);
            put(kBytesHi + e, d >> 16, 1);
        }
        return m;
    }

    std::vector<uint8_t> expectTyped()
    {
        std::vector<uint8_t> m(kTypedEnd, kFill);
        for (uint32_t e = 0; e < kTypedRecords; ++e)
        {
            const uint16_t h = halfOf(e);
            m[2u * e] = static_cast<uint8_t>(h);
            m[2u * e + 1u] = static_cast<uint8_t>(h >> 8);
            m[kTypedR8 + e] = static_cast<uint8_t>(e & 255u);
        }
        return m;
    }

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };

    void encodeVsharp(uint32_t* d, uint64_t va, uint32_t num_records, uint32_t stride, uint32_t fmt)
    {
        d[0] = static_cast<uint32_t>(va);
        d[1] = (static_cast<uint32_t>(va >> 32) & 0xFFFFu) | ((stride & 0x3FFFu) << 16);
        d[2] = num_records;
        d[3] = 4u | (5u << 3) | (6u << 6) | (7u << 9) | ((fmt & 0x7Fu) << 12) | (1u << 24) | (3u << 28);
    }

    uint32_t countOps(const std::vector<uint32_t>& words, std::initializer_list<uint32_t> ops)
    {
        uint32_t n = 0;
        for (size_t i = 5; i < words.size() && (words[i] >> 16) != 0u; i += words[i] >> 16)
        {
            n += std::count(ops.begin(), ops.end(), words[i] & 0xFFFFu) != 0 ? 1u : 0u;
        }
        return n;
    }

    enum class Kind
    {
        mubuf,
        global,
        typed_runtime,
        typed_static,
    };

    struct Harness
    {
        xbox::d3d12::VkBackend& vk;
        std::unique_ptr<uint8_t[], AlignedFree> block{static_cast<uint8_t*>(std::aligned_alloc(kBlock, kBlock))};
        uint64_t va = reinterpret_cast<uint64_t>(block.get());
        std::array<uint32_t, 8> table{};

        // Returns the failures, or -1 when the case could not run (`err` says why).
        int run(const char* name, Kind kind, bool narrow, bool tir, std::string& err)
        {
            shader::NativeProgram program{};
            program.stage = shader::HwStage::cs;
            program.wave32 = true;
            program.threadgroup_size = {32, 1, 1};
            shader::RootLayoutEntry root{};
            if (kind == Kind::global)
            {
                program.compute_pgm_rsrc2 = (4u << 1) | (1u << 7); // s[0:3] constants, s4 TGID
                root.root_type = shader::root_entry::constants;
                root.user_sgprs = 4;
                program.code = globalProgram();
            }
            else
            {
                program.compute_pgm_rsrc2 = (2u << 1) | (1u << 7); // s[0:1] the table, s2 TGID
                root.root_type = shader::root_entry::table;
                root.user_sgprs = 1;
                program.code = kind == Kind::mubuf ? mubufProgram() : typedProgram(kind == Kind::typed_static);
            }
            program.root_layout = {root};
            table.fill(0u);
            if (kind == Kind::mubuf)
            {
                encodeVsharp(&table[0], va, kUntypedEnd, 0, 4);
            }
            else if (kind != Kind::global)
            {
                encodeVsharp(&table[0], va, kTypedRecords * 2u, 2, kFmtR16Float);
                encodeVsharp(&table[4], va + kTypedR8, kTypedRecords, 1, kFmtR8Unorm);
            }

            shader::TargetFeatures features = vk.shaderFeatures();
            features.texel_buffers = false;
            features.narrow_stores = narrow;
            features.compute_ir = tir ? shader::kShaderIrOn : shader::kShaderIrOff;
            auto compiled = shader::compileXboxCompute(program, &err, features);
            if (!compiled)
            {
                return -1;
            }
            const auto& words = compiled->spirv.words;
            int failures = 0;
            if (tir && !compiled->spirv.tir)
            {
                std::fprintf(stderr, "[FAIL] %s: not translated through TIR (%s)\n", name,
                             compiled->spirv.tir_decline.c_str());
                ++failures;
            }
            if (const auto log = shader::validateSpirv(words, "vulkan1.3"))
            {
                std::fprintf(stderr, "[FAIL] %s: spirv-val:\n%s\n", name, log->c_str());
                return failures + 1;
            }
            const uint32_t atomics = countOps(words, {spv::OpAtomicAnd, spv::OpAtomicOr});
            if (narrow ? atomics != 0u : atomics == 0u)
            {
                std::fprintf(stderr, "[FAIL] %s: %u OpAtomicAnd / OpAtomicOr\n", name, atomics);
                ++failures;
            }

            std::memset(block.get(), kFill, kBlock);
            if (!dispatch(*compiled, err))
            {
                return -1;
            }
            const auto want = (kind == Kind::mubuf || kind == Kind::global) ? expectUntyped(narrow) : expectTyped();
            int wrong = 0;
            for (uint32_t at = 0; at < kBlock; ++at)
            {
                const uint8_t w = at < want.size() ? want[at] : kFill;
                const bool unmodelled = !narrow && (kind == Kind::mubuf || kind == Kind::global) &&
                                        at >= kOddShorts + 4u && at < kOddShorts + 4u * kThreads + 4u &&
                                        (at & 3u) == 0u;
                if (block[at] != w && !unmodelled && wrong++ < 6)
                {
                    std::fprintf(stderr, "[FAIL] %s: byte 0x%04X is 0x%02X, expected 0x%02X\n", name, at, block[at], w);
                }
            }
            failures += wrong;
            std::printf("  %s: %s\n", name, failures != 0 ? "FAIL" : "ok");
            return failures;
        }

        bool dispatch(const shader::CompiledCompute& compiled, std::string& err)
        {
            const shader::ResourcePlan& plan = compiled.plan;
            VkDevice dev = vk.device();
            std::vector<VkDescriptorSetLayoutBinding> bindings;
            for (const auto& b : plan.bindings)
            {
                if (b.is_array || (b.kind != shader::ResourceKind::ssbo_rw && b.kind != shader::ResourceKind::ssbo_ro &&
                                   b.kind != shader::ResourceKind::unknown))
                {
                    err = "unexpected binding " + std::to_string(b.binding);
                    return false;
                }
                VkDescriptorSetLayoutBinding lb{};
                lb.binding = b.binding;
                lb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                lb.descriptorCount = 1;
                lb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
                bindings.push_back(lb);
            }
            VkDescriptorSetLayoutCreateInfo sl{};
            sl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            sl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
            sl.bindingCount = static_cast<uint32_t>(bindings.size());
            sl.pBindings = bindings.data();
            VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
            vkCreateDescriptorSetLayout(dev, &sl, nullptr, &set_layout);
            const VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, shader::kComputePushDwords * 4u};
            VkPipelineLayoutCreateInfo pl{};
            pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pl.setLayoutCount = 1;
            pl.pSetLayouts = &set_layout;
            pl.pushConstantRangeCount = 1;
            pl.pPushConstantRanges = &pc;
            VkPipelineLayout layout = VK_NULL_HANDLE;
            vkCreatePipelineLayout(dev, &pl, nullptr, &layout);
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{};
            subgroup.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
            subgroup.requiredSubgroupSize = 32;
            VkShaderCreateInfoEXT si{};
            si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
            si.pNext = &subgroup;
            si.flags = VK_SHADER_CREATE_REQUIRE_FULL_SUBGROUPS_BIT_EXT;
            si.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
            si.codeSize = compiled.spirv.words.size() * sizeof(uint32_t);
            si.pCode = compiled.spirv.words.data();
            si.pName = "main";
            si.setLayoutCount = 1;
            si.pSetLayouts = &set_layout;
            si.pushConstantRangeCount = 1;
            si.pPushConstantRanges = &pc;
            VkShaderEXT shader = VK_NULL_HANDLE;
            auto cleanup = [&] {
                if (shader != VK_NULL_HANDLE)
                {
                    vk.vkDestroyShaderEXT(dev, shader, nullptr);
                }
                vkDestroyPipelineLayout(dev, layout, nullptr);
                vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
            };
            if (vk.createShader(si, compiled.spirv.dispatch_blocks, &shader) != VK_SUCCESS)
            {
                err = "vkCreateShadersEXT failed";
                cleanup();
                return false;
            }

            VkDeviceSize set_size = 0;
            vk.vkGetDescriptorSetLayoutSizeEXT(dev, set_layout, &set_size);
            xbox::d3d12::VkDescriptorArena* arena = vk.acquireArena(std::max<VkDeviceSize>(set_size, 64));
            xbox::d3d12::VkDescriptorArena* data = vk.acquireArena(4096, true);
            if (!arena || !data)
            {
                err = "acquireArena failed";
                cleanup();
                return false;
            }
            using namespace shader::typed_buffer_table_layout;
            std::vector<uint32_t> entries(size_t{std::max(plan.typedTableEntries(), 1u)} * kEntryWords, 0u);
            const VkDeviceSize align = vk.minStorageBufferAlignment();
            auto put = [&](const shader::ResourceBinding& b, VkDeviceAddress address, VkDeviceSize range) {
                VkDeviceSize offset = 0;
                vk.vkGetDescriptorSetLayoutBindingOffsetEXT(dev, set_layout, b.binding, &offset);
                VkDescriptorAddressInfoEXT addr{};
                addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                addr.address = address;
                addr.range = range;
                VkDescriptorGetInfoEXT gi{};
                gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                gi.data.pStorageBuffer = &addr;
                vk.vkGetDescriptorEXT(dev, &gi, vk.descriptorSizes().storage_buffer, arena->mapped + offset);
            };
            bool ok = true;
            for (const auto& b : plan.bindings)
            {
                if (b.is_typed_buffer_table)
                {
                    continue;
                }
                if (b.is_address_table)
                {
                    VkDeviceSize bytes = 0;
                    const auto t = vk.addressTable(&bytes);
                    ok = ok && t.has_value();
                    if (t)
                    {
                        put(b, t->address, bytes);
                    }
                    continue;
                }
                const uint32_t* vs = &table[b.table_offset_bytes / 4];
                const uint64_t base = vs[0] | (uint64_t{vs[1] & 0xFFFFu} << 32);
                const uint32_t range = vs[2]; // raw V#s: NUM_RECORDS is in bytes
                const auto r = vk.resolve(base, range);
                ok = ok && r.has_value();
                if (!r)
                {
                    continue;
                }
                const VkDeviceSize delta = r->address % align;
                if (b.typed_table_slot != UINT32_MAX)
                {
                    uint32_t* e = &entries[size_t{b.typed_table_slot} * kEntryWords];
                    e[0] = vs[1];
                    e[1] = vs[2];
                    e[2] = vs[3];
                    e[3] = static_cast<uint32_t>(delta);
                }
                put(b, r->address - delta, range + delta);
            }
            for (const auto& b : plan.bindings)
            {
                if (b.is_typed_buffer_table)
                {
                    std::memcpy(data->mapped, entries.data(), entries.size() * sizeof(uint32_t));
                    put(b, data->address, entries.size() * sizeof(uint32_t));
                }
            }
            bool done = false;
            if (ok)
            {
                auto& queue = vk.universalQueue();
                {
                    std::lock_guard lock(queue.submit_mutex);
                    VkCommandBuffer cb = vk.beginCommands(queue);
                    VkDescriptorBufferBindingInfoEXT bind{};
                    bind.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
                    bind.address = arena->address;
                    bind.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                                 VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
                    vk.vkCmdBindDescriptorBuffersEXT(cb, 1, &bind);
                    const uint32_t buffer_index = 0;
                    const VkDeviceSize set_offset = 0;
                    vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1,
                                                          &buffer_index, &set_offset);
                    std::array<uint32_t, shader::kComputePushDwords> push{};
                    push[0] = static_cast<uint32_t>(va);
                    push[1] = static_cast<uint32_t>(va >> 32);
                    push[shader::kComputeDispatchLimitOffsetDwords + 0] = UINT32_MAX;
                    push[shader::kComputeDispatchLimitOffsetDwords + 1] = UINT32_MAX;
                    push[shader::kComputeDispatchLimitOffsetDwords + 2] = UINT32_MAX;
                    vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push.data());
                    const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
                    vk.vkCmdBindShadersEXT(cb, 1, &stage, &shader);
                    vkCmdDispatch(cb, kGroups, 1, 1);
                    VkMemoryBarrier barrier{};
                    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                                         &barrier, 0, nullptr, 0, nullptr);
                    vkEndCommandBuffer(cb);
                    vk.submit(queue, {&cb, 1}, {}, {}, {});
                }
                done = vk.waitSubmitted(queue, 5'000'000'000ull);
                err = done ? "" : "the dispatch did not complete";
            }
            else
            {
                err = "cannot resolve a binding";
            }
            vk.releaseArena(arena);
            vk.releaseArena(data);
            cleanup();
            return done;
        }
    };
} // namespace

int main()
{
    std::string err;
    xbox::d3d12::VkConfig config{};
    config.preferred_device = ame::config().vk.device;
    auto vk = xbox::d3d12::VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    if (!vk->supportsSubgroupSize(32))
    {
        std::printf("[SKIP] %s cannot run wave32 programs\n", vk->deviceName().c_str());
        return kSkip;
    }
    Harness h{*vk};
    if (!vk->resolve(h.va, kBlock))
    {
        std::printf("[SKIP] %s cannot import host memory\n", vk->deviceName().c_str());
        return kSkip;
    }
    const bool has_narrow = vk->shaderFeatures().narrow_stores;
    if (!has_narrow)
    {
        std::printf("  %s has no 8- and 16-bit storage: only the atomic pair runs\n", vk->deviceName().c_str());
    }
    struct Case
    {
        const char* name;
        Kind kind;
        bool tir;
    };
    constexpr Case kCases[] = {
        {"buffer_store_byte/short[_d16_hi]", Kind::mubuf, false},
        {"global_store_byte/short[_d16_hi]", Kind::global, false},
        {"buffer_store_format_x r16f/r8", Kind::typed_runtime, false},
        {"buffer_store_format_x r16f/r8 (TIR)", Kind::typed_runtime, true},
        {"tbuffer_store_format_x r16f/r8", Kind::typed_static, false},
    };
    int failures = 0;
    for (const bool narrow : {false, true})
    {
        if (narrow && !has_narrow)
        {
            continue;
        }
        for (const Case& c : kCases)
        {
            const std::string name = std::string(c.name) + (narrow ? ", native" : ", atomic pair");
            const int r = h.run(name.c_str(), c.kind, narrow, c.tir, err);
            if (r < 0)
            {
                std::fprintf(stderr, "[FAIL] %s: %s\n", name.c_str(), err.c_str());
                ++failures;
                continue;
            }
            failures += r;
        }
    }
    vk->waitIdle();
    if (failures)
    {
        return 1;
    }
    std::printf("[PASS] byte and short stores exact on %s\n", vk->deviceName().c_str());
    return 0;
}
