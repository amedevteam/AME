// Runtime-format typed buffers without texel buffers (lowerTypedBuffersToStorage) against the static MTBUF
// path. Each D3D12 typed-view format is loaded and stored with buffer_* and tbuffer_* format ops; both must
// agree up to the V# swizzle. Lanes past NUM_RECORDS read 0 and drop stores; unaligned V# bases must work.
// Skips (77) without Vulkan.

#include "shader/compiler.hpp"
#include "shader/gfx10_isa.hpp"
#include "shader/resource_tracker.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace
{
    using namespace ame;

    constexpr int kSkip = 77;
    constexpr size_t kBlock = 64 * 1024;
    constexpr uint32_t kLanes = 32;
    constexpr uint32_t kInBounds = 24; // NUM_RECORDS of the runtime-format V#s
    constexpr uint32_t kMisalign = 4;  // byte offset of the runtime-format V# bases from an aligned address

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };

    struct FormatCase
    {
        uint32_t fmt;   // GFX10 BUF_FMT
        uint32_t bytes; // element size
        bool is_float;
        bool storable; // the static path can encode it
    };

    // shader::typed_buffer_table_layout::kFormats (the GFX10 formats of d3d12_xs typed buffer views), in order.
    constexpr FormatCase kFormats[] = {
        {1, 1, true, true},    {2, 1, true, true},    {5, 1, false, true},   {6, 1, false, true},
        {7, 2, true, true},    {8, 2, true, true},    {11, 2, false, true},  {12, 2, false, true},
        {13, 2, true, true},   {14, 2, true, true},   {15, 2, true, true},   {18, 2, false, true},
        {19, 2, false, true},  {20, 4, false, true},  {21, 4, false, true},  {22, 4, true, true},
        {23, 4, true, true},   {24, 4, true, true},   {27, 4, false, true},  {28, 4, false, true},
        {29, 4, true, true},   {36, 4, true, false},  {50, 4, true, true},   {54, 4, false, true},
        {56, 4, true, true},   {57, 4, true, true},   {60, 4, false, true},  {61, 4, false, true},
        {62, 8, false, true},  {63, 8, false, true},  {64, 8, true, true},   {65, 8, true, true},
        {66, 8, true, true},   {69, 8, false, true},  {70, 8, false, true},  {71, 8, true, true},
        {72, 12, false, true}, {73, 12, false, true}, {74, 12, true, true},  {75, 16, false, true},
        {76, 16, false, true}, {77, 16, true, true},
    };
    static_assert(std::size(kFormats) == std::size(shader::typed_buffer_table_layout::kFormats));

    // DST_SEL of the runtime-format load: X <- W, Y <- Z, Z <- 1, W <- 0.
    constexpr uint32_t kSwizzle = 7u | (6u << 3) | (1u << 6) | (0u << 9);
    constexpr uint32_t kIdentity = 4u | (5u << 3) | (6u << 6) | (7u << 9);

    void encodeVsharp(uint32_t* d, uint64_t va, uint32_t num_records, uint32_t stride, uint32_t fmt, uint32_t dst_sel,
                       bool raw)
    {
        d[0] = static_cast<uint32_t>(va);
        d[1] = (static_cast<uint32_t>(va >> 32) & 0xFFFFu) | ((stride & 0x3FFFu) << 16);
        d[2] = num_records;
        d[3] = dst_sel | ((fmt & 0x7Fu) << 12) | (1u << 24) | ((raw ? 3u : 0u) << 28);
    }

    // Table layout (root table at user data 0): 0x00 runtime-format source; 0x10 raw output; 0x20 runtime-format
    // store target; 0x30 static store target; 0x40 static source.
    std::vector<uint32_t> programCode(const FormatCase& f)
    {
        auto s_load = [](uint32_t sdata, uint32_t offset) {
            return std::vector<uint32_t>{0xF4080000u | (sdata << 6), 0xFA000000u | offset};
        };
        std::vector<uint32_t> code;
        for (const auto& [sd, off] : {std::pair{8u, 0x00u}, {12u, 0x10u}, {16u, 0x20u}, {20u, 0x30u}, {24u, 0x40u}})
        {
            const auto w = s_load(sd, off);
            code.insert(code.end(), w.begin(), w.end());
        }
        // The static-path V#s are aligned; their instructions add the runtime V#s' misalignment as an offset.
        const uint32_t tbuf_load = 0xE8000000u | (f.fmt << 19) | (3u << 16) | 0x1000u | kMisalign;
        const uint32_t tbuf_store = 0xE8000000u | (f.fmt << 19) | (7u << 16) | 0x1000u | kMisalign;
        code.insert(code.end(), {
            0xBF8CC07Fu,               // s_waitcnt lgkmcnt(0)
            0x16020080u | f.bytes,     // v_mul_u32_u24 v1, bytes, v0
            0x34140085u,               // v_lshlrev_b32 v10, 5, v0
            0xE00C1000u, 0x80020201u,  // buffer_load_format_xyzw v[2:5], v1, s[8:11], 0 offen
            tbuf_load, 0x80060601u,    // tbuffer_load_format_xyzw v[6:9], v1, s[24:27], 0 offen offset:4
            0xBF8C3F70u,               // s_waitcnt vmcnt(0)
            0xE0781000u, 0x8003020Au,  // buffer_store_dwordx4 v[2:5], v10, s[12:15], 0 offen
            0xE0781010u, 0x8003060Au,  // buffer_store_dwordx4 v[6:9], v10, s[12:15], 0 offen offset:16
        });
        if (f.storable)
        {
            code.insert(code.end(), {
                0xE01C1000u, 0x80040601u, // buffer_store_format_xyzw v[6:9], v1, s[16:19], 0 offen
                tbuf_store, 0x80050601u,  // tbuffer_store_format_xyzw v[6:9], v1, s[20:23], 0 offen offset:4
            });
        }
        code.push_back(0xBF810000u); // s_endpgm
        return code;
    }

    int failFormatList()
    {
        std::fprintf(stderr, "[FAIL] kFormats differs from shader::typed_buffer_table_layout::kFormats\n");
        return 1;
    }

    struct Block
    {
        std::unique_ptr<uint8_t[], AlignedFree> mem;
        uint64_t va{0};
    };

    Block makeBlock()
    {
        Block b{std::unique_ptr<uint8_t[], AlignedFree>(static_cast<uint8_t*>(std::aligned_alloc(kBlock, kBlock)))};
        b.va = reinterpret_cast<uint64_t>(b.mem.get());
        return b;
    }

    struct Harness
    {
        xbox::d3d12::VkBackend& vk;
        Block src = makeBlock();
        Block out = makeBlock();
        Block dst_runtime = makeBlock();
        Block dst_static = makeBlock();
        std::vector<uint32_t> table = std::vector<uint32_t>(0x50 / 4, 0u);

        bool import()
        {
            for (const Block* b : {&src, &out, &dst_runtime, &dst_static})
            {
                if (!vk.resolve(b->va, kBlock))
                {
                    return false;
                }
            }
            return true;
        }

        // One program per format; returns the failures (or -1 on a setup error, -2 on skipped translation).
        int run(const FormatCase& f, std::string& err)
        {
            for (uint32_t i = 0; i < kBlock; ++i)
            {
                src.mem[i] = static_cast<uint8_t>((i * 0x9E3779B1u) >> 13 ^ i * 7u);
            }
            std::memset(out.mem.get(), 0xCD, kBlock);
            std::memset(dst_runtime.mem.get(), 0xAB, kBlock);
            std::memset(dst_static.mem.get(), 0xAB, kBlock);
            encodeVsharp(&table[0], src.va + kMisalign, kInBounds * f.bytes, f.bytes, f.fmt, kSwizzle, true);
            encodeVsharp(&table[4], out.va, kLanes * 32, 0, 0, kIdentity, true);
            encodeVsharp(&table[8], dst_runtime.va + kMisalign, kInBounds * f.bytes, f.bytes, f.fmt, kIdentity, true);
            encodeVsharp(&table[12], dst_static.va, kLanes * f.bytes + 16, f.bytes, f.fmt, kIdentity, true);
            encodeVsharp(&table[16], src.va, kLanes * f.bytes + 16, f.bytes, f.fmt, kIdentity, true);

            shader::NativeProgram program{};
            program.stage = shader::HwStage::cs;
            program.wave32 = true;
            program.threadgroup_size = {kLanes, 1, 1};
            program.compute_pgm_rsrc2 = (2u << 1) | (1u << 7); // 2 user SGPRs (the table address), TGID_X_EN
            shader::RootLayoutEntry table_entry{};
            table_entry.root_type = shader::root_entry::table;
            table_entry.user_sgprs = 1;
            program.root_layout = {table_entry};
            program.code = programCode(f);
            shader::TargetFeatures features = vk.shaderFeatures();
            features.texel_buffers = false;
            auto compiled = shader::compileXboxProgram(program, &err, features);
            auto decoded = shader::gfx10::decodeProgram(program.code, &err);
            if (!compiled || !decoded)
            {
                return -1;
            }
            auto plan = shader::analyzeResources(*decoded, program.root_layout, {}, program.compute_pgm_rsrc2);
            shader::lowerTypedBuffersToStorage(plan);
            if (plan.typedBufferTable() == nullptr)
            {
                err = "no typed buffer table in the plan";
                return -1;
            }
            return dispatch(f, *compiled, plan, err);
        }

        int dispatch(const FormatCase& f, const shader::CompiledSpirv& compiled, const shader::ResourcePlan& plan,
                     std::string& err)
        {
            VkDevice dev = vk.device();
            std::vector<VkDescriptorSetLayoutBinding> bindings;
            for (const auto& b : plan.bindings)
            {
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
            const VkPushConstantRange pc{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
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
            si.codeSize = compiled.words.size() * sizeof(uint32_t);
            si.pCode = compiled.words.data();
            si.pName = "main";
            si.setLayoutCount = 1;
            si.pSetLayouts = &set_layout;
            si.pushConstantRangeCount = 1;
            si.pPushConstantRanges = &pc;
            VkShaderEXT shader = VK_NULL_HANDLE;
            if (vk.createShader(si, compiled.dispatch_blocks, &shader) != VK_SUCCESS)
            {
                err = "vkCreateShadersEXT failed";
                return -1;
            }

            VkDeviceSize set_size = 0;
            vk.vkGetDescriptorSetLayoutSizeEXT(dev, set_layout, &set_size);
            xbox::d3d12::VkDescriptorArena* arena = vk.acquireArena(set_size);
            xbox::d3d12::VkDescriptorArena* data = vk.acquireArena(4096, true);
            if (!arena || !data)
            {
                err = "acquire_arena failed";
                return -1;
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
            const shader::ResourceBinding* table_binding = nullptr;
            for (const auto& b : plan.bindings)
            {
                if (b.is_typed_buffer_table)
                {
                    table_binding = &b;
                    continue;
                }
                const uint32_t* v = &table[b.table_offset_bytes / 4];
                const uint64_t va = v[0] | (uint64_t{v[1] & 0xFFFFu} << 32);
                const auto r = vk.resolve(va, v[2]);
                if (!r)
                {
                    err = "resolve failed";
                    return -1;
                }
                const VkDeviceSize delta = r->address % align;
                if (b.typed_table_slot != UINT32_MAX)
                {
                    uint32_t* e = &entries[size_t{b.typed_table_slot} * kEntryWords];
                    e[0] = v[1];
                    e[1] = v[2];
                    e[2] = v[3];
                    e[3] = static_cast<uint32_t>(delta);
                }
                put(b, r->address - delta, v[2] + delta);
            }
            std::memcpy(data->mapped, entries.data(), entries.size() * sizeof(uint32_t));
            put(*table_binding, data->address, entries.size() * sizeof(uint32_t));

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
                vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &buffer_index,
                                                      &set_offset);
                const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
                vk.vkCmdBindShadersEXT(cb, 1, &stage, &shader);
                vkCmdDispatch(cb, 1, 1, 1);
                VkMemoryBarrier barrier{};
                barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier,
                                     0, nullptr, 0, nullptr);
                vkEndCommandBuffer(cb);
                vk.submit(queue, {&cb, 1}, {}, {}, {});
            }
            const bool done = vk.waitSubmitted(queue, 5'000'000'000ull);
            vk.releaseArena(arena);
            vk.releaseArena(data);
            vk.vkDestroyShaderEXT(dev, shader, nullptr);
            vkDestroyPipelineLayout(dev, layout, nullptr);
            vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
            if (!done)
            {
                err = "the dispatch did not complete";
                return -1;
            }
            return check(f);
        }

        int check(const FormatCase& f)
        {
            int failures = 0;
            auto report = [&](const char* what, uint32_t lane, uint32_t k, uint32_t got, uint32_t want) {
                if (failures++ < 6)
                {
                    std::fprintf(stderr, "[FAIL] format %u lane %u %s %u: 0x%08X, expected 0x%08X\n", f.fmt, lane, what, k,
                                 got, want);
                }
            };
            const uint32_t one = f.is_float ? 0x3F800000u : 1u;
            bool loaded = false;
            for (uint32_t lane = 0; lane < kLanes; ++lane)
            {
                uint32_t x = 0;
                std::memcpy(&x, &out.mem[lane * 32 + 16], 4);
                loaded = loaded || (x != 0u && x != 0xCDCDCDCDu);
            }
            if (!loaded)
            {
                report("static load (all lanes)", 0, 0, 0, 1);
            }
            for (uint32_t lane = 0; lane < kLanes; ++lane)
            {
                uint32_t rt[4];
                uint32_t st[4];
                std::memcpy(rt, &out.mem[lane * 32], 16);
                std::memcpy(st, &out.mem[lane * 32 + 16], 16);
                const bool in = lane < kInBounds;
                const uint32_t want[4] = {in ? st[3] : 0u, in ? st[2] : 0u, in ? one : 0u, 0u};
                for (uint32_t k = 0; k < 4; ++k)
                {
                    if (rt[k] != want[k])
                    {
                        report("load channel", lane, k, rt[k], want[k]);
                    }
                }
                if (!f.storable)
                {
                    continue;
                }
                for (uint32_t b = 0; b < f.bytes; ++b)
                {
                    const size_t at = kMisalign + lane * f.bytes + b;
                    const uint8_t want_byte = in ? dst_static.mem[at] : 0xABu;
                    if (dst_runtime.mem[at] != want_byte)
                    {
                        report("store byte", lane, b, dst_runtime.mem[at], want_byte);
                    }
                }
            }
            return failures;
        }
    };
} // namespace

int main()
{
    std::string err;
    xbox::d3d12::VkConfig config{};
    if (const char* device = std::getenv("AME_VK_DEVICE"))
    {
        config.preferred_device = device;
    }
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
    if (!h.import())
    {
        std::printf("[SKIP] %s cannot import host memory\n", vk->deviceName().c_str());
        return kSkip;
    }
    int failures = 0;
    for (size_t i = 0; i < std::size(kFormats); ++i)
    {
        if (kFormats[i].fmt != shader::typed_buffer_table_layout::kFormats[i])
        {
            return failFormatList();
        }
    }
    for (const auto& f : kFormats)
    {
        const int r = h.run(f, err);
        if (r < 0)
        {
            std::fprintf(stderr, "[FAIL] format %u: %s\n", f.fmt, err.c_str());
            ++failures;
            continue;
        }
        failures += r;
    }
    vk->waitIdle();
    if (failures)
    {
        return 1;
    }
    std::printf("[PASS] %zu typed buffer formats as storage buffers match the static-format path on %s\n",
                std::size(kFormats), vk->deviceName().c_str());
    return 0;
}
