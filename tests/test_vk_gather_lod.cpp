// image_gather4_l / gather4_l_o / gather4 / gather4_b against a model of the hardware gather, through the portable
// fallback (four explicit-LOD samples) and, where the device has it, VK_AMD_texture_gather_bias_lod. The explicit
// LOD program is the title's HiZ occlusion idiom (meshlet and water patch culling): texel-center coordinates
// (i + 0.5) / w on a mip of a texture whose sizes are not powers of two, a clamp-to-border sampler built in SGPRs,
// constant and per-lane offsets. The implicit LOD program minifies by 1, 2, 4 and 8 texels per lane in each quad
// (compute derivative groups), so the hardware reads levels 0-3 where a plain OpImageGather reads level 0.
// Skips (77) without Vulkan.

#include "common/config.hpp"
#include "shader/compiler.hpp"
#include "shader/gfx10_isa.hpp"
#include "shader/resource_tracker.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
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
    constexpr uint32_t kRounds = 16; // input sets per path
    constexpr uint32_t kWidth = 80;
    constexpr uint32_t kHeight = 135; // 135 / 67 / 33: (j + 0.5) * (1 / h) * h - 0.5 rounds below j for some j
    constexpr uint32_t kLevels = 8;
    constexpr uint32_t kOutDwords = 16; // per lane, up to three gathers
    constexpr int32_t kConstOffset[2] = {-2, 2};
    // The title's inline S#: clamp-to-border (transparent black), bilinear, linear mips, max LOD 12.
    constexpr std::array<uint32_t, 4> kSampler = {0x000001B6u, 0x00C00000u, 0x18500000u, 0u};

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };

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

    void encodeRawVsharp(uint32_t* d, uint64_t va, uint32_t bytes)
    {
        d[0] = static_cast<uint32_t>(va);
        d[1] = static_cast<uint32_t>(va >> 32) & 0xFFFFu;
        d[2] = bytes;
        d[3] = (4u | (5u << 3) | (6u << 6) | (7u << 9)) | (4u << 12) | (1u << 24) | (3u << 28);
    }

    // Table (root table at user data 0): 0x00 T# (the test binds its own view), 0x20 input V#, 0x30 output V#.
    // Input per lane: u, v, lod, offset dword.
    const std::vector<uint32_t> kProgram = {
        0xF40C0300u, 0xFA000000u, // s_load_dwordx8 s[12:19], s[0:1], 0x0
        0xF4080500u, 0xFA000020u, // s_load_dwordx4 s[20:23], s[0:1], 0x20
        0xF4080600u, 0xFA000030u, // s_load_dwordx4 s[24:27], s[0:1], 0x30
        0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
        0x34020084u,              // v_lshlrev_b32 v1, 4, v0
        0xE0381000u, 0x80050201u, // buffer_load_dwordx4 v[2:5], v1, s[20:23], 0 offen
        0xBF8C3F70u,              // s_waitcnt vmcnt(0)
        0xBE9F0380u,              // s_mov_b32 s31, 0
        0xBE9E03FFu, 0x18500000u, // s_mov_b32 s30, 0x18500000
        0xBE9D03FFu, 0x00C00000u, // s_mov_b32 s29, 0xc00000
        0xB01C01B6u,              // s_movk_i32 s28, 0x1b6
        0xF1100108u, 0x00E30602u, // image_gather4_l v[6:9], v[2:4], s[12:19], s[28:31] dmask:0x1 dim:2D
        0x7E160302u,              // v_mov_b32 v11, v2
        0x7E180303u,              // v_mov_b32 v12, v3
        0x7E1A0304u,              // v_mov_b32 v13, v4
        0x7E1402FFu, 0x0000023Eu, // v_mov_b32 v10, 0x23e (offset -2, 2)
        0xF1500108u, 0x00E30E0Au, // image_gather4_l_o v[14:17], v[10:13], s[12:19], s[28:31] dmask:0x1 dim:2D
        0x7E2C0305u,              // v_mov_b32 v22, v5
        0x7E2E0302u,              // v_mov_b32 v23, v2
        0x7E300303u,              // v_mov_b32 v24, v3
        0x7E320304u,              // v_mov_b32 v25, v4
        0xF1500108u, 0x00E31216u, // image_gather4_l_o v[18:21], v[22:25], s[12:19], s[28:31] dmask:0x1 dim:2D
        0xBF8C3F70u,              // s_waitcnt vmcnt(0)
        0x34020086u,              // v_lshlrev_b32 v1, 6, v0
        0xE0781000u, 0x80060601u, // buffer_store_dwordx4 v[6:9], v1, s[24:27], 0 offen
        0xE0781010u, 0x80060E01u, // buffer_store_dwordx4 v[14:17], v1, s[24:27], 0 offen offset:16
        0xE0781020u, 0x80061201u, // buffer_store_dwordx4 v[18:21], v1, s[24:27], 0 offen offset:32
        0xBF810000u,              // s_endpgm
    };

    // Input per lane: u, v, unused, bias.
    const std::vector<uint32_t> kImplicitProgram = {
        0xF40C0300u, 0xFA000000u, // s_load_dwordx8 s[12:19], s[0:1], 0x0
        0xF4080500u, 0xFA000020u, // s_load_dwordx4 s[20:23], s[0:1], 0x20
        0xF4080600u, 0xFA000030u, // s_load_dwordx4 s[24:27], s[0:1], 0x30
        0xBF8CC07Fu,              // s_waitcnt lgkmcnt(0)
        0x34020084u,              // v_lshlrev_b32 v1, 4, v0
        0xE0381000u, 0x80050201u, // buffer_load_dwordx4 v[2:5], v1, s[20:23], 0 offen
        0xBF8C3F70u,              // s_waitcnt vmcnt(0)
        0xBE9F0380u,              // s_mov_b32 s31, 0
        0xBE9E03FFu, 0x18500000u, // s_mov_b32 s30, 0x18500000
        0xBE9D03FFu, 0x00C00000u, // s_mov_b32 s29, 0xc00000
        0xB01C01B6u,              // s_movk_i32 s28, 0x1b6
        0xF1000108u, 0x00E30602u, // image_gather4 v[6:9], v[2:3], s[12:19], s[28:31] dmask:0x1 dim:2D
        0x7E140305u,              // v_mov_b32 v10, v5
        0x7E160302u,              // v_mov_b32 v11, v2
        0x7E180303u,              // v_mov_b32 v12, v3
        0xF1140108u, 0x00E30E0Au, // image_gather4_b v[14:17], v[10:12], s[12:19], s[28:31] dmask:0x1 dim:2D
        0xBF8C3F70u,              // s_waitcnt vmcnt(0)
        0x34020086u,              // v_lshlrev_b32 v1, 6, v0
        0xE0781000u, 0x80060601u, // buffer_store_dwordx4 v[6:9], v1, s[24:27], 0 offen
        0xE0781010u, 0x80060E01u, // buffer_store_dwordx4 v[14:17], v1, s[24:27], 0 offen offset:16
        0xBF810000u,              // s_endpgm
    };

    uint32_t levelSize(uint32_t base, uint32_t level) { return std::max(1u, base >> level); }

    float texelValue(uint32_t level, uint32_t x, uint32_t y)
    {
        return static_cast<float>(1u + (level << 16) + (y << 8) + x);
    }

    struct LaneInput
    {
        float u{0.0f};
        float v{0.0f};
        float lod{0.0f}; // implicit program: the bias
        int32_t off[2]{0, 0};
    };

    uint32_t nearestLevel(float lod)
    {
        return static_cast<uint32_t>(std::clamp(std::floor(lod + 0.5f), 0.0f, static_cast<float>(kLevels - 1u)));
    }

    std::vector<LaneInput> laneInputs(uint32_t round)
    {
        std::vector<LaneInput> in;
        // Texel centers as the title computes them: (i + 0.5) * rcp(size).
        auto center = [](uint32_t i, uint32_t size) {
            return (static_cast<float>(i) + 0.5f) * (1.0f / static_cast<float>(size));
        };
        const float lods[] = {0.0f, 1.0f, 2.0f, 3.0f, 0.4f, 0.6f, 1.25f, 1.75f};
        for (uint32_t k = 0; k < kLanes; ++k)
        {
            LaneInput l{};
            l.lod = lods[k % std::size(lods)];
            const uint32_t level = nearestLevel(l.lod);
            const uint32_t w = levelSize(kWidth, level);
            const uint32_t h = levelSize(kHeight, level);
            const uint32_t i = (k * 7u + 3u + round * 31u) % w;
            const uint32_t j = (k * 13u + 5u + round * 17u) % h;
            l.u = center(i, w);
            l.v = center(j, h);
            if (k >= 24u)
            {
                // Off-center, edges and outside the texture (border).
                const float du[] = {0.3f, -0.2f, 0.0f, 0.45f, -0.45f, 0.1f, 0.0f, 0.25f};
                l.u = (static_cast<float>(i) + 0.5f + du[k - 24u]) / static_cast<float>(w);
                l.v = (static_cast<float>(j) + 0.5f - du[k - 24u]) / static_cast<float>(h);
                if (k == 26u)
                {
                    l.u = center(0, w);
                    l.v = center(h - 1u, h);
                }
                if (k == 30u)
                {
                    l.u = -0.5f / static_cast<float>(w);
                    l.v = 1.0f + 0.5f / static_cast<float>(h);
                }
            }
            l.off[0] = static_cast<int32_t>(k % 7u) - 3;
            l.off[1] = static_cast<int32_t>(k % 5u) - 2;
            in.push_back(l);
        }
        return in;
    }

    // Each quad (lanes 4q..4q+3, x then y) covers 2x2 texel centers of level q % 4 from a level-0 point of view, so
    // its derivatives give that LOD; the bias cycles through 0, 1, -1.
    std::vector<LaneInput> implicitInputs(uint32_t round)
    {
        std::vector<LaneInput> in;
        for (uint32_t k = 0; k < kLanes; ++k)
        {
            const uint32_t q = k / 4u;
            const uint32_t level = q % 4u;
            const uint32_t w = levelSize(kWidth, level);
            const uint32_t h = levelSize(kHeight, level);
            const uint32_t i = (q * 5u + round * 3u) % (w - 1u);
            const uint32_t j = (q * 11u + round * 7u) % (h - 1u);
            LaneInput l{};
            l.u = (static_cast<float>(i + (k & 1u)) + 0.5f) / static_cast<float>(w);
            l.v = (static_cast<float>(j + ((k >> 1) & 1u)) + 0.5f) / static_cast<float>(h);
            const float biases[] = {0.0f, 1.0f, -1.0f};
            l.lod = biases[(q + round) % 3u];
            in.push_back(l);
        }
        return in;
    }

    // The quad's LOD from its coarse derivatives (lane 1 - lane 0, lane 2 - lane 0), isotropic.
    float implicitLod(const std::vector<LaneInput>& in, uint32_t k)
    {
        const LaneInput& l0 = in[k & ~3u];
        const double dx = std::fabs(static_cast<double>(in[(k & ~3u) + 1u].u) - l0.u) * kWidth;
        const double dy = std::fabs(static_cast<double>(in[(k & ~3u) + 2u].v) - l0.v) * kHeight;
        return static_cast<float>(std::log2(std::max(dx, dy)));
    }

    // The texture unit's view of a gather: texel space with 8 fractional bits, footprint at floor, offsets added to
    // the footprint, transparent black outside.
    std::array<float, 4> referenceGather(const LaneInput& l, uint32_t level, const int32_t* off)
    {
        const uint32_t w = levelSize(kWidth, level);
        const uint32_t h = levelSize(kHeight, level);
        auto first = [](float c, uint32_t size) {
            const double t = static_cast<double>(c) * size - 0.5;
            return static_cast<int32_t>(std::floor(std::nearbyint(t * 256.0) / 256.0));
        };
        const int32_t i0 = first(l.u, w) + off[0];
        const int32_t j0 = first(l.v, h) + off[1];
        auto tap = [&](int32_t x, int32_t y) {
            if (x < 0 || y < 0 || x >= static_cast<int32_t>(w) || y >= static_cast<int32_t>(h))
            {
                return 0.0f;
            }
            return texelValue(level, static_cast<uint32_t>(x), static_cast<uint32_t>(y));
        };
        return {tap(i0, j0 + 1), tap(i0 + 1, j0 + 1), tap(i0 + 1, j0), tap(i0, j0)};
    }

    struct Harness
    {
        xbox::d3d12::VkBackend& vk;
        Block upload = makeBlock();
        Block input = makeBlock();
        Block out = makeBlock();
        Block typed_table = makeBlock(); // the typed buffer table, for targets with offset entries (NVIDIA)
        std::vector<uint32_t> table = std::vector<uint32_t>(0x40 / 4, 0u);
        VkImage image{VK_NULL_HANDLE};
        VkDeviceMemory image_memory{VK_NULL_HANDLE};
        VkImageView view{VK_NULL_HANDLE};
        VkSampler sampler{VK_NULL_HANDLE};
        std::vector<LaneInput> inputs{};

        ~Harness()
        {
            VkDevice dev = vk.device();
            vkDestroySampler(dev, sampler, nullptr);
            vkDestroyImageView(dev, view, nullptr);
            vkDestroyImage(dev, image, nullptr);
            vkFreeMemory(dev, image_memory, nullptr);
        }

        bool setup(std::string& err)
        {
            for (const Block* b : {&upload, &input, &out})
            {
                if (!vk.resolve(b->va, kBlock))
                {
                    err = "cannot import host memory";
                    return false;
                }
            }
            VkDevice dev = vk.device();
            VkImageCreateInfo ii{};
            ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ii.imageType = VK_IMAGE_TYPE_2D;
            ii.format = VK_FORMAT_R32_SFLOAT;
            ii.extent = {kWidth, kHeight, 1};
            ii.mipLevels = kLevels;
            ii.arrayLayers = 1;
            ii.samples = VK_SAMPLE_COUNT_1_BIT;
            ii.tiling = VK_IMAGE_TILING_OPTIMAL;
            ii.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            if (vkCreateImage(dev, &ii, nullptr, &image) != VK_SUCCESS)
            {
                err = "vkCreateImage failed";
                return false;
            }
            VkMemoryRequirements reqs{};
            vkGetImageMemoryRequirements(dev, image, &reqs);
            const auto type = vk.findMemoryType(reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            VkMemoryAllocateInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            ai.allocationSize = reqs.size;
            ai.memoryTypeIndex = type.value_or(0u);
            if (!type || vkAllocateMemory(dev, &ai, nullptr, &image_memory) != VK_SUCCESS ||
                vkBindImageMemory(dev, image, image_memory, 0) != VK_SUCCESS)
            {
                err = "image memory allocation failed";
                return false;
            }
            VkImageViewCreateInfo vi{};
            vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            vi.image = image;
            vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
            vi.format = ii.format;
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, kLevels, 0, 1};
            if (vkCreateImageView(dev, &vi, nullptr, &view) != VK_SUCCESS)
            {
                err = "vkCreateImageView failed";
                return false;
            }
            VkSamplerReductionModeCreateInfo reduction{};
            const VkSamplerCreateInfo si = xbox::d3d12::samplerInfoFromDescriptor(kSampler.data(), reduction);
            if (vkCreateSampler(dev, &si, nullptr, &sampler) != VK_SUCCESS)
            {
                err = "vkCreateSampler failed";
                return false;
            }

            std::vector<VkBufferImageCopy> copies;
            size_t at = 0;
            float* texels = reinterpret_cast<float*>(upload.mem.get());
            for (uint32_t level = 0; level < kLevels; ++level)
            {
                const uint32_t w = levelSize(kWidth, level);
                const uint32_t h = levelSize(kHeight, level);
                VkBufferImageCopy c{};
                c.bufferOffset = at * sizeof(float);
                c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
                c.imageExtent = {w, h, 1};
                for (uint32_t y = 0; y < h; ++y)
                {
                    for (uint32_t x = 0; x < w; ++x)
                    {
                        texels[at++] = texelValue(level, x, y);
                    }
                }
                copies.push_back(c);
            }
            const auto src = vk.resolve(upload.va, kBlock);
            for (auto& c : copies)
            {
                c.bufferOffset += src->offset;
            }
            auto& queue = vk.universalQueue();
            {
                std::lock_guard lock(queue.submit_mutex);
                VkCommandBuffer cb = vk.beginCommands(queue);
                VkImageMemoryBarrier b{};
                b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = image;
                b.subresourceRange = vi.subresourceRange;
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                     nullptr, 0, nullptr, 1, &b);
                vkCmdCopyBufferToImage(cb, src->buffer, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       static_cast<uint32_t>(copies.size()), copies.data());
                b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0,
                                     nullptr, 0, nullptr, 1, &b);
                vkEndCommandBuffer(cb);
                vk.submit(queue, {&cb, 1}, {}, {}, {});
            }
            if (!vk.waitSubmitted(queue, 5'000'000'000ull))
            {
                err = "the upload did not complete";
                return false;
            }

            encodeRawVsharp(&table[8], input.va, kLanes * 16u);
            encodeRawVsharp(&table[12], out.va, kLanes * kOutDwords * 4u);
            return true;
        }

        // Returns the failures, or -1 on a setup error.
        int run(bool implicit, bool amd_gather_lod, std::string& err)
        {
            shader::NativeProgram program{};
            program.stage = shader::HwStage::cs;
            program.wave32 = true;
            program.threadgroup_size = {kLanes, 1, 1};
            program.compute_pgm_rsrc2 = (2u << 1) | (1u << 7); // 2 user SGPRs (the table address), TGID_X_EN
            shader::RootLayoutEntry table_entry{};
            table_entry.root_type = shader::root_entry::table;
            table_entry.user_sgprs = 1;
            program.root_layout = {table_entry};
            program.code = implicit ? kImplicitProgram : kProgram;
            shader::TargetFeatures features = vk.shaderFeatures();
            features.gather_bias_lod_amd = amd_gather_lod;
            auto compiled = shader::compileXboxProgram(program, &err, features);
            auto decoded = shader::gfx10::decodeProgram(program.code, &err);
            if (!compiled || !decoded)
            {
                return -1;
            }
            // The plan as the runtime binds it on this target (with storage buffer offset entries on NVIDIA).
            auto plan = shader::analyzeResources(*decoded, program.root_layout, {}, program.compute_pgm_rsrc2);
            shader::lowerPlanForTarget(plan, features);
            const char* path = amd_gather_lod ? "VK_AMD_texture_gather_bias_lod" : "fallback";
            int failures = 0;
            for (uint32_t round = 0; round < kRounds; ++round)
            {
                inputs = implicit ? implicitInputs(round) : laneInputs(round);
                for (uint32_t k = 0; k < kLanes; ++k)
                {
                    const LaneInput& l = inputs[k];
                    uint32_t* d = reinterpret_cast<uint32_t*>(input.mem.get()) + k * 4u;
                    std::memcpy(&d[0], &l.u, 4);
                    std::memcpy(&d[1], &l.v, 4);
                    std::memcpy(&d[implicit ? 3 : 2], &l.lod, 4);
                    if (!implicit)
                    {
                        d[3] = (static_cast<uint32_t>(l.off[0]) & 0x3Fu) |
                               ((static_cast<uint32_t>(l.off[1]) & 0x3Fu) << 8);
                    }
                }
                std::memset(out.mem.get(), 0xCD, kBlock);
                if (!dispatch(*compiled, plan, err))
                {
                    return -1;
                }
                failures += check(implicit, path, failures);
            }
            if (failures != 0)
            {
                std::fprintf(stderr, "[FAIL] %s %s LOD: %d of %u gathers differ\n", path,
                             implicit ? "implicit" : "explicit", failures, kRounds * kLanes * (implicit ? 2u : 3u));
            }
            return failures;
        }

        bool dispatch(const shader::CompiledSpirv& compiled, const shader::ResourcePlan& plan, std::string& err)
        {
            VkDevice dev = vk.device();
            std::vector<VkDescriptorSetLayoutBinding> bindings;
            for (const auto& b : plan.bindings)
            {
                VkDescriptorSetLayoutBinding lb{};
                lb.binding = b.binding;
                lb.descriptorType = b.kind == shader::ResourceKind::sampled_image ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE
                                    : b.kind == shader::ResourceKind::sampler     ? VK_DESCRIPTOR_TYPE_SAMPLER
                                                                                  : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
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
                vkDestroyPipelineLayout(dev, layout, nullptr);
                vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
                return false;
            }

            VkDeviceSize set_size = 0;
            vk.vkGetDescriptorSetLayoutSizeEXT(dev, set_layout, &set_size);
            xbox::d3d12::VkDescriptorArena* arena = vk.acquireArena(set_size);
            bool ok = arena != nullptr;
            const VkDeviceSize align = vk.minStorageBufferAlignment();
            for (const auto& b : plan.bindings)
            {
                if (!ok)
                {
                    break;
                }
                VkDeviceSize offset = 0;
                vk.vkGetDescriptorSetLayoutBindingOffsetEXT(dev, set_layout, b.binding, &offset);
                VkDescriptorGetInfoEXT gi{};
                gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                VkDescriptorImageInfo image_info{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                VkDescriptorAddressInfoEXT addr{};
                size_t size = 0;
                if (b.kind == shader::ResourceKind::sampled_image)
                {
                    gi.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                    gi.data.pSampledImage = &image_info;
                    size = vk.descriptorSizes().sampled_image;
                }
                else if (b.kind == shader::ResourceKind::sampler)
                {
                    if (!b.has_inline_desc || !std::equal(kSampler.begin(), kSampler.end(), b.inline_desc.begin()))
                    {
                        err = "the sampler binding does not carry the program's S#";
                        ok = false;
                        break;
                    }
                    gi.type = VK_DESCRIPTOR_TYPE_SAMPLER;
                    gi.data.pSampler = &sampler;
                    size = vk.descriptorSizes().sampler;
                }
                else if (b.is_typed_buffer_table)
                {
                    const auto r = vk.resolve(typed_table.va, kBlock);
                    if (!r)
                    {
                        err = "resolve failed";
                        ok = false;
                        break;
                    }
                    addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                    addr.address = r->address;
                    addr.range = kBlock;
                    gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    gi.data.pStorageBuffer = &addr;
                    size = vk.descriptorSizes().storage_buffer;
                }
                else
                {
                    const uint32_t* v = &table[b.table_offset_bytes / 4u];
                    const uint64_t va = v[0] | (uint64_t{v[1] & 0xFFFFu} << 32);
                    const auto r = vk.resolve(va, v[2]);
                    if (!r)
                    {
                        err = "resolve failed";
                        ok = false;
                        break;
                    }
                    const VkDeviceSize delta = r->address % align;
                    if (b.offset_entry)
                    {
                        // V# words 1-3 and the bytes the binding starts below the V# base.
                        uint32_t* entry = reinterpret_cast<uint32_t*>(typed_table.mem.get()) +
                                          b.typed_table_slot * shader::typed_buffer_table_layout::kEntryWords;
                        std::copy_n(v + 1, 3, entry);
                        entry[3] = static_cast<uint32_t>(delta);
                    }
                    addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                    addr.address = r->address - delta;
                    addr.range = v[2] + delta;
                    gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    gi.data.pStorageBuffer = &addr;
                    size = vk.descriptorSizes().storage_buffer;
                }
                vk.vkGetDescriptorEXT(dev, &gi, size, arena->mapped + offset);
            }

            auto& queue = vk.universalQueue();
            if (ok)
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
                std::array<uint32_t, shader::kComputePushDwords> push{};
                const uint64_t table_va = reinterpret_cast<uint64_t>(table.data());
                push[0] = static_cast<uint32_t>(table_va);
                push[1] = static_cast<uint32_t>(table_va >> 32);
                push[shader::kComputeDispatchLimitOffsetDwords + 0] = UINT32_MAX;
                push[shader::kComputeDispatchLimitOffsetDwords + 1] = UINT32_MAX;
                push[shader::kComputeDispatchLimitOffsetDwords + 2] = UINT32_MAX;
                vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), push.data());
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
            const bool done = ok && vk.waitSubmitted(queue, 5'000'000'000ull);
            if (arena != nullptr)
            {
                vk.releaseArena(arena);
            }
            vk.vkDestroyShaderEXT(dev, shader, nullptr);
            vkDestroyPipelineLayout(dev, layout, nullptr);
            vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
            if (ok && !done)
            {
                err = "the dispatch did not complete";
            }
            return done;
        }

        // `reported`: failures already printed by earlier rounds.
        int check(bool implicit, const char* path, int reported)
        {
            int failures = 0;
            const char* explicit_names[3] = {"gather4_l", "gather4_l_o (constant)", "gather4_l_o (per lane)"};
            const char* implicit_names[2] = {"gather4", "gather4_b"};
            const char* const* names = implicit ? implicit_names : explicit_names;
            for (uint32_t k = 0; k < kLanes; ++k)
            {
                const LaneInput& l = inputs[k];
                const int32_t none[2] = {0, 0};
                const int32_t* offsets[3] = {none, kConstOffset, l.off};
                for (uint32_t g = 0; g < (implicit ? 2u : 3u); ++g)
                {
                    const uint32_t level = !implicit ? nearestLevel(l.lod)
                                           : g == 0u ? nearestLevel(implicitLod(inputs, k))
                                                     : nearestLevel(implicitLod(inputs, k) + l.lod);
                    const auto want = referenceGather(l, level, implicit ? none : offsets[g]);
                    float got[4];
                    std::memcpy(got, out.mem.get() + (size_t{k} * kOutDwords + g * 4u) * 4u, sizeof(got));
                    if (std::memcmp(got, want.data(), sizeof(got)) != 0 && reported + failures++ < 12)
                    {
                        std::fprintf(stderr,
                                     "[FAIL] %s lane %u %s (u %.9g v %.9g %s %g, level %u): got %g %g %g %g, "
                                     "expected %g %g %g %g\n",
                                     path, k, names[g], l.u, l.v, implicit ? "bias" : "lod", l.lod, level, got[0],
                                     got[1], got[2], got[3], want[0], want[1], want[2], want[3]);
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
    int failures = 0;
    {
        Harness h{*vk};
        if (!h.setup(err))
        {
            std::printf("[SKIP] %s: %s\n", vk->deviceName().c_str(), err.c_str());
            return kSkip;
        }
        std::vector<bool> paths{false};
        if (vk->shaderFeatures().gather_bias_lod_amd)
        {
            paths.push_back(true);
        }
        for (const bool implicit : {false, true})
        {
            for (const bool amd : paths)
            {
                const int r = h.run(implicit, amd, err);
                if (r < 0)
                {
                    std::fprintf(stderr, "[FAIL] %s %s LOD: %s\n", amd ? "VK_AMD_texture_gather_bias_lod" : "fallback",
                                 implicit ? "implicit" : "explicit", err.c_str());
                    ++failures;
                    continue;
                }
                failures += r;
            }
        }
        vk->waitIdle();
    }
    if (failures)
    {
        return 1;
    }
    std::printf("[PASS] gather4_l / gather4_l_o / gather4 / gather4_b match the hardware gather model on %s\n",
                vk->deviceName().c_str());
    return 0;
}
