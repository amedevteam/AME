#include "apps/dev/replay_bink.hpp"

#include "apps/dev/shader_archive.hpp"
#include "common/config.hpp"
#include "shader/dxbc.hpp"
#include "shader/graphics.hpp"
#include "shader/xbox_container.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <spirv-tools/libspirv.hpp>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ame::dev
{
    namespace
    {
        namespace d3d = xbox::d3d12;

        constexpr uint32_t kWidth = 3840; // render target and luma plane
        constexpr uint32_t kHeight = 2160;
        constexpr uint32_t kChromaWidth = kWidth / 2;
        constexpr uint32_t kChromaHeight = kHeight / 2;

        // PS_BinkNoAlpha's constant buffer (t2 r3) as the intro binds it: the YUV->RGB matrix, offsets and scales;
        // dword 28 = 0 leaves the 3D LUT out.
        constexpr std::array<uint32_t, 48> kPsConstants = {
            0x3fb374bc, 0xbf36d1e1, 0x00000000, 0x00000000, 0x00000000, 0xbeb0331e, 0x3fe2d0e5, 0x00000000,
            0xbf3428e5, 0x3f07fdb6, 0xbf63b49a, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x00000000,
            0xbf36d1e1, 0x00000000, 0x00000000, 0x00000000, 0x3fb374bc, 0xbeb0331e, 0x3f800000, 0x3f800000,
            0x3f7fffff, 0x3f800000, 0x3f7fffff, 0x3f800000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x3f800000, 0x00000000, 0x00000000, 0x00000000,
            0x8168dc60, 0x00100000, 0x00000060, 0x0002403c, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        };

        // The intro's VS output interface (param0 = vertex colour, param1 = luma uv and chroma uv) for a
        // full-screen strip of four vertices: attr0 = (1, 1, 1, 1), attr1 = (u, v, u, v).
        constexpr const char* kVertexShader = R"(
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint Vertex %main "main" %vid %pos %param0 %param1
               OpDecorate %vid BuiltIn VertexIndex
               OpDecorate %pos BuiltIn Position
               OpDecorate %param0 Location 0
               OpDecorate %param1 Location 1
       %void = OpTypeVoid
         %fn = OpTypeFunction %void
        %int = OpTypeInt 32 1
      %float = OpTypeFloat 32
       %vec4 = OpTypeVector %float 4
     %in_int = OpTypePointer Input %int
   %out_vec4 = OpTypePointer Output %vec4
        %vid = OpVariable %in_int Input
        %pos = OpVariable %out_vec4 Output
     %param0 = OpVariable %out_vec4 Output
     %param1 = OpVariable %out_vec4 Output
      %int_1 = OpConstant %int 1
    %float_0 = OpConstant %float 0
    %float_1 = OpConstant %float 1
    %float_2 = OpConstant %float 2
       %ones = OpConstantComposite %vec4 %float_1 %float_1 %float_1 %float_1
       %main = OpFunction %void None %fn
      %entry = OpLabel
          %i = OpLoad %int %vid
         %xi = OpBitwiseAnd %int %i %int_1
         %ys = OpShiftRightArithmetic %int %i %int_1
         %yi = OpBitwiseAnd %int %ys %int_1
          %u = OpConvertSToF %float %xi
          %v = OpConvertSToF %float %yi
         %u2 = OpFMul %float %u %float_2
         %v2 = OpFMul %float %v %float_2
         %px = OpFSub %float %u2 %float_1
         %py = OpFSub %float %v2 %float_1
          %p = OpCompositeConstruct %vec4 %px %py %float_0 %float_1
               OpStore %pos %p
               OpStore %param0 %ones
         %uv = OpCompositeConstruct %vec4 %u %v %u %v
               OpStore %param1 %uv
               OpReturn
               OpFunctionEnd
)";

        bool readSpirv(const std::string& path, std::vector<uint32_t>& words)
        {
            std::ifstream f(path, std::ios::binary | std::ios::ate);
            if (!f)
            {
                return false;
            }
            const auto size = static_cast<size_t>(f.tellg());
            if (size == 0 || size % 4 != 0)
            {
                return false;
            }
            words.resize(size / 4);
            f.seekg(0);
            f.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(size));
            return static_cast<bool>(f) && words[0] == 0x07230203u;
        }

        // Moves every DescriptorSet decoration to `set`, as the runtime places a stage's bindings in its own set.
        void setDescriptorSet(std::vector<uint32_t>& spirv, uint32_t set)
        {
            for (size_t i = 5; i < spirv.size();)
            {
                const uint32_t words = spirv[i] >> 16;
                if (words == 0)
                {
                    break;
                }
                if ((spirv[i] & 0xFFFFu) == 71u /* OpDecorate */ && words >= 4 && spirv[i + 2] == 34u /* DescriptorSet */)
                {
                    spirv[i + 3] = set;
                }
                i += words;
            }
        }

        struct Buffer
        {
            VkBuffer buffer{VK_NULL_HANDLE};
            VkDeviceMemory memory{VK_NULL_HANDLE};
            void* mapped{nullptr};
            VkDeviceAddress address{0};
        };

        struct Image
        {
            VkImage image{VK_NULL_HANDLE};
            VkDeviceMemory memory{VK_NULL_HANDLE};
            VkImageView view{VK_NULL_HANDLE};
        };

        struct Replay
        {
            d3d::VkBackend& vk;
            std::vector<Buffer> buffers{};
            std::vector<Image> images{};
            std::vector<VkSampler> samplers{};
            std::vector<VkShaderEXT> shaders{};
            std::vector<VkDescriptorSetLayout> set_layouts{};
            VkPipelineLayout layout{VK_NULL_HANDLE};
            std::string err{};

            ~Replay()
            {
                VkDevice dev = vk.device();
                vkDeviceWaitIdle(dev);
                for (VkShaderEXT s : shaders)
                {
                    vk.vkDestroyShaderEXT(dev, s, nullptr);
                }
                vkDestroyPipelineLayout(dev, layout, nullptr);
                for (VkDescriptorSetLayout l : set_layouts)
                {
                    vkDestroyDescriptorSetLayout(dev, l, nullptr);
                }
                for (VkSampler s : samplers)
                {
                    vkDestroySampler(dev, s, nullptr);
                }
                for (const Image& i : images)
                {
                    vkDestroyImageView(dev, i.view, nullptr);
                    vkDestroyImage(dev, i.image, nullptr);
                    vkFreeMemory(dev, i.memory, nullptr);
                }
                for (const Buffer& b : buffers)
                {
                    vkDestroyBuffer(dev, b.buffer, nullptr);
                    vkFreeMemory(dev, b.memory, nullptr);
                }
            }

            bool fail(std::string what)
            {
                err = std::move(what);
                return false;
            }

            bool hostBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out)
            {
                VkDevice dev = vk.device();
                VkBufferCreateInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
                bi.size = size;
                bi.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
                if (vkCreateBuffer(dev, &bi, nullptr, &out.buffer) != VK_SUCCESS)
                {
                    return fail("vkCreateBuffer failed");
                }
                VkMemoryRequirements reqs{};
                vkGetBufferMemoryRequirements(dev, out.buffer, &reqs);
                const auto type = vk.findMemoryType(reqs.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                VkMemoryAllocateFlagsInfo flags{};
                flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
                flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                VkMemoryAllocateInfo ai{};
                ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                ai.pNext = &flags;
                ai.allocationSize = reqs.size;
                ai.memoryTypeIndex = type.value_or(0u);
                if (!type || vkAllocateMemory(dev, &ai, nullptr, &out.memory) != VK_SUCCESS)
                {
                    vkDestroyBuffer(dev, out.buffer, nullptr);
                    return fail("host buffer allocation failed");
                }
                buffers.push_back(out);
                if (vkBindBufferMemory(dev, out.buffer, out.memory, 0) != VK_SUCCESS ||
                    vkMapMemory(dev, out.memory, 0, VK_WHOLE_SIZE, 0, &out.mapped) != VK_SUCCESS)
                {
                    return fail("host buffer mapping failed");
                }
                VkBufferDeviceAddressInfo da{};
                da.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                da.buffer = out.buffer;
                out.address = vkGetBufferDeviceAddress(dev, &da);
                buffers.back() = out;
                return true;
            }

            bool image(VkImageType type, VkFormat format, VkExtent3D extent, VkImageUsageFlags usage, Image& out)
            {
                VkDevice dev = vk.device();
                VkImageCreateInfo ii{};
                ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                ii.imageType = type;
                ii.format = format;
                ii.extent = extent;
                ii.mipLevels = 1;
                ii.arrayLayers = 1;
                ii.samples = VK_SAMPLE_COUNT_1_BIT;
                ii.tiling = VK_IMAGE_TILING_OPTIMAL;
                ii.usage = usage;
                ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                if (vkCreateImage(dev, &ii, nullptr, &out.image) != VK_SUCCESS)
                {
                    return fail("vkCreateImage failed");
                }
                VkMemoryRequirements reqs{};
                vkGetImageMemoryRequirements(dev, out.image, &reqs);
                const auto mem = vk.findMemoryType(reqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                VkMemoryAllocateInfo ai{};
                ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                ai.allocationSize = reqs.size;
                ai.memoryTypeIndex = mem.value_or(0u);
                if (!mem || vkAllocateMemory(dev, &ai, nullptr, &out.memory) != VK_SUCCESS)
                {
                    vkDestroyImage(dev, out.image, nullptr);
                    return fail("image allocation failed");
                }
                images.push_back(out);
                if (vkBindImageMemory(dev, out.image, out.memory, 0) != VK_SUCCESS)
                {
                    return fail("vkBindImageMemory failed");
                }
                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.image = out.image;
                vi.viewType = type == VK_IMAGE_TYPE_3D ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D;
                vi.format = format;
                vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                if (vkCreateImageView(dev, &vi, nullptr, &out.view) != VK_SUCCESS)
                {
                    return fail("vkCreateImageView failed");
                }
                images.back() = out;
                return true;
            }
        };

        void barrier(VkCommandBuffer cb, VkImage image, VkImageLayout from, VkImageLayout to, VkAccessFlags src_access,
                     VkAccessFlags dst_access, VkPipelineStageFlags src, VkPipelineStageFlags dst)
        {
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.srcAccessMask = src_access;
            b.dstAccessMask = dst_access;
            b.oldLayout = from;
            b.newLayout = to;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cb, src, dst, 0, 0, nullptr, 0, nullptr, 1, &b);
        }

        struct Options
        {
            std::string ps_path{};
            std::string dxbc_path{};
            std::string device{};
            std::string out_path{};
        };

        constexpr const char* kPsName = "PS_BinkNoAlpha_e9aa19fd_Wrapped";

        // Translates the PS in an Xbox DXBC container as the runtime does on this device.
        bool translatePs(const d3d::VkBackend& vk, std::span<const uint8_t> bytes, std::vector<uint32_t>& spirv,
                         std::string& err)
        {
            auto container = shader::DxbcContainer::parse(bytes, &err);
            if (!container)
            {
                return false;
            }
            auto programs = shader::extractXboxPrograms(*container, &err);
            if (!programs)
            {
                return false;
            }
            for (const auto& prog : *programs)
            {
                if (prog.stage != shader::HwStage::ps)
                {
                    continue;
                }
                shader::GraphicsCompileOptions options{};
                options.features = vk.shaderFeatures();
                options.features.subgroup64 =
                    options.features.subgroup64 && (vk.subgroupSizeStages() & VK_SHADER_STAGE_FRAGMENT_BIT) != 0;
                auto compiled = shader::compileGraphicsStage(prog, options, &err);
                if (!compiled)
                {
                    return false;
                }
                spirv = std::move(compiled->spirv);
                return true;
            }
            err = "no pixel shader program in the container";
            return false;
        }

        // Runs the draw; `rgba` receives the render target (kWidth x kHeight, RGBA8).
        bool run(d3d::VkBackend& vk, const std::vector<uint32_t>& ps_spirv, std::vector<uint8_t>& rgba,
                 std::string& err)
        {
            Replay r{vk};
            VkDevice dev = vk.device();

            std::vector<uint32_t> vs_spirv;
            {
                spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
                if (!tools.Assemble(kVertexShader, &vs_spirv))
                {
                    err = "cannot assemble the vertex shader";
                    return false;
                }
            }
            std::vector<uint32_t> ps = ps_spirv;
            setDescriptorSet(ps, d3d::kGraphicsSetFragment);

            // PS bindings as the emitter numbers them: b0/b1/b2 the Cb/Cr/Y planes, b3 the constant buffer, b4 the
            // static sampler, b5 the 3D LUT.
            const std::array<VkDescriptorType, 6> kinds = {
                VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_SAMPLER,      VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            };
            const VkShaderStageFlags stages = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_MESH_BIT_EXT;
            for (uint32_t set = 0; set < d3d::kGraphicsSetResourceHeap; ++set)
            {
                std::vector<VkDescriptorSetLayoutBinding> bindings;
                if (set == d3d::kGraphicsSetFragment)
                {
                    for (uint32_t b = 0; b < kinds.size(); ++b)
                    {
                        bindings.push_back({b, kinds[b], 1, stages, nullptr});
                    }
                }
                VkDescriptorSetLayoutCreateInfo sl{};
                sl.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
                sl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
                sl.bindingCount = static_cast<uint32_t>(bindings.size());
                sl.pBindings = bindings.data();
                VkDescriptorSetLayout l = VK_NULL_HANDLE;
                if (vkCreateDescriptorSetLayout(dev, &sl, nullptr, &l) != VK_SUCCESS)
                {
                    err = "vkCreateDescriptorSetLayout failed";
                    return false;
                }
                r.set_layouts.push_back(l);
            }
            const VkPushConstantRange pc{stages, 0, d3d::kGraphicsPushBytes};
            VkPipelineLayoutCreateInfo pl{};
            pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            pl.setLayoutCount = static_cast<uint32_t>(r.set_layouts.size());
            pl.pSetLayouts = r.set_layouts.data();
            pl.pushConstantRangeCount = 1;
            pl.pPushConstantRanges = &pc;
            if (vkCreatePipelineLayout(dev, &pl, nullptr, &r.layout) != VK_SUCCESS)
            {
                err = "vkCreatePipelineLayout failed";
                return false;
            }

            // Unlinked shader objects with the subgroup size pinned where the device allows it, as
            // graphics_pipeline.cpp creates them.
            VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{};
            sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
            sg.requiredSubgroupSize = 32;
            const struct
            {
                VkShaderStageFlagBits stage;
                VkShaderStageFlags next;
                const std::vector<uint32_t>* code;
            } objects[] = {{VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT, &vs_spirv},
                           {VK_SHADER_STAGE_FRAGMENT_BIT, 0, &ps}};
            for (const auto& o : objects)
            {
                VkShaderCreateInfoEXT si{};
                si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
                if (vk.supportsSubgroupSize(32) && (vk.subgroupSizeStages() & o.stage))
                {
                    si.pNext = &sg;
                }
                si.stage = o.stage;
                si.nextStage = o.next;
                si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
                si.codeSize = o.code->size() * sizeof(uint32_t);
                si.pCode = o.code->data();
                si.pName = "main";
                si.setLayoutCount = static_cast<uint32_t>(r.set_layouts.size());
                si.pSetLayouts = r.set_layouts.data();
                si.pushConstantRangeCount = 1;
                si.pPushConstantRanges = &pc;
                VkShaderEXT shader = VK_NULL_HANDLE;
                if (vk.createShader(si, 0, &shader) != VK_SUCCESS)
                {
                    err = "vkCreateShadersEXT failed";
                    return false;
                }
                r.shaders.push_back(shader);
            }

            // Planes: Y constant mid-grey, Cr = its row and Cb = its row reversed (scaled to 0..255).
            Image y_plane, cb_plane, cr_plane, lut, target;
            const VkImageUsageFlags sampled = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
            if (!r.image(VK_IMAGE_TYPE_2D, VK_FORMAT_R8_UNORM, {kWidth, kHeight, 1}, sampled, y_plane) ||
                !r.image(VK_IMAGE_TYPE_2D, VK_FORMAT_R8_UNORM, {kChromaWidth, kChromaHeight, 1}, sampled, cb_plane) ||
                !r.image(VK_IMAGE_TYPE_2D, VK_FORMAT_R8_UNORM, {kChromaWidth, kChromaHeight, 1}, sampled, cr_plane) ||
                !r.image(VK_IMAGE_TYPE_3D, VK_FORMAT_R8G8B8A8_UNORM, {1, 1, 1}, sampled, lut) ||
                !r.image(VK_IMAGE_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, {kWidth, kHeight, 1},
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, target))
            {
                err = r.err;
                return false;
            }
            const VkDeviceSize y_bytes = VkDeviceSize{kWidth} * kHeight;
            const VkDeviceSize c_bytes = VkDeviceSize{kChromaWidth} * kChromaHeight;
            const VkDeviceSize rt_bytes = y_bytes * 4;
            Buffer upload, readback, constants;
            if (!r.hostBuffer(y_bytes + 2 * c_bytes + 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, upload) ||
                !r.hostBuffer(rt_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, readback) ||
                !r.hostBuffer(sizeof(kPsConstants), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, constants))
            {
                err = r.err;
                return false;
            }
            auto* up = static_cast<uint8_t*>(upload.mapped);
            std::memset(up, 128, y_bytes);
            for (uint32_t row = 0; row < kChromaHeight; ++row)
            {
                for (uint32_t col = 0; col < kChromaWidth; ++col)
                {
                    const auto value = static_cast<uint8_t>(row * 255u / (kChromaHeight - 1));
                    up[y_bytes + VkDeviceSize{row} * kChromaWidth + col] = static_cast<uint8_t>(255u - value);
                    up[y_bytes + c_bytes + VkDeviceSize{row} * kChromaWidth + col] = value;
                }
            }
            std::memset(up + y_bytes + 2 * c_bytes, 255, 4);
            std::memcpy(constants.mapped, kPsConstants.data(), sizeof(kPsConstants));

            VkSamplerCreateInfo smp{};
            smp.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            smp.magFilter = VK_FILTER_LINEAR;
            smp.minFilter = VK_FILTER_LINEAR;
            smp.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            smp.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            smp.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            smp.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            smp.maxLod = VK_LOD_CLAMP_NONE;
            VkSampler sampler = VK_NULL_HANDLE;
            if (vkCreateSampler(dev, &smp, nullptr, &sampler) != VK_SUCCESS)
            {
                err = "vkCreateSampler failed";
                return false;
            }
            r.samplers.push_back(sampler);

            // The PS set in a descriptor buffer.
            VkDeviceSize set_size = 0;
            vk.vkGetDescriptorSetLayoutSizeEXT(dev, r.set_layouts[d3d::kGraphicsSetFragment], &set_size);
            d3d::VkDescriptorArena* arena = vk.acquireArena(set_size);
            if (arena == nullptr)
            {
                err = "no descriptor arena";
                return false;
            }
            const std::array<VkImageView, 6> views = {cb_plane.view, cr_plane.view, y_plane.view,
                                                      VK_NULL_HANDLE, VK_NULL_HANDLE, lut.view};
            for (uint32_t b = 0; b < kinds.size(); ++b)
            {
                VkDeviceSize offset = 0;
                vk.vkGetDescriptorSetLayoutBindingOffsetEXT(dev, r.set_layouts[d3d::kGraphicsSetFragment], b, &offset);
                VkDescriptorGetInfoEXT gi{};
                gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                gi.type = kinds[b];
                const VkDescriptorImageInfo image_info{VK_NULL_HANDLE, views[b], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                VkDescriptorAddressInfoEXT addr{};
                addr.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                addr.address = constants.address;
                addr.range = sizeof(kPsConstants);
                if (kinds[b] == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
                {
                    gi.data.pSampledImage = &image_info;
                }
                else if (kinds[b] == VK_DESCRIPTOR_TYPE_SAMPLER)
                {
                    gi.data.pSampler = &sampler;
                }
                else
                {
                    gi.data.pStorageBuffer = &addr;
                }
                vk.vkGetDescriptorEXT(dev, &gi, vk.descriptorSizes().of(kinds[b]), arena->mapped + offset);
            }

            auto& queue = vk.universalQueue();
            bool done = false;
            {
                std::lock_guard lock(queue.submit_mutex);
                VkCommandBuffer cb = vk.beginCommands(queue);
                const VkPipelineStageFlags xfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
                for (const Image* i : {&y_plane, &cb_plane, &cr_plane, &lut})
                {
                    barrier(cb, i->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, xfer);
                }
                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.imageExtent = {kWidth, kHeight, 1};
                vkCmdCopyBufferToImage(cb, upload.buffer, y_plane.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
                copy.bufferOffset = y_bytes;
                copy.imageExtent = {kChromaWidth, kChromaHeight, 1};
                vkCmdCopyBufferToImage(cb, upload.buffer, cb_plane.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
                copy.bufferOffset = y_bytes + c_bytes;
                vkCmdCopyBufferToImage(cb, upload.buffer, cr_plane.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
                copy.bufferOffset = y_bytes + 2 * c_bytes;
                copy.imageExtent = {1, 1, 1};
                vkCmdCopyBufferToImage(cb, upload.buffer, lut.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
                for (const Image* i : {&y_plane, &cb_plane, &cr_plane, &lut})
                {
                    barrier(cb, i->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, xfer,
                            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
                }
                barrier(cb, target.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0,
                        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);

                VkRenderingAttachmentInfo color{};
                color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                color.imageView = target.view;
                color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
                color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                VkRenderingInfo ri{};
                ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                ri.renderArea = {{0, 0}, {kWidth, kHeight}};
                ri.layerCount = 1;
                ri.colorAttachmentCount = 1;
                ri.pColorAttachments = &color;
                vkCmdBeginRendering(cb, &ri);

                VkDescriptorBufferBindingInfoEXT bind{};
                bind.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
                bind.address = arena->address;
                bind.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                             VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
                vk.vkCmdBindDescriptorBuffersEXT(cb, 1, &bind);
                const uint32_t buffer_index = 0;
                const VkDeviceSize set_offset = 0;
                vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, r.layout,
                                                      d3d::kGraphicsSetFragment, 1, &buffer_index, &set_offset);
                const std::array<uint32_t, d3d::kGraphicsPushBytes / 4> push{};
                vkCmdPushConstants(cb, r.layout, stages, 0, sizeof(push), push.data());

                const VkShaderStageFlagBits bound[] = {VK_SHADER_STAGE_VERTEX_BIT, VK_SHADER_STAGE_FRAGMENT_BIT};
                vk.vkCmdBindShadersEXT(cb, 2, bound, r.shaders.data());
                const VkShaderStageFlagBits unbound[] = {VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT,
                                                         VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT,
                                                         VK_SHADER_STAGE_GEOMETRY_BIT};
                const VkShaderEXT none[] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
                vk.vkCmdBindShadersEXT(cb, 3, unbound, none);

                // The draw's state (command_graphics.cpp): no depth, no blending, a triangle strip.
                const VkViewport vp{0.0f, 0.0f, float(kWidth), float(kHeight), 0.0f, 1.0f};
                const VkRect2D sc{{0, 0}, {kWidth, kHeight}};
                vkCmdSetViewportWithCount(cb, 1, &vp);
                vkCmdSetScissorWithCount(cb, 1, &sc);
                vkCmdSetRasterizerDiscardEnable(cb, VK_FALSE);
                vk.vkCmdSetPolygonModeEXT(cb, VK_POLYGON_MODE_FILL);
                vkCmdSetCullMode(cb, VK_CULL_MODE_NONE);
                vkCmdSetFrontFace(cb, VK_FRONT_FACE_CLOCKWISE);
                vkCmdSetDepthBiasEnable(cb, VK_FALSE);
                vk.vkCmdSetDepthClampEnableEXT(cb, VK_FALSE);
                if (vk.vkCmdSetDepthClipEnableEXT)
                {
                    vk.vkCmdSetDepthClipEnableEXT(cb, VK_TRUE);
                }
                vkCmdSetLineWidth(cb, 1.0f);
                vk.vkCmdSetRasterizationSamplesEXT(cb, VK_SAMPLE_COUNT_1_BIT);
                const VkSampleMask mask = 0xFFFFFFFFu;
                vk.vkCmdSetSampleMaskEXT(cb, VK_SAMPLE_COUNT_1_BIT, &mask);
                vk.vkCmdSetAlphaToCoverageEnableEXT(cb, VK_FALSE);
                vk.vkCmdSetAlphaToOneEnableEXT(cb, VK_FALSE);
                vkCmdSetDepthTestEnable(cb, VK_FALSE);
                vkCmdSetDepthWriteEnable(cb, VK_FALSE);
                vkCmdSetDepthCompareOp(cb, VK_COMPARE_OP_ALWAYS);
                vkCmdSetDepthBoundsTestEnable(cb, VK_FALSE);
                vkCmdSetStencilTestEnable(cb, VK_FALSE);
                vkCmdSetPrimitiveTopology(cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP);
                vkCmdSetPrimitiveRestartEnable(cb, VK_FALSE);
                const VkBool32 blend = VK_FALSE;
                const VkColorBlendEquationEXT eq{VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
                                                 VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD};
                const VkColorComponentFlags write = 0xFu;
                vk.vkCmdSetColorBlendEnableEXT(cb, 0, 1, &blend);
                vk.vkCmdSetColorBlendEquationEXT(cb, 0, 1, &eq);
                vk.vkCmdSetColorWriteMaskEXT(cb, 0, 1, &write);
                vk.vkCmdSetLogicOpEnableEXT(cb, VK_FALSE);
                vk.vkCmdSetVertexInputEXT(cb, 0, nullptr, 0, nullptr);
                vkCmdDraw(cb, 4, 1, 0, 0);
                vkCmdEndRendering(cb);

                barrier(cb, target.image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, xfer);
                VkBufferImageCopy back{};
                back.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                back.imageExtent = {kWidth, kHeight, 1};
                vkCmdCopyImageToBuffer(cb, target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.buffer, 1, &back);
                VkMemoryBarrier host{};
                host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                vkCmdPipelineBarrier(cb, xfer, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
                vkEndCommandBuffer(cb);
                vk.submit(queue, {&cb, 1}, {}, {}, {});
            }
            done = vk.waitSubmitted(queue, 10'000'000'000ull);
            vk.releaseArena(arena);
            if (!done)
            {
                err = "the draw did not complete";
                return false;
            }
            const auto* px = static_cast<const uint8_t*>(readback.mapped);
            rgba.assign(px, px + rt_bytes);
            return true;
        }
    } // namespace

    void printReplayBinkUsage(const char* argv0)
    {
        std::fprintf(stderr,
                     "usage: %s replay-bink [--ps <PS_BinkNoAlpha.spv> | --dxbc <PS_BinkNoAlpha.dxbc>] "
                     "[--device <name>] [--out <file.ppm>]\n"
                     "  without --ps or --dxbc, translates PS_BinkNoAlpha from $AME_SHADERS_RPF\n",
                     argv0);
    }

    int cmdReplayBink(int argc, char** argv)
    {
        Options opt;
        opt.device = ame::config().vk.device;
        for (int i = 2; i < argc; ++i)
        {
            const std::string_view a = argv[i];
            if (i + 1 < argc && a == "--ps")
            {
                opt.ps_path = argv[++i];
            }
            else if (i + 1 < argc && a == "--dxbc")
            {
                opt.dxbc_path = argv[++i];
            }
            else if (i + 1 < argc && a == "--device")
            {
                opt.device = argv[++i];
            }
            else if (i + 1 < argc && a == "--out")
            {
                opt.out_path = argv[++i];
            }
            else
            {
                printReplayBinkUsage(argv[0]);
                return 2;
            }
        }
        std::string err;
        std::vector<uint32_t> ps;
        std::vector<uint8_t> dxbc;
        if (!opt.ps_path.empty() && !opt.dxbc_path.empty())
        {
            printReplayBinkUsage(argv[0]);
            return 2;
        }
        if (!opt.ps_path.empty() && !readSpirv(opt.ps_path, ps))
        {
            std::fprintf(stderr, "replay-bink: cannot read SPIR-V from '%s'\n", opt.ps_path.c_str());
            return 2;
        }
        if (!opt.dxbc_path.empty())
        {
            auto bytes = readWholeFile(opt.dxbc_path, &err);
            if (!bytes)
            {
                std::fprintf(stderr, "replay-bink: %s\n", err.c_str());
                return 2;
            }
            dxbc = std::move(*bytes);
        }
        else if (opt.ps_path.empty())
        {
            // The title's own PS from the shader corpus.
            const std::string& rpf = ame::config().debug.shaders_rpf;
            auto archive = rpf.empty() ? std::nullopt : readWholeFile(rpf, &err);
            auto shader = archive ? findNamedDxbc(*archive, kPsName) : std::nullopt;
            if (!shader)
            {
                std::printf("SKIP: %s not found (set AME_SHADERS_RPF)\n", kPsName);
                return 77;
            }
            dxbc = std::move(shader->dxbc);
        }

        d3d::VkConfig config{};
        config.preferred_device = opt.device;
        auto vk = d3d::VkBackend::create(config, &err);
        if (!vk)
        {
            std::printf("SKIP: no Vulkan device: %s\n", err.c_str());
            return 77;
        }
        if (!dxbc.empty() && !translatePs(*vk, dxbc, ps, err))
        {
            std::fprintf(stderr, "replay-bink: cannot translate %s: %s\n", kPsName, err.c_str());
            return 1;
        }
        std::vector<uint8_t> rgba;
        if (!run(*vk, ps, rgba, err))
        {
            std::fprintf(stderr, "replay-bink: %s: %s\n", vk->deviceName().c_str(), err.c_str());
            return 1;
        }

        if (!opt.out_path.empty())
        {
            std::ofstream f(opt.out_path, std::ios::binary);
            f << "P6\n" << kWidth << ' ' << kHeight << "\n255\n";
            for (size_t p = 0; p < rgba.size(); p += 4)
            {
                f.write(reinterpret_cast<const char*>(&rgba[p]), 3);
            }
        }

        // Red and green carry Cr and green and blue carry Cb, so each changes down a column as the chroma rows
        // do. Expected: the constants' matrix (R = Y + 1.402 Cr - 0.704, G = Y - 0.714 Cr - 0.344 Cb + 0.531,
        // B = Y + 1.772 Cb - 0.889) over the planes as the sampler filters them between chroma rows.
        auto f32 = [](uint32_t bits) {
            float f = 0.0f;
            std::memcpy(&f, &bits, sizeof(f));
            return f;
        };
        const uint32_t col = kWidth / 2;
        int worst = 0;
        for (uint32_t c = 0; c < 3; ++c)
        {
            std::printf("%s: %c down column %u:", vk->deviceName().c_str(), "RGB"[c], col);
            for (uint32_t row = 0; row < kHeight; ++row)
            {
                const float at = std::clamp((static_cast<float>(row) + 0.5f) / 2.0f - 0.5f, 0.0f,
                                            static_cast<float>(kChromaHeight - 1));
                const auto r0 = static_cast<uint32_t>(at);
                const uint32_t r1 = std::min(r0 + 1u, kChromaHeight - 1u);
                auto plane = [&](uint32_t r) { return static_cast<float>(r * 255u / (kChromaHeight - 1)) / 255.0f; };
                const float cr = plane(r0) + (plane(r1) - plane(r0)) * (at - static_cast<float>(r0));
                const float cb = 1.0f - cr;
                const float y = 128.0f / 255.0f;
                const float expected = y + f32(kPsConstants[c]) * cr + f32(kPsConstants[4 + c]) * cb +
                                       f32(kPsConstants[8 + c]);
                const int want = static_cast<int>(std::clamp(expected, 0.0f, 1.0f) * 255.0f + 0.5f);
                const uint8_t got = rgba[(size_t{row} * kWidth + col) * 4 + c];
                worst = std::max(worst, std::abs(static_cast<int>(got) - want));
                if (row % (kHeight / 8) == 0 || row == kHeight - 1)
                {
                    std::printf(" %u", got);
                }
            }
            std::printf("\n");
        }
        const bool ok = worst <= 3;
        std::printf("%s (largest difference from the expected colours %d)\n",
                    ok ? "chroma follows the rows" : "chroma does not follow the rows", worst);
        return ok ? 0 : 3;
    }
} // namespace ame::dev
