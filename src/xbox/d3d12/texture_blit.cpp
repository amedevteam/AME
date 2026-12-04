// Scaled linear texture blit helper for HLE upscalers (passthrough mode).
// Uses vkCmdBlitImage on graphics-capable queues when formats match and support blitting,
// falls back to a bilinear compute pass (texture_blit.comp) for async compute queues or
// TYPELESS view-format overrides, and finally to vkCmdCopyImage when copy-compatible.

#include "xbox/d3d12/texture_blit.hpp"

#include "common/log.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>

namespace ame::xbox::d3d12
{
    struct TextureBlitState
    {
        VkBackend* vk{nullptr};
        bool tried{false};
        VkDescriptorSetLayout set_layout{VK_NULL_HANDLE};
        VkPipelineLayout pipeline_layout{VK_NULL_HANDLE};
        VkShaderEXT shader{VK_NULL_HANDLE};
        VkSampler linear_sampler{VK_NULL_HANDLE};
        VkSampler nearest_sampler{VK_NULL_HANDLE};
        VkDeviceSize layout_size{0};
        std::array<VkDeviceSize, 3> binding_offsets{};

        ~TextureBlitState()
        {
            if (!vk)
            {
                return;
            }
            VkDevice dev = vk->device();
            if (shader != VK_NULL_HANDLE)
            {
                vk->destroyShader(shader);
            }
            if (pipeline_layout != VK_NULL_HANDLE)
            {
                vkDestroyPipelineLayout(dev, pipeline_layout, nullptr);
            }
            if (set_layout != VK_NULL_HANDLE)
            {
                vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
            }
            if (linear_sampler != VK_NULL_HANDLE)
            {
                vkDestroySampler(dev, linear_sampler, nullptr);
            }
            if (nearest_sampler != VK_NULL_HANDLE)
            {
                vkDestroySampler(dev, nearest_sampler, nullptr);
            }
        }
    };

    void TextureBlitStateDeleter::operator()(TextureBlitState* state) const noexcept
    {
        delete state;
    }

    namespace
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
        alignas(uint32_t) constexpr uint8_t kTextureBlitSpirv[] = {
#embed "texture_blit.spv"
        };
#pragma clang diagnostic pop
        static_assert(sizeof(kTextureBlitSpirv) % 4 == 0);

        struct BlitPushConstants
        {
            uint32_t src_width;
            uint32_t src_height;
            uint32_t dst_width;
            uint32_t dst_height;
        };
        static_assert(sizeof(BlitPushConstants) == 16);

        VkSampler createClampSampler(VkDevice dev, VkFilter filter) noexcept
        {
            VkSamplerCreateInfo sci{};
            sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
            sci.magFilter = filter;
            sci.minFilter = filter;
            sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            sci.maxLod = VK_LOD_CLAMP_NONE;
            VkSampler sampler = VK_NULL_HANDLE;
            if (vkCreateSampler(dev, &sci, nullptr, &sampler) != VK_SUCCESS)
            {
                return VK_NULL_HANDLE;
            }
            return sampler;
        }

        bool ensureComputeBlitReady(Device& dev)
        {
            std::lock_guard lock(dev.shader_mutex);
            if (!dev.blit_state)
            {
                dev.blit_state.reset(new TextureBlitState{});
                dev.blit_state->vk = dev.vk.get();
            }
            TextureBlitState& st = *dev.blit_state;
            if (st.tried)
            {
                return st.shader != VK_NULL_HANDLE;
            }
            st.tried = true;

            VkBackend& vk = *dev.vk;
            VkDevice vk_dev = vk.device();

            VkDescriptorSetLayoutBinding bindings[3]{};
            bindings[0].binding = 0;
            bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            bindings[0].descriptorCount = 1;
            bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings[1].binding = 1;
            bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
            bindings[1].descriptorCount = 1;
            bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings[2].binding = 2;
            bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            bindings[2].descriptorCount = 1;
            bindings[2].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

            VkDescriptorSetLayoutCreateInfo slci{};
            slci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            slci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
            slci.bindingCount = 3;
            slci.pBindings = bindings;
            if (vkCreateDescriptorSetLayout(vk_dev, &slci, nullptr, &st.set_layout) != VK_SUCCESS)
            {
                st.set_layout = VK_NULL_HANDLE;
                return false;
            }

            vk.vkGetDescriptorSetLayoutSizeEXT(vk_dev, st.set_layout, &st.layout_size);
            for (uint32_t i = 0; i < 3; ++i)
            {
                vk.vkGetDescriptorSetLayoutBindingOffsetEXT(vk_dev, st.set_layout, i, &st.binding_offsets[i]);
            }

            const VkPushConstantRange pc_range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BlitPushConstants)};
            VkPipelineLayoutCreateInfo plci{};
            plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
            plci.setLayoutCount = 1;
            plci.pSetLayouts = &st.set_layout;
            plci.pushConstantRangeCount = 1;
            plci.pPushConstantRanges = &pc_range;
            if (vkCreatePipelineLayout(vk_dev, &plci, nullptr, &st.pipeline_layout) != VK_SUCCESS)
            {
                st.pipeline_layout = VK_NULL_HANDLE;
                return false;
            }

            st.linear_sampler = createClampSampler(vk_dev, VK_FILTER_LINEAR);
            st.nearest_sampler = createClampSampler(vk_dev, VK_FILTER_NEAREST);
            if (st.linear_sampler == VK_NULL_HANDLE || st.nearest_sampler == VK_NULL_HANDLE)
            {
                return false;
            }

            VkShaderCreateInfoEXT si{};
            si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
            si.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
            si.codeSize = sizeof(kTextureBlitSpirv);
            si.pCode = kTextureBlitSpirv;
            si.pName = "main";
            si.setLayoutCount = 1;
            si.pSetLayouts = &st.set_layout;
            si.pushConstantRangeCount = 1;
            si.pPushConstantRanges = &pc_range;
            if (VkResult r = vk.createShader(si, 0, &st.shader); r != VK_SUCCESS)
            {
                st.shader = VK_NULL_HANDLE;
                AME_LOG_WARN("d3d12_xs", "texture_blit compute fallback unavailable (shader object: %d)", r);
                return false;
            }
            return true;
        }

        VkFormat resolveViewFormat(const VkGuestImage& img, uint32_t override_dxgi) noexcept
        {
            if (override_dxgi != 0)
            {
                const DxgiFormatInfo& fi = dxgiFormat(override_dxgi);
                const bool is_depth = (fi.flags & (kFormatDepth | kFormatStencil)) != 0;
                const bool is_bc = (fi.flags & kFormatBlockCompressed) != 0;
                if (fi.vk != VK_FORMAT_UNDEFINED && !is_depth && is_bc == img.desc.block_compressed &&
                    fi.bytes == img.desc.texel_bytes)
                {
                    return VkImageCache::viewFormat(img, fi.vk);
                }
            }
            return img.desc.format;
        }

        bool dispatchComputeBlit(Device& dev, VkCommandBuffer cb, VkGuestImage& src_img, VkFormat src_view_fmt,
                                 VkGuestImage& dst_img, VkFormat dst_view_fmt, uint32_t src_w, uint32_t src_h,
                                 uint32_t dst_w, uint32_t dst_h, bool linear_filter,
                                 std::vector<std::function<void()>>& completions)
        {
            if (!ensureComputeBlitReady(dev))
            {
                return false;
            }
            VkBackend& vk = *dev.vk;
            const TextureBlitState& st = *dev.blit_state;

            const VkComponentMapping identity{VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                                              VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
            VkImageView src_view = dev.images->view(src_img, VK_IMAGE_VIEW_TYPE_2D, src_view_fmt,
                                                    VK_IMAGE_ASPECT_COLOR_BIT, identity, 0, 1, 0, 1);
            VkImageView dst_view = dev.images->view(dst_img, VK_IMAGE_VIEW_TYPE_2D, dst_view_fmt,
                                                    VK_IMAGE_ASPECT_COLOR_BIT, identity, 0, 1, 0, 1);
            if (src_view == VK_NULL_HANDLE || dst_view == VK_NULL_HANDLE)
            {
                return false;
            }

            VkDescriptorArena* arena = vk.acquireArena(st.layout_size, false);
            if (!arena)
            {
                return false;
            }
            completions.push_back([&vk, arena] { vk.releaseArena(arena); });

            const VkDescriptorSizes& sizes = vk.descriptorSizes();
            uint8_t* base = arena->mapped;

            VkDescriptorImageInfo src_info{};
            src_info.imageView = src_view;
            src_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            VkDescriptorGetInfoEXT gi{};
            gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            gi.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            gi.data.pSampledImage = &src_info;
            vk.vkGetDescriptorEXT(vk.device(), &gi, sizes.sampled_image, base + st.binding_offsets[0]);

            VkSampler samp = linear_filter ? st.linear_sampler : st.nearest_sampler;
            gi = {};
            gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            gi.type = VK_DESCRIPTOR_TYPE_SAMPLER;
            gi.data.pSampler = &samp;
            vk.vkGetDescriptorEXT(vk.device(), &gi, sizes.sampler, base + st.binding_offsets[1]);

            VkDescriptorImageInfo dst_info{};
            dst_info.imageView = dst_view;
            dst_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            gi = {};
            gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            gi.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            gi.data.pStorageImage = &dst_info;
            vk.vkGetDescriptorEXT(vk.device(), &gi, sizes.storage_image, base + st.binding_offsets[2]);

            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

            VkDescriptorBufferBindingInfoEXT bbi{};
            bbi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
            bbi.address = arena->address;
            bbi.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                        VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
            vk.vkCmdBindDescriptorBuffersEXT(cb, 1, &bbi);

            const uint32_t buf_index = 0;
            const VkDeviceSize offset = 0;
            vk.vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, st.pipeline_layout, 0, 1,
                                                  &buf_index, &offset);

            const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
            vk.vkCmdBindShadersEXT(cb, 1, &stage, &st.shader);

            const BlitPushConstants pc{src_w, src_h, dst_w, dst_h};
            vkCmdPushConstants(cb, st.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
            vkCmdDispatch(cb, (dst_w + 7u) / 8u, (dst_h + 7u) / 8u, 1u);
            return true;
        }
    } // namespace

    bool recordTextureBlit(const TextureBlitRequest& req)
    {
        if (!req.command_list || !req.src_resource || !req.dst_resource)
        {
            return false;
        }
        auto* cl = guestCast<CommandListObj>(req.command_list);
        const auto* src = guestCast<ResourceObj>(req.src_resource);
        const auto* dst = guestCast<ResourceObj>(req.dst_resource);

        if (cl->g.unknown.function_table != reinterpret_cast<uint64_t>(commandListTable()) ||
            src->g.unknown.function_table != reinterpret_cast<uint64_t>(resourceTable()) ||
            dst->g.unknown.function_table != reinterpret_cast<uint64_t>(resourceTable()))
        {
            AME_LOG_WARN("d3d12_xs", "recordTextureBlit: invalid guest COM object handle");
            return false;
        }
        if (src->va == 0 || dst->va == 0 || src->desc.dimension == kResourceDimensionBuffer ||
            dst->desc.dimension == kResourceDimensionBuffer)
        {
            AME_LOG_WARN("d3d12_xs", "recordTextureBlit: source and destination must be texture resources");
            return false;
        }

        TextureBlitPayload payload{};
        payload.src_va = src->va;
        payload.src_resource = src->desc;
        payload.dst_va = dst->va;
        payload.dst_resource = dst->desc;
        payload.src_width = req.src_width;
        payload.src_height = req.src_height;
        payload.dst_width = req.dst_width;
        payload.dst_height = req.dst_height;
        payload.src_dxgi_format = req.src_dxgi_format;
        payload.dst_dxgi_format = req.dst_dxgi_format;

        std::lock_guard lock(cl->record_mutex);
        if (!cl->open)
        {
            AME_LOG_WARN("d3d12_xs", "recordTextureBlit: command list is closed");
            return false;
        }
        RecordedCommand cmd{.op = RecordedCommand::Kind::blit_texture};
        cmd.data_offset = static_cast<uint32_t>(cl->stream->data.size());
        const auto* bytes = reinterpret_cast<const uint8_t*>(&payload);
        cl->stream->data.insert(cl->stream->data.end(), bytes, bytes + sizeof(payload));
        cl->stream->commands.push_back(cmd);
        return true;
    }

    TextureBlitResult executeTextureBlit(Device& dev, VkCommandBuffer cb, bool queue_has_graphics,
                                         const TextureBlitPayload& p, std::vector<std::function<void()>>& completions,
                                         const QueuePoint& at)
    {
        TextureBlitResult result{};
        if (!dev.images || !dev.vk)
        {
            return result;
        }
        const ImageLockSite lock_site(GpuProfileCpu::image_held_copy);
        std::lock_guard il(dev.images->mutex());

        const VkImageDesc src_desc = dev.imageDescFromResource(p.src_va, p.src_resource, nullptr, true);
        const VkImageDesc dst_desc = dev.imageDescFromResource(p.dst_va, p.dst_resource, nullptr, true);
        VkGuestImage* src_img = dev.images->acquire(src_desc, ImageRole::sampled);
        VkGuestImage* dst_img = dev.images->acquire(dst_desc, ImageRole::storage);
        if (!src_img || !dst_img || src_img->image == dst_img->image)
        {
            return result;
        }

        static std::atomic<int> described{0};
        if (described.fetch_add(1) < 4)
        {
            // Which shadow images live at the blit's addresses: a source that is not the image the GPU wrote (same
            // memory under another key) reads stale guest memory on devices without zero-copy images.
            auto describe = [&](const char* what, uint64_t va, const VkGuestImage* chosen) {
                std::string others;
                dev.images->eachImage([&](VkGuestImage& img) {
                    if (img.desc.va == va)
                    {
                        char buf[96];
                        std::snprintf(buf, sizeof(buf), " [%ux%u fmt %d %s%s]", img.desc.width, img.desc.height,
                                      static_cast<int>(img.desc.format), &img == chosen ? "chosen " : "",
                                      img.gpu_written ? "gpu-written" : (img.loaded ? "loaded" : "empty"));
                        others += buf;
                    }
                });
                AME_LOG_INFO("d3d12_xs", "texture blit %s 0x%llX:%s", what, static_cast<unsigned long long>(va),
                             others.c_str());
            };
            describe("src", p.src_va, src_img);
            describe("dst", p.dst_va, dst_img);
        }
        const uint32_t src_w = p.src_width ? std::min(p.src_width, src_img->desc.width) : src_img->desc.width;
        const uint32_t src_h = p.src_height ? std::min(p.src_height, src_img->desc.height) : src_img->desc.height;
        const uint32_t dst_w = p.dst_width ? std::min(p.dst_width, dst_img->desc.width) : dst_img->desc.width;
        const uint32_t dst_h = p.dst_height ? std::min(p.dst_height, dst_img->desc.height) : dst_img->desc.height;
        if (src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0)
        {
            return result;
        }

        const VkFormat src_view_fmt = resolveViewFormat(*src_img, p.src_dxgi_format);
        const VkFormat dst_view_fmt = resolveViewFormat(*dst_img, p.dst_dxgi_format);
        const bool color_pair =
            src_img->aspects == VK_IMAGE_ASPECT_COLOR_BIT && dst_img->aspects == VK_IMAGE_ASPECT_COLOR_BIT;

        VkFormatProperties src_props{};
        VkFormatProperties dst_props{};
        vkGetPhysicalDeviceFormatProperties(dev.vk->physicalDevice(), src_view_fmt, &src_props);
        vkGetPhysicalDeviceFormatProperties(dev.vk->physicalDevice(), dst_view_fmt, &dst_props);

        const bool view_matches_image = src_view_fmt == src_img->desc.format && dst_view_fmt == dst_img->desc.format;
        const bool can_vk_blit = queue_has_graphics && color_pair && view_matches_image &&
                                 !src_img->zero_copy && !dst_img->zero_copy &&
                                 (src_props.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) != 0 &&
                                 (dst_props.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0;
        const bool src_linear = (src_props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
        const bool can_copy = !src_img->desc.block_compressed && !dst_img->desc.block_compressed &&
                              src_img->desc.texel_bytes == dst_img->desc.texel_bytes &&
                              src_img->aspects == dst_img->aspects;

        const bool partial_dst = dst_w < dst_img->desc.width || dst_h < dst_img->desc.height;
        // Level 0 of a single-layer destination is overwritten whole when it is not partial and the path taken
        // fills it: a blit always does, and the compute blit falls back to the copy, which needs a source as large.
        // Then its previous contents are not loaded; everything else of the destination is.
        const bool whole_level = !partial_dst && dst_img->desc.layers == 1u && dst_img->desc.depth == 1u &&
                                 (can_vk_blit || (can_copy && color_pair && src_w >= dst_w && src_h >= dst_h));
        auto prepare_if_needed = [&](VkGuestImage& img, uint32_t overwritten_levels) {
            if (dev.images->needsPrepare(img, true))
            {
                recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
                dev.images->prepare(cb, img, true, &completions, overwritten_levels);
            }
        };
        prepare_if_needed(*src_img, 0);
        prepare_if_needed(*dst_img, whole_level ? 1u : 0u);
        dev.images->referenced(cb, *src_img);
        dev.images->referenced(cb, *dst_img);
        // Shader stores to a depth/stencil image's planes reach it before the copy below reads or partly
        // overwrites it (as in Translation::copyTexture; only a queue with graphics may copy them back).
        if (queue_has_graphics)
        {
            for (VkGuestImage* img : {src_img, dst_img})
            {
                if (img->planes_newer != 0)
                {
                    dev.images->resolvePlanes(cb, *img, completions);
                }
            }
        }

        auto trace = [&](const char* how) {
            if (rgb9e5Trace() && (src_img->rgb9e5_as_b10g11r11 || dst_img->rgb9e5_as_b10g11r11 ||
                                  src_view_fmt == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 ||
                                  dst_view_fmt == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32))
            {
                static std::atomic<int> n{0};
                if (n.fetch_add(1) < 16)
                {
                    AME_LOG_INFO("d3d12_xs", "rgb9e5: texture blit 0x%llX (view %d%s) -> 0x%llX (view %d%s) by %s",
                                 static_cast<unsigned long long>(p.src_va), static_cast<int>(src_view_fmt),
                                 src_img->rgb9e5_as_b10g11r11 ? " substitute" : "",
                                 static_cast<unsigned long long>(p.dst_va), static_cast<int>(dst_view_fmt),
                                 dst_img->rgb9e5_as_b10g11r11 ? " substitute" : "", how);
                }
            }
        };

        if (can_vk_blit)
        {
            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
            VkImageBlit region{};
            region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.srcOffsets[0] = {0, 0, 0};
            region.srcOffsets[1] = {static_cast<int32_t>(src_w), static_cast<int32_t>(src_h), 1};
            region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.dstOffsets[0] = {0, 0, 0};
            region.dstOffsets[1] = {static_cast<int32_t>(dst_w), static_cast<int32_t>(dst_h), 1};
            vkCmdBlitImage(cb, src_img->image, VK_IMAGE_LAYOUT_GENERAL, dst_img->image, VK_IMAGE_LAYOUT_GENERAL, 1,
                           &region, src_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
            trace("vkCmdBlitImage");
            dev.images->gpuWrote(*dst_img);
            dev.images->aspectsWritten(*dst_img, at, &completions);
            result.dst_image = dst_img;
            return result;
        }

        const bool can_compute_blit =
            color_pair && src_img->desc.type == VK_IMAGE_TYPE_2D && dst_img->desc.type == VK_IMAGE_TYPE_2D &&
            src_img->desc.samples == VK_SAMPLE_COUNT_1_BIT && dst_img->desc.samples == VK_SAMPLE_COUNT_1_BIT &&
            (dst_img->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0 && dev.vk->storageImageWriteWithoutFormat() &&
            (src_props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0 &&
            (dst_props.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;

        if (can_compute_blit &&
            dispatchComputeBlit(dev, cb, *src_img, src_view_fmt, *dst_img, dst_view_fmt, src_w, src_h, dst_w, dst_h,
                                src_linear, completions))
        {
            trace("compute");
            dev.images->gpuWrote(*dst_img);
            dev.images->aspectsWritten(*dst_img, at, &completions);
            result.dst_image = dst_img;
            result.rebound_descriptors = true;
            return result;
        }

        if (can_copy)
        {
            recordMemoryBarrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
            VkImageCopy region{};
            region.srcSubresource = {src_img->aspects, 0, 0, 1};
            region.dstSubresource = {dst_img->aspects, 0, 0, 1};
            region.extent = {std::min(src_w, dst_w), std::min(src_h, dst_h), 1};
            vkCmdCopyImage(cb, src_img->image, VK_IMAGE_LAYOUT_GENERAL, dst_img->image, VK_IMAGE_LAYOUT_GENERAL, 1,
                           &region);
            // Between a substitute and a native RGB9E5 image the copy must also change the encoding.
            const VkGuestImage& native = src_img->rgb9e5_as_b10g11r11 ? *dst_img : *src_img;
            if (src_img->rgb9e5_as_b10g11r11 != dst_img->rgb9e5_as_b10g11r11 &&
                native.desc.format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 &&
                dev.images->convertRgb9e5(cb, *dst_img, region.dstSubresource, region.dstOffset, region.extent,
                                          src_img->rgb9e5_as_b10g11r11, completions))
            {
                result.rebound_descriptors = true;
                trace("vkCmdCopyImage, converted");
            }
            else
            {
                trace("vkCmdCopyImage (bits unchanged)");
            }
            dev.images->gpuWrote(*dst_img);
            dev.images->aspectsWritten(*dst_img, at, &completions);
            result.dst_image = dst_img;
            return result;
        }

        static std::atomic<bool> logged{false};
        if (!logged.exchange(true))
        {
            AME_LOG_WARN("d3d12_xs",
                         "executeTextureBlit: unsupported format/queue combination (src_fmt=%d, dst_fmt=%d, gfx=%d)",
                         static_cast<int>(src_view_fmt), static_cast<int>(dst_view_fmt), queue_has_graphics ? 1 : 0);
        }
        return result;
    }
} // namespace ame::xbox::d3d12
