#include "apps/dev/diff_runner.hpp"

#include "apps/dev/shader_archive.hpp"
#include "common/config.hpp"
#include "common/text.hpp"
#include "shader/dxbc.hpp"

#include <spirv/unified1/spirv.hpp>

#include <algorithm>
#include <bit>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <set>
#include <unordered_map>
#include <type_traits>
#include <utility>

namespace ame::dev
{
    namespace
    {
        using shader::ImageDim;
        using shader::ResourceBinding;
        using shader::ResourceKind;
        using shader::SampledType;

        // Interned pool slots behind each bindless array (slot 0 is the null descriptor where the device has one)
        // and guest heap slots in the indirection tables.
        constexpr uint32_t kPoolSlots = 8;
        constexpr uint32_t kHeapSlots = 256;
        // What the user-data dwords of bindless tables hold: any non-zero address the indirection headers agree on.
        constexpr uint32_t kResourceHeapVa = 0x00100000u;
        constexpr uint32_t kSamplerHeapVa = 0x00200000u;
        // Set 0 holds the plan's own bindings; bindless_layout names the pool sets behind it.
        constexpr uint32_t kLocalSet = 0;
        constexpr uint32_t kSets = 3;
        constexpr VkDeviceSize kBufferBytes = 64u * 1024u;
        // Values buffers and integer images hold: small enough to work as indices and counts.
        constexpr uint32_t kSmallValues = 64;

        void setError(std::string* error, std::string msg)
        {
            if (error != nullptr)
            {
                *error = std::move(msg);
            }
        }

        std::string vkError(const char* what, VkResult res)
        {
            return std::string(what) + " failed (VkResult " + std::to_string(static_cast<int32_t>(res)) + ")";
        }

        uint32_t mix(uint64_t seed, uint64_t tag, uint64_t index) noexcept
        {
            uint64_t x = seed + tag * 0x9E3779B97F4A7C15ull + index * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
            return static_cast<uint32_t>((x ^ (x >> 31)) >> 16);
        }

        uint32_t unitFloatBits(uint32_t h) noexcept
        {
            const float f = static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
            uint32_t bits = 0;
            std::memcpy(&bits, &f, sizeof(bits));
            return bits;
        }

        enum class Fill : uint8_t
        {
            mixed,  // three small unsigned integers for every float in [0, 1)
            floats, // floats in [0, 1)
            ints,   // small unsigned integers
        };

        void fillWords(uint32_t* dst, size_t words, Fill fill, uint64_t seed, uint64_t tag) noexcept
        {
            for (size_t i = 0; i < words; ++i)
            {
                const uint32_t h = mix(seed, tag, i);
                const bool as_float = fill == Fill::floats || (fill == Fill::mixed && (h & 3u) == 0u);
                dst[i] = as_float ? unitFloatBits(h) : (h >> 8) % kSmallValues;
            }
        }

        Fill fillFor(SampledType t) noexcept
        {
            return t == SampledType::f32 ? Fill::floats : Fill::ints;
        }

        VkDescriptorType descriptorType(ResourceKind k) noexcept
        {
            switch (k)
            {
            case ResourceKind::storage_image: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            case ResourceKind::sampled_image: return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            case ResourceKind::sampler: return VK_DESCRIPTOR_TYPE_SAMPLER;
            case ResourceKind::uniform_texel_buffer: return VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
            case ResourceKind::storage_texel_buffer: return VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
            default: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            }
        }

        VkFormat texelBufferFormat(SampledType t) noexcept
        {
            return t == SampledType::f32 ? VK_FORMAT_R32_SFLOAT
                   : t == SampledType::i32 ? VK_FORMAT_R32_SINT
                                           : VK_FORMAT_R32_UINT;
        }

        const DiffEnvLayout::TypedFormat* typedFormat(const DiffEnvLayout& layout, uint32_t binding) noexcept
        {
            for (const DiffEnvLayout::TypedFormat& f : layout.typed_formats)
            {
                if (f.binding == binding) return &f;
            }
            return nullptr;
        }

        // V# words 1..3 and the base byte offset of a buffer of `bytes` (typed_buffer_table_layout): 32-bit single
        // channel of the sampled type with a 4-byte stride, or `f`.
        std::array<uint32_t, 4> typedTableEntry(SampledType t, VkDeviceSize bytes,
                                                const DiffEnvLayout::TypedFormat* f) noexcept
        {
            // BUF_FMT_32 FLOAT / SINT / UINT, identity DST_SEL.
            const uint32_t format = f != nullptr ? f->gfx10 : t == SampledType::f32 ? 22u : t == SampledType::i32 ? 21u : 20u;
            const uint32_t stride = f != nullptr ? f->bytes : 4u;
            constexpr uint32_t identity = 4u | (5u << 3) | (6u << 6) | (7u << 9);
            return {stride << 16, static_cast<uint32_t>(bytes / stride), identity | (format << 12) | (1u << 24), 0u};
        }

        struct ImageSpec
        {
            ImageDim dim{ImageDim::d2};
            SampledType stype{SampledType::f32};
            bool storage{false};
            bool atomic{false}; // declared R32ui / R32i
            bool atomic64{false}; // declared R64ui

            bool operator==(const ImageSpec&) const = default;
        };

        struct Buffer
        {
            VkBuffer buffer{VK_NULL_HANDLE};
            VkDeviceMemory memory{VK_NULL_HANDLE};
            VkBufferView view{VK_NULL_HANDLE};
            VkDeviceSize size{0};
            uint8_t* mapped{nullptr};
            VkDeviceAddress address{0}; // guest memory regions only
            // Contents each run starts from (empty: left alone).
            std::vector<uint32_t> initial{};
        };

        struct Image
        {
            VkImage image{VK_NULL_HANDLE};
            VkDeviceMemory memory{VK_NULL_HANDLE};
            VkImageView view{VK_NULL_HANDLE};
            VkExtent3D extent{1, 1, 1};
            uint32_t layers{1};
            uint32_t mips{1};
            uint32_t texel_bytes{16};
            bool storage{false};
            bool multisampled{false};
            Buffer* staging{nullptr};
            Buffer* readback{nullptr};
        };

        VkExtent3D mipExtent(const Image& img, uint32_t level) noexcept
        {
            return {std::max(img.extent.width >> level, 1u), std::max(img.extent.height >> level, 1u),
                    std::max(img.extent.depth >> level, 1u)};
        }

        VkDeviceSize mipBytes(const Image& img, uint32_t level) noexcept
        {
            const VkExtent3D e = mipExtent(img, level);
            return VkDeviceSize{e.width} * e.height * e.depth * img.layers * img.texel_bytes;
        }

        struct OutputRef
        {
            std::string label{};
            bool f32{false};
            const Buffer* buffer{nullptr};
            const Buffer* initial{nullptr}; // the buffer whose `initial` words this resource starts from
            uint32_t texel_bytes{0};
            uint32_t width{0};
        };

        VkImageAspectFlags depthAspects(VkFormat f) noexcept
        {
            switch (f)
            {
            case VK_FORMAT_D32_SFLOAT_S8_UINT:
            case VK_FORMAT_D24_UNORM_S8_UINT: return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
            default: return VK_IMAGE_ASPECT_DEPTH_BIT;
            }
        }
    } // namespace

    struct DiffRunner::Env::State
    {
        DiffRunner* runner{nullptr};
        VkDevice device{VK_NULL_HANDLE};
        // Deques: resources are referred to by pointer while more are added.
        std::deque<Buffer> buffers{};
        std::deque<Image> images{};
        std::deque<Image> attachments{};
        VkSampler sampler{VK_NULL_HANDLE};
        std::vector<VkDescriptorSetLayout> set_layouts{};
        VkPipelineLayout pipeline_layout{VK_NULL_HANDLE};
        VkDescriptorPool descriptor_pool{VK_NULL_HANDLE};
        std::vector<VkDescriptorSet> sets{};
        VkCommandPool command_pool{VK_NULL_HANDLE};
        VkCommandBuffer command_buffer{VK_NULL_HANDLE};
        VkFence fence{VK_NULL_HANDLE};
        DiffEnvLayout layout{};
        VkPipelineStageFlags shader_stages{0}; // pipeline stages of layout.stages
        std::vector<uint32_t> push{};
        std::vector<OutputRef> outputs{};
        // Draws only: one per location of layout.color_formats (null: none), then depth / stencil.
        std::array<Image*, 8> colors{};
        Image* depth{nullptr};
        Buffer* depth_readback{nullptr};
        Buffer* stencil_readback{nullptr};
        Buffer* vertex_buffer{nullptr};
        Buffer* xfb_buffer{nullptr};

        ~State()
        {
            // After a hang the device may never go idle again; the process is about to exit anyway.
            if (device == VK_NULL_HANDLE || runner->dead_.load())
            {
                return;
            }
            if (fence != VK_NULL_HANDLE) vkDestroyFence(device, fence, nullptr);
            if (command_pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, command_pool, nullptr);
            if (descriptor_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
            if (pipeline_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
            for (const VkDescriptorSetLayout l : set_layouts)
            {
                vkDestroyDescriptorSetLayout(device, l, nullptr);
            }
            if (sampler != VK_NULL_HANDLE) vkDestroySampler(device, sampler, nullptr);
            for (const auto* list : {&images, &attachments})
            {
                for (const Image& i : *list)
                {
                    if (i.view != VK_NULL_HANDLE) vkDestroyImageView(device, i.view, nullptr);
                    if (i.image != VK_NULL_HANDLE) vkDestroyImage(device, i.image, nullptr);
                    if (i.memory != VK_NULL_HANDLE) vkFreeMemory(device, i.memory, nullptr);
                }
            }
            for (const Buffer& b : buffers)
            {
                if (b.view != VK_NULL_HANDLE) vkDestroyBufferView(device, b.view, nullptr);
                if (b.buffer != VK_NULL_HANDLE) vkDestroyBuffer(device, b.buffer, nullptr);
                if (b.memory != VK_NULL_HANDLE) vkFreeMemory(device, b.memory, nullptr);
            }
        }
    };

    namespace
    {
        using EnvState = DiffRunner::Env::State;

        // Builds the resources of one environment; every method returns false with `error` set on failure.
        struct EnvBuilder
        {
            EnvState& s;
            VkPhysicalDevice physical_device;
            uint64_t seed;
            bool linear_float_filter;
            uint32_t mip_levels;
            bool device_local{false}; // data buffers (addFilledBuffer, guest regions) in device-local memory
            std::string error{};

            bool fail(std::string msg)
            {
                error = std::move(msg);
                return false;
            }

            bool allocate(const VkMemoryRequirements& reqs, VkMemoryPropertyFlags flags, VkDeviceMemory& memory,
                          bool device_address = false)
            {
                VkPhysicalDeviceMemoryProperties props{};
                vkGetPhysicalDeviceMemoryProperties(physical_device, &props);
                for (uint32_t i = 0; i < props.memoryTypeCount; ++i)
                {
                    if ((reqs.memoryTypeBits & (1u << i)) == 0u || (props.memoryTypes[i].propertyFlags & flags) != flags)
                    {
                        continue;
                    }
                    VkMemoryAllocateInfo ai{};
                    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                    ai.allocationSize = reqs.size;
                    ai.memoryTypeIndex = i;
                    VkMemoryAllocateFlagsInfo flags_info{};
                    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
                    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
                    if (device_address) ai.pNext = &flags_info;
                    const VkResult res = vkAllocateMemory(s.device, &ai, nullptr, &memory);
                    return res == VK_SUCCESS || fail(vkError("vkAllocateMemory", res));
                }
                return fail("no suitable Vulkan memory type");
            }

            Buffer* addBuffer(VkDeviceSize bytes, VkBufferUsageFlags usage, bool device_address = false,
                              bool data = false)
            {
                Buffer& b = s.buffers.emplace_back();
                b.size = bytes;
                VkBufferCreateInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
                bi.size = bytes;
                bi.usage = usage | (device_address ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0u);
                bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                VkResult res = vkCreateBuffer(s.device, &bi, nullptr, &b.buffer);
                if (res != VK_SUCCESS)
                {
                    fail(vkError("vkCreateBuffer", res));
                    return nullptr;
                }
                VkMemoryRequirements reqs{};
                vkGetBufferMemoryRequirements(s.device, b.buffer, &reqs);
                const VkMemoryPropertyFlags local = data && device_local ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : 0u;
                if (!allocate(reqs, local | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                              b.memory, device_address))
                {
                    return nullptr;
                }
                void* mapped = nullptr;
                if ((res = vkBindBufferMemory(s.device, b.buffer, b.memory, 0)) != VK_SUCCESS ||
                    (res = vkMapMemory(s.device, b.memory, 0, VK_WHOLE_SIZE, 0, &mapped)) != VK_SUCCESS)
                {
                    fail(vkError("binding or mapping buffer memory", res));
                    return nullptr;
                }
                b.mapped = static_cast<uint8_t*>(mapped);
                if (device_address)
                {
                    VkBufferDeviceAddressInfo ai{};
                    ai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
                    ai.buffer = b.buffer;
                    b.address = vkGetBufferDeviceAddress(s.device, &ai);
                }
                return &b;
            }

            Buffer* addFilledBuffer(VkDeviceSize bytes, VkBufferUsageFlags usage, Fill fill, uint64_t tag)
            {
                Buffer* b = addBuffer(bytes, usage, false, true);
                if (b != nullptr)
                {
                    b->initial.resize(bytes / sizeof(uint32_t));
                    fillWords(b->initial.data(), b->initial.size(), fill, seed, tag);
                }
                return b;
            }

            Buffer* addWordBuffer(std::vector<uint32_t> words)
            {
                Buffer* b = addBuffer(std::max<VkDeviceSize>(words.size() * sizeof(uint32_t), 16u),
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
                if (b != nullptr)
                {
                    b->initial = std::move(words);
                    b->initial.resize(b->size / sizeof(uint32_t), 0u);
                }
                return b;
            }

            Buffer* addTexelBuffer(SampledType stype, bool storage, uint64_t tag, VkDeviceSize bytes,
                                   VkFormat format = VK_FORMAT_UNDEFINED)
            {
                Buffer* b = addFilledBuffer(bytes,
                                            storage ? VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT
                                                    : VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT,
                                            fillFor(stype), tag);
                if (b == nullptr)
                {
                    return nullptr;
                }
                VkBufferViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO;
                vi.buffer = b->buffer;
                vi.format = format != VK_FORMAT_UNDEFINED ? format : texelBufferFormat(stype);
                vi.range = VK_WHOLE_SIZE;
                const VkResult res = vkCreateBufferView(s.device, &vi, nullptr, &b->view);
                if (res != VK_SUCCESS)
                {
                    fail(vkError("vkCreateBufferView", res));
                    return nullptr;
                }
                return b;
            }

            Image* addImage(const ImageSpec& spec, uint64_t tag)
            {
                Image& img = s.images.emplace_back();
                img.storage = spec.storage;
                img.texel_bytes = spec.atomic64 ? 8u : spec.atomic ? 4u : 16u;
                VkImageCreateInfo ii{};
                ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                ii.imageType = VK_IMAGE_TYPE_2D;
                ii.mipLevels = 1;
                ii.samples = VK_SAMPLE_COUNT_1_BIT;
                ii.tiling = VK_IMAGE_TILING_OPTIMAL;
                ii.usage = (spec.storage ? VK_IMAGE_USAGE_STORAGE_BIT : VK_IMAGE_USAGE_SAMPLED_BIT) |
                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
                ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D;
                switch (spec.dim)
                {
                case ImageDim::d1:
                case ImageDim::d1_array:
                    ii.imageType = VK_IMAGE_TYPE_1D;
                    img.extent = {64, 1, 1};
                    img.layers = spec.dim == ImageDim::d1_array ? 4u : 1u;
                    view_type = spec.dim == ImageDim::d1_array ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
                    break;
                case ImageDim::d2:
                case ImageDim::d2_array:
                case ImageDim::d2_msaa:
                case ImageDim::d2_msaa_array:
                {
                    const bool arrayed = spec.dim == ImageDim::d2_array || spec.dim == ImageDim::d2_msaa_array;
                    img.extent = {32, 32, 1};
                    img.layers = arrayed ? 4u : 1u;
                    view_type = arrayed ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
                    img.multisampled = spec.dim == ImageDim::d2_msaa || spec.dim == ImageDim::d2_msaa_array;
                    if (img.multisampled) ii.samples = VK_SAMPLE_COUNT_4_BIT;
                    break;
                }
                case ImageDim::d3:
                    ii.imageType = VK_IMAGE_TYPE_3D;
                    img.extent = {16, 16, 16};
                    view_type = VK_IMAGE_VIEW_TYPE_3D;
                    break;
                case ImageDim::cube:
                    ii.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
                    img.extent = {32, 32, 1};
                    img.layers = 6;
                    view_type = VK_IMAGE_VIEW_TYPE_CUBE;
                    break;
                }
                const bool is_float = spec.stype == SampledType::f32;
                ii.format = spec.atomic64 ? VK_FORMAT_R64_UINT
                            : spec.atomic ? (spec.stype == SampledType::i32 ? VK_FORMAT_R32_SINT : VK_FORMAT_R32_UINT)
                            : is_float ? VK_FORMAT_R32G32B32A32_SFLOAT
                            : spec.stype == SampledType::i32 ? VK_FORMAT_R32G32B32A32_SINT
                                                             : VK_FORMAT_R32G32B32A32_UINT;
                ii.extent = img.extent;
                ii.arrayLayers = img.layers;
                if (!spec.storage && !img.multisampled)
                {
                    const uint32_t largest = std::max({img.extent.width, img.extent.height, img.extent.depth});
                    img.mips = std::clamp<uint32_t>(mip_levels, 1u, static_cast<uint32_t>(std::bit_width(largest)));
                    ii.mipLevels = img.mips;
                }

                VkImageFormatProperties fp{};
                if (vkGetPhysicalDeviceImageFormatProperties(physical_device, ii.format, ii.imageType, ii.tiling, ii.usage,
                                                             ii.flags, &fp) != VK_SUCCESS ||
                    (fp.sampleCounts & ii.samples) == 0u)
                {
                    fail(std::string("the device has no ") + (img.multisampled ? "multisampled " : "") +
                         (spec.storage ? "storage" : "sampled") + " image of the needed format");
                    return nullptr;
                }
                VkResult res = vkCreateImage(s.device, &ii, nullptr, &img.image);
                if (res != VK_SUCCESS)
                {
                    fail(vkError("vkCreateImage", res));
                    return nullptr;
                }
                VkMemoryRequirements reqs{};
                vkGetImageMemoryRequirements(s.device, img.image, &reqs);
                if (!allocate(reqs, 0, img.memory))
                {
                    return nullptr;
                }
                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.image = img.image;
                vi.viewType = view_type;
                vi.format = ii.format;
                vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, img.mips, 0, img.layers};
                if ((res = vkBindImageMemory(s.device, img.image, img.memory, 0)) != VK_SUCCESS ||
                    (res = vkCreateImageView(s.device, &vi, nullptr, &img.view)) != VK_SUCCESS)
                {
                    fail(vkError("binding image memory or creating its view", res));
                    return nullptr;
                }
                if (!img.multisampled)
                {
                    VkDeviceSize bytes = 0;
                    for (uint32_t level = 0; level < img.mips; ++level)
                    {
                        bytes += mipBytes(img, level);
                    }
                    img.staging = addFilledBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, fillFor(spec.stype), tag);
                    if (img.staging == nullptr)
                    {
                        return nullptr;
                    }
                    // Storage images have a single level.
                    if (spec.storage && (img.readback = addBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) == nullptr)
                    {
                        return nullptr;
                    }
                }
                return &img;
            }

            Image* addAttachment(VkFormat format, bool depth)
            {
                Image& img = s.attachments.emplace_back();
                img.extent = {s.layout.extent.width, s.layout.extent.height, 1};
                VkImageCreateInfo ii{};
                ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                ii.imageType = VK_IMAGE_TYPE_2D;
                ii.format = format;
                ii.extent = img.extent;
                ii.mipLevels = 1;
                ii.arrayLayers = 1;
                ii.samples = VK_SAMPLE_COUNT_1_BIT;
                ii.tiling = VK_IMAGE_TILING_OPTIMAL;
                ii.usage = (depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) |
                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                ii.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
                ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                VkResult res = vkCreateImage(s.device, &ii, nullptr, &img.image);
                if (res != VK_SUCCESS)
                {
                    fail(vkError("vkCreateImage (attachment)", res));
                    return nullptr;
                }
                VkMemoryRequirements reqs{};
                vkGetImageMemoryRequirements(s.device, img.image, &reqs);
                if (!allocate(reqs, 0, img.memory))
                {
                    return nullptr;
                }
                VkImageViewCreateInfo vi{};
                vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                vi.image = img.image;
                vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
                vi.format = format;
                vi.subresourceRange = {depthAspects(format), 0, 1, 0, 1};
                if (!depth)
                {
                    vi.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                }
                if ((res = vkBindImageMemory(s.device, img.image, img.memory, 0)) != VK_SUCCESS ||
                    (res = vkCreateImageView(s.device, &vi, nullptr, &img.view)) != VK_SUCCESS)
                {
                    fail(vkError("binding attachment memory or creating its view", res));
                    return nullptr;
                }
                return &img;
            }

            // A readback buffer for `texel_bytes`-byte pixels that starts out as the clear value, so written_dwords
            // counts what the draw changed.
            Buffer* addReadback(std::string label, bool f32, uint32_t texel_bytes, uint32_t clear_word)
            {
                const VkDeviceSize bytes = VkDeviceSize{s.layout.extent.width} * s.layout.extent.height * texel_bytes;
                Buffer* b = addBuffer(std::max<VkDeviceSize>(bytes, 4u), VK_BUFFER_USAGE_TRANSFER_DST_BIT);
                if (b == nullptr) return nullptr;
                b->initial.assign(b->size / sizeof(uint32_t), clear_word);
                s.outputs.push_back({std::move(label), f32, b, b, texel_bytes});
                return b;
            }

            // Attachments, vertex and transform feedback buffers of a draw.
            bool addDrawTargets()
            {
                if (!s.layout.vertex_data.empty())
                {
                    s.vertex_buffer = addBuffer(s.layout.vertex_data.size() * sizeof(uint32_t), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
                    if (s.vertex_buffer == nullptr) return false;
                    s.vertex_buffer->initial = s.layout.vertex_data;
                }
                if (s.layout.xfb_stride != 0u)
                {
                    s.xfb_buffer = addBuffer(VkDeviceSize{s.layout.xfb_stride} * s.layout.xfb_vertices,
                                             VK_BUFFER_USAGE_TRANSFORM_FEEDBACK_BUFFER_BIT_EXT);
                    if (s.xfb_buffer == nullptr) return false;
                    s.xfb_buffer->initial.assign(s.xfb_buffer->size / sizeof(uint32_t), kDiffClearWord);
                    s.outputs.push_back({"xfb", false, s.xfb_buffer, s.xfb_buffer, s.layout.xfb_stride});
                }
                for (uint32_t i = 0; i < s.layout.color_formats.size(); ++i)
                {
                    const VkFormat format = s.layout.color_formats[i];
                    if (format == VK_FORMAT_UNDEFINED) continue;
                    if ((s.colors[i] = addAttachment(format, false)) == nullptr) return false;
                    s.colors[i]->readback = addReadback("rt" + std::to_string(i), format == VK_FORMAT_R32G32B32A32_SFLOAT,
                                                        16u, kDiffClearWord);
                    if (s.colors[i]->readback == nullptr) return false;
                }
                const VkFormat ds = s.layout.depth_format;
                if (ds == VK_FORMAT_UNDEFINED) return true;
                if ((s.depth = addAttachment(ds, true)) == nullptr) return false;
                uint32_t clear_depth = 0;
                std::memcpy(&clear_depth, &kDiffClearDepth, sizeof(clear_depth));
                if ((s.depth_readback = addReadback("depth", true, 4u, clear_depth)) == nullptr) return false;
                if ((depthAspects(ds) & VK_IMAGE_ASPECT_STENCIL_BIT) != 0u)
                {
                    s.stencil_readback = addReadback("stencil", false, 1u, kDiffClearStencil * 0x01010101u);
                    if (s.stencil_readback == nullptr) return false;
                }
                return true;
            }

            bool addSampler()
            {
                if (s.sampler != VK_NULL_HANDLE)
                {
                    return true;
                }
                VkSamplerCreateInfo si{};
                si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
                si.magFilter = si.minFilter = linear_float_filter ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
                si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                // Depth-compare samples go through the same sampler; plain samples ignore the function.
                si.compareEnable = VK_TRUE;
                si.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
                si.maxLod = VK_LOD_CLAMP_NONE;
                const VkResult res = vkCreateSampler(s.device, &si, nullptr, &s.sampler);
                return res == VK_SUCCESS || fail(vkError("vkCreateSampler", res));
            }

            void addOutput(std::string label, bool f32, const Buffer* buffer)
            {
                s.outputs.push_back({std::move(label), f32, buffer, buffer});
            }

            // Storage images are compared through their readback copies; other images have nothing to compare.
            void addOutput(std::string label, bool f32, const Image& img)
            {
                if (img.readback != nullptr)
                {
                    s.outputs.push_back({std::move(label), f32, img.readback, img.staging, img.texel_bytes, img.extent.width});
                }
            }
        };

        // The descriptor writes of an environment and the infos they point to.
        struct Writes
        {
            std::deque<VkDescriptorBufferInfo> buffer_infos{};
            std::deque<VkDescriptorImageInfo> image_infos{};
            std::deque<VkBufferView> views{};
            std::vector<VkWriteDescriptorSet> writes{};
            std::vector<uint32_t> sets{}; // per write: the set index its dstSet is resolved from

            VkWriteDescriptorSet& add(uint32_t set, uint32_t binding, uint32_t element, VkDescriptorType type)
            {
                VkWriteDescriptorSet& w = writes.emplace_back();
                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                sets.push_back(set);
                w.dstBinding = binding;
                w.dstArrayElement = element;
                w.descriptorCount = 1;
                w.descriptorType = type;
                return w;
            }

            void buffer(uint32_t set, uint32_t binding, uint32_t element, const Buffer* b)
            {
                buffer_infos.push_back({b != nullptr ? b->buffer : VK_NULL_HANDLE, 0, VK_WHOLE_SIZE});
                add(set, binding, element, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &buffer_infos.back();
            }

            void texelBuffer(uint32_t set, uint32_t binding, uint32_t element, bool storage, const Buffer* b)
            {
                views.push_back(b != nullptr ? b->view : VK_NULL_HANDLE);
                add(set, binding, element,
                    storage ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER)
                    .pTexelBufferView = &views.back();
            }

            void image(uint32_t set, uint32_t binding, uint32_t element, bool storage, const Image* img)
            {
                image_infos.push_back({VK_NULL_HANDLE, img != nullptr ? img->view : VK_NULL_HANDLE,
                                       storage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
                add(set, binding, element, storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
                    .pImageInfo = &image_infos.back();
            }

            void sampler(uint32_t set, uint32_t binding, uint32_t element, VkSampler sampler)
            {
                image_infos.push_back({sampler, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED});
                add(set, binding, element, VK_DESCRIPTOR_TYPE_SAMPLER).pImageInfo = &image_infos.back();
            }
        };

        template <typename T>
        void addUnique(std::vector<T>& v, const T& value)
        {
            if (std::find(v.begin(), v.end(), value) == v.end())
            {
                v.push_back(value);
            }
        }

        std::vector<uint32_t> indirectionTable(uint32_t heap_va, uint64_t seed, uint64_t tag)
        {
            std::vector<uint32_t> words{heap_va, kHeapSlots, kPoolSlots - 1u, 0u};
            for (uint32_t i = 0; i < kHeapSlots; ++i)
            {
                words.push_back(1u + mix(seed, tag, i) % (kPoolSlots - 1u));
            }
            return words;
        }

        void applyPatches(std::span<const DiffPatch> patches, uint32_t binding, std::vector<uint32_t>& words)
        {
            for (const DiffPatch& p : patches)
            {
                if (p.binding != binding) continue;
                uint32_t k = 0;
                for (size_t at = p.offset / 4u; at + p.words.size() <= words.size(); at += p.stride / 4u, ++k)
                {
                    std::copy(p.words.begin(), p.words.end(), words.begin() + static_cast<ptrdiff_t>(at));
                    for (const DiffPatch::Index& x : p.index)
                    {
                        uint32_t v = k / x.div;
                        if (x.mod != 0u) v %= x.mod;
                        if (x.as_float) words[at + x.word] = std::bit_cast<uint32_t>(static_cast<float>(v) * x.scale);
                        else words[at + x.word] |= v << x.shift;
                    }
                    if (p.stride < 4u) break;
                }
            }
        }

        // address_table_layout words for the guest regions behind `buffers` (same order as `regions`).
        // address_table_layout words for `ranges` (any order).
        std::vector<uint32_t> addressTable(const std::vector<DiffGuestRegion>& regions, const std::vector<const Buffer*>& buffers,
                                           uint32_t padding)
        {
            std::vector<DiffEnvLayout::AsRange> ranges;
            uint64_t lo = ~uint64_t{0}, hi = 0;
            for (size_t i = 0; i < regions.size(); ++i)
            {
                ranges.push_back({regions[i].va, regions[i].words.size() * sizeof(uint32_t), buffers[i]->address});
                lo = std::min(lo, regions[i].va);
                hi = std::max(hi, regions[i].va + regions[i].words.size() * sizeof(uint32_t));
            }
            // No address the program computes falls in them; they name the first region's buffer only to hold a
            // valid device address.
            const uint64_t device = buffers.empty() ? 0u : buffers.front()->address;
            for (uint32_t k = 0; k < padding && !regions.empty(); ++k)
            {
                const uint64_t step = 0x2000u * (k / 2u + 1u);
                const uint64_t va = (k % 2u) == 0u ? lo - step : (hi + 0xFFFu) / 0x1000u * 0x1000u + step;
                if ((k % 2u) == 0u && lo < step) continue;
                ranges.push_back({va, 0x1000u, device});
            }
            return shader::address_table_layout::rangeTableWords(std::move(ranges));
        }

        void imageBarrier(VkCommandBuffer cb, const Image& img, VkImageLayout from, VkImageLayout to,
                          VkPipelineStageFlags shader_stages)
        {
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.srcAccessMask = from == VK_IMAGE_LAYOUT_UNDEFINED ? 0u
                              : VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                              VK_ACCESS_SHADER_WRITE_BIT;
            b.oldLayout = from;
            b.newLayout = to;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img.image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, img.mips, 0, img.layers};
            const VkPipelineStageFlags stages = VK_PIPELINE_STAGE_TRANSFER_BIT | shader_stages;
            vkCmdPipelineBarrier(cb, from == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : stages,
                                 stages, 0, 0, nullptr, 0, nullptr, 1, &b);
        }

        // Every level of `img`, packed one after the other.
        std::vector<VkBufferImageCopy> wholeImage(const Image& img, VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT)
        {
            std::vector<VkBufferImageCopy> regions(img.mips);
            VkDeviceSize offset = 0;
            for (uint32_t level = 0; level < img.mips; ++level)
            {
                VkBufferImageCopy& r = regions[level];
                r.bufferOffset = offset;
                r.imageSubresource = {aspect, level, 0, img.layers};
                r.imageExtent = mipExtent(img, level);
                offset += mipBytes(img, level);
            }
            return regions;
        }
    } // namespace

    bool parseDiffGroups(std::string_view s, std::array<uint32_t, 3>& groups)
    {
        groups = {1, 1, 1};
        for (size_t i = 0; i < 3; ++i)
        {
            const size_t x = s.find('x');
            if (!parseDiffNumber(s.substr(0, x), groups[i]) || groups[i] == 0u) return false;
            if (x == std::string_view::npos) return true;
            s = s.substr(x + 1);
        }
        return false;
    }

    bool parseDiffFormat(std::string_view name, DiffEnvLayout::TypedFormat& f)
    {
        struct Named
        {
            std::string_view name;
            VkFormat format;
            uint32_t gfx10; // BUF_FMT
            uint32_t bytes;
        };
        static constexpr Named kFormats[] = {
            {"r8u", VK_FORMAT_R8_UINT, 5, 1},                {"r8", VK_FORMAT_R8_UNORM, 1, 1},
            {"r16u", VK_FORMAT_R16_UINT, 11, 2},             {"r16f", VK_FORMAT_R16_SFLOAT, 13, 2},
            {"r16", VK_FORMAT_R16_UNORM, 7, 2},              {"r32f", VK_FORMAT_R32_SFLOAT, 22, 4},
            {"r32u", VK_FORMAT_R32_UINT, 20, 4},             {"r32i", VK_FORMAT_R32_SINT, 21, 4},
            {"rg32f", VK_FORMAT_R32G32_SFLOAT, 64, 8},       {"rg32u", VK_FORMAT_R32G32_UINT, 62, 8},
            {"rgb32f", VK_FORMAT_R32G32B32_SFLOAT, 74, 12},  {"rgb32u", VK_FORMAT_R32G32B32_UINT, 72, 12},
            {"rgba32f", VK_FORMAT_R32G32B32A32_SFLOAT, 77, 16}, {"rgba32u", VK_FORMAT_R32G32B32A32_UINT, 75, 16},
            {"rg16f", VK_FORMAT_R16G16_SFLOAT, 29, 4},       {"rg16u", VK_FORMAT_R16G16_UINT, 27, 4},
            {"rgba16u", VK_FORMAT_R16G16B16A16_UINT, 69, 8}, {"rgba16f", VK_FORMAT_R16G16B16A16_SFLOAT, 71, 8},
        };
        for (const Named& n : kFormats)
        {
            if (n.name != name) continue;
            f.format = n.format;
            f.gfx10 = n.gfx10;
            f.bytes = n.bytes;
            return true;
        }
        return false;
    }

    bool parseDiffPatch(std::string_view s, DiffPatch& p)
    {
        const size_t colon = s.find(':'), eq = s.find('=');
        if (colon == std::string_view::npos || eq == std::string_view::npos || eq < colon) return false;
        std::string_view where = s.substr(colon + 1, eq - colon - 1);
        const size_t at = where.find('@');
        if (at != std::string_view::npos && !parseDiffNumber(where.substr(at + 1), p.stride)) return false;
        if (!parseDiffNumber(s.substr(0, colon), p.binding) || !parseDiffNumber(where.substr(0, at), p.offset)) return false;
        return parseDiffList(s.substr(eq + 1), p.words, [&p](std::string_view w, uint32_t& out) {
            if (w.find('#') != std::string_view::npos)
            {
                // Terms joined by '|' (OR): integers, or #[/DIV][%MOD][<<SHIFT] / #[/DIV][%MOD][*SCALE].
                out = 0;
                while (!w.empty())
                {
                    const size_t bar = w.find('|');
                    std::string_view term = w.substr(0, bar);
                    w = bar == std::string_view::npos ? std::string_view{} : w.substr(bar + 1);
                    if (!term.starts_with('#'))
                    {
                        uint32_t c = 0;
                        if (!parseDiffNumber(term, c)) return false;
                        out |= c;
                        continue;
                    }
                    DiffPatch::Index& x = p.index.emplace_back();
                    x.word = static_cast<uint32_t>(p.words.size());
                    term.remove_prefix(1);
                    while (!term.empty())
                    {
                        const bool shift = term.starts_with("<<");
                        const char op = term[0];
                        const size_t from = shift ? 2u : 1u;
                        const size_t next = term.find_first_of("/%*<", from);
                        const std::string_view n = term.substr(from, next == std::string_view::npos ? next : next - from);
                        term = next == std::string_view::npos ? std::string_view{} : term.substr(next);
                        if (shift)
                        {
                            if (!parseDiffNumber(n, x.shift) || x.shift >= 32u) return false;
                            continue;
                        }
                        if (op == '/' && (!parseDiffNumber(n, x.div) || x.div == 0u)) return false;
                        if (op == '%' && !parseDiffNumber(n, x.mod)) return false;
                        if (op == '*')
                        {
                            const auto [end, ec] = std::from_chars(n.data(), n.data() + n.size(), x.scale);
                            if (ec != std::errc{} || end != n.data() + n.size()) return false;
                            x.as_float = true;
                        }
                        if (op != '/' && op != '%' && op != '*') return false;
                    }
                }
                return true;
            }
            if (w.find('.') == std::string_view::npos) return parseDiffNumber(w, out);
            float f = 0.0f;
            const auto [end, ec] = std::from_chars(w.data(), w.data() + w.size(), f);
            out = std::bit_cast<uint32_t>(f);
            return ec == std::errc{} && end == w.data() + w.size();
        }) && p.offset % 4u == 0u && p.stride % 4u == 0u;
    }

    DiffRunner::Env::~Env() = default;

    DiffRunner::Pipeline::~Pipeline()
    {
        if (runner_ == nullptr || runner_->dead_.load())
        {
            return;
        }
        if (pipeline_ != VK_NULL_HANDLE) vkDestroyPipeline(runner_->device_, pipeline_, nullptr);
        if (module_ != VK_NULL_HANDLE) vkDestroyShaderModule(runner_->device_, module_, nullptr);
        if (vertex_module_ != VK_NULL_HANDLE) vkDestroyShaderModule(runner_->device_, vertex_module_, nullptr);
    }

    DiffRunner::~DiffRunner()
    {
        if (dead_.load())
        {
            return;
        }
        if (device_ != VK_NULL_HANDLE)
        {
            vkDeviceWaitIdle(device_);
            vkDestroyDevice(device_, nullptr);
        }
        if (instance_ != VK_NULL_HANDLE)
        {
            vkDestroyInstance(instance_, nullptr);
        }
    }

    std::unique_ptr<DiffRunner> DiffRunner::create(std::string_view device, std::string* error)
    {
        std::unique_ptr<DiffRunner> r(new DiffRunner());

        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.pApplicationName = "ame-dev diff-shaders";
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ici.pApplicationInfo = &app;
        VkResult res = vkCreateInstance(&ici, nullptr, &r->instance_);
        if (res != VK_SUCCESS)
        {
            setError(error, vkError("vkCreateInstance", res));
            return nullptr;
        }

        uint32_t count = 0;
        vkEnumeratePhysicalDevices(r->instance_, &count, nullptr);
        std::vector<VkPhysicalDevice> devices(count);
        vkEnumeratePhysicalDevices(r->instance_, &count, devices.data());
        devices.resize(count);
        const bool by_index = !device.empty() && std::all_of(device.begin(), device.end(), [](char c) {
            return c >= '0' && c <= '9';
        });
        std::string known;
        for (uint32_t i = 0; i < count && r->physical_device_ == VK_NULL_HANDLE; ++i)
        {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(devices[i], &props);
            known += "\n  " + std::to_string(i) + ": " + props.deviceName;
            if (props.apiVersion >= VK_API_VERSION_1_3 &&
                (by_index ? std::to_string(i) == device : containsIcase(props.deviceName, device)))
            {
                r->physical_device_ = devices[i];
                r->device_name_ = props.deviceName;
            }
        }
        if (r->physical_device_ == VK_NULL_HANDLE)
        {
            setError(error, "no Vulkan 1.3 device matches '" + std::string(device) + "'; devices:" + known);
            return nullptr;
        }
        const VkPhysicalDevice phys = r->physical_device_;

        uint32_t family_count = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &family_count, nullptr);
        std::vector<VkQueueFamilyProperties> families(family_count);
        vkGetPhysicalDeviceQueueFamilyProperties(phys, &family_count, families.data());
        // A universal queue where there is one, so the same runner can also draw.
        const auto has = [](VkQueueFlags flags) {
            return [flags](const VkQueueFamilyProperties& f) { return (f.queueFlags & flags) == flags && f.queueCount != 0u; };
        };
        auto family = std::find_if(families.begin(), families.end(), has(VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT));
        if (family == families.end())
        {
            family = std::find_if(families.begin(), families.end(), has(VK_QUEUE_COMPUTE_BIT));
        }
        if (family == families.end())
        {
            setError(error, "the device has no compute queue");
            return nullptr;
        }
        r->queue_family_ = static_cast<uint32_t>(family - families.begin());
        r->timestamp_bits_ = family->timestampValidBits;
        {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(phys, &props);
            r->timestamp_period_ns_ = props.limits.timestampPeriod;
        }

        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> exts(ext_count);
        vkEnumerateDeviceExtensionProperties(phys, nullptr, &ext_count, exts.data());
        std::vector<const char*> enabled;
        const auto enable = [&](const char* name) {
            const bool has = std::any_of(exts.begin(), exts.end(), [&](const VkExtensionProperties& e) {
                return std::strcmp(e.extensionName, name) == 0;
            });
            if (has) enabled.push_back(name);
            return has;
        };

        // Everything the device offers is enabled, as translated modules use whatever TargetFeatures allows. Robust
        // buffer and image access keep out-of-range accesses of the random inputs defined.
        VkPhysicalDeviceFeatures2 f2{};
        f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        VkPhysicalDeviceVulkan11Features f11{};
        f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceVulkan13Features f13{};
        f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceRobustness2FeaturesEXT robust2{};
        robust2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
        VkPhysicalDeviceComputeShaderDerivativesFeaturesKHR derivatives{};
        derivatives.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_KHR;
        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic_float{};
        atomic_float.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT;
        VkPhysicalDeviceShaderAtomicFloat2FeaturesEXT atomic_float2{};
        atomic_float2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT;
        VkPhysicalDeviceShaderImageAtomicInt64FeaturesEXT image_atomic_int64{};
        image_atomic_int64.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT;
        VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR max_reconvergence{};
        max_reconvergence.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
        VkPhysicalDeviceTransformFeedbackFeaturesEXT transform_feedback{};
        transform_feedback.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT;
        VkPhysicalDeviceFragmentShaderBarycentricFeaturesKHR barycentric{};
        barycentric.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR;
        VkPhysicalDeviceAccelerationStructureFeaturesKHR accel{};
        accel.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        VkPhysicalDeviceRayQueryFeaturesKHR ray_query{};
        ray_query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        f2.pNext = &f11;
        f11.pNext = &f12;
        f12.pNext = &f13;
        void** tail = &f13.pNext;
        const auto chain = [&](auto& features) {
            *tail = &features;
            tail = &features.pNext;
        };
        if (enable(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME)) chain(robust2);
        if (enable(VK_KHR_COMPUTE_SHADER_DERIVATIVES_EXTENSION_NAME)) chain(derivatives);
        if (enable(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME))
        {
            chain(atomic_float);
            if (enable(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME)) chain(atomic_float2);
        }
        if (enable(VK_EXT_SHADER_IMAGE_ATOMIC_INT64_EXTENSION_NAME)) chain(image_atomic_int64);
        if (enable(VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME) &&
            enable(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME))
        {
            chain(max_reconvergence);
        }
        // What translated pixel shaders may use.
        if (enable(VK_KHR_FRAGMENT_SHADER_BARYCENTRIC_EXTENSION_NAME)) chain(barycentric);
        const bool xfb = enable(VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME);
        if (xfb) chain(transform_feedback);
        enable(VK_EXT_SHADER_STENCIL_EXPORT_EXTENSION_NAME);
        // What lifted ray tracing programs run on.
        const auto offered = [&](const char* name) {
            return std::any_of(exts.begin(), exts.end(),
                               [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; });
        };
        const bool rt = offered(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) && offered(VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
                        offered(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        if (rt)
        {
            enable(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
            enable(VK_KHR_RAY_QUERY_EXTENSION_NAME);
            enable(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
            chain(accel);
            chain(ray_query);
        }
        r->features_.gather_bias_lod_amd = enable(VK_AMD_TEXTURE_GATHER_BIAS_LOD_EXTENSION_NAME);
        vkGetPhysicalDeviceFeatures2(phys, &f2);
        accel.accelerationStructureCaptureReplay = VK_FALSE;
        accel.accelerationStructureHostCommands = VK_FALSE;

        VkPhysicalDeviceVulkan12Properties p12{};
        p12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
        VkPhysicalDeviceVulkan13Properties p13{};
        p13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        p12.pNext = &p13;
        VkPhysicalDeviceProperties2 p2{};
        p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        p2.pNext = &p12;
        vkGetPhysicalDeviceProperties2(phys, &p2);

        r->features_.integer_dot_product = f13.shaderIntegerDotProduct == VK_TRUE;
        r->features_.atomic_float32_min_max = atomic_float2.shaderBufferFloat32AtomicMinMax == VK_TRUE;
        r->features_.atomic_float64_min_max = atomic_float2.shaderBufferFloat64AtomicMinMax == VK_TRUE;
        r->features_.image_int64_atomics =
            image_atomic_int64.shaderImageInt64Atomics == VK_TRUE && f12.shaderBufferInt64Atomics == VK_TRUE;
        r->features_.subgroup64 = f13.subgroupSizeControl == VK_TRUE && p13.maxSubgroupSize >= 64u &&
                                  (p13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u;
        // As the runtime decides it: other drivers get typed buffers as storage buffers.
        r->features_.texel_buffers = p12.driverID == VK_DRIVER_ID_MESA_RADV;
        r->features_.keep_address_selects = p12.driverID == VK_DRIVER_ID_MESA_RADV;
        r->features_.maximal_reconvergence = max_reconvergence.shaderMaximalReconvergence == VK_TRUE;
        r->features_.narrow_stores = f11.storageBuffer16BitAccess == VK_TRUE &&
                                     f12.storageBuffer8BitAccess == VK_TRUE && ame::config().vk.narrow_stores;
        r->null_descriptor_ = robust2.nullDescriptor == VK_TRUE;
        r->full_subgroups_ = f13.computeFullSubgroups == VK_TRUE;
        if (f13.subgroupSizeControl == VK_TRUE)
        {
            r->min_subgroup_size_ = p13.minSubgroupSize;
            r->max_subgroup_size_ = p13.maxSubgroupSize;
            r->subgroup_size_stages_ = p13.requiredSubgroupSizeStages;
        }
        VkFormatProperties float_props{};
        vkGetPhysicalDeviceFormatProperties(phys, VK_FORMAT_R32G32B32A32_SFLOAT, &float_props);
        r->linear_float_filter_ =
            (float_props.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0u;

        const float priority = 1.0f;
        VkDeviceQueueCreateInfo qi{};
        qi.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qi.queueFamilyIndex = r->queue_family_;
        qi.queueCount = 1;
        qi.pQueuePriorities = &priority;
        VkDeviceCreateInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        di.pNext = &f2;
        di.queueCreateInfoCount = 1;
        di.pQueueCreateInfos = &qi;
        di.enabledExtensionCount = static_cast<uint32_t>(enabled.size());
        di.ppEnabledExtensionNames = enabled.data();
        res = vkCreateDevice(phys, &di, nullptr, &r->device_);
        if (res != VK_SUCCESS)
        {
            setError(error, vkError("vkCreateDevice", res));
            return nullptr;
        }
        vkGetDeviceQueue(r->device_, r->queue_family_, 0, &r->queue_);
        if (rt && accel.accelerationStructure == VK_TRUE && ray_query.rayQuery == VK_TRUE &&
            f12.bufferDeviceAddress == VK_TRUE)
        {
            const auto load = [&](auto& fn, const char* name) {
                fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(vkGetDeviceProcAddr(r->device_, name));
            };
            load(r->as_.create, "vkCreateAccelerationStructureKHR");
            load(r->as_.destroy, "vkDestroyAccelerationStructureKHR");
            load(r->as_.build_sizes, "vkGetAccelerationStructureBuildSizesKHR");
            load(r->as_.cmd_build, "vkCmdBuildAccelerationStructuresKHR");
            load(r->as_.address, "vkGetAccelerationStructureDeviceAddressKHR");
            VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props{};
            as_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
            VkPhysicalDeviceProperties2 props{};
            props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            props.pNext = &as_props;
            vkGetPhysicalDeviceProperties2(phys, &props);
            r->as_.scratch_alignment = std::max<VkDeviceSize>(as_props.minAccelerationStructureScratchOffsetAlignment, 1u);
            if (r->as_.destroy == nullptr || r->as_.build_sizes == nullptr || r->as_.cmd_build == nullptr ||
                r->as_.address == nullptr)
            {
                r->as_.create = nullptr;
            }
        }
        if (xfb && transform_feedback.transformFeedback == VK_TRUE)
        {
            const auto load = [&](auto& fn, const char* name) {
                fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(vkGetDeviceProcAddr(r->device_, name));
            };
            load(r->cmd_bind_xfb_, "vkCmdBindTransformFeedbackBuffersEXT");
            load(r->cmd_begin_xfb_, "vkCmdBeginTransformFeedbackEXT");
            load(r->cmd_end_xfb_, "vkCmdEndTransformFeedbackEXT");
            if (r->cmd_begin_xfb_ == nullptr || r->cmd_end_xfb_ == nullptr) r->cmd_bind_xfb_ = nullptr;
        }
        return r;
    }

    std::unique_ptr<DiffRunner::Env> DiffRunner::createEnv(const shader::ResourcePlan& plan, uint64_t seed,
                                                           const DiffEnvLayout& layout, std::string* error)
    {
        using namespace shader::bindless_layout;
        std::unique_ptr<Env> env(new Env());
        env->s_ = std::make_unique<Env::State>();
        EnvState& s = *env->s_;
        s.runner = this;
        s.device = device_;
        s.layout = layout;
        s.shader_stages = ((layout.stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : 0u) |
                          ((layout.stages & VK_SHADER_STAGE_VERTEX_BIT) != 0u ? VK_PIPELINE_STAGE_VERTEX_SHADER_BIT : 0u) |
                          ((layout.stages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0u ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : 0u);
        EnvBuilder build{s, physical_device_, seed, linear_float_filter_, layout.mip_levels, layout.device_local, {}};
        const VkDeviceSize buffer_bytes = layout.buffer_bytes != 0u ? layout.buffer_bytes : kBufferBytes;
        const auto failed = [&]() {
            setError(error, build.error);
            return nullptr;
        };

        s.push.assign(layout.push_dwords, 0u);
        uint32_t* const user_data = s.push.data() + layout.user_data_offset_dwords;
        for (uint32_t d = 0; d < layout.user_data_dwords; ++d)
        {
            user_data[d] = mix(seed, 0xFFFFu, d) % 8u;
        }
        if ((layout.stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u)
        {
            std::copy(layout.thread_limits.begin(), layout.thread_limits.end(),
                      s.push.begin() + shader::kComputeDispatchLimitOffsetDwords);
        }
        if (!build.addDrawTargets()) return failed();

        std::vector<const Buffer*> guest_buffers;
        for (const DiffGuestRegion& g : layout.guest)
        {
            Buffer* b = build.addBuffer(std::max<VkDeviceSize>(g.words.size() * sizeof(uint32_t), 16u),
                                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, true);
            if (b == nullptr) return failed();
            b->initial = g.words;
            b->initial.resize(b->size / sizeof(uint32_t), 0u);
            if (!g.label.empty()) build.addOutput("guest." + g.label, false, b);
            guest_buffers.push_back(b);
        }

        Writes writes;
        std::vector<VkDescriptorSetLayoutBinding> local;
        std::vector<uint32_t> typed_table(size_t{std::max(plan.typedTableEntries(), 1u)} *
                                              shader::typed_buffer_table_layout::kEntryWords,
                                          0u);
        const ResourceBinding* typed_table_binding = nullptr;
        // What the program's bindless arrays expect behind a pool slot, per kind.
        std::vector<ImageSpec> pool_sampled;
        std::vector<ImageSpec> pool_storage;
        std::vector<SampledType> pool_uniform_texel;
        std::vector<SampledType> pool_storage_texel;
        bool pool_buffers = false;
        // Texel buffer arrays lowered to storage buffers (no texel buffers on the device): their slots hold what the
        // texel pool would, so the reference does not depend on the device.
        std::vector<SampledType> pool_lowered_texel;
        bool pool_lowered_storage = false;
        bool pool_raw_buffers = false;
        bool pool_samplers = false;

        for (const ResourceBinding& b : plan.bindings)
        {
            const uint64_t tag = b.binding;
            if (b.is_array)
            {
                const bool is_sampler = b.kind == ResourceKind::sampler;
                if (b.user_data_dword < layout.user_data_dwords)
                {
                    user_data[b.user_data_dword] = is_sampler ? kSamplerHeapVa : kResourceHeapVa;
                }
                switch (b.kind)
                {
                case ResourceKind::sampled_image: addUnique(pool_sampled, {b.dim, b.stype, false, false}); break;
                case ResourceKind::storage_image: addUnique(pool_storage, {b.dim, b.stype, true, b.atomic_image, b.atomic64}); break;
                case ResourceKind::uniform_texel_buffer: addUnique(pool_uniform_texel, b.stype); break;
                case ResourceKind::storage_texel_buffer: addUnique(pool_storage_texel, b.stype); break;
                case ResourceKind::sampler: pool_samplers = true; break;
                default:
                    pool_buffers = true;
                    if (b.uses_heap_typed_table && !b.runtime_stride)
                    {
                        if (pool_lowered_texel.empty()) pool_lowered_storage = b.kind == ResourceKind::ssbo_rw;
                        addUnique(pool_lowered_texel, b.stype);
                    }
                    else
                    {
                        pool_raw_buffers = true;
                    }
                    break;
                }
                continue;
            }
            local.push_back({b.binding, descriptorType(b.kind), 1u, layout.stages, nullptr});
            if (b.is_typed_buffer_table)
            {
                typed_table_binding = &b;
                continue;
            }
            if (b.is_address_table)
            {
                // Without guest regions, every raw guest address reads 0 and drops its stores.
                const Buffer* table = build.addWordBuffer(addressTable(layout.guest, guest_buffers, layout.address_table_padding));
                if (table == nullptr) return failed();
                writes.buffer(kLocalSet, b.binding, 0, table);
                continue;
            }
            if (b.is_as_table)
            {
                // Without ranges every traced VA misses (the lookup returns 0 and the query never hits).
                const Buffer* table = build.addWordBuffer(shader::address_table_layout::rangeTableWords(layout.as_table));
                if (table == nullptr) return failed();
                writes.buffer(kLocalSet, b.binding, 0, table);
                continue;
            }
            if (b.is_bindless_resource_indir || b.is_bindless_sampler_indir)
            {
                const Buffer* table = build.addWordBuffer(
                    indirectionTable(b.is_bindless_sampler_indir ? kSamplerHeapVa : kResourceHeapVa, seed, tag));
                if (table == nullptr) return failed();
                writes.buffer(kLocalSet, b.binding, 0, table);
                continue;
            }
            const std::string label = "b" + std::to_string(b.binding);
            switch (b.kind)
            {
            case ResourceKind::sampler:
                if (!build.addSampler()) return failed();
                writes.sampler(kLocalSet, b.binding, 0, s.sampler);
                break;
            case ResourceKind::sampled_image:
            case ResourceKind::storage_image:
            {
                const bool storage = b.kind == ResourceKind::storage_image;
                const Image* img = build.addImage({b.dim, b.stype, storage, storage && b.atomic_image, storage && b.atomic64}, tag);
                if (img == nullptr) return failed();
                if (img->staging != nullptr) applyPatches(layout.patches, b.binding, img->staging->initial);
                writes.image(kLocalSet, b.binding, 0, storage, img);
                build.addOutput(label, b.stype == SampledType::f32, *img);
                break;
            }
            case ResourceKind::uniform_texel_buffer:
            case ResourceKind::storage_texel_buffer:
            {
                const bool storage = b.kind == ResourceKind::storage_texel_buffer;
                const DiffEnvLayout::TypedFormat* f = typedFormat(layout, b.binding);
                Buffer* buf = build.addTexelBuffer(b.stype, storage, tag, buffer_bytes,
                                                   f != nullptr ? f->format : VK_FORMAT_UNDEFINED);
                if (buf == nullptr) return failed();
                applyPatches(layout.patches, b.binding, buf->initial);
                writes.texelBuffer(kLocalSet, b.binding, 0, storage, buf);
                if (storage) build.addOutput(label, b.stype == SampledType::f32, buf);
                break;
            }
            default:
            {
                // A texel buffer lowered to a storage buffer (no texel buffers on the device) holds what the texel
                // buffer would, so the reference does not depend on the device.
                const bool lowered_texel = b.typed_table_slot != UINT32_MAX && !b.runtime_stride;
                Buffer* buf = build.addFilledBuffer(buffer_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                    lowered_texel ? fillFor(b.stype) : Fill::mixed, tag);
                if (buf == nullptr) return failed();
                applyPatches(layout.patches, b.binding, buf->initial);
                writes.buffer(kLocalSet, b.binding, 0, buf);
                if (b.kind != ResourceKind::ssbo_ro) build.addOutput(label, false, buf);
                if (b.typed_table_slot != UINT32_MAX)
                {
                    const auto entry = typedTableEntry(b.stype, buf->size, typedFormat(layout, b.binding));
                    std::copy(entry.begin(), entry.end(),
                              typed_table.begin() +
                                  size_t{b.typed_table_slot} * shader::typed_buffer_table_layout::kEntryWords);
                }
                break;
            }
            }
        }
        for (const auto& [dword, value] : layout.user_data)
        {
            if (dword < layout.user_data_dwords) user_data[dword] = value;
        }
        if (typed_table_binding != nullptr)
        {
            const Buffer* table = build.addWordBuffer(std::move(typed_table));
            if (table == nullptr) return failed();
            writes.buffer(kLocalSet, typed_table_binding->binding, 0, table);
        }

        // The bindless pools. A pool slot holds one resource per kind; where a program reads one binding through
        // several image shapes, the slots take turns.
        std::vector<VkDescriptorSetLayoutBinding> res_pool;
        std::vector<VkDescriptorSetLayoutBinding> smp_pool;
        const auto pool_binding = [&](uint32_t binding, VkDescriptorType type, uint32_t n) {
            res_pool.push_back({binding, type, n, layout.stages, nullptr});
        };
        // Slot 0 stays null where the device can express that; otherwise it holds a resource like any other.
        const uint32_t first_slot = null_descriptor_ ? 1u : 0u;
        const auto pool_tag = [](uint32_t binding, uint32_t slot) { return uint64_t{0x10000u} + binding * 256u + slot; };
        for (const bool storage : {false, true})
        {
            const auto& specs = storage ? pool_storage : pool_sampled;
            if (specs.empty()) continue;
            const uint32_t binding = storage ? kBindingStorageImage : kBindingSampledImage;
            pool_binding(binding, storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kPoolSlots);
            for (uint32_t slot = 0; slot < kPoolSlots; ++slot)
            {
                const Image* img = nullptr;
                if (slot >= first_slot)
                {
                    const ImageSpec& spec = specs[slot % specs.size()];
                    if ((img = build.addImage(spec, pool_tag(binding, slot))) == nullptr) return failed();
                    build.addOutput("heap.image[" + std::to_string(slot) + "]", spec.stype == SampledType::f32, *img);
                }
                writes.image(kResourceSet, binding, slot, storage, img);
            }
        }
        for (const bool storage : {false, true})
        {
            const auto& types = storage ? pool_storage_texel : pool_uniform_texel;
            if (types.empty()) continue;
            const uint32_t binding = storage ? kBindingStorageTexelBuffer : kBindingUniformTexelBuffer;
            pool_binding(binding, storage ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
                         kPoolSlots);
            for (uint32_t slot = 0; slot < kPoolSlots; ++slot)
            {
                const Buffer* buf = nullptr;
                if (slot >= first_slot)
                {
                    const SampledType stype = types[slot % types.size()];
                    if ((buf = build.addTexelBuffer(stype, storage, pool_tag(binding, slot), kBufferBytes)) == nullptr)
                    {
                        return failed();
                    }
                    if (storage)
                    {
                        build.addOutput("heap.texel_buffer[" + std::to_string(slot) + "]", stype == SampledType::f32, buf);
                    }
                }
                writes.texelBuffer(kResourceSet, binding, slot, storage, buf);
            }
        }
        if (pool_buffers)
        {
            pool_binding(kBindingStorageBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kPoolSlots);
            std::vector<uint32_t> heap_typed_table(size_t{kPoolSlots} * shader::typed_buffer_table_layout::kEntryWords, 0u);
            for (uint32_t slot = 0; slot < kPoolSlots; ++slot)
            {
                const Buffer* buf = nullptr;
                if (slot >= first_slot)
                {
                    const bool as_texel = !pool_raw_buffers && !pool_lowered_texel.empty();
                    const SampledType stype =
                        as_texel ? pool_lowered_texel[slot % pool_lowered_texel.size()] : SampledType::u32;
                    const uint32_t texel_binding =
                        pool_lowered_storage ? kBindingStorageTexelBuffer : kBindingUniformTexelBuffer;
                    buf = build.addFilledBuffer(kBufferBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                as_texel ? fillFor(stype) : Fill::mixed,
                                                pool_tag(as_texel ? texel_binding : kBindingStorageBuffer, slot));
                    if (buf == nullptr) return failed();
                    build.addOutput("heap.buffer[" + std::to_string(slot) + "]", false, buf);
                    const auto entry = typedTableEntry(stype, buf->size, nullptr);
                    std::copy(entry.begin(), entry.end(),
                              heap_typed_table.begin() + size_t{slot} * shader::typed_buffer_table_layout::kEntryWords);
                }
                writes.buffer(kResourceSet, kBindingStorageBuffer, slot, buf);
            }
            if (plan.usesHeapTypedTable())
            {
                const Buffer* table = build.addWordBuffer(std::move(heap_typed_table));
                if (table == nullptr) return failed();
                pool_binding(kBindingTypedTable, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u);
                writes.buffer(kResourceSet, kBindingTypedTable, 0, table);
            }
        }
        if (pool_samplers)
        {
            if (!build.addSampler()) return failed();
            smp_pool.push_back({kBindingSampler, VK_DESCRIPTOR_TYPE_SAMPLER, kPoolSlots, layout.stages, nullptr});
            for (uint32_t slot = 0; slot < kPoolSlots; ++slot)
            {
                writes.sampler(kSamplerSet, kBindingSampler, slot, s.sampler);
            }
        }

        // Layouts, sets and the descriptors gathered above.
        const bool any_pool = !res_pool.empty() || !smp_pool.empty();
        const std::vector<VkDescriptorSetLayoutBinding>* set_bindings[kSets] = {&local, &res_pool, &smp_pool};
        const uint32_t set_count = any_pool ? kSets : 1u;
        std::vector<VkDescriptorPoolSize> pool_sizes;
        for (uint32_t i = 0; i < set_count; ++i)
        {
            VkDescriptorSetLayoutCreateInfo li{};
            li.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
            li.bindingCount = static_cast<uint32_t>(set_bindings[i]->size());
            li.pBindings = set_bindings[i]->data();
            VkDescriptorSetLayout layout = VK_NULL_HANDLE;
            const VkResult res = vkCreateDescriptorSetLayout(device_, &li, nullptr, &layout);
            if (res != VK_SUCCESS)
            {
                setError(error, vkError("vkCreateDescriptorSetLayout", res));
                return nullptr;
            }
            s.set_layouts.push_back(layout);
            for (const auto& lb : *set_bindings[i])
            {
                pool_sizes.push_back({lb.descriptorType, lb.descriptorCount});
            }
        }
        VkPushConstantRange pc{layout.stages, 0, static_cast<uint32_t>(s.push.size() * sizeof(uint32_t))};
        VkPipelineLayoutCreateInfo pli{};
        pli.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pli.setLayoutCount = set_count;
        pli.pSetLayouts = s.set_layouts.data();
        pli.pushConstantRangeCount = 1;
        pli.pPushConstantRanges = &pc;
        VkResult res = vkCreatePipelineLayout(device_, &pli, nullptr, &s.pipeline_layout);
        if (res != VK_SUCCESS)
        {
            setError(error, vkError("vkCreatePipelineLayout", res));
            return nullptr;
        }
        if (pool_sizes.empty())
        {
            pool_sizes.push_back({VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u});
        }
        VkDescriptorPoolCreateInfo dpi{};
        dpi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpi.maxSets = set_count;
        dpi.poolSizeCount = static_cast<uint32_t>(pool_sizes.size());
        dpi.pPoolSizes = pool_sizes.data();
        if ((res = vkCreateDescriptorPool(device_, &dpi, nullptr, &s.descriptor_pool)) != VK_SUCCESS)
        {
            setError(error, vkError("vkCreateDescriptorPool", res));
            return nullptr;
        }
        s.sets.resize(set_count);
        VkDescriptorSetAllocateInfo dai{};
        dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dai.descriptorPool = s.descriptor_pool;
        dai.descriptorSetCount = set_count;
        dai.pSetLayouts = s.set_layouts.data();
        if ((res = vkAllocateDescriptorSets(device_, &dai, s.sets.data())) != VK_SUCCESS)
        {
            setError(error, vkError("vkAllocateDescriptorSets", res));
            return nullptr;
        }
        for (size_t i = 0; i < writes.writes.size(); ++i)
        {
            writes.writes[i].dstSet = s.sets[writes.sets[i]];
        }
        vkUpdateDescriptorSets(device_, static_cast<uint32_t>(writes.writes.size()), writes.writes.data(), 0, nullptr);

        VkCommandPoolCreateInfo cpi{};
        cpi.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpi.queueFamilyIndex = queue_family_;
        VkCommandBufferAllocateInfo cai{};
        cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        VkFenceCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if ((res = vkCreateCommandPool(device_, &cpi, nullptr, &s.command_pool)) != VK_SUCCESS ||
            (cai.commandPool = s.command_pool,
             res = vkAllocateCommandBuffers(device_, &cai, &s.command_buffer)) != VK_SUCCESS ||
            (res = vkCreateFence(device_, &fi, nullptr, &s.fence)) != VK_SUCCESS)
        {
            setError(error, vkError("creating the command buffer", res));
            return nullptr;
        }
        return env;
    }

    std::unique_ptr<DiffRunner::Pipeline> DiffRunner::createPipeline(const Env& env, const shader::CompiledSpirv& spirv,
                                                                     std::string* error)
    {
        std::unique_ptr<Pipeline> p(new Pipeline());
        p->runner_ = this;
        VkShaderModuleCreateInfo mi{};
        mi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        mi.codeSize = spirv.words.size() * sizeof(uint32_t);
        mi.pCode = spirv.words.data();
        VkResult res = vkCreateShaderModule(device_, &mi, nullptr, &p->module_);
        if (res != VK_SUCCESS)
        {
            setError(error, vkError("vkCreateShaderModule", res));
            return nullptr;
        }
        // A wave-emulating module maps lane i to subgroup invocation i, so its subgroups must be whole waves.
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{};
        subgroup.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        subgroup.requiredSubgroupSize = spirv.subgroup_size;
        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = p->module_;
        ci.stage.pName = "main";
        if (!spirv.per_thread)
        {
            ci.stage.pNext = &subgroup;
            if (full_subgroups_ && spirv.local_size[0] % spirv.subgroup_size == 0u)
            {
                ci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            }
        }
        ci.flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT; // DiffRunner::run with `serial`
        ci.layout = env.s_->pipeline_layout;
        res = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &ci, nullptr, &p->pipeline_);
        if (res != VK_SUCCESS)
        {
            setError(error, vkError("vkCreateComputePipelines", res));
            return nullptr;
        }
        return p;
    }

    std::unique_ptr<DiffRunner::Pipeline> DiffRunner::createGraphicsPipeline(const Env& env,
                                                                             const DiffGraphicsPipelineDesc& desc,
                                                                             std::string* error)
    {
        const EnvState& s = *env.s_;
        std::unique_ptr<Pipeline> p(new Pipeline());
        p->runner_ = this;
        const bool fragment = !desc.fragment.empty();
        for (const bool vertex : {true, false})
        {
            const std::span<const uint32_t> code = vertex ? desc.vertex : desc.fragment;
            if (code.empty()) continue;
            VkShaderModuleCreateInfo mi{};
            mi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
            mi.codeSize = code.size_bytes();
            mi.pCode = code.data();
            const VkResult res = vkCreateShaderModule(device_, &mi, nullptr, vertex ? &p->vertex_module_ : &p->module_);
            if (res != VK_SUCCESS)
            {
                setError(error, vkError("vkCreateShaderModule", res));
                return nullptr;
            }
        }
        // As the runtime does: the wave size the module was written against where the stage can be pinned.
        std::array<VkPipelineShaderStageRequiredSubgroupSizeCreateInfo, 2> subgroups{};
        std::array<VkPipelineShaderStageCreateInfo, 2> stages{};
        for (uint32_t i = 0; i < stages.size(); ++i)
        {
            VkPipelineShaderStageCreateInfo& st = stages[i];
            st.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st.stage = i == 0u ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_FRAGMENT_BIT;
            st.module = i == 0u ? p->vertex_module_ : p->module_;
            st.pName = "main";
            const uint32_t size = i == 0u ? desc.vertex_subgroup_size : desc.fragment_subgroup_size;
            subgroups[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
            subgroups[i].requiredSubgroupSize = size;
            if (size != 0u && (subgroup_size_stages_ & st.stage) != 0u && size >= min_subgroup_size_ &&
                size <= max_subgroup_size_)
            {
                st.pNext = &subgroups[i];
            }
        }

        const VkVertexInputBindingDescription vertex_binding{0, desc.vertex_stride, VK_VERTEX_INPUT_RATE_VERTEX};
        VkPipelineVertexInputStateCreateInfo vertex_input{};
        vertex_input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        if (!desc.attributes.empty())
        {
            vertex_input.vertexBindingDescriptionCount = 1;
            vertex_input.pVertexBindingDescriptions = &vertex_binding;
            vertex_input.vertexAttributeDescriptionCount = static_cast<uint32_t>(desc.attributes.size());
            vertex_input.pVertexAttributeDescriptions = desc.attributes.data();
        }
        VkPipelineInputAssemblyStateCreateInfo assembly{};
        assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        assembly.topology = desc.topology;
        const VkViewport viewport{0.0f, 0.0f, static_cast<float>(s.layout.extent.width),
                                  static_cast<float>(s.layout.extent.height), 0.0f, 1.0f};
        const VkRect2D scissor{{0, 0}, s.layout.extent};
        VkPipelineViewportStateCreateInfo viewport_state{};
        viewport_state.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewport_state.viewportCount = 1;
        viewport_state.pViewports = &viewport;
        viewport_state.scissorCount = 1;
        viewport_state.pScissors = &scissor;
        VkPipelineRasterizationStateCreateInfo raster{};
        raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth = 1.0f;
        raster.rasterizerDiscardEnable = fragment ? VK_FALSE : VK_TRUE;
        VkPipelineMultisampleStateCreateInfo multisample{};
        multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        const VkImageAspectFlags ds_aspects = depthAspects(s.layout.depth_format);
        const bool has_depth = s.layout.depth_format != VK_FORMAT_UNDEFINED;
        const bool has_stencil = has_depth && (ds_aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0u;
        VkPipelineDepthStencilStateCreateInfo depth{};
        depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        depth.depthTestEnable = has_depth ? VK_TRUE : VK_FALSE;
        depth.depthWriteEnable = has_depth ? VK_TRUE : VK_FALSE;
        depth.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        depth.stencilTestEnable = has_stencil ? VK_TRUE : VK_FALSE;
        // An exported stencil value replaces the reference, which REPLACE then stores.
        depth.front = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 0xFFu, 0xFFu, 0u};
        depth.back = depth.front;

        std::array<VkPipelineColorBlendAttachmentState, 8> blend{};
        uint32_t color_count = 0;
        for (uint32_t i = 0; i < blend.size(); ++i)
        {
            if (s.layout.color_formats[i] == VK_FORMAT_UNDEFINED) continue;
            blend[i].colorWriteMask = desc.write_masks[i];
            color_count = i + 1;
        }
        VkPipelineColorBlendStateCreateInfo blend_state{};
        blend_state.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        blend_state.attachmentCount = color_count;
        blend_state.pAttachments = blend.data();

        VkPipelineRenderingCreateInfo rendering{};
        rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        rendering.colorAttachmentCount = color_count;
        rendering.pColorAttachmentFormats = s.layout.color_formats.data();
        rendering.depthAttachmentFormat = s.layout.depth_format;
        rendering.stencilAttachmentFormat = has_stencil ? s.layout.depth_format : VK_FORMAT_UNDEFINED;

        VkGraphicsPipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        ci.pNext = &rendering;
        ci.stageCount = fragment ? 2u : 1u;
        ci.pStages = stages.data();
        ci.pVertexInputState = &vertex_input;
        ci.pInputAssemblyState = &assembly;
        ci.pViewportState = &viewport_state;
        ci.pRasterizationState = &raster;
        ci.pMultisampleState = &multisample;
        ci.pDepthStencilState = &depth;
        ci.pColorBlendState = &blend_state;
        ci.layout = s.pipeline_layout;
        const VkResult res = vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &ci, nullptr, &p->pipeline_);
        if (res != VK_SUCCESS)
        {
            setError(error, vkError("vkCreateGraphicsPipelines", res));
            return nullptr;
        }
        return p;
    }

    namespace
    {
        // Restores every buffer's initial contents and begins the environment's command buffer with each resource
        // image uploaded and in the layout its descriptor uses.
        VkResult beginCommands(EnvState& s)
        {
            for (Buffer& b : s.buffers)
            {
                if (!b.initial.empty())
                {
                    std::memcpy(b.mapped, b.initial.data(), b.initial.size() * sizeof(uint32_t));
                }
            }
            const VkCommandBuffer cb = s.command_buffer;
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            const VkResult res = vkBeginCommandBuffer(cb, &bi);
            if (res != VK_SUCCESS)
            {
                return res;
            }
            for (const Image& img : s.images)
            {
                imageBarrier(cb, img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, s.shader_stages);
                if (img.staging != nullptr)
                {
                    const std::vector<VkBufferImageCopy> regions = wholeImage(img);
                    vkCmdCopyBufferToImage(cb, img.staging->buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           static_cast<uint32_t>(regions.size()), regions.data());
                }
                else
                {
                    // Multisampled images cannot be copied to: every sample starts as the same constant.
                    const VkClearColorValue half{{0.5f, 0.5f, 0.5f, 0.5f}};
                    const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, img.layers};
                    vkCmdClearColorImage(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &half, 1, &range);
                }
                imageBarrier(cb, img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                             img.storage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             s.shader_stages);
            }
            return VK_SUCCESS;
        }

        void attachmentBarrier(VkCommandBuffer cb, const Image& img, VkImageAspectFlags aspects, bool to_transfer)
        {
            const bool depth = (aspects & VK_IMAGE_ASPECT_COLOR_BIT) == 0u;
            const VkImageLayout attachment =
                depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            const VkAccessFlags write =
                depth ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            const VkPipelineStageFlags stage =
                depth ? VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                      : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.srcAccessMask = to_transfer ? write : 0u;
            b.dstAccessMask = to_transfer ? VK_ACCESS_TRANSFER_READ_BIT
                                          : write | (depth ? VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT : 0u);
            b.oldLayout = to_transfer ? attachment : VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = to_transfer ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : attachment;
            b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img.image;
            b.subresourceRange = {aspects, 0, 1, 0, 1};
            vkCmdPipelineBarrier(cb, to_transfer ? stage : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 to_transfer ? VK_PIPELINE_STAGE_TRANSFER_BIT : stage, 0, 0, nullptr, 0, nullptr, 1, &b);
        }

        void copyAttachment(VkCommandBuffer cb, const Image& img, VkImageAspectFlags aspect, const Buffer& readback)
        {
            VkBufferImageCopy r{};
            r.imageSubresource = {aspect, 0, 0, 1};
            r.imageExtent = img.extent;
            vkCmdCopyImageToBuffer(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback.buffer, 1, &r);
        }
    } // namespace

    DiffRunStatus DiffRunner::run(Env& env, const Pipeline& pipeline, const std::array<uint32_t, 3>& groups,
                                  uint64_t timeout_ns, std::vector<DiffOutput>& outputs, std::string* error, bool serial)
    {
        EnvState& s = *env.s_;
        std::lock_guard lock(dispatch_mutex_);
        if (dead_.load())
        {
            setError(error, "an earlier dispatch left the device unusable");
            return DiffRunStatus::refused;
        }
        if (const VkResult res = beginCommands(s); res != VK_SUCCESS)
        {
            setError(error, vkError("vkBeginCommandBuffer", res));
            return DiffRunStatus::failed;
        }
        const VkCommandBuffer cb = s.command_buffer;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline_layout, 0,
                                static_cast<uint32_t>(s.sets.size()), s.sets.data(), 0, nullptr);
        vkCmdPushConstants(cb, s.pipeline_layout, s.layout.stages, 0,
                           static_cast<uint32_t>(s.push.size() * sizeof(uint32_t)), s.push.data());
        if (!serial)
        {
            vkCmdDispatch(cb, groups[0], groups[1], groups[2]);
            return submit(env, timeout_ns, outputs, error);
        }
        VkMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        for (uint32_t z = 0; z < groups[2]; ++z)
        {
            for (uint32_t y = 0; y < groups[1]; ++y)
            {
                for (uint32_t x = 0; x < groups[0]; ++x)
                {
                    if (x + y + z != 0u)
                    {
                        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 1, &b, 0, nullptr, 0, nullptr);
                    }
                    vkCmdDispatchBase(cb, x, y, z, 1, 1, 1);
                }
            }
        }
        return submit(env, timeout_ns, outputs, error);
    }

    DiffRunStatus DiffRunner::time(Env& env, const Pipeline& pipeline, const std::array<uint32_t, 3>& groups,
                                   uint32_t repeats, uint64_t timeout_ns, std::vector<double>& ms, std::string* error)
    {
        EnvState& s = *env.s_;
        ms.clear();
        if (timestamp_bits_ == 0u || repeats == 0u)
        {
            setError(error, "the queue has no timestamps");
            return DiffRunStatus::failed;
        }
        VkQueryPoolCreateInfo qi{};
        qi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = 2u * repeats;
        VkQueryPool pool = VK_NULL_HANDLE;
        if (const VkResult res = vkCreateQueryPool(device_, &qi, nullptr, &pool); res != VK_SUCCESS)
        {
            setError(error, vkError("vkCreateQueryPool", res));
            return DiffRunStatus::failed;
        }
        std::lock_guard lock(dispatch_mutex_);
        const auto finish = [&](DiffRunStatus status) {
            if (!dead_.load()) vkDestroyQueryPool(device_, pool, nullptr);
            return status;
        };
        if (dead_.load())
        {
            setError(error, "an earlier dispatch left the device unusable");
            return finish(DiffRunStatus::refused);
        }
        if (const VkResult res = beginCommands(s); res != VK_SUCCESS)
        {
            setError(error, vkError("vkBeginCommandBuffer", res));
            return finish(DiffRunStatus::failed);
        }
        const VkCommandBuffer cb = s.command_buffer;
        vkCmdResetQueryPool(cb, pool, 0, qi.queryCount);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, s.pipeline_layout, 0,
                                static_cast<uint32_t>(s.sets.size()), s.sets.data(), 0, nullptr);
        vkCmdPushConstants(cb, s.pipeline_layout, s.layout.stages, 0,
                           static_cast<uint32_t>(s.push.size() * sizeof(uint32_t)), s.push.data());
        VkMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        for (uint32_t i = 0; i < repeats; ++i)
        {
            // Each dispatch reads what the one before it wrote, so it waits for it.
            if (i != 0u)
            {
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                                     &b, 0, nullptr, 0, nullptr);
            }
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pool, 2u * i);
            vkCmdDispatch(cb, groups[0], groups[1], groups[2]);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, 2u * i + 1u);
        }
        std::vector<DiffOutput> outputs;
        if (const DiffRunStatus st = submit(env, timeout_ns, outputs, error); st != DiffRunStatus::ok)
        {
            return finish(st);
        }
        std::vector<uint64_t> stamps(qi.queryCount);
        if (const VkResult res = vkGetQueryPoolResults(device_, pool, 0, qi.queryCount, stamps.size() * sizeof(uint64_t),
                                                       stamps.data(), sizeof(uint64_t),
                                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            res != VK_SUCCESS)
        {
            setError(error, vkError("vkGetQueryPoolResults", res));
            return finish(DiffRunStatus::failed);
        }
        const uint64_t mask = timestamp_bits_ >= 64u ? ~uint64_t{0} : (uint64_t{1} << timestamp_bits_) - 1u;
        for (uint32_t i = 0; i < repeats; ++i)
        {
            const uint64_t ticks = (stamps[2u * i + 1u] - stamps[2u * i]) & mask;
            ms.push_back(static_cast<double>(ticks) * timestamp_period_ns_ / 1e6);
        }
        return finish(DiffRunStatus::ok);
    }

    DiffRunStatus DiffRunner::draw(Env& env, const Pipeline& pipeline, uint32_t vertices, uint32_t instances,
                                   uint64_t timeout_ns, std::vector<DiffOutput>& outputs, std::string* error)
    {
        EnvState& s = *env.s_;
        std::lock_guard lock(dispatch_mutex_);
        if (dead_.load())
        {
            setError(error, "an earlier dispatch left the device unusable");
            return DiffRunStatus::refused;
        }
        if (const VkResult res = beginCommands(s); res != VK_SUCCESS)
        {
            setError(error, vkError("vkBeginCommandBuffer", res));
            return DiffRunStatus::failed;
        }
        const VkCommandBuffer cb = s.command_buffer;
        const VkImageAspectFlags ds_aspects = depthAspects(s.layout.depth_format);

        std::array<VkRenderingAttachmentInfo, 8> colors{};
        uint32_t color_count = 0;
        for (uint32_t i = 0; i < colors.size(); ++i)
        {
            VkRenderingAttachmentInfo& a = colors[i];
            a.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            if (s.colors[i] == nullptr) continue;
            attachmentBarrier(cb, *s.colors[i], VK_IMAGE_ASPECT_COLOR_BIT, false);
            a.imageView = s.colors[i]->view;
            a.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            std::fill_n(a.clearValue.color.uint32, 4, kDiffClearWord);
            color_count = i + 1;
        }
        VkRenderingAttachmentInfo depth{};
        depth.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        if (s.depth != nullptr)
        {
            attachmentBarrier(cb, *s.depth, ds_aspects, false);
            depth.imageView = s.depth->view;
            depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
            depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            depth.clearValue.depthStencil = {kDiffClearDepth, kDiffClearStencil};
        }
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, s.layout.extent};
        ri.layerCount = 1;
        ri.colorAttachmentCount = color_count;
        ri.pColorAttachments = colors.data();
        if (s.depth != nullptr)
        {
            ri.pDepthAttachment = &depth;
            if ((ds_aspects & VK_IMAGE_ASPECT_STENCIL_BIT) != 0u) ri.pStencilAttachment = &depth;
        }
        vkCmdBeginRendering(cb, &ri);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline.pipeline_);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, s.pipeline_layout, 0,
                                static_cast<uint32_t>(s.sets.size()), s.sets.data(), 0, nullptr);
        vkCmdPushConstants(cb, s.pipeline_layout, s.layout.stages, 0,
                           static_cast<uint32_t>(s.push.size() * sizeof(uint32_t)), s.push.data());
        if (s.vertex_buffer != nullptr)
        {
            const VkDeviceSize offset = 0;
            vkCmdBindVertexBuffers(cb, 0, 1, &s.vertex_buffer->buffer, &offset);
        }
        if (s.xfb_buffer != nullptr)
        {
            const VkDeviceSize offset = 0;
            cmd_bind_xfb_(cb, 0, 1, &s.xfb_buffer->buffer, &offset, &s.xfb_buffer->size);
            cmd_begin_xfb_(cb, 0, 0, nullptr, nullptr);
        }
        vkCmdDraw(cb, vertices, instances, 0, 0);
        if (s.xfb_buffer != nullptr)
        {
            cmd_end_xfb_(cb, 0, 0, nullptr, nullptr);
        }
        vkCmdEndRendering(cb);
        if (s.xfb_buffer != nullptr)
        {
            VkMemoryBarrier to_host{};
            to_host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            to_host.srcAccessMask = VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT;
            to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                                 &to_host, 0, nullptr, 0, nullptr);
        }

        for (uint32_t i = 0; i < colors.size(); ++i)
        {
            if (s.colors[i] == nullptr) continue;
            attachmentBarrier(cb, *s.colors[i], VK_IMAGE_ASPECT_COLOR_BIT, true);
            copyAttachment(cb, *s.colors[i], VK_IMAGE_ASPECT_COLOR_BIT, *s.colors[i]->readback);
        }
        if (s.depth != nullptr)
        {
            attachmentBarrier(cb, *s.depth, ds_aspects, true);
            copyAttachment(cb, *s.depth, VK_IMAGE_ASPECT_DEPTH_BIT, *s.depth_readback);
            if (s.stencil_readback != nullptr)
            {
                copyAttachment(cb, *s.depth, VK_IMAGE_ASPECT_STENCIL_BIT, *s.stencil_readback);
            }
        }
        return submit(env, timeout_ns, outputs, error);
    }

    DiffRunStatus DiffRunner::submit(Env& env, uint64_t timeout_ns, std::vector<DiffOutput>& outputs, std::string* error)
    {
        EnvState& s = *env.s_;
        const VkCommandBuffer cb = s.command_buffer;
        for (const Image& img : s.images)
        {
            if (img.readback != nullptr)
            {
                imageBarrier(cb, img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, s.shader_stages);
                const std::vector<VkBufferImageCopy> regions = wholeImage(img);
                vkCmdCopyImageToBuffer(cb, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img.readback->buffer,
                                       static_cast<uint32_t>(regions.size()), regions.data());
            }
        }
        VkMemoryBarrier to_host{};
        to_host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        to_host.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        to_host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb, s.shader_stages | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1,
                             &to_host, 0, nullptr, 0, nullptr);
        VkResult res = vkEndCommandBuffer(cb);
        if (res != VK_SUCCESS)
        {
            setError(error, vkError("vkEndCommandBuffer", res));
            return DiffRunStatus::failed;
        }

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        if ((res = vkResetFences(device_, 1, &s.fence)) == VK_SUCCESS &&
            (res = vkQueueSubmit(queue_, 1, &si, s.fence)) == VK_SUCCESS)
        {
            res = vkWaitForFences(device_, 1, &s.fence, VK_TRUE, timeout_ns);
        }
        if (res == VK_TIMEOUT || res == VK_ERROR_DEVICE_LOST)
        {
            dead_.store(true);
            setError(error, res == VK_TIMEOUT ? "the dispatch did not finish in time" : "the device was lost");
            return res == VK_TIMEOUT ? DiffRunStatus::timeout : DiffRunStatus::device_lost;
        }
        if (res != VK_SUCCESS)
        {
            setError(error, vkError("submitting the dispatch", res));
            return DiffRunStatus::failed;
        }

        outputs.clear();
        for (const OutputRef& o : s.outputs)
        {
            DiffOutput& out = outputs.emplace_back();
            out.label = o.label;
            out.f32 = o.f32;
            out.texel_bytes = o.texel_bytes;
            out.width = o.width;
            out.bytes.assign(o.buffer->mapped, o.buffer->mapped + o.buffer->size);
            for (size_t w = 0; w < o.initial->initial.size(); ++w)
            {
                out.written_dwords += std::memcmp(out.bytes.data() + w * sizeof(uint32_t), &o.initial->initial[w],
                                                  sizeof(uint32_t)) != 0;
            }
        }
        return DiffRunStatus::ok;
    }

    std::optional<std::vector<DiffJob>> loadDiffJobs(const std::filesystem::path& input, std::string_view name_filter,
                                                     const std::optional<std::filesystem::path>& names_file,
                                                     shader::HwStage stage, size_t& programs)
    {
        std::string err;
        const auto buf = readWholeFile(input, &err);
        if (!buf)
        {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return std::nullopt;
        }
        std::optional<std::set<std::string>> names;
        if (names_file)
        {
            std::ifstream in(*names_file);
            if (!in)
            {
                std::fprintf(stderr, "error: cannot read %s\n", names_file->string().c_str());
                return std::nullopt;
            }
            names.emplace();
            for (std::string line; std::getline(in, line);)
            {
                while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                if (!line.empty()) names->insert(line);
            }
        }

        std::vector<DiffJob> jobs;
        std::unordered_map<uint64_t, size_t> by_hash;
        programs = 0;
        for (const auto& s : collectDxbcContainers(*buf))
        {
            const std::string label = s.name.empty() ? input.filename().string() + "@" + hexOffset(s.file_offset) : s.name;
            if (!name_filter.empty() && label.find(name_filter) == std::string::npos) continue;
            if (names && !names->contains(label)) continue;
            const auto container = shader::DxbcContainer::parse(s.dxbc, &err);
            if (!container) continue;
            auto extracted = shader::extractXboxPrograms(*container, &err);
            if (!extracted) continue;
            for (auto& prog : *extracted)
            {
                if (prog.stage != stage) continue;
                ++programs;
                const uint64_t hash = shader::programCodeHash(prog.code);
                if (const auto [it, added] = by_hash.try_emplace(hash, jobs.size()); !added)
                {
                    ++jobs[it->second].duplicates;
                    continue;
                }
                jobs.push_back({label, std::move(prog), hash, 0});
            }
        }
        return jobs;
    }

    namespace
    {
        bool isNan(uint32_t bits) noexcept
        {
            return (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
        }

        std::vector<uint32_t> sortedDwords(const std::vector<uint8_t>& bytes)
        {
            std::vector<uint32_t> words(bytes.size() / sizeof(uint32_t));
            std::memcpy(words.data(), bytes.data(), words.size() * sizeof(uint32_t));
            std::sort(words.begin(), words.end());
            return words;
        }
    } // namespace

    bool isSpirvPreamble(uint32_t op) noexcept
    {
        return op == spv::OpCapability || op == spv::OpExtension || op == spv::OpExtInstImport ||
               op == spv::OpMemoryModel || op == spv::OpEntryPoint || op == spv::OpExecutionMode ||
               op == spv::OpExecutionModeId || op == spv::OpString || op == spv::OpSource ||
               op == spv::OpSourceExtension || op == spv::OpSourceContinued || op == spv::OpName ||
               op == spv::OpMemberName || op == spv::OpModuleProcessed || op == spv::OpDecorate ||
               op == spv::OpMemberDecorate || op == spv::OpDecorateId || op == spv::OpDecorateString ||
               op == spv::OpMemberDecorateString || op == spv::OpDecorationGroup || op == spv::OpGroupDecorate ||
               op == spv::OpGroupMemberDecorate;
    }

    void addNoContraction(std::vector<uint32_t>& spirv)
    {
        size_t annotations_end = 0;
        std::unordered_map<uint32_t, bool> decorated;
        std::vector<uint32_t> results;
        for (size_t i = 5; i < spirv.size();)
        {
            const uint32_t words = spirv[i] >> 16;
            const auto op = static_cast<spv::Op>(spirv[i] & 0xFFFFu);
            if (words == 0u || i + words > spirv.size()) break;
            if (!isSpirvPreamble(op) && annotations_end == 0u) annotations_end = i;
            if (op == spv::OpDecorate && words >= 3u && spirv[i + 2] == spv::DecorationNoContraction)
            {
                decorated[spirv[i + 1]] = true;
            }
            if ((op == spv::OpFAdd || op == spv::OpFSub || op == spv::OpFMul || op == spv::OpVectorTimesScalar) &&
                words >= 3u)
            {
                results.push_back(spirv[i + 2]);
            }
            i += words;
        }
        if (annotations_end == 0u) return;
        std::vector<uint32_t> decorations;
        for (const uint32_t id : results)
        {
            if (decorated.contains(id)) continue;
            decorations.insert(decorations.end(), {(3u << 16) | spv::OpDecorate, id,
                                                   static_cast<uint32_t>(spv::DecorationNoContraction)});
        }
        spirv.insert(spirv.begin() + static_cast<ptrdiff_t>(annotations_end), decorations.begin(), decorations.end());
    }

    // <dir>/<code hash>/<resource>.{reference,candidate}.bin, for every resource of a program that differed.
    void dumpDiffOutputs(const std::filesystem::path& dir, const DiffJob& job, const std::vector<DiffOutput>& a,
                         const std::vector<DiffOutput>& b)
    {
        char hash[24];
        std::snprintf(hash, sizeof(hash), "%016" PRIx64, job.code_hash);
        const std::filesystem::path sub = dir / hash;
        std::error_code ec;
        std::filesystem::create_directories(sub, ec);
        auto write = [&](const std::vector<DiffOutput>& outs, const char* which) {
            for (const DiffOutput& o : outs)
            {
                std::string file = o.label;
                std::replace_if(file.begin(), file.end(), [](char c) { return c == '[' || c == ']' || c == '/'; }, '_');
                std::ofstream(sub / (file + "." + which + ".bin"), std::ios::binary)
                    .write(reinterpret_cast<const char*>(o.bytes.data()), static_cast<std::streamsize>(o.bytes.size()));
            }
        };
        write(a, "reference");
        write(b, "candidate");
        std::ofstream(sub / "name.txt") << job.name << "\n";
    }

    std::optional<DiffDifference> compareDiffOutputs(const std::vector<DiffOutput>& a, const std::vector<DiffOutput>& b)
    {
        DiffDifference d{};
        for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        {
            const size_t words = std::min(a[i].bytes.size(), b[i].bytes.size()) / sizeof(uint32_t);
            bool differs = false;
            for (size_t w = 0; w < words; ++w)
            {
                uint32_t va = 0;
                uint32_t vb = 0;
                std::memcpy(&va, a[i].bytes.data() + w * sizeof(uint32_t), sizeof(va));
                std::memcpy(&vb, b[i].bytes.data() + w * sizeof(uint32_t), sizeof(vb));
                if (va == vb || (a[i].f32 && isNan(va) && isNan(vb)))
                {
                    continue;
                }
                if (d.words++ == 0)
                {
                    d.output = a[i].label;
                    d.offset = w * sizeof(uint32_t);
                    d.a = va;
                    d.b = vb;
                }
                differs = true;
            }
            if (differs)
            {
                ++d.outputs;
                d.reordered = d.reordered && sortedDwords(a[i].bytes) == sortedDwords(b[i].bytes);
            }
        }
        return d.words != 0 ? std::optional(d) : std::nullopt;
    }
} // namespace ame::dev
