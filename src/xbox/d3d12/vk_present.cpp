#include "xbox/d3d12/vk_present.hpp"

#include "common/config.hpp"
#include "common/log.hpp"
#include "common/text.hpp"
#include "platform/host_display.hpp"
#include "xbox/d3d12/gpu_profile.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace ame::xbox::d3d12
{
    namespace
    {
        constexpr uint64_t kSecondNs = 1'000'000'000ull;
        constexpr uint64_t kSizeCheckInterval = 30; // frames between window-size checks
        constexpr size_t kRelayAlignment = 64 * 1024; // above every minImportedHostPointerAlignment seen

        // AME_GPU_PROFILE: times one step of a present; the acquire and the present also count as running for the
        // submits other threads make meanwhile.
        class PresentStep
        {
          public:
            explicit PresentStep(GpuProfileCpu part)
                : part_(part), on_(gpuProfileEnabled()), wsi_(part != GpuProfileCpu::present_slot_wait)
            {
                if (on_ && wsi_)
                {
                    gpuProfileWsiCall(true);
                }
            }
            ~PresentStep()
            {
                if (on_)
                {
                    gpuProfileAddCpu(part_, std::chrono::steady_clock::now() - start_);
                    if (wsi_)
                    {
                        gpuProfileWsiCall(false);
                    }
                }
            }
            PresentStep(const PresentStep&) = delete;
            PresentStep& operator=(const PresentStep&) = delete;

          private:
            GpuProfileCpu part_;
            bool on_;
            bool wsi_;
            std::chrono::steady_clock::time_point start_{std::chrono::steady_clock::now()};
        };

        uint32_t texelBytes(VkFormat f) noexcept
        {
            switch (f)
            {
            case VK_FORMAT_R16G16B16A16_SFLOAT: return 8;
            case VK_FORMAT_R32G32B32A32_SFLOAT: return 16;
            default: return 4;
            }
        }

        VkImageMemoryBarrier2 imageBarrier(VkImage image, VkImageLayout from, VkImageLayout to,
                                            VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
        {
            VkImageMemoryBarrier2 b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
            b.dstStageMask = dst_stage;
            b.dstAccessMask = dst_access;
            b.oldLayout = from;
            b.newLayout = to;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            return b;
        }

        bool isHdr10(const VkSurfaceFormatKHR& f) noexcept
        {
            return f.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT &&
                   (f.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || f.format == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
        }

        // The UNORM view of an sRGB format: the conversion pass decodes the transfer function itself.
        VkFormat unormViewFormat(VkFormat f) noexcept
        {
            switch (f)
            {
            case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
            case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
            case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return VK_FORMAT_A8B8G8R8_UNORM_PACK32;
            default: return f;
            }
        }

        // Formats texelFetch on a float sampler can read (UNORM, SNORM, float).
        bool floatSampledFormat(VkFormat f) noexcept
        {
            switch (f)
            {
            case VK_FORMAT_R8G8B8A8_UNORM:
            case VK_FORMAT_B8G8R8A8_UNORM:
            case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
            case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
            case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
            case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
            case VK_FORMAT_R16G16B16A16_UNORM:
            case VK_FORMAT_R16G16B16A16_SFLOAT:
            case VK_FORMAT_R32G32B32A32_SFLOAT: return true;
            default: return false;
            }
        }

        void barrier(VkCommandBuffer cb, const VkImageMemoryBarrier2& b)
        {
            VkDependencyInfo di{};
            di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            di.imageMemoryBarrierCount = 1;
            di.pImageMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cb, &di);
        }

        void toTransferDst(VkCommandBuffer cb, VkImage image, VkImageLayout from)
        {
            barrier(cb, imageBarrier(image, from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                      VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT));
        }

        void toTransferSrc(VkCommandBuffer cb, VkImage image)
        {
            barrier(cb, imageBarrier(image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                      VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT));
        }

        void toPresent(VkCommandBuffer cb, VkImage image)
        {
            barrier(cb, imageBarrier(image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                      VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE));
        }

        void clear(VkCommandBuffer cb, VkImage image, float r, float g, float b)
        {
            const VkClearColorValue color{{r, g, b, 1.0f}};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(cb, image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &range);
        }

        void blit(VkCommandBuffer cb, VkImage src, const VkRect2D& from, VkImage dst, const VkRect2D& to,
                  VkFilter filter, VkImageLayout src_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
        {
            VkImageBlit region{};
            region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.srcOffsets[0] = {from.offset.x, from.offset.y, 0};
            region.srcOffsets[1] = {from.offset.x + static_cast<int32_t>(from.extent.width),
                                    from.offset.y + static_cast<int32_t>(from.extent.height), 1};
            region.dstSubresource = region.srcSubresource;
            region.dstOffsets[0] = {to.offset.x, to.offset.y, 0};
            region.dstOffsets[1] = {to.offset.x + static_cast<int32_t>(to.extent.width),
                                    to.offset.y + static_cast<int32_t>(to.extent.height), 1};
            vkCmdBlitImage(cb, src, src_layout, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, filter);
        }

        // The largest rectangle with the source's aspect ratio centred in `extent`.
        VkRect2D letterbox(VkExtent2D src, VkExtent2D extent)
        {
            const double scale = std::min(double(extent.width) / src.width, double(extent.height) / src.height);
            const auto w = std::max<uint32_t>(1, static_cast<uint32_t>(src.width * scale));
            const auto h = std::max<uint32_t>(1, static_cast<uint32_t>(src.height * scale));
            return VkRect2D{{static_cast<int32_t>((extent.width - w) / 2), static_cast<int32_t>((extent.height - h) / 2)},
                            {w, h}};
        }

        VkRect2D sourceRect(const PresentSource& s) noexcept
        {
            VkRect2D r = s.src;
            if (r.extent.width == 0 || r.extent.height == 0)
            {
                r = {{0, 0}, {s.width, s.height}};
            }
            return r;
        }

        void copyGuestToStaging(VkCommandBuffer cb, const PresentSource& s, const VkGpuRange& range, VkImage staging)
        {
            const uint32_t bpp = texelBytes(s.format);
            const uint32_t row_texels = std::max(s.row_texels, s.width);
            const auto rows = static_cast<uint32_t>(
                std::min<uint64_t>(s.height, s.size / (uint64_t{row_texels} * bpp)));
            toTransferDst(cb, staging, VK_IMAGE_LAYOUT_UNDEFINED);
            VkBufferImageCopy copy{};
            copy.bufferOffset = range.offset;
            copy.bufferRowLength = row_texels;
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {s.width, rows, 1};
            vkCmdCopyBufferToImage(cb, range.buffer, staging, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        }

        VkPresentModeKHR wantedPresentMode()
        {
            switch (ame::config().present.mode)
            {
            case PresentMode::mailbox: return VK_PRESENT_MODE_MAILBOX_KHR;
            case PresentMode::immediate: return VK_PRESENT_MODE_IMMEDIATE_KHR;
            case PresentMode::fifo: break;
            }
            return VK_PRESENT_MODE_FIFO_KHR;
        }

        bool hasDeviceExtension(VkPhysicalDevice p, const char* name)
        {
            uint32_t n = 0;
            vkEnumerateDeviceExtensionProperties(p, nullptr, &n, nullptr);
            std::vector<VkExtensionProperties> exts(n);
            vkEnumerateDeviceExtensionProperties(p, nullptr, &n, exts.data());
            return std::any_of(exts.begin(), exts.end(),
                               [&](const VkExtensionProperties& e) { return std::strcmp(e.extensionName, name) == 0; });
        }

        std::optional<platform::PciAddress> pciAddressOf(VkPhysicalDevice p)
        {
            if (!hasDeviceExtension(p, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME))
            {
                return std::nullopt;
            }
            VkPhysicalDevicePCIBusInfoPropertiesEXT pci{};
            pci.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
            VkPhysicalDeviceProperties2 props{};
            props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            props.pNext = &pci;
            vkGetPhysicalDeviceProperties2(p, &props);
            return platform::PciAddress{pci.pciDomain, pci.pciBus, pci.pciDevice, pci.pciFunction};
        }

        std::string deviceName(VkPhysicalDevice p)
        {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(p, &props);
            return props.deviceName;
        }

        // A queue family of `p` that can present to `surface` and copy (graphics or transfer).
        std::optional<uint32_t> presentFamily(VkPhysicalDevice p, VkSurfaceKHR surface)
        {
            uint32_t n = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(p, &n, nullptr);
            std::vector<VkQueueFamilyProperties> fams(n);
            vkGetPhysicalDeviceQueueFamilyProperties(p, &n, fams.data());
            for (uint32_t i = 0; i < n; ++i)
            {
                VkBool32 ok = VK_FALSE;
                if ((fams[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_TRANSFER_BIT)) &&
                    vkGetPhysicalDeviceSurfaceSupportKHR(p, i, surface, &ok) == VK_SUCCESS && ok == VK_TRUE)
                {
                    return i;
                }
            }
            return std::nullopt;
        }

        // The device the swapchain should live on: AME_PRESENT_DEVICE (index, name substring or "render"), else the
        // GPU driving a display when the render GPU drives none.
        VkPhysicalDevice chooseDisplayDevice(VkBackend& vk)
        {
            uint32_t count = 0;
            vkEnumeratePhysicalDevices(vk.instance(), &count, nullptr);
            std::vector<VkPhysicalDevice> phys(count);
            vkEnumeratePhysicalDevices(vk.instance(), &count, phys.data());

            if (const std::optional<std::string>& setting = ame::config().present.device)
            {
                const std::string_view want = *setting;
                if (want == "render" || want.empty())
                {
                    return vk.physicalDevice();
                }
                const bool index = std::all_of(want.begin(), want.end(),
                                               [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; });
                for (uint32_t i = 0; i < count; ++i)
                {
                    if (index ? std::to_string(i) == want : containsIcase(deviceName(phys[i]), want))
                    {
                        return phys[i];
                    }
                }
                AME_LOG_WARN("d3d12_xs", "AME_PRESENT_DEVICE=%s matches no device; presenting from the render device",
                             setting->c_str());
                return vk.physicalDevice();
            }

            const auto displays = platform::displayGpus();
            const auto render = pciAddressOf(vk.physicalDevice());
            if (displays.empty() || !render || std::find(displays.begin(), displays.end(), *render) != displays.end())
            {
                return vk.physicalDevice();
            }
            for (VkPhysicalDevice p : phys)
            {
                const auto pci = pciAddressOf(p);
                if (pci && std::find(displays.begin(), displays.end(), *pci) != displays.end() &&
                    presentFamily(p, vk.surface()))
                {
                    return p;
                }
            }
            return vk.physicalDevice();
        }

        std::optional<uint32_t> memoryType(VkPhysicalDevice p, uint32_t bits, VkMemoryPropertyFlags flags)
        {
            VkPhysicalDeviceMemoryProperties mp{};
            vkGetPhysicalDeviceMemoryProperties(p, &mp);
            for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
            {
                if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & flags) == flags)
                {
                    return i;
                }
            }
            return std::nullopt;
        }

        // Device memory of `device`: through `backend` (its memory-op lock) when `device` is the render device, which
        // has one, else directly on the display device.
        VkResult allocateOn(VkDevice device, VkBackend* backend, const VkMemoryAllocateInfo& mai, VkDeviceMemory* out)
        {
            return backend ? backend->allocateDeviceMemory(mai, out, "a present relay buffer")
                           : vkAllocateMemory(device, &mai, nullptr, out);
        }

        void freeOn(VkDevice device, VkBackend* backend, VkDeviceMemory memory)
        {
            if (backend)
            {
                backend->freeMemory(memory);
            }
            else
            {
                vkFreeMemory(device, memory, nullptr);
            }
        }

        // Wraps host memory in a VkBuffer of `device` (VK_EXT_external_memory_host).
        bool importHostBuffer(VkPhysicalDevice physical, VkDevice device, VkBackend* backend,
                              PFN_vkGetMemoryHostPointerPropertiesEXT props_fn, void* host, size_t bytes,
                              VkBufferUsageFlags usage, VkBuffer& buffer, VkDeviceMemory& memory)
        {
            VkMemoryHostPointerPropertiesEXT hpp{};
            hpp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
            if (!props_fn ||
                props_fn(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host, &hpp) != VK_SUCCESS)
            {
                return false;
            }
            VkExternalMemoryBufferCreateInfo ext{};
            ext.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
            ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.pNext = &ext;
            bci.size = bytes;
            bci.usage = usage;
            if (vkCreateBuffer(device, &bci, nullptr, &buffer) != VK_SUCCESS)
            {
                buffer = VK_NULL_HANDLE;
                return false;
            }
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(device, buffer, &req);
            const auto type = memoryType(physical, req.memoryTypeBits & hpp.memoryTypeBits, 0);
            VkImportMemoryHostPointerInfoEXT import{};
            import.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
            import.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            import.pHostPointer = host;
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.pNext = &import;
            mai.allocationSize = bytes;
            mai.memoryTypeIndex = type.value_or(0);
            if (!type || allocateOn(device, backend, mai, &memory) != VK_SUCCESS)
            {
                vkDestroyBuffer(device, buffer, nullptr);
                buffer = VK_NULL_HANDLE;
                memory = VK_NULL_HANDLE;
                return false;
            }
            vkBindBufferMemory(device, buffer, memory, 0);
            return true;
        }

        // A mapped host-visible buffer of `device`: the relay's fallback when the device cannot import host memory
        // (e.g. under a capture layer that filters VK_EXT_external_memory_host); the frame is then memcpy'd.
        bool mappedBuffer(VkPhysicalDevice physical, VkDevice device, VkBackend* backend, size_t bytes,
                          VkBufferUsageFlags usage, VkBuffer& buffer, VkDeviceMemory& memory, void*& mapped)
        {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = bytes;
            bci.usage = usage;
            if (vkCreateBuffer(device, &bci, nullptr, &buffer) != VK_SUCCESS)
            {
                buffer = VK_NULL_HANDLE;
                return false;
            }
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(device, buffer, &req);
            auto type = memoryType(physical, req.memoryTypeBits,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                        VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
            if (!type)
            {
                type = memoryType(physical, req.memoryTypeBits,
                                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            }
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = req.size;
            mai.memoryTypeIndex = type.value_or(0);
            if (!type || allocateOn(device, backend, mai, &memory) != VK_SUCCESS ||
                vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
            {
                if (memory != VK_NULL_HANDLE)
                {
                    freeOn(device, backend, memory);
                }
                vkDestroyBuffer(device, buffer, nullptr);
                buffer = VK_NULL_HANDLE;
                memory = VK_NULL_HANDLE;
                return false;
            }
            vkBindBufferMemory(device, buffer, memory, 0);
            return true;
        }
    } // namespace

    SurfaceChoice chooseSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& formats, bool want_hdr,
                                         const std::function<bool(VkFormat)>& usable)
    {
        SurfaceChoice c{};
        if (formats.empty())
        {
            return c;
        }
        auto find = [&](auto&& pred) -> const VkSurfaceFormatKHR* {
            auto it = std::find_if(formats.begin(), formats.end(), [&](const VkSurfaceFormatKHR& f) {
                return pred(f) && (!usable || usable(f.format));
            });
            return it != formats.end() ? &*it : nullptr;
        };
        if (want_hdr)
        {
            // HDR10 first: it is what consoles scan out, and an R10G10B10A2 PQ frame then needs no conversion.
            for (const VkFormat want : {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2R10G10B10_UNORM_PACK32})
            {
                if (const auto* f = find([&](const VkSurfaceFormatKHR& f) { return isHdr10(f) && f.format == want; }))
                {
                    return {*f, PresentTarget::hdr10};
                }
            }
            if (const auto* f = find([](const VkSurfaceFormatKHR& f) {
                    return f.format == VK_FORMAT_R16G16B16A16_SFLOAT &&
                           f.colorSpace == VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT;
                }))
            {
                return {*f, PresentTarget::scrgb};
            }
        }
        // UNORM: the title's 8-bit output is already display-encoded, an sRGB swapchain would encode it twice.
        c.format = formats[0];
        for (const VkFormat want : {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM})
        {
            if (const auto* f = find([&](const VkSurfaceFormatKHR& f) {
                    return f.format == want && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
                }))
            {
                c.format = *f;
                break;
            }
        }
        return c;
    }

    const char* vkFormatName(VkFormat format) noexcept
    {
        switch (format)
        {
        case VK_FORMAT_B8G8R8A8_UNORM: return "B8G8R8A8_UNORM";
        case VK_FORMAT_B8G8R8A8_SRGB: return "B8G8R8A8_SRGB";
        case VK_FORMAT_R8G8B8A8_UNORM: return "R8G8B8A8_UNORM";
        case VK_FORMAT_R8G8B8A8_SRGB: return "R8G8B8A8_SRGB";
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return "A2B10G10R10_UNORM";
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32: return "A2R10G10B10_UNORM";
        case VK_FORMAT_R16G16B16A16_SFLOAT: return "R16G16B16A16_SFLOAT";
        case VK_FORMAT_R16G16B16A16_UNORM: return "R16G16B16A16_UNORM";
        case VK_FORMAT_R5G6B5_UNORM_PACK16: return "R5G6B5_UNORM";
        case VK_FORMAT_B5G6R5_UNORM_PACK16: return "B5G6R5_UNORM";
        case VK_FORMAT_A1R5G5B5_UNORM_PACK16: return "A1R5G5B5_UNORM";
        case VK_FORMAT_R5G5B5A1_UNORM_PACK16: return "R5G5B5A1_UNORM";
        case VK_FORMAT_B5G5R5A1_UNORM_PACK16: return "B5G5R5A1_UNORM";
        default: return "other";
        }
    }

    const char* vkColorSpaceName(VkColorSpaceKHR color_space) noexcept
    {
        switch (color_space)
        {
        case VK_COLOR_SPACE_SRGB_NONLINEAR_KHR: return "SRGB_NONLINEAR";
        case VK_COLOR_SPACE_DISPLAY_P3_NONLINEAR_EXT: return "DISPLAY_P3_NONLINEAR";
        case VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT: return "EXTENDED_SRGB_LINEAR";
        case VK_COLOR_SPACE_DISPLAY_P3_LINEAR_EXT: return "DISPLAY_P3_LINEAR";
        case VK_COLOR_SPACE_DCI_P3_NONLINEAR_EXT: return "DCI_P3_NONLINEAR";
        case VK_COLOR_SPACE_BT709_LINEAR_EXT: return "BT709_LINEAR";
        case VK_COLOR_SPACE_BT709_NONLINEAR_EXT: return "BT709_NONLINEAR";
        case VK_COLOR_SPACE_BT2020_LINEAR_EXT: return "BT2020_LINEAR";
        case VK_COLOR_SPACE_HDR10_ST2084_EXT: return "HDR10_ST2084";
        case VK_COLOR_SPACE_HDR10_HLG_EXT: return "HDR10_HLG";
        case VK_COLOR_SPACE_ADOBERGB_LINEAR_EXT: return "ADOBERGB_LINEAR";
        case VK_COLOR_SPACE_ADOBERGB_NONLINEAR_EXT: return "ADOBERGB_NONLINEAR";
        case VK_COLOR_SPACE_PASS_THROUGH_EXT: return "PASS_THROUGH";
        case VK_COLOR_SPACE_EXTENDED_SRGB_NONLINEAR_EXT: return "EXTENDED_SRGB_NONLINEAR";
        default: return "other";
        }
    }

    VkFormat presentFormatFromDxgi(uint32_t dxgi) noexcept
    {
        switch (dxgi)
        {
        case 2: return VK_FORMAT_R32G32B32A32_SFLOAT;     // R32G32B32A32_FLOAT
        case 9:                                           // R16G16B16A16_TYPELESS
        case 10: return VK_FORMAT_R16G16B16A16_SFLOAT;    // R16G16B16A16_FLOAT
        case 23:                                          // R10G10B10A2_TYPELESS
        case 24: return VK_FORMAT_A2B10G10R10_UNORM_PACK32; // R10G10B10A2_UNORM
        case 26: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;  // R11G11B10_FLOAT
        case 27:                                            // R8G8B8A8_TYPELESS
        case 28:                                            // R8G8B8A8_UNORM
        case 29: return VK_FORMAT_R8G8B8A8_UNORM;           // R8G8B8A8_UNORM_SRGB
        case 87:                                            // B8G8R8A8_UNORM
        case 88:                                            // B8G8R8X8_UNORM
        case 90:                                            // B8G8R8A8_TYPELESS
        case 91: return VK_FORMAT_B8G8R8A8_UNORM;           // B8G8R8A8_UNORM_SRGB
        default: return VK_FORMAT_UNDEFINED;
        }
    }

    std::unique_ptr<VkPresenter> VkPresenter::create(VkBackend& vk, std::function<VkExtent2D()> window_extent,
                                                       const std::optional<HdrLuminance>& hdr)
    {
        const VkSurfaceKHR surface = vk.surface();
        if (surface == VK_NULL_HANDLE)
        {
            return nullptr;
        }
        std::unique_ptr<VkPresenter> p(new VkPresenter(vk));
        p->window_extent_ = std::move(window_extent);

        const VkPhysicalDevice display_gpu = vk.offscreenSurface() ? vk.physicalDevice() : chooseDisplayDevice(vk);
        if (display_gpu != vk.physicalDevice() && p->openDisplayDevice(display_gpu))
        {
            p->route_ = "relayed to " + deviceName(display_gpu);
        }
        else if (vk.canPresent())
        {
            p->disp_.physical = vk.physicalDevice();
            p->disp_.device = vk.device();
            p->disp_.queue = vk.universalQueue().queue;
            p->disp_.family = vk.universalQueue().family;
            if (vk.hdrMetadata())
            {
                p->disp_.set_hdr_metadata = reinterpret_cast<PFN_vkSetHdrMetadataEXT>(
                    vkGetDeviceProcAddr(vk.device(), "vkSetHdrMetadataEXT"));
            }
        }
        else
        {
            AME_LOG_WARN("d3d12_xs", "present: no device can present to the window");
            return nullptr;
        }

        uint32_t n = 0;
        vkGetPhysicalDeviceSurfaceFormatsKHR(p->disp_.physical, surface, &n, nullptr);
        p->surface_formats_.resize(n);
        vkGetPhysicalDeviceSurfaceFormatsKHR(p->disp_.physical, surface, &n, p->surface_formats_.data());
        p->surface_formats_.resize(n);
        if (p->surface_formats_.empty())
        {
            AME_LOG_WARN("d3d12_xs", "present: the surface reports no formats");
            return nullptr;
        }
        std::string listed;
        for (const VkSurfaceFormatKHR& f : p->surface_formats_)
        {
            listed += std::string(listed.empty() ? "" : ", ") + vkFormatName(f.format) + "/" +
                      vkColorSpaceName(f.colorSpace);
        }
        AME_LOG_INFO("d3d12_xs", "present: %s: %u surface formats%s", deviceName(p->disp_.physical).c_str(), n,
                     vk.swapchainColorspace() ? "" : " (no VK_EXT_swapchain_colorspace)");
        AME_LOG_DEBUG("d3d12_xs", "present formats: %s", listed.c_str());
        p->hdr_ = hdr;
        const SurfaceChoice choice = p->chooseFormat();
        p->surface_format_ = choice.format;
        p->target_ = choice.target;
        // The frame is composed by blitting into an image of the swapchain format on the render device.
        if (!p->usableFormat(p->surface_format_.format))
        {
            AME_LOG_WARN("d3d12_xs", "present: surface format %d is not usable", p->surface_format_.format);
            return nullptr;
        }

        vkGetPhysicalDeviceSurfacePresentModesKHR(p->disp_.physical, surface, &n, nullptr);
        std::vector<VkPresentModeKHR> modes(n);
        vkGetPhysicalDeviceSurfacePresentModesKHR(p->disp_.physical, surface, &n, modes.data());
        const VkPresentModeKHR want = wantedPresentMode();
        p->present_mode_ = std::find(modes.begin(), modes.end(), want) != modes.end() ? want : VK_PRESENT_MODE_FIFO_KHR;

        if (!p->createSwapchain())
        {
            return nullptr;
        }
        AME_LOG_INFO("d3d12_xs", "present: swapchain %ux%u, %s/%s (%s), %zu images, %s, %s", p->extent_.width,
                     p->extent_.height, vkFormatName(p->surface_format_.format),
                     vkColorSpaceName(p->surface_format_.colorSpace), presentTargetName(p->target_),
                     p->images_.size(), p->presentModeName(), p->route_.c_str());
        return p;
    }

    bool VkPresenter::openDisplayDevice(VkPhysicalDevice physical)
    {
        const auto family = presentFamily(physical, vk_.surface());
        std::vector<const char*> exts = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physical, &props);
        if (!family || props.apiVersion < VK_API_VERSION_1_3 || !hasDeviceExtension(physical, exts[0]))
        {
            AME_LOG_WARN("d3d12_xs", "present: %s cannot present the relayed frames", props.deviceName);
            return false;
        }
        const float prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = *family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &prio;
        VkPhysicalDeviceVulkan13Features f13{};
        f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        f13.synchronization2 = VK_TRUE;
        VkPhysicalDeviceVulkan12Features f12{};
        f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f12.pNext = &f13;
        f12.timelineSemaphore = VK_TRUE;
        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &f12;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        for (const char* e : {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME, VK_EXT_HDR_METADATA_EXTENSION_NAME})
        {
            if (hasDeviceExtension(physical, e))
            {
                exts.push_back(e);
            }
        }
        dci.enabledExtensionCount = static_cast<uint32_t>(exts.size());
        dci.ppEnabledExtensionNames = exts.data();
        if (VkResult r = vkCreateDevice(physical, &dci, nullptr, &disp_.device); r != VK_SUCCESS)
        {
            AME_LOG_WARN("d3d12_xs", "present: vkCreateDevice on %s failed (%d)", props.deviceName, r);
            disp_.device = VK_NULL_HANDLE;
            return false;
        }
        disp_.physical = physical;
        disp_.family = *family;
        disp_.owned = true;
        vkGetDeviceQueue(disp_.device, *family, 0, &disp_.queue);
        disp_.get_host_pointer_properties = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
            vkGetDeviceProcAddr(disp_.device, "vkGetMemoryHostPointerPropertiesEXT"));
        if (std::find_if(exts.begin(), exts.end(), [](const char* e) {
                return std::strcmp(e, VK_EXT_HDR_METADATA_EXTENSION_NAME) == 0;
            }) != exts.end())
        {
            disp_.set_hdr_metadata =
                reinterpret_cast<PFN_vkSetHdrMetadataEXT>(vkGetDeviceProcAddr(disp_.device, "vkSetHdrMetadataEXT"));
        }
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pci.queueFamilyIndex = *family;
        vkCreateCommandPool(disp_.device, &pci, nullptr, &disp_.pool);
        VkSemaphoreTypeCreateInfo tci{};
        tci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        sci.pNext = &tci;
        vkCreateSemaphore(disp_.device, &sci, nullptr, &disp_.timeline);
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = disp_.pool;
        ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        ai.commandBufferCount = 1;
        for (auto& s : slots_)
        {
            vkAllocateCommandBuffers(disp_.device, &ai, &s.display_commands);
        }
        return true;
    }

    VkPresenter::~VkPresenter()
    {
        for (uint32_t seconds = 1; !waitDisplayIdle() && !vk_.deviceLost() && !display_lost_; ++seconds)
        {
            if (seconds == 10)
            {
                AME_LOG_WARN("d3d12_xs", "present: frames still in flight after 10 s at shutdown");
            }
        }
        // Presents hold their semaphores and swapchain images until the queue has processed them, which no
        // timeline value covers.
        if (disp_.owned)
        {
            vkQueueWaitIdle(disp_.queue);
        }
        else if (disp_.queue != VK_NULL_HANDLE)
        {
            std::lock_guard lock(vk_.universalQueue().submit_mutex);
            vkQueueWaitIdle(disp_.queue);
        }
        destroyRelay();
        destroySwapchain(swapchain_);
        for (auto& s : slots_)
        {
            vkDestroySemaphore(disp_.device, s.acquired, nullptr);
        }
        destroyImage(staging_);
        destroyImage(staging_overlay_);
        destroyConvertPass();
        destroyImage(converted_);
        overlay_.reset();
        if (disp_.owned)
        {
            vkDestroySemaphore(disp_.device, disp_.timeline, nullptr);
            vkDestroyCommandPool(disp_.device, disp_.pool, nullptr);
            vkDestroyDevice(disp_.device, nullptr);
        }
    }

    const char* VkPresenter::presentModeName() const noexcept
    {
        switch (present_mode_)
        {
        case VK_PRESENT_MODE_MAILBOX_KHR: return "mailbox";
        case VK_PRESENT_MODE_IMMEDIATE_KHR: return "immediate";
        default: return "fifo";
        }
    }

    // Direct: the slot's last frame, one universal-queue submission. Relay: every composition, and every display
    // submission, since they share the relay buffer.
    bool VkPresenter::waitSlot(const FrameSlot& slot)
    {
        if (!disp_.owned)
        {
            return vk_.waitValue(vk_.universalQueue(), slot.used_by, kSecondNs);
        }
        return vk_.waitValue(vk_.universalQueue(), relay_composed_, kSecondNs) && waitDisplayValue(disp_.submitted);
    }

    bool VkPresenter::waitDisplayValue(uint64_t value)
    {
        if (display_lost_)
        {
            return false;
        }
        VkSemaphoreWaitInfo wi{};
        wi.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wi.semaphoreCount = 1;
        wi.pSemaphores = &disp_.timeline;
        wi.pValues = &value;
        const VkResult r = vkWaitSemaphores(disp_.device, &wi, kSecondNs);
        if (r == VK_ERROR_DEVICE_LOST)
        {
            AME_LOG_WARN("d3d12_xs", "present: the display device was lost");
            display_lost_ = true;
        }
        return r == VK_SUCCESS;
    }

    bool VkPresenter::waitDisplayIdle()
    {
        if (disp_.owned)
        {
            return waitSlot(slots_[0]);
        }
        return waitSlot(slots_[0]) && waitSlot(slots_[1]);
    }

    void VkPresenter::retireImage(Image& img, VkImageView view)
    {
        if (img.image != VK_NULL_HANDLE || img.memory != VK_NULL_HANDLE || view != VK_NULL_HANDLE)
        {
            vk_.retireAfterQueues([vk = &vk_, dev = vk_.device(), image = img.image, memory = img.memory, view] {
                vkDestroyImageView(dev, view, nullptr);
                vkDestroyImage(dev, image, nullptr);
                vk->freeMemory(memory);
            });
        }
        img = {};
    }

    VkExtent2D VkPresenter::wantedExtent() const
    {
        VkSurfaceCapabilitiesKHR caps{};
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(disp_.physical, vk_.surface(), &caps);
        if (caps.currentExtent.width != 0xFFFFFFFFu)
        {
            return caps.currentExtent;
        }
        // The surface takes its size from the swapchain (Wayland): use the window's.
        VkExtent2D e = window_extent_ ? window_extent_() : VkExtent2D{1280, 720};
        e.width = std::clamp(e.width, caps.minImageExtent.width, caps.maxImageExtent.width);
        e.height = std::clamp(e.height, caps.minImageExtent.height, caps.maxImageExtent.height);
        return e;
    }

    bool VkPresenter::createSwapchain()
    {
        // The old swapchain's images (and the relay buffers sized for them) may still be in flight: try again at
        // the next present if they still are.
        if (!waitDisplayIdle())
        {
            stale_ = true;
            return false;
        }
        VkSurfaceCapabilitiesKHR caps{};
        vkGetPhysicalDeviceSurfaceCapabilitiesKHR(disp_.physical, vk_.surface(), &caps);
        const VkExtent2D extent = wantedExtent();
        if (extent.width == 0 || extent.height == 0)
        {
            return false; // minimized
        }
        if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT))
        {
            AME_LOG_WARN("d3d12_xs", "present: swapchain images cannot be transfer destinations");
            return false;
        }
        uint32_t count = std::max(caps.minImageCount + 1, 3u);
        if (caps.maxImageCount != 0)
        {
            count = std::min(count, caps.maxImageCount);
        }
        const SurfaceChoice choice = chooseFormat();
        if (choice.format.format != surface_format_.format || choice.format.colorSpace != surface_format_.colorSpace)
        {
            AME_LOG_INFO("d3d12_xs", "present: swapchain format %s/%s (%s) -> %s/%s (%s)",
                         vkFormatName(surface_format_.format), vkColorSpaceName(surface_format_.colorSpace),
                         presentTargetName(target_), vkFormatName(choice.format.format),
                         vkColorSpaceName(choice.format.colorSpace), presentTargetName(choice.target));
            surface_format_ = choice.format;
            target_ = choice.target;
        }
        VkCompositeAlphaFlagBitsKHR alpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        if (!(caps.supportedCompositeAlpha & alpha))
        {
            alpha = static_cast<VkCompositeAlphaFlagBitsKHR>(caps.supportedCompositeAlpha &
                                                             (~caps.supportedCompositeAlpha + 1u));
        }

        VkSwapchainCreateInfoKHR ci{};
        ci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
        ci.surface = vk_.surface();
        ci.minImageCount = count;
        ci.imageFormat = surface_format_.format;
        ci.imageColorSpace = surface_format_.colorSpace;
        ci.imageExtent = extent;
        ci.imageArrayLayers = 1;
        ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.preTransform = caps.currentTransform;
        ci.compositeAlpha = alpha;
        ci.presentMode = present_mode_;
        ci.clipped = VK_TRUE;
        ci.oldSwapchain = swapchain_;
        VkSwapchainKHR created = VK_NULL_HANDLE;
        if (VkResult r = vkCreateSwapchainKHR(disp_.device, &ci, nullptr, &created); r != VK_SUCCESS)
        {
            AME_LOG_WARN("d3d12_xs", "present: vkCreateSwapchainKHR %ux%u failed (%d)", extent.width, extent.height, r);
            return false;
        }
        destroySwapchain(swapchain_);
        swapchain_ = created;
        extent_ = extent;
        stale_ = false;
        applyHdrMetadata();

        uint32_t n = 0;
        vkGetSwapchainImagesKHR(disp_.device, swapchain_, &n, nullptr);
        images_.resize(n);
        vkGetSwapchainImagesKHR(disp_.device, swapchain_, &n, images_.data());
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        rendered_.resize(n);
        for (auto& s : rendered_)
        {
            vkCreateSemaphore(disp_.device, &sci, nullptr, &s);
        }
        for (auto& s : slots_)
        {
            if (s.acquired == VK_NULL_HANDLE)
            {
                vkCreateSemaphore(disp_.device, &sci, nullptr, &s.acquired);
            }
        }
        if (disp_.owned && !createRelay())
        {
            stale_ = true;
            return false;
        }
        return true;
    }

    void VkPresenter::destroySwapchain(VkSwapchainKHR swapchain)
    {
        for (VkSemaphore s : rendered_)
        {
            vkDestroySemaphore(disp_.device, s, nullptr);
        }
        rendered_.clear();
        images_.clear();
        if (swapchain != VK_NULL_HANDLE)
        {
            vkDestroySwapchainKHR(disp_.device, swapchain, nullptr);
        }
    }

    bool VkPresenter::createRelay()
    {
        destroyRelay();
        const size_t bytes = (size_t{extent_.width} * extent_.height * 4 + kRelayAlignment - 1) / kRelayAlignment *
                             kRelayAlignment;
        relay_.host = std::aligned_alloc(kRelayAlignment, bytes);
        relay_.bytes = bytes;
        auto side = [&](VkPhysicalDevice physical, VkDevice device, VkBackend* backend,
                        PFN_vkGetMemoryHostPointerPropertiesEXT props, VkBufferUsageFlags usage, VkBuffer& buffer,
                        VkDeviceMemory& memory, void*& mapped) {
            return importHostBuffer(physical, device, backend, props, relay_.host, bytes, usage, buffer, memory) ||
                   mappedBuffer(physical, device, backend, bytes, usage, buffer, memory, mapped);
        };
        if (!relay_.host ||
            !side(vk_.physicalDevice(), vk_.device(), &vk_, vk_.vkGetMemoryHostPointerPropertiesEXT,
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT, relay_.render_buffer, relay_.render_memory, relay_.render_mapped) ||
            !side(disp_.physical, disp_.device, disp_.owned ? nullptr : &vk_, disp_.get_host_pointer_properties,
                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT, relay_.display_buffer, relay_.display_memory,
                  relay_.display_mapped) ||
            !makeImage(relay_.composed, surface_format_.format, extent_.width, extent_.height))
        {
            AME_LOG_WARN("d3d12_xs", "present: cannot set up the %zu-byte relay buffer", bytes);
            destroyRelay();
            return false;
        }
        return true;
    }

    void VkPresenter::destroyRelay()
    {
        destroyImage(relay_.composed);
        vkDestroyBuffer(vk_.device(), relay_.render_buffer, nullptr);
        vk_.freeMemory(relay_.render_memory);
        if (disp_.owned)
        {
            vkDestroyBuffer(disp_.device, relay_.display_buffer, nullptr);
            vkFreeMemory(disp_.device, relay_.display_memory, nullptr);
        }
        std::free(relay_.host);
        relay_ = {};
    }

    bool VkPresenter::makeImage(Image& img, VkFormat format, uint32_t width, uint32_t height,
                                  VkImageUsageFlags usage)
    {
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = {width, height, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(vk_.device(), &ci, nullptr, &img.image) != VK_SUCCESS)
        {
            img.image = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(vk_.device(), img.image, &req);
        VkMemoryAllocRequest alloc_req{};
        alloc_req.requirements = req;
        alloc_req.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        alloc_req.priority = memory_priority::kTarget;
        alloc_req.allow_host_overflow = true;
        img.memory = vk_.allocateMemory(alloc_req).memory;
        if (img.memory == VK_NULL_HANDLE)
        {
            destroyImage(img);
            return false;
        }
        vkBindImageMemory(vk_.device(), img.image, img.memory, 0);
        img.format = format;
        img.width = width;
        img.height = height;
        return true;
    }

    void VkPresenter::destroyImage(Image& img)
    {
        if (img.image != VK_NULL_HANDLE)
        {
            vkDestroyImage(vk_.device(), img.image, nullptr);
        }
        if (img.memory != VK_NULL_HANDLE)
        {
            vk_.freeMemory(img.memory);
        }
        img = {};
    }

    SurfaceChoice VkPresenter::chooseFormat() const
    {
        return chooseSurfaceFormat(surface_formats_, hdr_.has_value(),
                                     [this](VkFormat f) { return usableFormat(f); });
    }

    bool VkPresenter::usableFormat(VkFormat format) const
    {
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(vk_.physicalDevice(), format, &fp);
        // The relay copies 4-byte texels through host memory.
        return (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0 &&
               (!disp_.owned || texelBytes(format) == 4);
    }

    void VkPresenter::setHdr(const std::optional<HdrLuminance>& hdr)
    {
        const bool same = hdr.has_value() == hdr_.has_value() &&
                          (!hdr || std::memcmp(&*hdr, &*hdr_, sizeof(HdrLuminance)) == 0);
        if (same)
        {
            return;
        }
        hdr_ = hdr;
        const SurfaceChoice c = chooseFormat();
        // New luminance values only need new metadata, which a new swapchain gets.
        stale_ = stale_ || c.target != target_ || c.format.format != surface_format_.format ||
                 c.format.colorSpace != surface_format_.colorSpace || target_ != PresentTarget::sdr;
    }

    Rgb VkPresenter::targetColor(Rgb srgb) const noexcept
    {
        return encodeSdrColor(target_, srgb, kHdrReferenceWhiteNits);
    }

    void VkPresenter::applyHdrMetadata()
    {
        if (target_ == PresentTarget::sdr || !disp_.set_hdr_metadata || swapchain_ == VK_NULL_HANDLE)
        {
            return;
        }
        const HdrLuminance l = hdr_.value_or(kDefaultHdrLuminance);
        VkHdrMetadataEXT md{};
        md.sType = VK_STRUCTURE_TYPE_HDR_METADATA_EXT;
        // The container's primaries: what the frames can hold, as the console's HDMI infoframe would describe them.
        if (target_ == PresentTarget::hdr10)
        {
            md.displayPrimaryRed = {0.708f, 0.292f};
            md.displayPrimaryGreen = {0.170f, 0.797f};
            md.displayPrimaryBlue = {0.131f, 0.046f};
        }
        else
        {
            md.displayPrimaryRed = {0.64f, 0.33f};
            md.displayPrimaryGreen = {0.30f, 0.60f};
            md.displayPrimaryBlue = {0.15f, 0.06f};
        }
        md.whitePoint = {0.3127f, 0.3290f};
        md.maxLuminance = l.max_tone_map_luminance;
        md.minLuminance = l.min_tone_map_luminance;
        md.maxContentLightLevel = l.max_tone_map_luminance;
        md.maxFrameAverageLightLevel = l.max_full_frame_tone_map_luminance;
        disp_.set_hdr_metadata(disp_.device, 1, &swapchain_, &md);
        AME_LOG_INFO("d3d12_xs", "present: HDR metadata: luminance %.3f-%.0f nits, MaxCLL %.0f, MaxFALL %.0f",
                     md.minLuminance, md.maxLuminance, md.maxContentLightLevel, md.maxFrameAverageLightLevel);
    }

    bool VkPresenter::createConvertPass()
    {
        if (convert_.pipeline != VK_NULL_HANDLE || convert_.failed)
        {
            return !convert_.failed;
        }
        convert_.failed = true;
        const VkDevice dev = vk_.device();
        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        if (vkCreateSampler(dev, &sci, nullptr, &convert_.sampler) != VK_SUCCESS)
        {
            return false;
        }
        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0].binding = 0;
        bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[0].descriptorCount = 1;
        bindings[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bindings[0].pImmutableSamplers = &convert_.sampler;
        bindings[1].binding = 1;
        bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        bindings[1].descriptorCount = 1;
        bindings[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        lci.bindingCount = 2;
        lci.pBindings = bindings;
        if (vkCreateDescriptorSetLayout(dev, &lci, nullptr, &convert_.set_layout) != VK_SUCCESS)
        {
            return false;
        }
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ColorConversion)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &convert_.set_layout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &push;
        if (vkCreatePipelineLayout(dev, &plci, nullptr, &convert_.layout) != VK_SUCCESS)
        {
            return false;
        }
        VkShaderModuleCreateInfo mci{};
        mci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        const std::span<const uint32_t> spirv = presentColorSpirv();
        mci.codeSize = spirv.size_bytes();
        mci.pCode = spirv.data();
        VkShaderModule module = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev, &mci, nullptr, &module) != VK_SUCCESS)
        {
            return false;
        }
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = module;
        cpci.stage.pName = "main";
        cpci.layout = convert_.layout;
        const VkResult r = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &convert_.pipeline);
        vkDestroyShaderModule(dev, module, nullptr);
        if (r != VK_SUCCESS)
        {
            convert_.pipeline = VK_NULL_HANDLE;
            return false;
        }
        const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
                                              {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4}};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 4;
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes = sizes;
        if (vkCreateDescriptorPool(dev, &dpci, nullptr, &convert_.pool) != VK_SUCCESS)
        {
            return false;
        }
        const VkDescriptorSetLayout layouts[4] = {convert_.set_layout, convert_.set_layout, convert_.set_layout,
                                                  convert_.set_layout};
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = convert_.pool;
        ai.descriptorSetCount = 4;
        ai.pSetLayouts = layouts;
        if (vkAllocateDescriptorSets(dev, &ai, &convert_.sets[0][0]) != VK_SUCCESS)
        {
            return false;
        }
        convert_.failed = false;
        return true;
    }

    void VkPresenter::destroyConvertPass()
    {
        const VkDevice dev = vk_.device();
        for (auto& slot_views : convert_.source_views)
        {
            for (VkImageView v : slot_views)
            {
                vkDestroyImageView(dev, v, nullptr);
            }
        }
        vkDestroyImageView(dev, convert_.output_view, nullptr);
        vkDestroyDescriptorPool(dev, convert_.pool, nullptr);
        vkDestroyPipeline(dev, convert_.pipeline, nullptr);
        vkDestroyPipelineLayout(dev, convert_.layout, nullptr);
        vkDestroyDescriptorSetLayout(dev, convert_.set_layout, nullptr);
        vkDestroySampler(dev, convert_.sampler, nullptr);
        convert_ = {};
    }

    bool VkPresenter::recordConvert(VkCommandBuffer cb, uint32_t slot, uint32_t plane, VkImage src,
                                    VkFormat src_format, VkImageLayout src_layout, const VkRect2D& rect,
                                    const ColorEncoding& encoding, bool blend, bool final_pass)
    {
        const VkFormat view_format = unormViewFormat(src_format);
        if (!floatSampledFormat(view_format) || converted_.image == VK_NULL_HANDLE || converted_.width == 0 ||
            converted_.height == 0 || rect.extent.width == 0 || rect.extent.height == 0 ||
            convert_.output_view == VK_NULL_HANDLE || !createConvertPass())
        {
            return false;
        }
        const VkDevice dev = vk_.device();
        // The slot's previous frame has completed (waitSlot), so its views and sets are free.
        vkDestroyImageView(dev, convert_.source_views[slot][plane], nullptr);
        convert_.source_views[slot][plane] = VK_NULL_HANDLE;
        VkImageViewUsageCreateInfo usage{};
        usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        VkImageViewCreateInfo vci{};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.pNext = &usage;
        vci.image = src;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = view_format;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(dev, &vci, nullptr, &convert_.source_views[slot][plane]) != VK_SUCCESS)
        {
            convert_.source_views[slot][plane] = VK_NULL_HANDLE;
            return false;
        }
        const VkDescriptorImageInfo src_info{VK_NULL_HANDLE, convert_.source_views[slot][plane], src_layout};
        const VkDescriptorImageInfo dst_info{VK_NULL_HANDLE, convert_.output_view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet writes[2]{};
        for (uint32_t i = 0; i < 2; ++i)
        {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = convert_.sets[slot][plane];
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
        }
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[0].pImageInfo = &src_info;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[1].pImageInfo = &dst_info;
        vkUpdateDescriptorSets(dev, 2, writes, 0, nullptr);

        // The source was written by the title's queues or a copy just recorded; for pass 0 the output was last read
        // by an earlier frame's blit, and for pass 1 (blend) it holds pass 0's output.
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        VkImageMemoryBarrier2 out = imageBarrier(
            converted_.image, blend ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            blend ? (VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)
                  : VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        if (blend)
        {
            out.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            out.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        }
        VkDependencyInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &out;
        vkCmdPipelineBarrier2(cb, &di);

        const float peak = hdr_.value_or(kDefaultHdrLuminance).max_tone_map_luminance;
        ColorConversion pc =
            makeColorConversion(encoding, encodingOfTarget(target_), kHdrReferenceWhiteNits, peak);
        pc.src_x = rect.offset.x;
        pc.src_y = rect.offset.y;
        pc.width = converted_.width;
        pc.height = converted_.height;
        pc.src_width = rect.extent.width;
        pc.src_height = rect.extent.height;
        pc.blend_mode = blend ? 1u : 0u;
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, convert_.pipeline);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, convert_.layout, 0, 1,
                                &convert_.sets[slot][plane], 0, nullptr);
        vkCmdPushConstants(cb, convert_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, (pc.width + 7) / 8, (pc.height + 7) / 8, 1);

        if (final_pass)
        {
            VkImageMemoryBarrier2 to_src = imageBarrier(
                converted_.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            to_src.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            to_src.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            barrier(cb, to_src);
        }
        return true;
    }

    std::optional<VkGpuRange> VkPresenter::prepareStaging(const PresentSource* source, Image& staging)
    {
        if (!source || !source->width || !source->height || source->image != VK_NULL_HANDLE)
        {
            return std::nullopt;
        }
        VkFormatProperties fp{};
        vkGetPhysicalDeviceFormatProperties(vk_.physicalDevice(), source->format, &fp);
        const uint32_t bpp = texelBytes(source->format);
        std::optional<VkGpuRange> range;
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT)
        {
            range = vk_.resolve(source->va, source->size);
        }
        if (range && (range->offset % bpp != 0 || source->size < uint64_t{source->width} * bpp))
        {
            range.reset();
        }
        if (range && (staging.format != source->format || staging.width != source->width ||
                      staging.height != source->height))
        {
            retireImage(staging);
            if (!makeImage(staging, source->format, source->width, source->height,
                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                               VK_IMAGE_USAGE_SAMPLED_BIT))
            {
                range.reset();
            }
        }
        return range;
    }

    void VkPresenter::compose(VkCommandBuffer cb, VkImage target, const PresentSource* source,
                              const std::optional<VkGpuRange>& range, const PresentSource* overlay,
                              const std::optional<VkGpuRange>& overlay_range, uint32_t slot)
    {
        toTransferDst(cb, target, VK_IMAGE_LAYOUT_UNDEFINED);
        const bool shadow = source && source->image != VK_NULL_HANDLE;
        const bool has_overlay = overlay && (overlay->image != VK_NULL_HANDLE || overlay_range);
        if (shadow || range)
        {
            VkFormatProperties fp{};
            vkGetPhysicalDeviceFormatProperties(vk_.physicalDevice(), source->format, &fp);
            const VkFilter filter =
                (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) ? VK_FILTER_LINEAR
                                                                                               : VK_FILTER_NEAREST;
            const VkRect2D src = sourceRect(*source);
            VkImage src_image = source->image;
            // Shadow images d3d12_xs rendered stay in GENERAL; the staging copy of guest memory is made here.
            VkImageLayout src_layout = VK_IMAGE_LAYOUT_GENERAL;
            if (!shadow)
            {
                copyGuestToStaging(cb, *source, *range, staging_.image);
                src_image = staging_.image;
                src_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            }
            const std::optional<ColorEncoding> plane = encodingOfDxgiColorSpace(source->color_space);
            if (!plane && unconvertible_logged_ != source->color_space + 1)
            {
                unconvertible_logged_ = source->color_space + 1;
                AME_LOG_WARN("d3d12_xs", "present: DXGI colour space %u is not supported; shown as sRGB",
                             source->color_space);
            }
            const ColorEncoding src_enc = plane.value_or(encodingOfTarget(PresentTarget::sdr));
            const bool will_blend = has_overlay && floatSampledFormat(unormViewFormat(overlay->format));
            bool converted = false;
            if (will_blend || src_enc != encodingOfTarget(target_))
            {
                if (!shadow)
                {
                    barrier(cb, imageBarrier(staging_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                             VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                             VK_ACCESS_2_SHADER_SAMPLED_READ_BIT));
                    src_layout = VK_IMAGE_LAYOUT_GENERAL;
                }
                converted = recordConvert(cb, slot, 0, src_image, source->format, src_layout, src, src_enc, false,
                                          !will_blend);
                if (converted && will_blend)
                {
                    const bool ov_shadow = overlay->image != VK_NULL_HANDLE;
                    VkImage ov_image = overlay->image;
                    VkImageLayout ov_layout = VK_IMAGE_LAYOUT_GENERAL;
                    if (!ov_shadow)
                    {
                        copyGuestToStaging(cb, *overlay, *overlay_range, staging_overlay_.image);
                        barrier(cb, imageBarrier(staging_overlay_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                 VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                                 VK_ACCESS_2_SHADER_SAMPLED_READ_BIT));
                        ov_image = staging_overlay_.image;
                    }
                    const ColorEncoding ov_enc =
                        encodingOfDxgiColorSpace(overlay->color_space).value_or(encodingOfTarget(PresentTarget::sdr));
                    if (!recordConvert(cb, slot, 1, ov_image, overlay->format, ov_layout, sourceRect(*overlay),
                                       ov_enc, true, true))
                    {
                        VkImageMemoryBarrier2 to_src = imageBarrier(
                            converted_.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                        to_src.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                        to_src.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                        barrier(cb, to_src);
                    }
                }
            }
            if (!shadow && !converted)
            {
                barrier(cb, imageBarrier(staging_.image, src_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT));
                src_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            }
            clear(cb, target, 0.0f, 0.0f, 0.0f);
            toTransferDst(cb, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL); // clear before blit
            if (shadow && !converted)
            {
                // The title's queues wrote the shadow image.
                VkMemoryBarrier2 mb{};
                mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
                mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                VkDependencyInfo di{};
                di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                di.memoryBarrierCount = 1;
                di.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(cb, &di);
            }
            if (converted)
            {
                const VkExtent2D out_extent{converted_.width, converted_.height};
                blit(cb, converted_.image, {{0, 0}, out_extent}, target, letterbox(out_extent, extent_),
                     VK_FILTER_LINEAR);
            }
            else
            {
                blit(cb, src_image, src, target, letterbox(src.extent, extent_), filter, src_layout);
            }
            return;
        }
        clear(cb, target, 0.0f, 0.0f, 0.0f);
    }

    bool VkPresenter::acquireImage(FrameSlot& slot, uint32_t& index)
    {
        VkResult acquired = VK_SUCCESS;
        {
            const PresentStep step(GpuProfileCpu::present_acquire);
            acquired = vkAcquireNextImageKHR(disp_.device, swapchain_, kSecondNs, slot.acquired, VK_NULL_HANDLE, &index);
        }
        if (acquired == VK_ERROR_OUT_OF_DATE_KHR)
        {
            // Relay mode recreates the relay buffer with the swapchain, so the frame composed for the old one is
            // dropped.
            if (!createSwapchain() || disp_.owned)
            {
                return false;
            }
            const PresentStep step(GpuProfileCpu::present_acquire);
            acquired = vkAcquireNextImageKHR(disp_.device, swapchain_, kSecondNs, slot.acquired, VK_NULL_HANDLE, &index);
        }
        if (acquired != VK_SUCCESS && acquired != VK_SUBOPTIMAL_KHR)
        {
            AME_LOG_WARN("d3d12_xs", "present: vkAcquireNextImageKHR failed (%d)", acquired);
            return false;
        }
        stale_ = acquired == VK_SUBOPTIMAL_KHR;
        skip_logged_ = false;
        return true;
    }

    bool VkPresenter::present(const PresentSource* source, VkQueueState& after, const PresentOverlays& overlays,
                              const PresentSource* overlay)
    {
        if ((!source || !source->width || !source->height) && overlay && overlay->width && overlay->height)
        {
            source = overlay;
            overlay = nullptr;
        }
        if (++frames_since_size_check_ >= kSizeCheckInterval)
        {
            frames_since_size_check_ = 0;
            const VkExtent2D want = wantedExtent();
            stale_ = stale_ || want.width != extent_.width || want.height != extent_.height;
        }
        if ((stale_ || swapchain_ == VK_NULL_HANDLE) && !createSwapchain())
        {
            return false;
        }
        if (disp_.owned && relay_.composed.image == VK_NULL_HANDLE)
        {
            stale_ = true;
            return false;
        }

        const uint32_t slot_index = next_slot_;
        FrameSlot& slot = slots_[slot_index];
        {
            const PresentStep step(GpuProfileCpu::present_slot_wait);
            // Until the slot's last frame has completed, its acquire semaphore, descriptor sets, source views and
            // display command buffer (and in relay mode the relay buffer) are still in use: skip this frame.
            if (!waitSlot(slot))
            {
                if (!skip_logged_ && !vk_.deviceLost() && !display_lost_)
                {
                    AME_LOG_WARN("d3d12_xs", "present: an earlier frame has not completed after 1 s; skipping frames "
                                             "until it has");
                    skip_logged_ = true;
                }
                return false;
            }
        }
        next_slot_ = (next_slot_ + 1) % 2;

        // Relay mode composes into its own image and acquires once the frame is in host memory.
        uint32_t index = 0;
        if (!disp_.owned && !acquireImage(slot, index))
        {
            return false;
        }

        const std::optional<VkGpuRange> range = prepareStaging(source, staging_);
        const std::optional<VkGpuRange> overlay_range = prepareStaging(overlay, staging_overlay_);
        const bool has_source = source && (source->image != VK_NULL_HANDLE || range);
        const bool has_overlay = overlay && (overlay->image != VK_NULL_HANDLE || overlay_range);
        const bool need_convert =
            has_source &&
            ((has_overlay && floatSampledFormat(unormViewFormat(overlay->format))) ||
             encodingOfDxgiColorSpace(source->color_space).value_or(encodingOfTarget(PresentTarget::sdr)) !=
                 encodingOfTarget(target_));
        // The conversion/compositing pass writes into converted_, sized here, before compose takes the queue's submit
        // lock. The old image goes once the frames using it have completed.
        if (need_convert)
        {
            VkExtent2D e = sourceRect(*source).extent;
            if (has_overlay)
            {
                const VkExtent2D oe = sourceRect(*overlay).extent;
                e.width = std::max(e.width, oe.width);
                e.height = std::max(e.height, oe.height);
            }
            if (converted_.width != e.width || converted_.height != e.height)
            {
                retireImage(converted_, convert_.output_view);
                convert_.output_view = VK_NULL_HANDLE;
                if (makeImage(converted_, VK_FORMAT_R16G16B16A16_SFLOAT, e.width, e.height,
                               VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
                {
                    VkImageViewCreateInfo vci{};
                    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                    vci.image = converted_.image;
                    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                    vci.format = converted_.format;
                    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    if (vkCreateImageView(vk_.device(), &vci, nullptr, &convert_.output_view) != VK_SUCCESS)
                    {
                        convert_.output_view = VK_NULL_HANDLE;
                    }
                }
            }
        }

        VkQueueState& q = vk_.universalQueue();
        VkBackend& vk = vk_;
        const std::pair<VkSemaphore, uint64_t> after_done{after.progress,
                                                          after.last_submitted.load(std::memory_order_acquire)};
        uint64_t composed = 0;
        {
            std::lock_guard lock(q.submit_mutex);
            VkCommandBuffer cb = vk_.beginCommands(q);
            if (cb == VK_NULL_HANDLE)
            {
                return false;
            }
            const VkImage target = disp_.owned ? relay_.composed.image : images_[index];
            compose(cb, target, source, range, overlay, overlay_range, slot_index);
            // Drawn on the render device in both routes, so relay mode ships them with the frame.
            const bool has_text =
                !overlays.bottom_left.empty() || !overlays.debug_info.empty() || !overlays.notifications.empty();
            if (has_text || !overlays.logo_version.empty())
            {
                if (!overlay_)
                {
                    overlay_ = std::make_unique<VkTextOverlay>(vk_);
                }
                if (has_text)
                {
                    // The default colours, as SDR content on this swapchain.
                    auto to_bytes = [&](const std::array<uint8_t, 4>& srgb) {
                        const Rgb c = targetColor({srgb[0] / 255.0f, srgb[1] / 255.0f, srgb[2] / 255.0f});
                        std::array<uint8_t, 4> out{};
                        for (int i = 0; i < 3; ++i)
                        {
                            out[i] = static_cast<uint8_t>(std::lround(std::clamp(c[i], 0.0f, 1.0f) * 255.0f));
                        }
                        out[3] = srgb[3];
                        return out;
                    };
                    const TextPalette sdr{};
                    overlay_->setPalette({to_bytes(sdr.text), to_bytes(sdr.box)});
                }
                uint32_t logo_height = 0;
                if (!overlays.logo_version.empty())
                {
                    overlay_->recordLogo(cb, target, extent_, overlays.logo_version, target_, &logo_height);
                }
                if (!overlays.debug_info.empty())
                {
                    const int32_t offset_y =
                        logo_height != 0 ? static_cast<int32_t>(logo_height + 4 * VkTextOverlay::scaleFor(extent_)) : 0;
                    overlay_->record(cb, target, extent_, overlays.debug_info, OverlayAnchor::top_left, offset_y);
                }
                if (!overlays.notifications.empty())
                {
                    overlay_->record(cb, target, extent_, overlays.notifications, OverlayAnchor::top_right);
                }
                if (!overlays.bottom_left.empty())
                {
                    overlay_->record(cb, target, extent_, overlays.bottom_left, OverlayAnchor::bottom_left);
                }
            }
            if (!disp_.owned)
            {
                toPresent(cb, target);
                vkEndCommandBuffer(cb);
                const std::pair<VkSemaphore, uint64_t> waits[] = {{slot.acquired, 0}, after_done};
                const std::pair<VkSemaphore, uint64_t> signal{rendered_[index], 0};
                slot.used_by = vk_.submit(q, std::span(&cb, 1), waits, std::span(&signal, 1),
                                          [&vk, &q, cb] { vk.freeCommands(q, cb); });
                if (slot.used_by == 0)
                {
                    stale_ = true;
                    return false;
                }
                VkPresentInfoKHR pi{};
                pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
                pi.waitSemaphoreCount = 1;
                pi.pWaitSemaphores = &rendered_[index];
                pi.swapchainCount = 1;
                pi.pSwapchains = &swapchain_;
                pi.pImageIndices = &index;
                VkResult presented = VK_SUCCESS;
                {
                    const PresentStep step(GpuProfileCpu::present_queue);
                    presented = vkQueuePresentKHR(q.queue, &pi);
                }
                stale_ = stale_ || presented == VK_ERROR_OUT_OF_DATE_KHR || presented == VK_SUBOPTIMAL_KHR;
                return presented == VK_SUCCESS || presented == VK_SUBOPTIMAL_KHR || presented == VK_ERROR_OUT_OF_DATE_KHR;
            }
            // Relay: the composed frame goes to host memory, which the display device reads. The previous frame's
            // display copy out of it has completed (waitSlot).
            toTransferSrc(cb, target);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {extent_.width, extent_.height, 1};
            vkCmdCopyImageToBuffer(cb, target, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, relay_.render_buffer, 1, &copy);
            VkMemoryBarrier2 mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
            mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
            VkDependencyInfo di{};
            di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            di.memoryBarrierCount = 1;
            di.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cb, &di);
            vkEndCommandBuffer(cb);
            composed = vk_.submit(q, std::span(&cb, 1), std::span(&after_done, 1), {},
                                  [&vk, &q, cb] { vk.freeCommands(q, cb); });
            if (composed == 0)
            {
                stale_ = true;
                return false;
            }
            relay_composed_ = composed;
        }
        // Two devices share no semaphores here, so the hand-off is a CPU wait. Nothing is acquired yet: a frame
        // that is not done in time is dropped, and the next one waits for it (waitSlot).
        if (!vk_.waitValue(q, composed, kSecondNs))
        {
            if (!skip_logged_ && !vk_.deviceLost())
            {
                AME_LOG_WARN("d3d12_xs", "present: the render device did not finish the frame within 1 s; skipped");
                skip_logged_ = true;
            }
            return false;
        }
        if (!acquireImage(slot, index))
        {
            return false;
        }
        if (relay_.render_mapped)
        {
            std::memcpy(relay_.host, relay_.render_mapped, relay_.bytes);
        }
        if (relay_.display_mapped)
        {
            std::memcpy(relay_.display_mapped, relay_.host, relay_.bytes);
        }

        VkCommandBuffer dcb = slot.display_commands;
        vkResetCommandBuffer(dcb, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(dcb, &bi);
        toTransferDst(dcb, images_[index], VK_IMAGE_LAYOUT_UNDEFINED);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {extent_.width, extent_.height, 1};
        vkCmdCopyBufferToImage(dcb, relay_.display_buffer, images_[index], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                               &copy);
        toPresent(dcb, images_[index]);
        vkEndCommandBuffer(dcb);

        VkSemaphoreSubmitInfo wait{};
        wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        wait.semaphore = slot.acquired;
        wait.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        VkSemaphoreSubmitInfo signals[2]{};
        signals[0].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        signals[0].semaphore = rendered_[index];
        signals[0].stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        signals[1] = signals[0];
        signals[1].semaphore = disp_.timeline;
        signals[1].value = ++disp_.submitted;
        VkCommandBufferSubmitInfo cbi{};
        cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cbi.commandBuffer = dcb;
        VkSubmitInfo2 si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        si.waitSemaphoreInfoCount = 1;
        si.pWaitSemaphoreInfos = &wait;
        si.commandBufferInfoCount = 1;
        si.pCommandBufferInfos = &cbi;
        si.signalSemaphoreInfoCount = 2;
        si.pSignalSemaphoreInfos = signals;
        if (VkResult r = vkQueueSubmit2(disp_.queue, 1, &si, VK_NULL_HANDLE); r != VK_SUCCESS)
        {
            AME_LOG_WARN("d3d12_xs", "present: display-device submit failed (%d)", r);
            return false;
        }
        slot.used_by = disp_.submitted;
        VkPresentInfoKHR pi{};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &rendered_[index];
        pi.swapchainCount = 1;
        pi.pSwapchains = &swapchain_;
        pi.pImageIndices = &index;
        VkResult presented = VK_SUCCESS;
        {
            const PresentStep step(GpuProfileCpu::present_queue);
            presented = vkQueuePresentKHR(disp_.queue, &pi);
        }
        stale_ = stale_ || presented == VK_ERROR_OUT_OF_DATE_KHR || presented == VK_SUBOPTIMAL_KHR;
        return presented == VK_SUCCESS || presented == VK_SUBOPTIMAL_KHR || presented == VK_ERROR_OUT_OF_DATE_KHR;
    }
} // namespace ame::xbox::d3d12
