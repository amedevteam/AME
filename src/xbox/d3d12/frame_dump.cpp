#include "xbox/d3d12/frame_dump.hpp"

#include "common/log.hpp"

#include <zlib.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>

namespace ame::xbox::d3d12
{
    namespace
    {
        constexpr uint64_t kReadbackTimeoutNs = 5'000'000'000ull;

        enum class Layout : uint8_t
        {
            unsupported,
            rgba8,
            bgra8,
            r8,
            rg8,
            a2b10g10r10,
            a2r10g10b10,
            rgba16f,
            rg16f,
            r16f,
            r16,
            b10g11r11f,
            r32f,
            rg32f,
            rgba32f,
            d32f,
        };

        Layout layoutOf(VkFormat f) noexcept
        {
            switch (f)
            {
            case VK_FORMAT_R8G8B8A8_UNORM:
            case VK_FORMAT_R8G8B8A8_SRGB:
            case VK_FORMAT_R8G8B8A8_UINT:
            case VK_FORMAT_R8G8B8A8_SNORM: return Layout::rgba8;
            case VK_FORMAT_B8G8R8A8_UNORM:
            case VK_FORMAT_B8G8R8A8_SRGB: return Layout::bgra8;
            case VK_FORMAT_R8_UNORM:
            case VK_FORMAT_R8_UINT: return Layout::r8;
            case VK_FORMAT_R8G8_UNORM: return Layout::rg8;
            case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
            case VK_FORMAT_A2B10G10R10_UINT_PACK32: return Layout::a2b10g10r10;
            case VK_FORMAT_A2R10G10B10_UNORM_PACK32: return Layout::a2r10g10b10;
            case VK_FORMAT_R16G16B16A16_SFLOAT: return Layout::rgba16f;
            case VK_FORMAT_R16G16_SFLOAT: return Layout::rg16f;
            case VK_FORMAT_R16_SFLOAT: return Layout::r16f;
            case VK_FORMAT_R16_UNORM:
            case VK_FORMAT_R16_UINT: return Layout::r16;
            case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return Layout::b10g11r11f;
            case VK_FORMAT_R32_SFLOAT:
            case VK_FORMAT_R32_UINT: return Layout::r32f;
            case VK_FORMAT_R32G32_SFLOAT: return Layout::rg32f;
            case VK_FORMAT_R32G32B32A32_SFLOAT: return Layout::rgba32f;
            case VK_FORMAT_D32_SFLOAT: return Layout::d32f;
            default: return Layout::unsupported;
            }
        }

        uint32_t bytesOf(Layout l) noexcept
        {
            switch (l)
            {
            case Layout::r8: return 1;
            case Layout::rg8:
            case Layout::r16f:
            case Layout::r16: return 2;
            case Layout::rgba16f:
            case Layout::rg32f: return 8;
            case Layout::rgba32f: return 16;
            case Layout::unsupported: return 0;
            default: return 4;
            }
        }

        float halfToFloat(uint16_t h) noexcept
        {
            const uint32_t sign = (h >> 15) & 1u;
            const uint32_t exp = (h >> 10) & 0x1Fu;
            const uint32_t mant = h & 0x3FFu;
            float v = exp == 0 ? std::ldexp(float(mant), -24)
                      : exp == 31 ? (mant ? NAN : INFINITY)
                                  : std::ldexp(float(mant | 0x400u), int(exp) - 25);
            return sign ? -v : v;
        }

        // Unsigned small floats of R11G11B10 (5-bit exponent, 6 or 5 mantissa bits).
        float smallFloat(uint32_t bits, uint32_t mant_bits) noexcept
        {
            const uint32_t exp = bits >> mant_bits;
            const uint32_t mant = bits & ((1u << mant_bits) - 1u);
            if (exp == 31)
            {
                return mant ? NAN : INFINITY;
            }
            return exp == 0 ? std::ldexp(float(mant), -14 - int(mant_bits))
                            : std::ldexp(float(mant | (1u << mant_bits)), int(exp) - 15 - int(mant_bits));
        }

        uint8_t unorm8(float v) noexcept
        {
            if (!(v > 0.0f)) // NaN too
            {
                return 0;
            }
            return v >= 1.0f ? 255 : static_cast<uint8_t>(v * 255.0f + 0.5f);
        }

        void convert(Layout l, const uint8_t* src, uint8_t* dst) noexcept
        {
            uint32_t w = 0;
            std::memcpy(&w, src, std::min(4u, bytesOf(l)));
            auto f32 = [src](uint32_t i) {
                float v;
                std::memcpy(&v, src + 4 * i, 4);
                return v;
            };
            auto f16 = [src](uint32_t i) {
                uint16_t v;
                std::memcpy(&v, src + 2 * i, 2);
                return halfToFloat(v);
            };
            switch (l)
            {
            case Layout::rgba8: std::memcpy(dst, src, 4); return;
            case Layout::bgra8: dst[0] = src[2], dst[1] = src[1], dst[2] = src[0], dst[3] = src[3]; return;
            case Layout::r8: dst[0] = dst[1] = dst[2] = src[0], dst[3] = 255; return;
            case Layout::rg8: dst[0] = src[0], dst[1] = src[1], dst[2] = 0, dst[3] = 255; return;
            case Layout::a2b10g10r10:
                dst[0] = uint8_t((w & 0x3FF) >> 2), dst[1] = uint8_t(((w >> 10) & 0x3FF) >> 2),
                dst[2] = uint8_t(((w >> 20) & 0x3FF) >> 2), dst[3] = uint8_t((w >> 30) * 85);
                return;
            case Layout::a2r10g10b10:
                dst[2] = uint8_t((w & 0x3FF) >> 2), dst[1] = uint8_t(((w >> 10) & 0x3FF) >> 2),
                dst[0] = uint8_t(((w >> 20) & 0x3FF) >> 2), dst[3] = uint8_t((w >> 30) * 85);
                return;
            case Layout::rgba16f:
                for (uint32_t i = 0; i < 4; ++i)
                {
                    dst[i] = unorm8(f16(i));
                }
                return;
            case Layout::rg16f: dst[0] = unorm8(f16(0)), dst[1] = unorm8(f16(1)), dst[2] = 0, dst[3] = 255; return;
            case Layout::r16f: dst[0] = dst[1] = dst[2] = unorm8(f16(0)), dst[3] = 255; return;
            case Layout::r16: dst[0] = dst[1] = dst[2] = uint8_t((w & 0xFFFF) >> 8), dst[3] = 255; return;
            case Layout::b10g11r11f:
                dst[0] = unorm8(smallFloat(w & 0x7FF, 6)), dst[1] = unorm8(smallFloat((w >> 11) & 0x7FF, 6)),
                dst[2] = unorm8(smallFloat(w >> 22, 5)), dst[3] = 255;
                return;
            case Layout::r32f:
            case Layout::d32f: dst[0] = dst[1] = dst[2] = unorm8(f32(0)), dst[3] = 255; return;
            case Layout::rg32f: dst[0] = unorm8(f32(0)), dst[1] = unorm8(f32(1)), dst[2] = 0, dst[3] = 255; return;
            case Layout::rgba32f:
                for (uint32_t i = 0; i < 4; ++i)
                {
                    dst[i] = unorm8(f32(i));
                }
                return;
            case Layout::unsupported: return;
            }
        }

        void putBe32(std::vector<uint8_t>& out, uint32_t v)
        {
            for (int s = 24; s >= 0; s -= 8)
            {
                out.push_back(static_cast<uint8_t>(v >> s));
            }
        }

        void putChunk(std::vector<uint8_t>& out, const char type[4], const std::vector<uint8_t>& data)
        {
            putBe32(out, static_cast<uint32_t>(data.size()));
            const size_t start = out.size();
            out.insert(out.end(), type, type + 4);
            out.insert(out.end(), data.begin(), data.end());
            const uLong crc = crc32(0, out.data() + start, static_cast<uInt>(out.size() - start));
            putBe32(out, static_cast<uint32_t>(crc));
        }
    } // namespace

    Rgba8Image::Stats Rgba8Image::channelStats() const noexcept
    {
        Stats s{};
        s.min.fill(255);
        std::array<uint64_t, 4> sum{};
        const size_t n = pixels.size() / 4;
        for (size_t i = 0; i < n; ++i)
        {
            for (uint32_t c = 0; c < 4; ++c)
            {
                const uint8_t v = pixels[4 * i + c];
                s.min[c] = std::min(s.min[c], v);
                s.max[c] = std::max(s.max[c], v);
                sum[c] += v;
            }
        }
        for (uint32_t c = 0; c < 4; ++c)
        {
            s.mean[c] = n ? double(sum[c]) / double(n) : 0.0;
        }
        return s;
    }

    bool frameDumpSupported(VkFormat format) noexcept
    {
        return layoutOf(format) != Layout::unsupported;
    }

    void ImageReadback::release() noexcept
    {
        if (!vk)
        {
            return;
        }
        if (buffer != VK_NULL_HANDLE)
        {
            vkDestroyBuffer(vk->device(), buffer, nullptr);
        }
        if (memory != VK_NULL_HANDLE)
        {
            vkFreeMemory(vk->device(), memory, nullptr);
        }
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        mapped = nullptr;
        vk = nullptr;
    }

    std::unique_ptr<ImageReadback> recordReadback(VkBackend& vk, VkCommandBuffer cb, VkImage image, VkFormat format,
                                                    uint32_t width, uint32_t height)
    {
        const Layout l = layoutOf(format);
        const uint32_t bpp = bytesOf(l);
        if (image == VK_NULL_HANDLE || !width || !height || !bpp)
        {
            return nullptr;
        }
        auto rb = std::make_unique<ImageReadback>();
        rb->vk = &vk;
        rb->format = format;
        rb->width = width;
        rb->height = height;
        const VkDevice dev = vk.device();
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = VkDeviceSize{width} * height * bpp;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vkCreateBuffer(dev, &bi, nullptr, &rb->buffer) != VK_SUCCESS)
        {
            rb->buffer = VK_NULL_HANDLE;
            return nullptr;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, rb->buffer, &req);
        constexpr VkMemoryPropertyFlags kMapped = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        auto type = vk.findMemoryType(req.memoryTypeBits, kMapped | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        if (!type)
        {
            type = vk.findMemoryType(req.memoryTypeBits, kMapped);
        }
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = req.size;
        ai.memoryTypeIndex = type.value_or(0);
        if (!type || vkAllocateMemory(dev, &ai, nullptr, &rb->memory) != VK_SUCCESS ||
            vkBindBufferMemory(dev, rb->buffer, rb->memory, 0) != VK_SUCCESS ||
            vkMapMemory(dev, rb->memory, 0, VK_WHOLE_SIZE, 0, &rb->mapped) != VK_SUCCESS)
        {
            return nullptr;
        }
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        VkDependencyInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cb, &di);
        VkBufferImageCopy r{};
        r.imageSubresource = {l == Layout::d32f ? VkImageAspectFlags(VK_IMAGE_ASPECT_DEPTH_BIT)
                                                : VkImageAspectFlags(VK_IMAGE_ASPECT_COLOR_BIT),
                              0, 0, 1};
        r.imageExtent = {width, height, 1};
        vkCmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_GENERAL, rb->buffer, 1, &r);
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier2(cb, &di);
        return rb;
    }

    Rgba8Image finishReadback(const ImageReadback& rb)
    {
        const Layout l = layoutOf(rb.format);
        const uint32_t bpp = bytesOf(l);
        Rgba8Image img{rb.width, rb.height, std::vector<uint8_t>(size_t{rb.width} * rb.height * 4)};
        const auto* bytes = static_cast<const uint8_t*>(rb.mapped);
        for (size_t i = 0; i < size_t{rb.width} * rb.height; ++i)
        {
            convert(l, bytes + i * bpp, img.pixels.data() + 4 * i);
        }
        return img;
    }

    std::optional<Rgba8Image> readImageRgba8(VkBackend& vk, VkImage image, VkFormat format, uint32_t width,
                                                uint32_t height, VkQueueState& after)
    {
        VkQueueState& q = vk.universalQueue();
        const std::pair<VkSemaphore, uint64_t> wait{after.progress, after.last_submitted.load(std::memory_order_acquire)};
        std::unique_ptr<ImageReadback> rb;
        uint64_t done = 0;
        {
            std::lock_guard lock(q.submit_mutex);
            VkCommandBuffer cb = vk.beginCommands(q);
            if (cb == VK_NULL_HANDLE)
            {
                return std::nullopt;
            }
            rb = recordReadback(vk, cb, image, format, width, height);
            vkEndCommandBuffer(cb);
            VkBackend* be = &vk;
            done = vk.submit(q, std::span(&cb, 1), std::span(&wait, 1), {}, [be, &q, cb] { be->freeCommands(q, cb); });
        }
        if (!rb || !done || !vk.waitValue(q, done, kReadbackTimeoutNs))
        {
            return std::nullopt;
        }
        return finishReadback(*rb);
    }

    void writeDump(const std::filesystem::path& path, const Rgba8Image& img, const char* what)
    {
        if (!writePng(path, img))
        {
            AME_LOG_WARN("d3d12_xs", "frame dump: could not write %s", path.string().c_str());
            return;
        }
        const auto st = img.channelStats();
        AME_LOG_INFO("d3d12_xs",
                     "frame dump: %s %ux%u -> %s (rgba min %u/%u/%u/%u max %u/%u/%u/%u mean %.1f/%.1f/%.1f/%.1f)", what,
                     img.width, img.height, path.filename().string().c_str(), st.min[0], st.min[1], st.min[2],
                     st.min[3], st.max[0], st.max[1], st.max[2], st.max[3], st.mean[0], st.mean[1], st.mean[2],
                     st.mean[3]);
    }

    PassDump& passDumps()
    {
        static PassDump d{};
        return d;
    }

    void dumpImage(VkBackend& vk, VkQueueState& after, const std::filesystem::path& path, VkImage image, VkFormat format,
                    uint32_t width, uint32_t height, const char* what)
    {
        const auto img = readImageRgba8(vk, image, format, width, height, after);
        if (!img)
        {
            AME_LOG_WARN("d3d12_xs", "frame dump: could not read %s (format %d)", path.string().c_str(), format);
            return;
        }
        writeDump(path, *img, what);
    }

    bool writePng(const std::filesystem::path& path, const Rgba8Image& image)
    {
        std::vector<uint8_t> raw;
        raw.reserve((size_t{image.width} * 4 + 1) * image.height);
        for (uint32_t y = 0; y < image.height; ++y)
        {
            raw.push_back(0); // filter: none
            const uint8_t* row = image.pixels.data() + size_t{y} * image.width * 4;
            raw.insert(raw.end(), row, row + size_t{image.width} * 4);
        }
        uLongf packed_size = compressBound(static_cast<uLong>(raw.size()));
        std::vector<uint8_t> packed(packed_size);
        if (compress2(packed.data(), &packed_size, raw.data(), static_cast<uLong>(raw.size()), 3) != Z_OK)
        {
            return false;
        }
        packed.resize(packed_size);
        std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
        std::vector<uint8_t> ihdr;
        putBe32(ihdr, image.width);
        putBe32(ihdr, image.height);
        ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0}); // 8-bit RGBA, deflate, no filter, no interlace
        putChunk(out, "IHDR", ihdr);
        putChunk(out, "IDAT", packed);
        putChunk(out, "IEND", {});
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
        return static_cast<bool>(f);
    }
} // namespace ame::xbox::d3d12
