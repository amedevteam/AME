// RGB9E5 images the title writes are held as B10G11R11 where the device cannot write RGB9E5 (VkImageCache). Forces
// the substitute on any device and checks which images get it, that guest RGB9E5 bits are converted on upload and
// back to RGB9E5 on the way out, and that a substitute viewed in another format becomes native RGB9E5. Runs on the
// default GPU and on AMD (AME_VK_DEVICE=AMD); skips (77) without a usable Vulkan device.

#include "common/config.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace
{
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr size_t kGuestBlock = 64 * 1024;
    constexpr uint32_t kDim = 64;
    constexpr uint32_t kTexels = kDim * kDim;

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };

    int fail(const char* what)
    {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        return 1;
    }

    uint32_t packRgb9e5(uint32_t r, uint32_t g, uint32_t b, uint32_t e)
    {
        return r | (g << 9) | (b << 18) | (e << 27);
    }

    void decodeRgb9e5(uint32_t v, float out[3])
    {
        const float scale = std::ldexp(1.0f, static_cast<int>(v >> 27) - 15 - 9);
        for (int c = 0; c < 3; ++c)
        {
            out[c] = static_cast<float>((v >> (9 * c)) & 0x1FFu) * scale;
        }
    }

    // An unsigned float with `mant` mantissa bits and a 5-bit exponent (bias 15).
    float decodeSmallFloat(uint32_t bits, uint32_t mant)
    {
        const uint32_t e = bits >> mant;
        const uint32_t m = bits & ((1u << mant) - 1u);
        const float frac = static_cast<float>(m) / static_cast<float>(1u << mant);
        return e == 0 ? std::ldexp(frac, -14) : std::ldexp(1.0f + frac, static_cast<int>(e) - 15);
    }

    void decodeB10g11r11(uint32_t v, float out[3])
    {
        out[0] = decodeSmallFloat(v & 0x7FFu, 6);
        out[1] = decodeSmallFloat((v >> 11) & 0x7FFu, 6);
        out[2] = decodeSmallFloat(v >> 22, 5);
    }

    // Guest texels: RGB9E5 values B10G11R11 holds exactly (one or two significant mantissa bits) in the first half,
    // arbitrary ones in the second.
    uint32_t guestTexel(uint32_t i)
    {
        if (i < kTexels / 2)
        {
            const uint32_t e = 8u + (i % 16u);
            return packRgb9e5(256u, (i & 1u) ? 384u : 128u, (i & 2u) ? 0u : 256u, e);
        }
        uint32_t x = i * 2654435761u;
        x ^= x >> 13;
        x *= 0x5bd1e995u;
        x ^= x >> 15;
        return packRgb9e5((x & 0x1FFu) | 0x100u, (x >> 9) & 0x1FFu, (x >> 18) & 0x1FFu, 5u + ((x >> 27) % 20u));
    }

    // Allowed error of a channel that went through B10G11R11 (5 or 6 mantissa bits) and, on the way back, RGB9E5
    // (9 bits below the shared exponent of the texel's largest channel).
    bool close(float got, float want, float largest, float mant_bits)
    {
        const float tol = want * std::ldexp(1.0f, -static_cast<int>(mant_bits)) + largest * std::ldexp(1.0f, -8) +
                          std::ldexp(1.0f, -20); // B10G11R11 subnormal steps
        return std::fabs(got - want) <= tol;
    }

    struct HostBuffer
    {
        VkBackend* vk{nullptr};
        VkBuffer buffer{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        uint32_t* mapped{nullptr};
        VkDeviceAddress address{0};

        bool create(VkBackend& backend, VkDeviceSize size)
        {
            vk = &backend;
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = size;
            bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
            if (vkCreateBuffer(vk->device(), &bci, nullptr, &buffer) != VK_SUCCESS)
            {
                return false;
            }
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(vk->device(), buffer, &req);
            VkMemoryAllocateFlagsInfo flags{};
            flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
            flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocRequest ar{};
            ar.requirements = req;
            ar.required_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            ar.priority = memory_priority::kStaging;
            ar.next = &flags;
            memory = vk->allocateMemory(ar).memory;
            void* p = nullptr;
            if (memory == VK_NULL_HANDLE || vkBindBufferMemory(vk->device(), buffer, memory, 0) != VK_SUCCESS ||
                vkMapMemory(vk->device(), memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS)
            {
                return false;
            }
            mapped = static_cast<uint32_t*>(p);
            std::memset(mapped, 0, size);
            VkBufferDeviceAddressInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
            ai.buffer = buffer;
            address = vkGetBufferDeviceAddress(vk->device(), &ai);
            return address != 0;
        }

        ~HostBuffer()
        {
            if (buffer != VK_NULL_HANDLE)
            {
                vkDestroyBuffer(vk->device(), buffer, nullptr);
            }
            if (memory != VK_NULL_HANDLE)
            {
                vkFreeMemory(vk->device(), memory, nullptr);
            }
        }
    };

    template <typename Fn>
    bool runCommands(VkBackend& vk, Fn&& record)
    {
        VkQueueState& q = vk.universalQueue();
        uint64_t submitted = 0;
        {
            std::lock_guard lock(q.submit_mutex);
            VkCommandBuffer cb = vk.beginCommands(q);
            if (cb == VK_NULL_HANDLE)
            {
                return false;
            }
            std::vector<std::function<void()>> after;
            record(cb, after);
            vkEndCommandBuffer(cb);
            submitted = vk.submit(q, std::span(&cb, 1), {}, {}, [&vk, &q, cb, after = std::move(after)]() {
                for (const auto& fn : after)
                {
                    fn();
                }
                vk.freeCommands(q, cb);
            });
        }
        return submitted != 0 && vk.waitValue(q, submitted, 5'000'000'000ull);
    }

    void transferBarrier(VkCommandBuffer cb)
    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        VkDependencyInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cb, &di);
    }
} // namespace

int main()
{
    ame::ConfigOverride settings;
    settings->vk.force_rgb9e5_substitute = true;
    std::string err;
    VkConfig config{};
    config.preferred_device = ame::config().vk.device;
    auto vk = VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    VkImageCache images(*vk);

    std::unique_ptr<uint32_t[], AlignedFree> guest(static_cast<uint32_t*>(std::aligned_alloc(kGuestBlock, 4 * kGuestBlock)));
    std::memset(guest.get(), 0, 4 * kGuestBlock);
    for (uint32_t i = 0; i < kTexels; ++i)
    {
        guest[i] = guestTexel(i);
    }
    VkImageDesc desc{};
    desc.va = reinterpret_cast<uint64_t>(guest.get());
    desc.type = VK_IMAGE_TYPE_2D;
    desc.format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    desc.width = kDim;
    desc.height = kDim;
    desc.texel_bytes = 4;

    // Sampled-only RGB9E5 memory keeps its bits (the title samples R32_UINT-written tables as RGB9E5).
    VkImageDesc table = desc;
    table.va += kGuestBlock;
    VkGuestImage* native = images.acquire(table, ImageRole::sampled);
    if (!native || native->rgb9e5_as_b10g11r11 || native->desc.format != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)
    {
        return fail("sampled-only RGB9E5 image is not native");
    }
    // A storage use of an R32_UINT image does not make it a substitute.
    VkImageDesc packed = desc;
    packed.va += 2 * kGuestBlock;
    packed.format = VK_FORMAT_R32_UINT;
    VkGuestImage* uint_img = images.acquire(packed, ImageRole::storage);
    packed.format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    if (!uint_img || images.acquire(packed, ImageRole::storage) != uint_img || uint_img->rgb9e5_as_b10g11r11)
    {
        return fail("R32_UINT image written as RGB9E5 changed encoding");
    }

    // A writable resource is substituted even when first acquired for sampling (bindless heaps do that).
    desc.writable = true;
    VkGuestImage* img = images.acquire(desc, ImageRole::sampled);
    if (!img || !img->rgb9e5_as_b10g11r11 || img->desc.format != VK_FORMAT_B10G11R11_UFLOAT_PACK32)
    {
        return fail("writable RGB9E5 image is not a B10G11R11 substitute");
    }
    if (VkImageCache::viewFormat(*img, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) != VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
        VkImageCache::viewFormat(*native, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)
    {
        return fail("viewFormat");
    }
    if (!vk->resolve(desc.va, kTexels * 4u))
    {
        std::printf("[SKIP] guest memory cannot be imported\n");
        return kSkip;
    }

    // Upload: B10G11R11 texels of the guest's values. Readback through the conversion: RGB9E5 again.
    HostBuffer raw;
    HostBuffer back;
    if (!raw.create(*vk, kTexels * 4u) || !back.create(*vk, kTexels * 4u))
    {
        return fail("host buffers");
    }
    bool converted = false;
    const bool ran = runCommands(*vk, [&](VkCommandBuffer cb, std::vector<std::function<void()>>& after) {
        images.prepare(cb, *img, true, &after);
        transferBarrier(cb);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {kDim, kDim, 1};
        vkCmdCopyImageToBuffer(cb, img->image, VK_IMAGE_LAYOUT_GENERAL, raw.buffer, 1, &copy);
        transferBarrier(cb);
        converted = images.convertRgb9e5(cb, *img, copy.imageSubresource, {0, 0, 0}, copy.imageExtent, true, after,
                                         back.address, kDim * 4u);
    });
    if (!ran || !converted)
    {
        return fail("upload / conversion submission");
    }
    for (uint32_t i = 0; i < kTexels; ++i)
    {
        float want[3];
        float mid[3];
        float got[3];
        decodeRgb9e5(guest[i], want);
        decodeB10g11r11(raw.mapped[i], mid);
        decodeRgb9e5(back.mapped[i], got);
        const float largest = std::fmax(want[0], std::fmax(want[1], want[2]));
        const bool exact = i < kTexels / 2;
        for (int c = 0; c < 3; ++c)
        {
            const float mant = c == 2 ? 5.0f : 6.0f;
            const bool mid_ok = exact ? mid[c] == want[c] : close(mid[c], want[c], 0.0f, mant);
            const bool back_ok = exact ? back.mapped[i] == guest[i] : close(got[c], want[c], largest, mant);
            if (!mid_ok || !back_ok)
            {
                std::fprintf(stderr,
                             "[FAIL] texel %u channel %d: guest %08X (%g) -> B10G11R11 %08X (%g) -> RGB9E5 %08X (%g)\n",
                             i, c, guest[i], want[c], raw.mapped[i], mid[c], back.mapped[i], got[c]);
                return 1;
            }
        }
    }

    // A substitute viewed as R32_UINT (packed RGB9E5 stores) becomes native RGB9E5 on its next acquire.
    images.view(*img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32_UINT, VK_IMAGE_ASPECT_COLOR_BIT, VkComponentMapping{}, 0, 1, 0,
                1);
    VkGuestImage* again = images.acquire(desc, ImageRole::storage);
    if (!again || again->rgb9e5_as_b10g11r11 || again->desc.format != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)
    {
        return fail("substitute viewed as R32_UINT did not become native RGB9E5");
    }
    vk->waitIdle();
    std::printf("[PASS] rgb9e5_substitute (%s)\n", vk->deviceName().c_str());
    return 0;
}
