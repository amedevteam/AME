// A LINEAR console texture whose row pitch is wider than its rows (a Bink chroma plane: R8 1920x1080, pitch 2048)
// uploads row for row: texel (x, y) of the image is guest byte y * pitch + x, on the CPU-staged and on the GPU copy
// path. Runs on the default GPU and on AMD (AME_VK_DEVICE=AMD); skips (77) without a usable Vulkan device.

#include "common/config.hpp"
#include "xbox/d3d12/texture_layout.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace
{
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr size_t kGuestBlock = 64 * 1024;
    constexpr uint32_t kWidth = 1920;
    constexpr uint32_t kHeight = 1080;
    constexpr uint32_t kPitch = 2048;
    constexpr size_t kBytes = size_t{kPitch} * kHeight;

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };

    int fail(const char* what)
    {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        return 1;
    }

    struct HostBuffer
    {
        VkBackend* vk{nullptr};
        VkBuffer buffer{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        uint8_t* mapped{nullptr};

        bool create(VkBackend& backend, VkDeviceSize size)
        {
            vk = &backend;
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = size;
            bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            if (vkCreateBuffer(vk->device(), &bci, nullptr, &buffer) != VK_SUCCESS)
            {
                return false;
            }
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(vk->device(), buffer, &req);
            VkMemoryAllocRequest ar{};
            ar.requirements = req;
            ar.required_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            ar.priority = memory_priority::kStaging;
            memory = vk->allocateMemory(ar).memory;
            void* p = nullptr;
            if (memory == VK_NULL_HANDLE || vkBindBufferMemory(vk->device(), buffer, memory, 0) != VK_SUCCESS ||
                vkMapMemory(vk->device(), memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS)
            {
                return false;
            }
            mapped = static_cast<uint8_t*>(p);
            return true;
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

    uint8_t texel(uint32_t x, uint32_t y)
    {
        return static_cast<uint8_t>(x * 7u + y * 13u + (y >> 8));
    }
} // namespace

int main()
{
    ame::ConfigOverride settings;
    settings->vk.zero_copy_images = false;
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

    TextureLayout layout{};
    layout.size = kBytes;
    layout.array_slice_bytes = kBytes;
    layout.bytes_per_element = 1;
    layout.mips = 1;
    layout.planes = 1;
    TextureLayout::Mip& m = layout.mip_levels[0];
    m.size = kBytes;
    m.slice_2d_bytes = kBytes;
    m.pitch_bytes = kPitch;
    m.pitch_elements = kPitch;
    m.padded_height_elements = kHeight;
    m.swizzle_mode = xg::kSwizzleLinear;

    std::unique_ptr<uint8_t[], AlignedFree> guest(
        static_cast<uint8_t*>(std::aligned_alloc(kGuestBlock, 2 * kBytes)));
    for (int path = 0; path < 2; ++path)
    {
        uint8_t* plane = guest.get() + path * kBytes;
        for (uint32_t y = 0; y < kHeight; ++y)
        {
            for (uint32_t x = 0; x < kPitch; ++x)
            {
                plane[size_t{y} * kPitch + x] = x < kWidth ? texel(x, y) : 0xEEu;
            }
        }
        VkImageDesc desc{};
        desc.va = reinterpret_cast<uint64_t>(plane);
        desc.format = VK_FORMAT_R8_UNORM;
        desc.width = kWidth;
        desc.height = kHeight;
        desc.texel_bytes = 1;
        desc.layout = &layout;
        VkGuestImage* img = images.acquire(desc, ImageRole::sampled);
        HostBuffer back;
        if (!img || !back.create(*vk, size_t{kWidth} * kHeight))
        {
            return fail("image / readback buffer");
        }
        VkQueueState& q = vk->universalQueue();
        uint64_t submitted = 0;
        {
            std::lock_guard lock(q.submit_mutex);
            VkCommandBuffer cb = vk->beginCommands(q);
            if (cb == VK_NULL_HANDLE)
            {
                return fail("beginCommands");
            }
            std::vector<std::function<void()>> before;
            std::vector<std::function<void()>> after;
            VkImageCache::PrepareSplit split{};
            split.allow_cpu_detile = true;
            split.before_submission = &before;
            const std::pair<VkGuestImage*, bool> item{img, true};
            {
                std::lock_guard il(images.mutex());
                images.prepareBatch(cb, std::span(&item, 1), &after, path == 0 ? &split : nullptr);
            }
            for (const auto& fn : before)
            {
                fn();
            }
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
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {kWidth, kHeight, 1};
            vkCmdCopyImageToBuffer(cb, img->image, VK_IMAGE_LAYOUT_GENERAL, back.buffer, 1, &copy);
            vkEndCommandBuffer(cb);
            submitted = vk->submit(q, std::span(&cb, 1), {}, {}, [&vk, &q, cb, after = std::move(after)]() {
                for (const auto& fn : after)
                {
                    fn();
                }
                vk->freeCommands(q, cb);
            });
        }
        if (submitted == 0 || !vk->waitValue(q, submitted, 5'000'000'000ull))
        {
            return fail("submission");
        }
        {
            std::lock_guard lock(q.submit_mutex);
            vk->collect(q);
        }
        size_t bad = 0;
        uint32_t fx = 0;
        uint32_t fy = 0;
        for (uint32_t y = 0; y < kHeight; ++y)
        {
            for (uint32_t x = 0; x < kWidth; ++x)
            {
                if (back.mapped[size_t{y} * kWidth + x] != texel(x, y) && bad++ == 0)
                {
                    fx = x;
                    fy = y;
                }
            }
        }
        if (bad != 0)
        {
            std::fprintf(stderr, "[FAIL] %s path: %zu texels differ, first (%u, %u): %u, want %u\n",
                         path == 0 ? "CPU-staged" : "GPU", bad, fx, fy, back.mapped[size_t{fy} * kWidth + fx],
                         texel(fx, fy));
            return 1;
        }
    }
    vk->waitIdle();
    std::printf("[PASS] vk_linear_pitch (%s)\n", vk->deviceName().c_str());
    return 0;
}
