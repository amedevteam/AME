// CPU-staged image uploads hold guest memory as of their submission, not as of the copy into staging: the console's
// GPU reads the texture when the draw executes, so writes the title makes after VkImageCache staged it (a video
// decoder filling a plane column by column on its own threads) must reach the upload. A writer thread rewrites a
// watched linear R8 image column by column while prepareBatch() stages it and keeps going after; the uploaded image
// must equal guest memory as it was when the command buffer was submitted. Needs uffd_wp write tracking. Runs on the
// default GPU and on AMD (AME_VK_DEVICE=AMD); skips (77) without a usable Vulkan device.

#include "common/config.hpp"
#include "platform/host_write_tracker.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace
{
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr size_t kGuestBlock = 64 * 1024;
    constexpr uint32_t kWidth = 512;
    constexpr uint32_t kHeight = 256;
    constexpr size_t kBytes = size_t{kWidth} * kHeight;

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
            std::memset(mapped, 0, size);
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

    // Rewrites the image one column at a time, top to bottom, like a decoder filling a plane slice by slice. Each
    // pass writes values no earlier pass wrote at that texel.
    struct ColumnWriter
    {
        uint8_t* plane{nullptr};
        std::atomic<uint32_t> started{0};
        std::atomic<uint32_t> finished{0};
        std::atomic<bool> stop{false};

        void run()
        {
            for (uint32_t pass = 1; !stop.load(std::memory_order_acquire); ++pass)
            {
                started.store(pass, std::memory_order_release);
                for (uint32_t x = 0; x < kWidth && !stop.load(std::memory_order_relaxed); ++x)
                {
                    for (uint32_t y = 0; y < kHeight; ++y)
                    {
                        std::atomic_ref<uint8_t>(plane[size_t{y} * kWidth + x])
                            .store(static_cast<uint8_t>(pass * 37u + x + y * 3u), std::memory_order_relaxed);
                    }
                }
                finished.store(pass, std::memory_order_release);
            }
        }
    };
} // namespace

int main()
{
    if (ame::platform::WriteTracker::instance().mode() != ame::platform::WriteTracking::uffd_wp)
    {
        std::printf("[SKIP] needs uffd_wp write tracking\n");
        return kSkip;
    }
    // A zero-copy UMA image reads guest memory itself; the staged upload is the one under test.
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

    std::unique_ptr<uint8_t[], AlignedFree> guest(static_cast<uint8_t*>(std::aligned_alloc(kGuestBlock, kBytes)));
    std::memset(guest.get(), 0, kBytes);
    VkImageDesc desc{};
    desc.va = reinterpret_cast<uint64_t>(guest.get());
    desc.type = VK_IMAGE_TYPE_2D;
    desc.format = VK_FORMAT_R8_UNORM;
    desc.width = kWidth;
    desc.height = kHeight;
    desc.texel_bytes = 1;
    VkGuestImage* img = images.acquire(desc, ImageRole::sampled);
    HostBuffer back;
    if (!img || !back.create(*vk, kBytes))
    {
        return fail("image / readback buffer");
    }

    // Two uploads: the first watches the image, the second re-uploads it after the writer has started.
    for (int round = 0; round < 2; ++round)
    {
        images.nextSubmission();
        ColumnWriter writer{guest.get()};
        std::thread thread;
        if (round == 1)
        {
            if (img->watch == 0)
            {
                // RADV imports plain host memory by pointer, whose GPU use reads as writes: fingerprinted instead.
                vk->waitIdle();
                std::printf("[SKIP] the image is fingerprinted, not watched, on %s\n", vk->deviceName().c_str());
                return kSkip;
            }
            thread = std::thread([&writer] { writer.run(); });
            while (writer.finished.load(std::memory_order_acquire) == 0)
            {
                std::this_thread::yield();
            }
        }
        std::vector<uint8_t> at_submit(kBytes);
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
                if (round == 1 && !images.needsPrepare(*img, true))
                {
                    writer.stop.store(true, std::memory_order_release);
                    thread.join();
                    return fail("the written image does not need an upload");
                }
                images.prepareBatch(cb, std::span(&item, 1), &after, &split);
            }
            if (round == 1)
            {
                // Writes after the staging copy: let a whole pass start and finish after prepareBatch returned.
                const uint32_t next = writer.started.load(std::memory_order_acquire) + 1;
                while (writer.finished.load(std::memory_order_acquire) < next)
                {
                    std::this_thread::yield();
                }
                writer.stop.store(true, std::memory_order_release);
                thread.join();
            }
            for (const auto& fn : before)
            {
                fn();
            }
            std::memcpy(at_submit.data(), guest.get(), kBytes);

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
            // Hands the staging buffer back to `images` while it exists.
            std::lock_guard lock(q.submit_mutex);
            vk->collect(q);
        }
        size_t mismatches = 0;
        size_t first = kBytes;
        for (size_t i = 0; i < kBytes; ++i)
        {
            if (back.mapped[i] != at_submit[i])
            {
                first = mismatches++ == 0 ? i : first;
            }
        }
        if (mismatches != 0)
        {
            std::fprintf(stderr,
                         "[FAIL] round %d: %zu of %zu texels differ from guest memory at submission, first at column "
                         "%zu row %zu (uploaded %u, memory %u)\n",
                         round, mismatches, kBytes, first % kWidth, first / kWidth, back.mapped[first],
                         at_submit[first]);
            return 1;
        }
    }
    vk->waitIdle();
    std::printf("[PASS] vk_restage (%s)\n", vk->deviceName().c_str());
    return 0;
}
