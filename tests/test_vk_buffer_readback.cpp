// Traced dispatches dump their buffers as they were right before and right after the dispatch
// (recordBufferReadback), since rings a frame reuses hold other contents once the submission completes. Here a fill
// stands in for the dispatch between the two copies. Runs on the default GPU and on AMD (AME_VK_DEVICE=AMD); skips
// (77) without a usable Vulkan device.

#include "common/config.hpp"
#include "xbox/d3d12/frame_dump.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <string>

namespace
{
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr VkDeviceSize kBytes = 4096;
    constexpr VkDeviceSize kOffset = 256;
    constexpr VkDeviceSize kCopied = 1024;

    int fail(const char* what)
    {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        return 1;
    }

    bool allWords(const void* p, VkDeviceSize bytes, uint32_t value)
    {
        const auto* w = static_cast<const uint32_t*>(p);
        for (VkDeviceSize i = 0; i < bytes / 4; ++i)
        {
            if (w[i] != value)
            {
                return false;
            }
        }
        return true;
    }
} // namespace

int main()
{
    std::string err;
    VkConfig config{};
    config.preferred_device = ame::config().vk.device;
    auto vk = VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = kBytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer buffer = VK_NULL_HANDLE;
    if (vkCreateBuffer(vk->device(), &bci, nullptr, &buffer) != VK_SUCCESS)
    {
        return fail("vkCreateBuffer");
    }
    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(vk->device(), buffer, &req);
    VkMemoryAllocRequest ar{};
    ar.requirements = req;
    const VkDeviceMemory memory = vk->allocateMemory(ar).memory;
    if (memory == VK_NULL_HANDLE || vkBindBufferMemory(vk->device(), buffer, memory, 0) != VK_SUCCESS)
    {
        return fail("buffer memory");
    }

    VkQueueState& q = vk->universalQueue();
    std::unique_ptr<ImageReadback> before;
    std::unique_ptr<ImageReadback> after;
    uint64_t submitted = 0;
    {
        std::lock_guard lock(q.submit_mutex);
        VkCommandBuffer cb = vk->beginCommands(q);
        if (cb == VK_NULL_HANDLE)
        {
            return fail("beginCommands");
        }
        vkCmdFillBuffer(cb, buffer, 0, kBytes, 0x11111111u);
        before = recordBufferReadback(*vk, cb, buffer, kOffset, kCopied);
        vkCmdFillBuffer(cb, buffer, 0, kBytes, 0x22222222u);
        after = recordBufferReadback(*vk, cb, buffer, kOffset, kCopied);
        vkEndCommandBuffer(cb);
        VkBackend* be = vk.get();
        submitted = vk->submit(q, std::span(&cb, 1), {}, {}, [be, &q, cb] { be->freeCommands(q, cb); });
    }
    if (submitted == 0 || !vk->waitValue(q, submitted, 5'000'000'000ull))
    {
        return fail("submission did not complete");
    }
    if (!before || !after || before->width != kCopied || !before->mapped || !after->mapped)
    {
        return fail("readbacks not recorded");
    }
    if (!allWords(before->mapped, kCopied, 0x11111111u))
    {
        return fail("the copy before the write saw the write");
    }
    if (!allWords(after->mapped, kCopied, 0x22222222u))
    {
        return fail("the copy after the write missed it");
    }
    before.reset();
    after.reset();
    vk->waitIdle();
    vkDestroyBuffer(vk->device(), buffer, nullptr);
    vkFreeMemory(vk->device(), memory, nullptr);
    std::printf("[PASS] vk_buffer_readback (%s)\n", vk->deviceName().c_str());
    return 0;
}
