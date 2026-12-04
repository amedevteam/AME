// VkGuestImage::id stays unique when VkImageCache replaces an image at the same VA and extent, including when the
// driver gives the replacement the Vulkan handle of the destroyed image (bindless slots check image identity by id;
// a reused handle left a slot's descriptor on a destroyed image). Runs on the default GPU and on AMD
// (AME_VK_DEVICE=AMD); skips (77) without a usable Vulkan device.

#include "common/config.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_set>

namespace
{
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr uint64_t kVa = 0x10000000ull;
    constexpr uint32_t kDim = 64;

    int fail(const char* what)
    {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        return 1;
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
    VkImageCache images(*vk);
    std::lock_guard lock(images.mutex());

    VkImageDesc desc{};
    desc.va = kVa;
    desc.type = VK_IMAGE_TYPE_2D;
    desc.format = VK_FORMAT_R8G8B8A8_UNORM;
    desc.width = kDim;
    desc.height = kDim;
    desc.texel_bytes = 4;

    std::unordered_set<uint64_t> ids;
    std::unordered_set<VkImage> handles;
    uint64_t prev_id = 0;
    bool handle_reused = false;
    // Each acquire wants one more mip level, so it replaces the image before; frames pass in between so the replaced
    // images are destroyed while later ones are created.
    for (uint32_t mips = 1; mips <= 7; ++mips)
    {
        desc.mips = mips;
        VkGuestImage* img = images.acquire(desc, ImageRole::sampled);
        if (!img || img->id == 0)
        {
            return fail("acquire");
        }
        if (!ids.insert(img->id).second)
        {
            return fail("a replacement image has the id of an earlier one");
        }
        handle_reused |= !handles.insert(img->image).second;
        if (images.findById(kVa, img->id) != img)
        {
            return fail("findById does not find the live image");
        }
        if (prev_id != 0 && images.findById(kVa, prev_id) != nullptr)
        {
            return fail("findById finds a replaced image");
        }
        if (images.find(kVa, kDim, kDim) != img)
        {
            return fail("find does not return the replacement");
        }
        prev_id = img->id;
        vkDeviceWaitIdle(vk->device());
        for (int f = 0; f < 31; ++f)
        {
            images.mutex().unlock();
            images.nextFrame();
            images.mutex().lock();
        }
    }
    if (images.findById(kVa, 0) != nullptr || images.findById(kVa + 4096, prev_id) != nullptr)
    {
        return fail("findById matches id 0 or another VA");
    }
    std::printf("[PASS] image ids stay unique across %zu replacements (driver reused a handle: %s)\n", ids.size(),
                handle_reused ? "yes" : "no");
    return 0;
}
