// With AME_VK_ADDRESS_REPORT=1 small sampled images still come out of VkImageCache's slabs: their recorded address
// is the slab's capture address plus their offset, so images sharing a slab are recorded that far apart. Each
// image's own capture-replay allocation cost 17-50 ms on NVIDIA under VRAM pressure. Runs on the default GPU and on
// AMD (AME_VK_DEVICE=AMD); skips (77) without a usable Vulkan device or without capture-replay addresses.

#include "common/config.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace
{
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr uint64_t kVa = 0x10000000ull;
    constexpr uint32_t kImages = 8;

    int fail(const char* what)
    {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        return 1;
    }
} // namespace

int main()
{
    ame::ConfigOverride settings;
    settings->vk.address_report = true;
    std::string err;
    VkConfig config{};
    config.preferred_device = ame::config().vk.device;
    auto vk = VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    if (!vk->recordsImageAddresses())
    {
        std::printf("[SKIP] %s records no image addresses\n", vk->deviceName().c_str());
        return kSkip;
    }
    {
        VkImageCache images(*vk);
        std::lock_guard lock(images.mutex());
        std::vector<VkGuestImage*> made;
        std::unordered_set<uint64_t> addresses;
        for (uint32_t i = 0; i < kImages; ++i)
        {
            VkImageDesc desc{};
            desc.va = kVa + uint64_t{i} * 0x100000;
            desc.type = VK_IMAGE_TYPE_2D;
            desc.format = VK_FORMAT_R8G8B8A8_UNORM;
            desc.width = 32 << (i % 3);
            desc.height = 32;
            desc.mips = 1 + i % 4;
            desc.texel_bytes = 4;
            VkGuestImage* img = images.acquire(desc, ImageRole::sampled);
            if (!img)
            {
                return fail("acquire");
            }
            if (!img->slab)
            {
                return fail("a small sampled image got its own allocation");
            }
            if (img->memory_address == 0 || !addresses.insert(img->memory_address).second)
            {
                return fail("image addresses are not distinct");
            }
            made.push_back(img);
        }
        for (const VkGuestImage* a : made)
        {
            for (const VkGuestImage* b : made)
            {
                if (a->slab == b->slab &&
                    a->memory_address - b->memory_address != a->memory_offset - b->memory_offset)
                {
                    return fail("images in one slab are not recorded at their offsets");
                }
            }
        }
    }
    vk->waitIdle();
    std::printf("[PASS] vk_image_slab_addresses (%s)\n", vk->deviceName().c_str());
    return 0;
}
