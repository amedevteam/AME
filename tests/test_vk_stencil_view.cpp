// Stencil SRVs (X32_TYPELESS_G8X24_UINT, X24_TYPELESS_G8_UINT, X16_TYPELESS_G8_UINT) of a depth/stencil target: the
// T# carries the depth resource's address with the stencil plane's format, so it must resolve to the target's own
// image (its stencil exists only there, guest memory never receives it) and be viewed through the stencil aspect
// with the stencil channel in R. Depth SRVs of the same resource keep the depth aspect. Runs on the default GPU and
// on AMD (AME_VK_DEVICE=AMD); skips (77) without a usable Vulkan device.

#include "common/config.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace
{
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr size_t kGuestBlock = 64 * 1024;
    constexpr uint32_t kWidth = 64;
    constexpr uint32_t kHeight = 32;

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };

    int fail(const char* what)
    {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        return 1;
    }

    // The T# CreateShaderResourceView writes for a view of a resource in DXGI format `dxgi`.
    TextureDescriptor srvOf(uint64_t va, uint32_t dxgi)
    {
        const DxgiFormatInfo& f = dxgiFormat(dxgi);
        TextureDescriptor t{};
        t.va = va;
        t.format = f.gfx10;
        t.width = kWidth;
        t.height = kHeight;
        t.type = kImgType2D;
        t.dst_sel = f.dst_sel;
        return t;
    }

    bool isR(VkComponentSwizzle s) { return s == VK_COMPONENT_SWIZZLE_R; }
} // namespace

int main()
{
    // DXGI depth/stencil SRV formats: {stencil view, depth view} pairs for D32S8, D24S8 and the GDK's D16S8.
    constexpr uint32_t kStencilFormats[] = {22u /*X32_TYPELESS_G8X24_UINT*/, 47u /*X24_TYPELESS_G8_UINT*/,
                                            120u /*X16_TYPELESS_G8_UINT*/};
    constexpr uint32_t kDepthFormats[] = {21u /*R32_FLOAT_X8X24_TYPELESS*/, 46u /*R24_UNORM_X8_TYPELESS*/,
                                          119u /*R16_UNORM_X8_TYPELESS*/};
    for (uint32_t dxgi : kStencilFormats)
    {
        const TextureDescriptor t = srvOf(0x10000, dxgi);
        const VkComponentMapping c = stencilViewComponents(t);
        // D3D reads stencil from .y; the stencil aspect has it in R.
        if (!isStencilTextureView(t) || !isR(c.g) || c.r != VK_COMPONENT_SWIZZLE_ZERO)
        {
            std::fprintf(stderr, "[FAIL] DXGI %u: stencil %d, components %d %d %d %d\n", dxgi,
                         isStencilTextureView(t), c.r, c.g, c.b, c.a);
            return 1;
        }
    }
    for (uint32_t dxgi : kDepthFormats)
    {
        if (isStencilTextureView(srvOf(0x10000, dxgi)))
        {
            std::fprintf(stderr, "[FAIL] DXGI %u (a depth view) classified as stencil\n", dxgi);
            return 1;
        }
    }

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
    std::unique_ptr<uint8_t[], AlignedFree> guest(static_cast<uint8_t*>(std::aligned_alloc(kGuestBlock, 2 * kGuestBlock)));
    std::memset(guest.get(), 0, 2 * kGuestBlock);
    const uint64_t va = reinterpret_cast<uint64_t>(guest.get());

    VkImageDesc target{};
    target.va = va;
    target.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
    target.width = kWidth;
    target.height = kHeight;
    target.texel_bytes = 8;
    target.writable = true;
    VkGuestImage* ds = images.acquire(target, ImageRole::target);
    if (!ds || (ds->aspects & VK_IMAGE_ASPECT_STENCIL_BIT) == 0)
    {
        std::printf("[SKIP] no D32_SFLOAT_S8_UINT target\n");
        return kSkip;
    }
    ds->loaded = true;
    ds->gpu_written = true;

    // A stencil T# over memory no resource describes yields an R8_UINT desc (tsharpResourceDesc): it must still
    // resolve to the target, not to an image uploaded from guest memory.
    VkImageDesc stencil = target;
    stencil.format = VK_FORMAT_R8_UINT;
    stencil.texel_bytes = 1;
    stencil.writable = false;
    if (images.acquire(stencil, ImageRole::sampled) != ds)
    {
        return fail("stencil SRV did not resolve to the depth/stencil target");
    }

    const TextureDescriptor st = srvOf(va, 22u);
    const VkImageView stencil_view = images.view(*ds, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8_UINT,
                                                 VK_IMAGE_ASPECT_STENCIL_BIT, stencilViewComponents(st), 0, 1, 0, 1,
                                                 VK_IMAGE_USAGE_SAMPLED_BIT);
    const VkImageView depth_view = images.view(*ds, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R32_SFLOAT,
                                               VK_IMAGE_ASPECT_COLOR_BIT, textureViewComponents(srvOf(va, 21u)), 0, 1,
                                               0, 1, VK_IMAGE_USAGE_SAMPLED_BIT);
    if (stencil_view == VK_NULL_HANDLE || depth_view == VK_NULL_HANDLE || stencil_view == depth_view)
    {
        return fail("stencil and depth views of the target");
    }
    bool stencil_aspect = false;
    bool depth_aspect = false;
    for (const auto& [key, view] : ds->views)
    {
        stencil_aspect |= view == stencil_view && key.aspects == VK_IMAGE_ASPECT_STENCIL_BIT;
        depth_aspect |= view == depth_view && key.aspects == VK_IMAGE_ASPECT_DEPTH_BIT;
    }
    if (!stencil_aspect || !depth_aspect)
    {
        return fail("view aspects (stencil SRV must read the stencil aspect, depth SRV the depth aspect)");
    }
    vk->waitIdle();
    std::printf("[PASS] vk_stencil_view (%s)\n", vk->deviceName().c_str());
    return 0;
}
