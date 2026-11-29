// HDR output: present_color conversions, swapchain format choice, the XDisplay HDR decision, and on Vulkan
// present_color.comp against the CPU reference plus the presenter conversion path.

#include "xbox/d3d12/present_color.hpp"
#include "xbox/d3d12/vk_present.hpp"
#include "xbox/display_hdr.hpp"

#include "common/log.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace
{
    int g_failures = 0;

#define CHECK(expr)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(expr))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #expr);                       \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

    namespace d3d = ame::xbox::d3d12;
    namespace xbox = ame::xbox;
    using d3d::Rgb;

    constexpr uint64_t kSecondNs = 1'000'000'000ull;
    constexpr float kWhite = xbox::kHdrReferenceWhiteNits;

    bool near(float a, float b, float tol = 1e-4f)
    {
        return std::fabs(a - b) <= tol;
    }

    bool nearRgb(const Rgb& a, const Rgb& b, float tol = 1e-4f)
    {
        return near(a[0], b[0], tol) && near(a[1], b[1], tol) && near(a[2], b[2], tol);
    }

    d3d::ColorEncoding enc(uint32_t dxgi)
    {
        return d3d::encodingOfDxgiColorSpace(dxgi).value();
    }

    void testTransferFunctions()
    {
        // ST 2084 code values (ITU-R BT.2100 / BT.2408 tables).
        CHECK(near(d3d::linearToPq(0.0f), 0.0f, 1e-6f));
        CHECK(near(d3d::linearToPq(1.0f), 1.0f, 1e-6f));
        CHECK(near(d3d::linearToPq(100.0f / 10000.0f), 0.5081f, 2e-4f));
        CHECK(near(d3d::linearToPq(203.0f / 10000.0f), 0.5806f, 2e-4f));
        CHECK(near(d3d::linearToPq(1000.0f / 10000.0f), 0.7518f, 2e-4f));
        for (float v : {0.001f, 0.05f, 0.3f, 0.58f, 0.9f})
        {
            CHECK(near(d3d::linearToPq(d3d::pqToLinear(v)), v, 1e-5f));
            CHECK(near(d3d::linearToSrgb(d3d::srgbToLinear(v)), v, 1e-5f));
        }
        CHECK(near(d3d::srgbToLinear(0.5f), 0.21404f, 1e-4f));
        CHECK(near(d3d::srgbToLinear(0.02f), 0.02f / 12.92f, 1e-7f));
    }

    void testPrimaries()
    {
        // BT.2087 Table 2: linear BT.709 to BT.2020.
        const d3d::Mat3 m = d3d::primariesMatrix(d3d::ColorPrimaries::bt709, d3d::ColorPrimaries::bt2020);
        const float bt2087[3][3] = {
            {0.6274f, 0.3293f, 0.0433f}, {0.0691f, 0.9195f, 0.0114f}, {0.0164f, 0.0880f, 0.8956f}};
        for (int i = 0; i < 3; ++i)
        {
            CHECK(near(m[i][0] + m[i][1] + m[i][2], 1.0f, 1e-5f)); // white stays white
            for (int j = 0; j < 3; ++j)
            {
                CHECK(near(m[i][j], bt2087[i][j], 2e-4f));
            }
        }
        const d3d::Mat3 back = d3d::primariesMatrix(d3d::ColorPrimaries::bt2020, d3d::ColorPrimaries::bt709);
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                float v = 0.0f;
                for (int k = 0; k < 3; ++k)
                {
                    v += back[i][k] * m[k][j];
                }
                CHECK(near(v, i == j ? 1.0f : 0.0f, 1e-5f));
            }
        }
        CHECK(near(back[0][0], 1.6605f, 2e-4f) && near(back[0][1], -0.5876f, 2e-4f));
        const d3d::Mat3 p3 = d3d::primariesMatrix(d3d::ColorPrimaries::p3_d65, d3d::ColorPrimaries::bt709);
        CHECK(near(p3[0][0], 1.2249f, 2e-4f) && near(p3[1][1], 1.0421f, 2e-4f));
        const d3d::Mat3 id = d3d::primariesMatrix(d3d::ColorPrimaries::bt2020, d3d::ColorPrimaries::bt2020);
        CHECK(id[0][0] == 1.0f && id[0][1] == 0.0f && id[2][2] == 1.0f);
    }

    void testEncodings()
    {
        CHECK(!d3d::encodingOfDxgiColorSpace(2));  // studio range
        CHECK(!d3d::encodingOfDxgiColorSpace(13)); // YCbCr
        CHECK(!enc(0).hdr() && enc(12).hdr() && enc(0x10000000).hdr());
        CHECK(enc(12) == d3d::encodingOfTarget(d3d::PresentTarget::hdr10));
        CHECK(enc(0) == d3d::encodingOfTarget(d3d::PresentTarget::sdr));
        CHECK(enc(0x10000002).primaries == d3d::ColorPrimaries::p3_d65);
        CHECK(enc(1).linear_white_nits == 10000.0f); // hdr-support.md: 1.0 = 10,000 nits
    }

    void testToneCurve()
    {
        const float peak = 600.0f / kWhite;
        CHECK(d3d::toneMap(0.3f, peak) == 0.3f);
        CHECK(near(d3d::toneMap(peak, peak), 1.0f, 1e-5f));
        CHECK(near(d3d::toneMap(1.5f, 1.0f), 1.0f, 0.0f));
        float last = 0.0f;
        for (float x = 0.0f; x <= peak; x += 0.01f)
        {
            const float y = d3d::toneMap(x, peak);
            CHECK(y >= last && y <= 1.0f + 1e-6f);
            last = y;
        }
        // Continuous slope at the knee.
        const float k = 0.6f;
        CHECK(near((d3d::toneMap(k + 1e-3f, peak) - d3d::toneMap(k, peak)) / 1e-3f, 1.0f, 5e-3f));
    }

    void testConversions()
    {
        const auto sdr = d3d::encodingOfTarget(d3d::PresentTarget::sdr);
        const auto hdr10 = d3d::encodingOfTarget(d3d::PresentTarget::hdr10);
        const auto scrgb = d3d::encodingOfTarget(d3d::PresentTarget::scrgb);
        const float pq_white = d3d::linearToPq(kWhite / 10000.0f);

        // SDR on HDR10: white at the reference level, greys stay grey, black stays black.
        const auto sdr_to_hdr = d3d::makeColorConversion(sdr, hdr10, kWhite, 1000.0f);
        CHECK(sdr_to_hdr.peak == 0.0f);
        CHECK(nearRgb(d3d::convertColor(sdr_to_hdr, {1, 1, 1}), {pq_white, pq_white, pq_white}, 1e-4f));
        CHECK(nearRgb(d3d::convertColor(sdr_to_hdr, {0, 0, 0}), {0, 0, 0}, 1e-6f));
        const Rgb grey = d3d::convertColor(sdr_to_hdr, {0.5f, 0.5f, 0.5f});
        CHECK(near(grey[0], grey[1], 1e-5f) && near(grey[1], grey[2], 1e-5f));
        CHECK(near(grey[0], d3d::linearToPq(d3d::srgbToLinear(0.5f) * kWhite / 10000.0f), 1e-4f));
        // Pure BT.709 red is inside BT.2020: positive in all channels after the matrix, mostly red.
        const Rgb red = d3d::convertColor(sdr_to_hdr, {1, 0, 0});
        CHECK(red[0] > red[1] && red[1] > 0.0f && red[2] > 0.0f);

        // HDR10 on SDR: SDR white back to 1.0, dark levels untouched, highlights compressed below 1.
        const auto hdr_to_sdr = d3d::makeColorConversion(hdr10, sdr, kWhite, 600.0f);
        CHECK(near(hdr_to_sdr.peak, 600.0f / kWhite, 1e-5f));
        // SDR white sits above the knee, so it comes out a little darker to leave room for the highlights.
        const float white_out = d3d::convertColor(hdr_to_sdr, {pq_white, pq_white, pq_white})[0];
        CHECK(white_out > 0.85f && white_out < 1.0f);
        const auto clip = d3d::makeColorConversion(hdr10, sdr, kWhite, kWhite);
        CHECK(nearRgb(d3d::convertColor(clip, {pq_white, pq_white, pq_white}), {1, 1, 1}, 2e-4f));
        const float pq50 = d3d::linearToPq(50.0f / 10000.0f);
        CHECK(near(d3d::convertColor(hdr_to_sdr, {pq50, pq50, pq50})[0], d3d::linearToSrgb(50.0f / kWhite), 2e-4f));
        const float pq400 = d3d::linearToPq(400.0f / 10000.0f);
        const float sdr400 = d3d::convertColor(hdr_to_sdr, {pq400, pq400, pq400})[0];
        CHECK(sdr400 < 1.0f && sdr400 > d3d::convertColor(hdr_to_sdr, {pq_white, pq_white, pq_white})[0] - 1e-3f);
        // A hue keeps its channel ratios when the tone curve scales it.
        const Rgb orange = d3d::convertColor(hdr_to_sdr, {d3d::linearToPq(0.06f), d3d::linearToPq(0.03f), 0.0f});
        CHECK(orange[0] > orange[1] && orange[1] > orange[2]);

        // Round trips through both encodings.
        const auto back = d3d::makeColorConversion(hdr10, sdr, kWhite, kWhite);
        for (const Rgb c : {Rgb{0.2f, 0.5f, 0.8f}, Rgb{0.9f, 0.1f, 0.4f}})
        {
            CHECK(nearRgb(d3d::convertColor(back, d3d::convertColor(sdr_to_hdr, c)), c, 5e-4f));
        }
        // scRGB: 1.0 is SDR white, highlights go above 1.
        const auto hdr_to_scrgb = d3d::makeColorConversion(hdr10, scrgb, kWhite, 1000.0f);
        CHECK(hdr_to_scrgb.peak == 0.0f);
        CHECK(near(d3d::convertColor(hdr_to_scrgb, {pq_white, pq_white, pq_white})[0], 1.0f, 5e-4f));
        CHECK(near(d3d::convertColor(hdr_to_scrgb, {pq400, pq400, pq400})[0], 400.0f / kWhite, 2e-3f));
        // Xbox linear HDR (1.0 = 10,000 nits) to HDR10 is the PQ curve.
        const auto lin_to_hdr = d3d::makeColorConversion(enc(0x10000000), hdr10, kWhite, 1000.0f);
        CHECK(near(d3d::convertColor(lin_to_hdr, {0.01f, 0.01f, 0.01f})[1], d3d::linearToPq(0.01f), 1e-5f));

        // SDR colours drawn on each swapchain (overlay).
        CHECK(nearRgb(d3d::encodeSdrColor(d3d::PresentTarget::sdr, {0.25f, 0.5f, 1.0f}, kWhite),
                       {0.25f, 0.5f, 1.0f}, 1e-5f));
        CHECK(near(d3d::encodeSdrColor(d3d::PresentTarget::hdr10, {1, 1, 1}, kWhite)[0], pq_white, 1e-4f));
        CHECK(near(d3d::encodeSdrColor(d3d::PresentTarget::scrgb, {1, 1, 1}, kWhite)[2], 1.0f, 1e-5f));

        // Dual-plane premultiplied-alpha compositing.
        const auto sdr_to_sdr = d3d::makeColorConversion(sdr, sdr, kWhite, kWhite);
        CHECK(nearRgb(d3d::compositeColor(sdr_to_sdr, {0.0f, 0.0f, 0.0f}, 0.0f, {0.2f, 0.6f, 0.9f}),
                      {0.2f, 0.6f, 0.9f}, 1e-5f));
        CHECK(nearRgb(d3d::compositeColor(sdr_to_sdr, {0.8f, 0.3f, 0.1f}, 1.0f, {0.2f, 0.6f, 0.9f}),
                      {0.8f, 0.3f, 0.1f}, 1e-5f));
        // Premultiplied 50% white over black vs over white.
        const float half_srgb = d3d::linearToSrgb(0.5f);
        CHECK(nearRgb(d3d::compositeColor(sdr_to_sdr, {half_srgb, half_srgb, half_srgb}, 0.5f, {0.0f, 0.0f, 0.0f}),
                      {half_srgb, half_srgb, half_srgb}, 1e-4f));
        CHECK(nearRgb(d3d::compositeColor(sdr_to_sdr, {half_srgb, half_srgb, half_srgb}, 0.5f, {1.0f, 1.0f, 1.0f}),
                      {1.0f, 1.0f, 1.0f}, 1e-4f));
        // SDR UI over HDR10 background: opaque SDR white -> 203 nits PQ; transparent -> HDR highlight untouched.
        CHECK(nearRgb(d3d::compositeColor(sdr_to_hdr, {1.0f, 1.0f, 1.0f}, 1.0f, {pq400, pq400, pq400}),
                      {pq_white, pq_white, pq_white}, 1e-4f));
        CHECK(nearRgb(d3d::compositeColor(sdr_to_hdr, {0.0f, 0.0f, 0.0f}, 0.0f, {pq400, pq400, pq400}),
                      {pq400, pq400, pq400}, 1e-4f));
    }

    void testSurfaceChoice()
    {
        // What the NVIDIA 610 driver offers on KWin 6.5 with HDR on (subset, its order).
        const std::vector<VkSurfaceFormatKHR> nvidia = {
            {VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
            {VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT},
            {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
            {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT},
            {VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
            {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
            {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
            {VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT},
        };
        const auto any = [](VkFormat) { return true; };
        auto c = d3d::chooseSurfaceFormat(nvidia, false, any);
        CHECK(c.target == d3d::PresentTarget::sdr && c.format.format == VK_FORMAT_B8G8R8A8_UNORM &&
              c.format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR);
        c = d3d::chooseSurfaceFormat(nvidia, true, any);
        CHECK(c.target == d3d::PresentTarget::hdr10 && c.format.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 &&
              c.format.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT);
        c = d3d::chooseSurfaceFormat(nvidia, true,
                                       [](VkFormat f) { return f != VK_FORMAT_A2B10G10R10_UNORM_PACK32; });
        CHECK(c.target == d3d::PresentTarget::hdr10 && c.format.format == VK_FORMAT_A2R10G10B10_UNORM_PACK32);
        c = d3d::chooseSurfaceFormat(nvidia, true, [](VkFormat f) {
            return f == VK_FORMAT_R16G16B16A16_SFLOAT || f == VK_FORMAT_B8G8R8A8_UNORM;
        });
        CHECK(c.target == d3d::PresentTarget::scrgb);
        // The relay only moves 4-byte texels: no scRGB there, SDR instead.
        c = d3d::chooseSurfaceFormat(nvidia, true, [](VkFormat f) { return f == VK_FORMAT_B8G8R8A8_UNORM; });
        CHECK(c.target == d3d::PresentTarget::sdr && c.format.format == VK_FORMAT_B8G8R8A8_UNORM);
        // A surface without HDR formats (KWin with HDR off, or no VK_EXT_swapchain_colorspace).
        const std::vector<VkSurfaceFormatKHR> sdr_only = {
            {VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR},
            {VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR}};
        c = d3d::chooseSurfaceFormat(sdr_only, true, any);
        CHECK(c.target == d3d::PresentTarget::sdr && c.format.format == VK_FORMAT_B8G8R8A8_UNORM);
        CHECK(d3d::chooseSurfaceFormat({}, true, any).format.format == VK_FORMAT_UNDEFINED);
    }

    void testHdrDecision()
    {
        CHECK(xbox::parseHdrMode(nullptr) == xbox::HdrMode::off);
        CHECK(xbox::parseHdrMode("yes") == xbox::HdrMode::off);
        CHECK(xbox::parseHdrMode("auto") == xbox::HdrMode::automatic);
        CHECK(xbox::parseHdrMode("0") == xbox::HdrMode::off);
        CHECK(xbox::parseHdrMode("1") == xbox::HdrMode::on);

        const auto l = xbox::parseHdrLuminance("0.005,800,400");
        CHECK(l && l->min_tone_map_luminance == 0.005f && l->max_tone_map_luminance == 800.0f &&
              l->max_full_frame_tone_map_luminance == 400.0f);
        const auto l2 = xbox::parseHdrLuminance("0.01,600");
        CHECK(l2 && l2->max_full_frame_tone_map_luminance == 600.0f);
        for (const char* bad : {"", "600", "a,600", "0.01,600,", "0.01,600,700", "600,0.01", "0,1,2,3", "0.01, 600"})
        {
            CHECK(!xbox::parseHdrLuminance(bad));
        }

        // KWin: HDR on, peak 600 nits over SDR brightness 200 -> headroom 3, no absolute SDR white.
        ame::platform::HostHdrInfo kwin{true, true, 1.0f, 3.0f};
        auto d = xbox::decideHdr(xbox::HdrMode::automatic, kwin, std::nullopt);
        CHECK(d.enabled && near(d.luminance.max_tone_map_luminance, 3.0f * kWhite, 1e-3f) &&
              d.luminance.max_full_frame_tone_map_luminance == d.luminance.max_tone_map_luminance &&
              d.luminance.min_tone_map_luminance == xbox::kDefaultHdrLuminance.min_tone_map_luminance);
        // Windows reports SDR white in 80-nit units.
        ame::platform::HostHdrInfo windows{true, true, 3.0f, 4.0f};
        CHECK(near(xbox::decideHdr(xbox::HdrMode::automatic, windows, std::nullopt).luminance.max_tone_map_luminance,
                   960.0f, 1e-3f));
        CHECK(!xbox::decideHdr(xbox::HdrMode::off, kwin, std::nullopt).enabled);
        const ame::platform::HostHdrInfo sdr_host{true, false, 1.0f, 1.0f};
        d = xbox::decideHdr(xbox::HdrMode::automatic, sdr_host, std::nullopt);
        CHECK(!d.enabled);
        d = xbox::decideHdr(xbox::HdrMode::on, sdr_host, std::nullopt);
        CHECK(d.enabled && d.luminance.max_tone_map_luminance == xbox::kDefaultHdrLuminance.max_tone_map_luminance);
        d = xbox::decideHdr(xbox::HdrMode::automatic, kwin, l);
        CHECK(d.enabled && d.luminance.max_tone_map_luminance == 800.0f);
        CHECK(!xbox::decideHdr(xbox::HdrMode::automatic, {}, std::nullopt).enabled); // headless

        xbox::setTitleHdr({true, {0.01f, 609.0f, 609.0f}});
        const auto title = xbox::titleHdr();
        CHECK(title && title->enabled && title->luminance.max_tone_map_luminance == 609.0f);
    }

    // GPU
    float halfToFloat(uint16_t h)
    {
        const uint32_t sign = (h >> 15) & 1;
        const uint32_t exp = (h >> 10) & 0x1F;
        const uint32_t mant = h & 0x3FF;
        float v = 0.0f;
        if (exp == 0)
        {
            v = std::ldexp(static_cast<float>(mant), -24);
        }
        else if (exp == 31)
        {
            v = mant ? NAN : INFINITY;
        }
        else
        {
            v = std::ldexp(static_cast<float>(mant | 0x400), static_cast<int>(exp) - 25);
        }
        return sign ? -v : v;
    }

    struct GpuBuffer
    {
        VkBuffer buffer{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        void* mapped{nullptr};
    };

    GpuBuffer hostBuffer(d3d::VkBackend& vk, VkDeviceSize bytes, VkBufferUsageFlags usage)
    {
        GpuBuffer b{};
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = bytes;
        bi.usage = usage;
        CHECK(vkCreateBuffer(vk.device(), &bi, nullptr, &b.buffer) == VK_SUCCESS);
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(vk.device(), b.buffer, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex =
            vk.findMemoryType(req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                .value_or(0);
        CHECK(vkAllocateMemory(vk.device(), &mai, nullptr, &b.memory) == VK_SUCCESS);
        CHECK(vkBindBufferMemory(vk.device(), b.buffer, b.memory, 0) == VK_SUCCESS);
        CHECK(vkMapMemory(vk.device(), b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped) == VK_SUCCESS);
        return b;
    }

    void destroy(d3d::VkBackend& vk, GpuBuffer& b)
    {
        vkDestroyBuffer(vk.device(), b.buffer, nullptr);
        vkFreeMemory(vk.device(), b.memory, nullptr);
        b = {};
    }

    struct GpuImage
    {
        VkImage image{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        VkImageView view{VK_NULL_HANDLE};
    };

    GpuImage deviceImage(d3d::VkBackend& vk, VkFormat format, uint32_t w, uint32_t h, VkImageUsageFlags usage)
    {
        GpuImage img{};
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = format;
        ci.extent = {w, h, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = usage;
        CHECK(vkCreateImage(vk.device(), &ci, nullptr, &img.image) == VK_SUCCESS);
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(vk.device(), img.image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = vk.findMemoryType(req.memoryTypeBits, 0).value_or(0);
        CHECK(vkAllocateMemory(vk.device(), &mai, nullptr, &img.memory) == VK_SUCCESS);
        CHECK(vkBindImageMemory(vk.device(), img.image, img.memory, 0) == VK_SUCCESS);
        VkImageViewCreateInfo vci{};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = img.image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = format;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        CHECK(vkCreateImageView(vk.device(), &vci, nullptr, &img.view) == VK_SUCCESS);
        return img;
    }

    void destroy(d3d::VkBackend& vk, GpuImage& img)
    {
        vkDestroyImageView(vk.device(), img.view, nullptr);
        vkDestroyImage(vk.device(), img.image, nullptr);
        vkFreeMemory(vk.device(), img.memory, nullptr);
        img = {};
    }

    void toGeneral(VkCommandBuffer cb, VkImage image)
    {
        VkImageMemoryBarrier2 b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        di.imageMemoryBarrierCount = 1;
        di.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(cb, &di);
    }

    void memoryBarrier(VkCommandBuffer cb)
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

    template <class Fn>
    void runCommands(d3d::VkBackend& vk, Fn&& record)
    {
        d3d::VkQueueState& q = vk.universalQueue();
        {
            std::lock_guard lock(q.submit_mutex);
            VkCommandBuffer cb = vk.beginCommands(q);
            record(cb);
            vkEndCommandBuffer(cb);
            CHECK(vk.submit(q, std::span(&cb, 1), {}, {}, [&vk, &q, cb] { vk.freeCommands(q, cb); }) != 0);
        }
        CHECK(vk.waitSubmitted(q, 5 * kSecondNs));
    }

    constexpr uint32_t kW = 16;
    constexpr uint32_t kH = 8;

    // Input texel (x, y): a ramp over all three channels with different slopes, so every channel and the matrix
    // mixing show.
    Rgb inputTexel(uint32_t x, uint32_t y)
    {
        const float t = (y * kW + x) / float(kW * kH - 1);
        return {t, std::fmod(t * 3.0f, 1.0f), 1.0f - t};
    }

    // present_color.comp against convertColor for the conversions the presenter makes.
    void testShader(d3d::VkBackend& vk)
    {
        const VkDevice dev = vk.device();
        GpuImage src = deviceImage(vk, VK_FORMAT_R32G32B32A32_SFLOAT, kW, kH,
                                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        GpuImage dst = deviceImage(vk, VK_FORMAT_R16G16B16A16_SFLOAT, kW, kH,
                                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        GpuBuffer upload = hostBuffer(vk, kW * kH * 16, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        GpuBuffer readback = hostBuffer(vk, kW * kH * 8, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        auto* in = static_cast<float*>(upload.mapped);
        for (uint32_t y = 0; y < kH; ++y)
        {
            for (uint32_t x = 0; x < kW; ++x)
            {
                const Rgb c = inputTexel(x, y);
                float* t = in + (y * kW + x) * 4;
                t[0] = c[0];
                t[1] = c[1];
                t[2] = c[2];
                t[3] = 1.0f;
            }
        }
        runCommands(vk, [&](VkCommandBuffer cb) {
            toGeneral(cb, src.image);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {kW, kH, 1};
            vkCmdCopyBufferToImage(cb, upload.buffer, src.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        });

        VkSamplerCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        VkSampler sampler = VK_NULL_HANDLE;
        CHECK(vkCreateSampler(dev, &sci, nullptr, &sampler) == VK_SUCCESS);
        VkDescriptorSetLayoutBinding bindings[2]{};
        bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, &sampler};
        bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        lci.bindingCount = 2;
        lci.pBindings = bindings;
        VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
        CHECK(vkCreateDescriptorSetLayout(dev, &lci, nullptr, &set_layout) == VK_SUCCESS);
        const VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(d3d::ColorConversion)};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &set_layout;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &push;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        CHECK(vkCreatePipelineLayout(dev, &plci, nullptr, &layout) == VK_SUCCESS);
        const auto spirv = d3d::presentColorSpirv();
        VkShaderModuleCreateInfo mci{};
        mci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        mci.codeSize = spirv.size_bytes();
        mci.pCode = spirv.data();
        VkShaderModule module = VK_NULL_HANDLE;
        CHECK(vkCreateShaderModule(dev, &mci, nullptr, &module) == VK_SUCCESS);
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = module;
        cpci.stage.pName = "main";
        cpci.layout = layout;
        VkPipeline pipeline = VK_NULL_HANDLE;
        CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipeline) == VK_SUCCESS);
        vkDestroyShaderModule(dev, module, nullptr);
        const VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1},
                                              {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1}};
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 1;
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes = sizes;
        VkDescriptorPool pool = VK_NULL_HANDLE;
        CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &pool) == VK_SUCCESS);
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &set_layout;
        VkDescriptorSet set = VK_NULL_HANDLE;
        CHECK(vkAllocateDescriptorSets(dev, &ai, &set) == VK_SUCCESS);
        const VkDescriptorImageInfo src_info{VK_NULL_HANDLE, src.view, VK_IMAGE_LAYOUT_GENERAL};
        const VkDescriptorImageInfo dst_info{VK_NULL_HANDLE, dst.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet writes[2]{};
        for (uint32_t i = 0; i < 2; ++i)
        {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType =
                i == 0 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[i].pImageInfo = i == 0 ? &src_info : &dst_info;
        }
        vkUpdateDescriptorSets(dev, 2, writes, 0, nullptr);

        struct ConversionCase
        {
            const char* name;
            d3d::ColorEncoding from;
            d3d::ColorEncoding to;
            float peak;
            VkRect2D rect;
        };
        const auto sdr = d3d::encodingOfTarget(d3d::PresentTarget::sdr);
        const auto hdr10 = d3d::encodingOfTarget(d3d::PresentTarget::hdr10);
        const auto scrgb = d3d::encodingOfTarget(d3d::PresentTarget::scrgb);
        const ConversionCase cases[] = {
            {"SDR -> HDR10", sdr, hdr10, 1000.0f, {{0, 0}, {kW, kH}}},
            {"HDR10 -> SDR (tone-mapped)", hdr10, sdr, 609.0f, {{0, 0}, {kW, kH}}},
            {"HDR10 -> scRGB", hdr10, scrgb, 1000.0f, {{0, 0}, {kW, kH}}},
            {"linear BT.2020 -> HDR10", enc(0x10000000), hdr10, 1000.0f, {{0, 0}, {kW, kH}}},
            {"PQ P3 -> SDR, offset rectangle", enc(0x10000002), sdr, 1000.0f, {{3, 2}, {kW - 5, kH - 3}}},
        };
        for (const ConversionCase& t : cases)
        {
            d3d::ColorConversion pc = d3d::makeColorConversion(t.from, t.to, kWhite, t.peak);
            pc.src_x = t.rect.offset.x;
            pc.src_y = t.rect.offset.y;
            pc.width = t.rect.extent.width;
            pc.height = t.rect.extent.height;
            runCommands(vk, [&](VkCommandBuffer cb) {
                toGeneral(cb, dst.image);
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
                vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(cb, (pc.width + 7) / 8, (pc.height + 7) / 8, 1);
                memoryBarrier(cb);
                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.imageExtent = {kW, kH, 1};
                vkCmdCopyImageToBuffer(cb, dst.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &copy);
            });
            const auto* out = static_cast<const uint16_t*>(readback.mapped);
            float worst = 0.0f;
            for (uint32_t y = 0; y < pc.height; ++y)
            {
                for (uint32_t x = 0; x < pc.width; ++x)
                {
                    const Rgb want = d3d::convertColor(pc, inputTexel(x + pc.src_x, y + pc.src_y));
                    for (int c = 0; c < 3; ++c)
                    {
                        const float got = halfToFloat(out[(y * kW + x) * 4 + c]);
                        // fp16 keeps 11 significant bits.
                        worst = std::max(worst, std::fabs(got - want[c]) / std::max(1.0f, std::fabs(want[c])));
                    }
                }
            }
            if (worst > 2e-3f)
            {
                std::fprintf(stderr, "[FAIL] %s: GPU differs from the CPU reference by %g\n", t.name, worst);
                ++g_failures;
            }
        }

        // Dual-plane compositing on GPU: pass 0 writes background, pass 1 blends a premultiplied-alpha overlay.
        GpuImage ov = deviceImage(vk, VK_FORMAT_R32G32B32A32_SFLOAT, kW, kH,
                                  VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        GpuBuffer ov_upload = hostBuffer(vk, kW * kH * 16, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        auto* ov_in = static_cast<float*>(ov_upload.mapped);
        auto ovTexel = [&](uint32_t x, uint32_t y) -> std::array<float, 4> {
            const float a = (x < kW / 4) ? 0.0f : (x >= 3 * kW / 4 ? 1.0f : 0.5f);
            const float r = a > 0.0f ? d3d::linearToSrgb(0.8f * a) : 0.0f;
            const float g = a > 0.0f ? d3d::linearToSrgb((y / float(kH)) * a) : 0.0f;
            const float b = a > 0.0f ? d3d::linearToSrgb(0.25f * a) : 0.0f;
            return {r, g, b, a};
        };
        for (uint32_t y = 0; y < kH; ++y)
        {
            for (uint32_t x = 0; x < kW; ++x)
            {
                const auto c = ovTexel(x, y);
                float* t = ov_in + (y * kW + x) * 4;
                for (int k = 0; k < 4; ++k)
                {
                    t[k] = c[k];
                }
            }
        }
        runCommands(vk, [&](VkCommandBuffer cb) {
            toGeneral(cb, ov.image);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {kW, kH, 1};
            vkCmdCopyBufferToImage(cb, ov_upload.buffer, ov.image, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
        });
        VkDescriptorPool ov_pool = VK_NULL_HANDLE;
        CHECK(vkCreateDescriptorPool(dev, &dpci, nullptr, &ov_pool) == VK_SUCCESS);
        VkDescriptorSet ov_set = VK_NULL_HANDLE;
        VkDescriptorSetAllocateInfo ov_ai = ai;
        ov_ai.descriptorPool = ov_pool;
        CHECK(vkAllocateDescriptorSets(dev, &ov_ai, &ov_set) == VK_SUCCESS);
        const VkDescriptorImageInfo ov_src_info{VK_NULL_HANDLE, ov.view, VK_IMAGE_LAYOUT_GENERAL};
        VkWriteDescriptorSet ov_writes[2] = {writes[0], writes[1]};
        ov_writes[0].dstSet = ov_writes[1].dstSet = ov_set;
        ov_writes[0].pImageInfo = &ov_src_info;
        vkUpdateDescriptorSets(dev, 2, ov_writes, 0, nullptr);

        struct CompositeCase
        {
            const char* name;
            d3d::ColorEncoding bg;
            d3d::ColorEncoding fg;
            d3d::ColorEncoding to;
            float peak;
        };
        const CompositeCase comp_cases[] = {
            {"SDR overlay over SDR -> SDR", sdr, sdr, sdr, kWhite},
            {"SDR overlay over HDR10 -> HDR10", hdr10, sdr, hdr10, 1000.0f},
            {"SDR overlay over HDR10 -> SDR", hdr10, sdr, sdr, 609.0f},
        };
        for (const CompositeCase& t : comp_cases)
        {
            d3d::ColorConversion bg_pc = d3d::makeColorConversion(t.bg, t.to, kWhite, t.peak);
            bg_pc.width = kW;
            bg_pc.height = kH;
            d3d::ColorConversion fg_pc = d3d::makeColorConversion(t.fg, t.to, kWhite, t.peak);
            fg_pc.width = kW;
            fg_pc.height = kH;
            fg_pc.blend_mode = 1;
            runCommands(vk, [&](VkCommandBuffer cb) {
                toGeneral(cb, dst.image);
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
                vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bg_pc), &bg_pc);
                vkCmdDispatch(cb, (kW + 7) / 8, (kH + 7) / 8, 1);
                memoryBarrier(cb);
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &ov_set, 0, nullptr);
                vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(fg_pc), &fg_pc);
                vkCmdDispatch(cb, (kW + 7) / 8, (kH + 7) / 8, 1);
                memoryBarrier(cb);
                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.imageExtent = {kW, kH, 1};
                vkCmdCopyImageToBuffer(cb, dst.image, VK_IMAGE_LAYOUT_GENERAL, readback.buffer, 1, &copy);
            });
            const auto* out = static_cast<const uint16_t*>(readback.mapped);
            float worst = 0.0f;
            for (uint32_t y = 0; y < kH; ++y)
            {
                for (uint32_t x = 0; x < kW; ++x)
                {
                    const Rgb bg_enc = d3d::convertColor(bg_pc, inputTexel(x, y));
                    const auto fg = ovTexel(x, y);
                    const Rgb want = d3d::compositeColor(fg_pc, {fg[0], fg[1], fg[2]}, fg[3], bg_enc);
                    for (int c = 0; c < 3; ++c)
                    {
                        const float got = halfToFloat(out[(y * kW + x) * 4 + c]);
                        worst = std::max(worst, std::fabs(got - want[c]) / std::max(1.0f, std::fabs(want[c])));
                    }
                }
            }
            if (worst > 3e-3f)
            {
                std::fprintf(stderr, "[FAIL] %s: GPU differs from the CPU reference by %g\n", t.name, worst);
                ++g_failures;
            }
        }
        vkDestroyDescriptorPool(dev, ov_pool, nullptr);
        destroy(vk, ov_upload);
        destroy(vk, ov);

        vkDestroyDescriptorPool(dev, pool, nullptr);
        vkDestroyPipeline(dev, pipeline, nullptr);
        vkDestroyPipelineLayout(dev, layout, nullptr);
        vkDestroyDescriptorSetLayout(dev, set_layout, nullptr);
        vkDestroySampler(dev, sampler, nullptr);
        destroy(vk, upload);
        destroy(vk, readback);
        destroy(vk, src);
        destroy(vk, dst);
    }

    // The presenter's conversion path end to end on a headless surface: an HDR10 shadow image shown on whatever
    // swapchain the surface allows, with and without HDR wanted, and an SDR frame after it.
    bool testPresenter()
    {
        d3d::VkConfig cfg{};
        if (const char* v = std::getenv("AME_VK_DEVICE"))
        {
            cfg.preferred_device = v;
        }
        cfg.validation = std::getenv("AME_VK_VALIDATION") && std::getenv("AME_VK_VALIDATION")[0] == '1';
        cfg.instance_extensions = {VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_HEADLESS_SURFACE_EXTENSION_NAME};
        cfg.offscreen_surface = true;
        cfg.create_surface = [](VkInstance instance) {
            auto create = reinterpret_cast<PFN_vkCreateHeadlessSurfaceEXT>(
                vkGetInstanceProcAddr(instance, "vkCreateHeadlessSurfaceEXT"));
            VkHeadlessSurfaceCreateInfoEXT ci{};
            ci.sType = VK_STRUCTURE_TYPE_HEADLESS_SURFACE_CREATE_INFO_EXT;
            VkSurfaceKHR surface = VK_NULL_HANDLE;
            return create && create(instance, &ci, nullptr, &surface) == VK_SUCCESS ? surface : VK_NULL_HANDLE;
        };
        cfg.destroy_surface = [](VkInstance instance, VkSurfaceKHR surface) {
            vkDestroySurfaceKHR(instance, surface, nullptr);
        };
        std::string err;
        auto vk = d3d::VkBackend::create(cfg, &err);
        if (!vk || vk->surface() == VK_NULL_HANDLE || !vk->canPresent())
        {
            std::printf("[SKIP] presenter: no device presenting to a headless surface (%s)\n", err.c_str());
            return false;
        }
        constexpr uint32_t kSize = 64;
        constexpr uint32_t kOverlaySize = 96;
        GpuImage frame = deviceImage(*vk, VK_FORMAT_A2B10G10R10_UNORM_PACK32, kSize, kSize,
                                       VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        GpuImage ui_overlay = deviceImage(*vk, VK_FORMAT_R8G8B8A8_UNORM, kOverlaySize, kOverlaySize,
                                          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                              VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        runCommands(*vk, [&](VkCommandBuffer cb) {
            toGeneral(cb, frame.image);
            toGeneral(cb, ui_overlay.image);
            const float pq = d3d::linearToPq(400.0f / 10000.0f);
            const VkClearColorValue c{{pq, pq * 0.8f, pq * 0.5f, 1.0f}};
            const VkClearColorValue ui_c{{0.5f, 0.25f, 0.1f, 0.5f}};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(cb, frame.image, VK_IMAGE_LAYOUT_GENERAL, &c, 1, &range);
            vkCmdClearColorImage(cb, ui_overlay.image, VK_IMAGE_LAYOUT_GENERAL, &ui_c, 1, &range);
        });
        const xbox::HdrLuminance lum{0.01f, 609.0f, 609.0f};
        auto presenter = d3d::VkPresenter::create(*vk, [] { return VkExtent2D{160, 90}; }, lum);
        CHECK(presenter != nullptr);
        if (!presenter)
        {
            destroy(*vk, ui_overlay);
            destroy(*vk, frame);
            return true;
        }
        d3d::PresentSource s{};
        s.image = frame.image;
        s.format = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        s.width = s.height = s.row_texels = kSize;
        s.color_space = d3d::kDxgiColorSpaceRgbFullG2084P2020;
        d3d::PresentSource ov{};
        ov.image = ui_overlay.image;
        ov.format = VK_FORMAT_R8G8B8A8_UNORM;
        ov.width = ov.height = ov.row_texels = kOverlaySize;
        ov.color_space = d3d::kDxgiColorSpaceRgbFullG22P709;
        d3d::VkQueueState& q = vk->universalQueue();
        for (uint64_t f = 1; f <= 4; ++f)
        {
            CHECK(presenter->present(&s, q, {.bottom_left = f == 2 ? "overlay text" : ""}, f >= 3 ? &ov : nullptr));
        }
        presenter->setHdr(std::nullopt);
        for (uint64_t f = 5; f <= 8; ++f)
        {
            s.color_space = f >= 7 ? d3d::kDxgiColorSpaceRgbFullG22P709 : d3d::kDxgiColorSpaceRgbFullG2084P2020;
            CHECK(presenter->present(&s, q, {.bottom_left = "overlay text"}, f >= 6 ? &ov : nullptr));
        }
        CHECK(presenter->target() == d3d::PresentTarget::sdr);
        std::printf("presenter: headless swapchain %s\n", d3d::presentTargetName(presenter->target()));
        presenter.reset();
        destroy(*vk, ui_overlay);
        destroy(*vk, frame);
        return true;
    }

    // Returns false to skip (no Vulkan device).
    bool testGpu()
    {
        std::string err;
        d3d::VkConfig cfg{};
        if (const char* v = std::getenv("AME_VK_DEVICE"))
        {
            cfg.preferred_device = v;
        }
        auto vk = d3d::VkBackend::create(cfg, &err);
        if (!vk)
        {
            std::printf("[SKIP] present_color.comp: no Vulkan device (%s)\n", err.c_str());
            return false;
        }
        testShader(*vk);
        return true;
    }
} // namespace

int main()
{
    ame::log::minLevel() = ame::log::Level::warn;
    testTransferFunctions();
    testPrimaries();
    testEncodings();
    testToneCurve();
    testConversions();
    testSurfaceChoice();
    testHdrDecision();
    const bool gpu = testGpu();
    const bool presenter = testPresenter();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] %d present colour checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] transfer functions, primaries, tone curve, conversions, surface format choice, HDR "
                "decision%s%s\n",
                gpu ? ", present_color.comp on Vulkan" : "", presenter ? ", presenter conversion path" : "");
    return 0;
}
