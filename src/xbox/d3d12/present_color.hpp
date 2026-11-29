#pragma once

// Colour conversion between title planes and the swapchain; CPU reference for present_color.comp.

#include <array>
#include <cstdint>
#include <optional>
#include <span>

namespace ame::xbox::d3d12
{
    // DXGI_COLOR_SPACE_TYPE (d3d12_xs.h), the values a title can present.
    constexpr uint32_t kDxgiColorSpaceRgbFullG22P709 = 0;
    constexpr uint32_t kDxgiColorSpaceRgbFullG10P709 = 1;
    constexpr uint32_t kDxgiColorSpaceRgbFullG2084P2020 = 12;
    constexpr uint32_t kDxgiColorSpaceRgbFullG10P2020 = 0x10000000;
    constexpr uint32_t kDxgiColorSpaceRgbFullG10D65P3 = 0x10000001;
    constexpr uint32_t kDxgiColorSpaceRgbFullG2084D65P3 = 0x10000002;
    constexpr uint32_t kDxgiColorSpaceRgbFullG2084P709 = 0x10000003;

    // Values match present_color.comp.
    enum class ColorTransfer : uint32_t
    {
        srgb = 0,   // IEC 61966-2-1 piecewise curve, 1.0 = SDR white
        pq = 1,     // SMPTE ST 2084, 1.0 = 10000 nits
        linear = 2, // 1.0 = ColorEncoding::linear_white_nits
    };

    enum class ColorPrimaries : uint32_t
    {
        bt709,
        bt2020,
        p3_d65,
    };

    struct ColorEncoding
    {
        ColorTransfer transfer{ColorTransfer::srgb};
        ColorPrimaries primaries{ColorPrimaries::bt709};
        float linear_white_nits{0.0f}; // linear transfer only; 0 = the reference white

        bool hdr() const noexcept; // can hold levels above SDR white

        friend bool operator==(const ColorEncoding&, const ColorEncoding&) = default;
    };

    // Nullopt for colour spaces a plane cannot use (YCbCr, studio range, custom).
    std::optional<ColorEncoding> encodingOfDxgiColorSpace(uint32_t color_space) noexcept;

    // What the swapchain images hold.
    enum class PresentTarget
    {
        sdr,   // VK_COLOR_SPACE_SRGB_NONLINEAR_KHR
        hdr10, // VK_COLOR_SPACE_HDR10_ST2084_EXT (BT.2020 primaries, PQ)
        scrgb, // VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT (BT.709 primaries, linear, 1.0 = SDR white)
    };
    ColorEncoding encodingOfTarget(PresentTarget target) noexcept;
    const char* presentTargetName(PresentTarget target) noexcept;

    float srgbToLinear(float v) noexcept;
    float linearToSrgb(float v) noexcept;
    float pqToLinear(float v) noexcept; // 1.0 = 10000 nits
    float linearToPq(float v) noexcept;

    using Rgb = std::array<float, 3>;
    using Mat3 = std::array<std::array<float, 3>, 3>; // rows

    // Linear RGB of `to` from linear RGB of `from` (both D65).
    Mat3 primariesMatrix(ColorPrimaries from, ColorPrimaries to) noexcept;

    // present_color.comp's push constants (std430).
    struct ColorConversion
    {
        float matrix[3][4];     // rows; the fourth column pads each row to a vec4
        uint32_t src_transfer;  // ColorTransfer
        uint32_t dst_transfer;
        float src_scale;        // nits of a decoded 1.0
        float dst_scale;        // 1 / nits of an encoded 1.0
        float peak;             // tone-map peak over SDR white, 0 = no tone mapping
        float reference_white;  // nits of SDR white
        int32_t src_x;          // source rectangle; destination texel (x, y) reads source (src_x + x, src_y + y)
        int32_t src_y;
        uint32_t width;
        uint32_t height;
        uint32_t src_width;     // source rectangle extent; 0 = matches (width, height) and uses exact texelFetch
        uint32_t src_height;
        uint32_t blend_mode;    // 0 = overwrite dst, 1 = premultiplied-alpha composite over dst
        uint32_t pad0;
    };
    static_assert(sizeof(ColorConversion) == 104);

    // `peak_nits` is the brightest level the source is mastered for (the title's XDisplayHdrModeInfo maximum);
    // HDR shown on an SDR target is tone-mapped so that it reaches SDR white.
    ColorConversion makeColorConversion(const ColorEncoding& src, const ColorEncoding& dst,
                                           float reference_white_nits, float peak_nits) noexcept;

    // The shader's per-texel functions.
    Rgb convertColor(const ColorConversion& c, Rgb v) noexcept;
    // Premultiplied-alpha composite of `fg` (alpha `fg_alpha`, source encoding) over `bg_encoded` (destination
    // encoding), matching present_color.comp with blend_mode = 1.
    Rgb compositeColor(const ColorConversion& c, Rgb fg, float fg_alpha, Rgb bg_encoded) noexcept;
    // The tone curve on a level relative to SDR white: identity below a knee, reaching 1 at `peak`.
    float toneMap(float x, float peak) noexcept;

    // present_color.comp, compiled (present_color.spv).
    std::span<const uint32_t> presentColorSpirv() noexcept;

    // An sRGB-encoded SDR colour (overlay text) as `target` encodes it.
    Rgb encodeSdrColor(PresentTarget target, Rgb srgb, float reference_white_nits) noexcept;
} // namespace ame::xbox::d3d12
