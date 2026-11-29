#include "xbox/d3d12/present_color.hpp"

#include <algorithm>
#include <cmath>

namespace ame::xbox::d3d12
{
    namespace
    {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
        alignas(4) constexpr unsigned char kPresentColorSpirv[] = {
#embed "present_color.spv"
        };
#pragma clang diagnostic pop
        static_assert(sizeof(kPresentColorSpirv) % 4 == 0);

        constexpr float kPqMaxNits = 10000.0f;
        // ST 2084 constants.
        constexpr float kPqM1 = 2610.0f / 16384.0f;
        constexpr float kPqM2 = 2523.0f / 4096.0f * 128.0f;
        constexpr float kPqC1 = 3424.0f / 4096.0f;
        constexpr float kPqC2 = 2413.0f / 4096.0f * 32.0f;
        constexpr float kPqC3 = 2392.0f / 4096.0f * 32.0f;
        // The tone curve passes levels below this fraction of SDR white unchanged.
        constexpr float kToneKnee = 0.6f;

        struct Xy
        {
            double x;
            double y;
        };
        constexpr Xy kD65{0.3127, 0.3290};

        std::array<Xy, 3> chromaticities(ColorPrimaries p) noexcept
        {
            switch (p)
            {
            case ColorPrimaries::bt2020: return {{{0.708, 0.292}, {0.170, 0.797}, {0.131, 0.046}}};
            case ColorPrimaries::p3_d65: return {{{0.680, 0.320}, {0.265, 0.690}, {0.150, 0.060}}};
            case ColorPrimaries::bt709: break;
            }
            return {{{0.64, 0.33}, {0.30, 0.60}, {0.15, 0.06}}};
        }

        using Dmat3 = std::array<std::array<double, 3>, 3>;

        Dmat3 multiply(const Dmat3& a, const Dmat3& b) noexcept
        {
            Dmat3 r{};
            for (int i = 0; i < 3; ++i)
            {
                for (int j = 0; j < 3; ++j)
                {
                    for (int k = 0; k < 3; ++k)
                    {
                        r[i][j] += a[i][k] * b[k][j];
                    }
                }
            }
            return r;
        }

        Dmat3 inverse(const Dmat3& m) noexcept
        {
            const double det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                               m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                               m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
            Dmat3 r{};
            r[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) / det;
            r[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / det;
            r[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / det;
            r[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) / det;
            r[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / det;
            r[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / det;
            r[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) / det;
            r[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / det;
            r[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / det;
            return r;
        }

        // Linear RGB -> CIE XYZ with Y = 1 for white.
        Dmat3 rgbToXyz(ColorPrimaries p) noexcept
        {
            const auto c = chromaticities(p);
            Dmat3 m{};
            for (int i = 0; i < 3; ++i)
            {
                m[0][i] = c[i].x / c[i].y;
                m[1][i] = 1.0;
                m[2][i] = (1.0 - c[i].x - c[i].y) / c[i].y;
            }
            const double white[3] = {kD65.x / kD65.y, 1.0, (1.0 - kD65.x - kD65.y) / kD65.y};
            const Dmat3 inv = inverse(m);
            for (int i = 0; i < 3; ++i)
            {
                const double s = inv[i][0] * white[0] + inv[i][1] * white[1] + inv[i][2] * white[2];
                for (int r = 0; r < 3; ++r)
                {
                    m[r][i] *= s;
                }
            }
            return m;
        }

        float decode(ColorTransfer t, float v) noexcept
        {
            switch (t)
            {
            case ColorTransfer::srgb: return srgbToLinear(v);
            case ColorTransfer::pq: return pqToLinear(v);
            case ColorTransfer::linear: break;
            }
            return v;
        }

        float encode(ColorTransfer t, float v) noexcept
        {
            switch (t)
            {
            case ColorTransfer::srgb: return linearToSrgb(std::clamp(v, 0.0f, 1.0f));
            case ColorTransfer::pq: return linearToPq(std::clamp(v, 0.0f, 1.0f));
            case ColorTransfer::linear: break;
            }
            return v;
        }

        float nitsOfOne(const ColorEncoding& e, float reference_white_nits) noexcept
        {
            switch (e.transfer)
            {
            case ColorTransfer::srgb: return reference_white_nits;
            case ColorTransfer::pq: return kPqMaxNits;
            case ColorTransfer::linear: break;
            }
            return e.linear_white_nits > 0.0f ? e.linear_white_nits : reference_white_nits;
        }
        Rgb toDestinationLinear(const ColorConversion& c, Rgb v) noexcept
        {
            const auto src = static_cast<ColorTransfer>(c.src_transfer);
            Rgb nits{};
            for (int i = 0; i < 3; ++i)
            {
                nits[i] = decode(src, v[i]) * c.src_scale;
            }
            Rgb out{};
            for (int i = 0; i < 3; ++i)
            {
                out[i] =
                    std::max(c.matrix[i][0] * nits[0] + c.matrix[i][1] * nits[1] + c.matrix[i][2] * nits[2], 0.0f);
            }
            if (c.peak > 0.0f)
            {
                // On the largest channel, so hues survive and nothing clips.
                const float m = std::max({out[0], out[1], out[2]}) / c.reference_white;
                if (m > 0.0f)
                {
                    const float s = toneMap(m, c.peak) / m;
                    for (float& x : out)
                    {
                        x *= s;
                    }
                }
            }
            for (float& x : out)
            {
                x *= c.dst_scale;
            }
            return out;
        }
    } // namespace

    bool ColorEncoding::hdr() const noexcept
    {
        return transfer != ColorTransfer::srgb;
    }

    std::optional<ColorEncoding> encodingOfDxgiColorSpace(uint32_t color_space) noexcept
    {
        // hdr-support.md: in the linear HDR spaces a D65 10,000 nit white is (1, 1, 1) whatever the primaries.
        switch (color_space)
        {
        case kDxgiColorSpaceRgbFullG22P709: return ColorEncoding{ColorTransfer::srgb, ColorPrimaries::bt709, 0.0f};
        case kDxgiColorSpaceRgbFullG10P709:
            return ColorEncoding{ColorTransfer::linear, ColorPrimaries::bt709, kPqMaxNits};
        case kDxgiColorSpaceRgbFullG2084P2020: return ColorEncoding{ColorTransfer::pq, ColorPrimaries::bt2020, 0.0f};
        case kDxgiColorSpaceRgbFullG10P2020:
            return ColorEncoding{ColorTransfer::linear, ColorPrimaries::bt2020, kPqMaxNits};
        case kDxgiColorSpaceRgbFullG10D65P3:
            return ColorEncoding{ColorTransfer::linear, ColorPrimaries::p3_d65, kPqMaxNits};
        case kDxgiColorSpaceRgbFullG2084D65P3: return ColorEncoding{ColorTransfer::pq, ColorPrimaries::p3_d65, 0.0f};
        case kDxgiColorSpaceRgbFullG2084P709: return ColorEncoding{ColorTransfer::pq, ColorPrimaries::bt709, 0.0f};
        default: return std::nullopt;
        }
    }

    ColorEncoding encodingOfTarget(PresentTarget target) noexcept
    {
        switch (target)
        {
        case PresentTarget::hdr10: return {ColorTransfer::pq, ColorPrimaries::bt2020, 0.0f};
        // 1.0 is SDR white, as compositors show scRGB; linear_white_nits 0 = the reference white.
        case PresentTarget::scrgb: return {ColorTransfer::linear, ColorPrimaries::bt709, 0.0f};
        case PresentTarget::sdr: break;
        }
        return {ColorTransfer::srgb, ColorPrimaries::bt709, 0.0f};
    }

    const char* presentTargetName(PresentTarget target) noexcept
    {
        switch (target)
        {
        case PresentTarget::hdr10: return "HDR10 (BT.2020, ST 2084)";
        case PresentTarget::scrgb: return "scRGB (BT.709, linear)";
        case PresentTarget::sdr: break;
        }
        return "SDR (sRGB)";
    }

    float srgbToLinear(float v) noexcept
    {
        return v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
    }

    float linearToSrgb(float v) noexcept
    {
        return v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
    }

    float pqToLinear(float v) noexcept
    {
        const float p = std::pow(std::max(v, 0.0f), 1.0f / kPqM2);
        return std::pow(std::max(p - kPqC1, 0.0f) / (kPqC2 - kPqC3 * p), 1.0f / kPqM1);
    }

    float linearToPq(float v) noexcept
    {
        const float p = std::pow(std::max(v, 0.0f), kPqM1);
        return std::pow((kPqC1 + kPqC2 * p) / (1.0f + kPqC3 * p), kPqM2);
    }

    Mat3 primariesMatrix(ColorPrimaries from, ColorPrimaries to) noexcept
    {
        const Dmat3 m = multiply(inverse(rgbToXyz(to)), rgbToXyz(from));
        Mat3 r{};
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                r[i][j] = from == to ? (i == j ? 1.0f : 0.0f) : static_cast<float>(m[i][j]);
            }
        }
        return r;
    }

    ColorConversion makeColorConversion(const ColorEncoding& src, const ColorEncoding& dst,
                                           float reference_white_nits, float peak_nits) noexcept
    {
        ColorConversion c{};
        const Mat3 m = primariesMatrix(src.primaries, dst.primaries);
        for (int i = 0; i < 3; ++i)
        {
            for (int j = 0; j < 3; ++j)
            {
                c.matrix[i][j] = m[i][j];
            }
        }
        c.src_transfer = static_cast<uint32_t>(src.transfer);
        c.dst_transfer = static_cast<uint32_t>(dst.transfer);
        c.src_scale = nitsOfOne(src, reference_white_nits);
        c.dst_scale = 1.0f / nitsOfOne(dst, reference_white_nits);
        c.reference_white = reference_white_nits;
        c.peak = src.hdr() && !dst.hdr() ? std::max(peak_nits, reference_white_nits) / reference_white_nits : 0.0f;
        return c;
    }

    float toneMap(float x, float peak) noexcept
    {
        if (peak <= 1.0f)
        {
            return std::min(x, 1.0f);
        }
        if (x <= kToneKnee)
        {
            return x;
        }
        // Extended Reinhard on the part above the knee: slope 1 at the knee, 1 at the peak.
        const float u = (x - kToneKnee) / (1.0f - kToneKnee);
        const float w = (peak - kToneKnee) / (1.0f - kToneKnee);
        return kToneKnee + (1.0f - kToneKnee) * (u * (1.0f + u / (w * w)) / (1.0f + u));
    }

    Rgb convertColor(const ColorConversion& c, Rgb v) noexcept
    {
        const auto dst = static_cast<ColorTransfer>(c.dst_transfer);
        Rgb out = toDestinationLinear(c, v);
        for (int i = 0; i < 3; ++i)
        {
            out[i] = encode(dst, out[i]);
        }
        return out;
    }

    Rgb compositeColor(const ColorConversion& c, Rgb fg, float fg_alpha, Rgb bg_encoded) noexcept
    {
        const auto dst = static_cast<ColorTransfer>(c.dst_transfer);
        Rgb out_lin = toDestinationLinear(c, fg);
        const float a = std::clamp(fg_alpha, 0.0f, 1.0f);
        Rgb out{};
        for (int i = 0; i < 3; ++i)
        {
            const float bg_lin = decode(dst, bg_encoded[i]);
            out[i] = encode(dst, out_lin[i] + bg_lin * (1.0f - a));
        }
        return out;
    }

    std::span<const uint32_t> presentColorSpirv() noexcept
    {
        return {reinterpret_cast<const uint32_t*>(kPresentColorSpirv), sizeof(kPresentColorSpirv) / 4};
    }

    Rgb encodeSdrColor(PresentTarget target, Rgb srgb, float reference_white_nits) noexcept
    {
        const ColorConversion c = makeColorConversion(encodingOfTarget(PresentTarget::sdr),
                                                         encodingOfTarget(target), reference_white_nits,
                                                         reference_white_nits);
        return convertColor(c, srgb);
    }
} // namespace ame::xbox::d3d12
