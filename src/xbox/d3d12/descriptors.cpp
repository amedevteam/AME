// RDNA2 image and sampler descriptors (T#, S#) and the DXGI format tables.

#include "common/log.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/texture_layout.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

namespace ame::xbox::d3d12
{
    namespace
    {
        constexpr uint8_t kSel0 = 0;
        constexpr uint8_t kSel1 = 1;
        constexpr uint8_t kSelX = 4;
        constexpr uint8_t kSelY = 5;
        constexpr uint8_t kSelZ = 6;
        constexpr uint8_t kSelW = 7;

        constexpr DxgiFormatInfo make(VkFormat vk, uint32_t gfx10, uint32_t bytes, FormatClass cls = FormatClass::fp,
                                        std::array<uint8_t, 4> sel = {kSelX, kSelY, kSelZ, kSelW}, uint32_t flags = 0)
        {
            return DxgiFormatInfo{vk, gfx10, bytes, cls, sel, flags};
        }

        constexpr std::array<uint8_t, 4> kBgra{kSelZ, kSelY, kSelX, kSelW};
        constexpr std::array<uint8_t, 4> kBgrx{kSelZ, kSelY, kSelX, kSel1};
        constexpr std::array<uint8_t, 4> kAlphaOnly{kSel0, kSel0, kSel0, kSelX};

        // Indexed by DXGI_FORMAT. Typeless formats take the UNORM/UINT member of their family: images are created
        // mutable, so every size-compatible view works.
        constexpr auto kDxgiFormats = [] {
            std::array<DxgiFormatInfo, 121> t{};
            using F = FormatClass;
            t[1] = make(VK_FORMAT_R32G32B32A32_UINT, 75, 16, F::uint);
            t[2] = make(VK_FORMAT_R32G32B32A32_SFLOAT, 77, 16);
            t[3] = make(VK_FORMAT_R32G32B32A32_UINT, 75, 16, F::uint);
            t[4] = make(VK_FORMAT_R32G32B32A32_SINT, 76, 16, F::sint);
            t[5] = make(VK_FORMAT_R32G32B32_UINT, 72, 12, F::uint);
            t[6] = make(VK_FORMAT_R32G32B32_SFLOAT, 74, 12);
            t[7] = make(VK_FORMAT_R32G32B32_UINT, 72, 12, F::uint);
            t[8] = make(VK_FORMAT_R32G32B32_SINT, 73, 12, F::sint);
            t[9] = make(VK_FORMAT_R16G16B16A16_UNORM, 65, 8);
            t[10] = make(VK_FORMAT_R16G16B16A16_SFLOAT, 71, 8);
            t[11] = make(VK_FORMAT_R16G16B16A16_UNORM, 65, 8);
            t[12] = make(VK_FORMAT_R16G16B16A16_UINT, 69, 8, F::uint);
            t[13] = make(VK_FORMAT_R16G16B16A16_SNORM, 66, 8);
            t[14] = make(VK_FORMAT_R16G16B16A16_SINT, 70, 8, F::sint);
            t[15] = make(VK_FORMAT_R32G32_UINT, 62, 8, F::uint);
            t[16] = make(VK_FORMAT_R32G32_SFLOAT, 64, 8);
            t[17] = make(VK_FORMAT_R32G32_UINT, 62, 8, F::uint);
            t[18] = make(VK_FORMAT_R32G32_SINT, 63, 8, F::sint);
            t[19] = make(VK_FORMAT_D32_SFLOAT_S8_UINT, 22, 8, F::fp, {kSelX, kSelY, kSelZ, kSelW}, kFormatDepth | kFormatStencil);
            t[20] = t[19];
            t[21] = make(VK_FORMAT_D32_SFLOAT_S8_UINT, 22, 8, F::fp, {kSelX, kSel0, kSel0, kSel1}, kFormatDepth | kFormatStencil);
            t[22] = make(VK_FORMAT_D32_SFLOAT_S8_UINT, 5, 8, F::uint, {kSel0, kSelX, kSel0, kSel1}, kFormatDepth | kFormatStencil);
            t[23] = make(VK_FORMAT_A2B10G10R10_UNORM_PACK32, 50, 4);
            t[24] = make(VK_FORMAT_A2B10G10R10_UNORM_PACK32, 50, 4);
            t[25] = make(VK_FORMAT_A2B10G10R10_UINT_PACK32, 54, 4, F::uint);
            t[26] = make(VK_FORMAT_B10G11R11_UFLOAT_PACK32, 36, 4);
            t[27] = make(VK_FORMAT_R8G8B8A8_UNORM, 56, 4);
            t[28] = make(VK_FORMAT_R8G8B8A8_UNORM, 56, 4);
            t[29] = make(VK_FORMAT_R8G8B8A8_SRGB, 130, 4);
            t[30] = make(VK_FORMAT_R8G8B8A8_UINT, 60, 4, F::uint);
            t[31] = make(VK_FORMAT_R8G8B8A8_SNORM, 57, 4);
            t[32] = make(VK_FORMAT_R8G8B8A8_SINT, 61, 4, F::sint);
            t[33] = make(VK_FORMAT_R16G16_UNORM, 23, 4);
            t[34] = make(VK_FORMAT_R16G16_SFLOAT, 29, 4);
            t[35] = make(VK_FORMAT_R16G16_UNORM, 23, 4);
            t[36] = make(VK_FORMAT_R16G16_UINT, 27, 4, F::uint);
            t[37] = make(VK_FORMAT_R16G16_SNORM, 24, 4);
            t[38] = make(VK_FORMAT_R16G16_SINT, 28, 4, F::sint);
            t[39] = make(VK_FORMAT_R32_UINT, 20, 4, F::uint);
            t[40] = make(VK_FORMAT_D32_SFLOAT, 22, 4, F::fp, {kSelX, kSelY, kSelZ, kSelW}, kFormatDepth);
            t[41] = make(VK_FORMAT_R32_SFLOAT, 22, 4);
            t[42] = make(VK_FORMAT_R32_UINT, 20, 4, F::uint);
            t[43] = make(VK_FORMAT_R32_SINT, 21, 4, F::sint);
            t[44] = make(VK_FORMAT_D24_UNORM_S8_UINT, 141, 4, F::fp, {kSelX, kSelY, kSelZ, kSelW}, kFormatDepth | kFormatStencil);
            t[45] = t[44];
            t[46] = make(VK_FORMAT_D24_UNORM_S8_UINT, 141, 4, F::fp, {kSelX, kSel0, kSel0, kSel1}, kFormatDepth | kFormatStencil);
            t[47] = make(VK_FORMAT_D24_UNORM_S8_UINT, 142, 4, F::uint, {kSel0, kSelY, kSel0, kSel1}, kFormatDepth | kFormatStencil);
            t[48] = make(VK_FORMAT_R8G8_UNORM, 14, 2);
            t[49] = make(VK_FORMAT_R8G8_UNORM, 14, 2);
            t[50] = make(VK_FORMAT_R8G8_UINT, 18, 2, F::uint);
            t[51] = make(VK_FORMAT_R8G8_SNORM, 15, 2);
            t[52] = make(VK_FORMAT_R8G8_SINT, 19, 2, F::sint);
            t[53] = make(VK_FORMAT_R16_UNORM, 7, 2);
            t[54] = make(VK_FORMAT_R16_SFLOAT, 13, 2);
            t[55] = make(VK_FORMAT_D16_UNORM, 7, 2, F::fp, {kSelX, kSelY, kSelZ, kSelW}, kFormatDepth);
            t[56] = make(VK_FORMAT_R16_UNORM, 7, 2);
            t[57] = make(VK_FORMAT_R16_UINT, 11, 2, F::uint);
            t[58] = make(VK_FORMAT_R16_SNORM, 8, 2);
            t[59] = make(VK_FORMAT_R16_SINT, 12, 2, F::sint);
            t[60] = make(VK_FORMAT_R8_UNORM, 1, 1);
            t[61] = make(VK_FORMAT_R8_UNORM, 1, 1);
            t[62] = make(VK_FORMAT_R8_UINT, 5, 1, F::uint);
            t[63] = make(VK_FORMAT_R8_SNORM, 2, 1);
            t[64] = make(VK_FORMAT_R8_SINT, 6, 1, F::sint);
            t[kDxgiFormatA8Unorm] = make(VK_FORMAT_R8_UNORM, 1, 1, F::fp, kAlphaOnly);
            t[67] = make(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, 132, 4);
            const uint32_t bc = kFormatBlockCompressed;
            t[70] = make(VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 169, 8, F::fp, {kSelX, kSelY, kSelZ, kSelW}, bc);
            t[71] = t[70];
            t[72] = make(VK_FORMAT_BC1_RGBA_SRGB_BLOCK, 170, 8, F::fp, {kSelX, kSelY, kSelZ, kSelW}, bc);
            t[73] = make(VK_FORMAT_BC2_UNORM_BLOCK, 171, 16, F::fp, {kSelX, kSelY, kSelZ, kSelW}, bc);
            t[74] = t[73];
            t[75] = make(VK_FORMAT_BC2_SRGB_BLOCK, 172, 16, F::fp, {kSelX, kSelY, kSelZ, kSelW}, bc);
            t[76] = make(VK_FORMAT_BC3_UNORM_BLOCK, 173, 16, F::fp, {kSelX, kSelY, kSelZ, kSelW}, bc);
            t[77] = t[76];
            t[78] = make(VK_FORMAT_BC3_SRGB_BLOCK, 174, 16, F::fp, {kSelX, kSelY, kSelZ, kSelW}, bc);
            t[79] = make(VK_FORMAT_BC4_UNORM_BLOCK, 175, 8, F::fp, {kSelX, kSelY, kSelZ, kSelW}, bc);
            t[80] = t[79];
            t[81] = make(VK_FORMAT_BC4_SNORM_BLOCK, 176, 8, F::fp, {kSelX, kSelY, kSelZ, kSelW}, bc);
            t[82] = make(VK_FORMAT_BC5_UNORM_BLOCK, 177, 16, F::fp, {kSelX, kSelY, kSelZ, kSelW}, bc);
            t[83] = t[82];
            t[84] = make(VK_FORMAT_BC5_SNORM_BLOCK, 178, 16, F::fp, {kSelX, kSelY, kSelZ, kSelW}, bc);
            t[85] = make(VK_FORMAT_R5G6B5_UNORM_PACK16, 133, 2, F::fp, {kSelZ, kSelY, kSelX, kSel1});
            t[86] = make(VK_FORMAT_A1R5G5B5_UNORM_PACK16, 134, 2, F::fp, kBgra);
            t[87] = make(VK_FORMAT_B8G8R8A8_UNORM, 56, 4, F::fp, kBgra);
            t[88] = make(VK_FORMAT_B8G8R8A8_UNORM, 56, 4, F::fp, kBgrx);
            t[90] = make(VK_FORMAT_B8G8R8A8_UNORM, 56, 4, F::fp, kBgra);
            t[91] = make(VK_FORMAT_B8G8R8A8_SRGB, 130, 4, F::fp, kBgra);
            t[92] = make(VK_FORMAT_B8G8R8A8_UNORM, 56, 4, F::fp, kBgrx);
            t[93] = make(VK_FORMAT_B8G8R8A8_SRGB, 130, 4, F::fp, kBgrx);
            t[94] = make(VK_FORMAT_BC6H_UFLOAT_BLOCK, 179, 16, F::fp, {kSelX, kSelY, kSelZ, kSelW}, bc);
            t[95] = t[94];
            t[96] = make(VK_FORMAT_BC6H_SFLOAT_BLOCK, 180, 16, F::fp, {kSelX, kSelY, kSelZ, kSelW}, bc);
            t[97] = make(VK_FORMAT_BC7_UNORM_BLOCK, 181, 16, F::fp, {kSelX, kSelY, kSelZ, kSelW}, bc);
            t[98] = t[97];
            t[99] = make(VK_FORMAT_BC7_SRGB_BLOCK, 182, 16, F::fp, {kSelX, kSelY, kSelZ, kSelW}, bc);
            t[115] = make(VK_FORMAT_A4R4G4B4_UNORM_PACK16, 136, 2, F::fp, kBgra);
            // Xbox GDK depth/stencil 16+8 formats (primary depth plane is 2 bytes/texel; falls back to D32_SFLOAT_S8_UINT on GPUs without D16_UNORM_S8_UINT).
            t[118] = make(VK_FORMAT_D16_UNORM_S8_UINT, 7, 2, F::fp, {kSelX, kSelY, kSelZ, kSelW}, kFormatDepth | kFormatStencil);
            t[119] = make(VK_FORMAT_D16_UNORM_S8_UINT, 7, 2, F::fp, {kSelX, kSel0, kSel0, kSel1}, kFormatDepth | kFormatStencil);
            t[120] = make(VK_FORMAT_D16_UNORM_S8_UINT, 5, 2, F::uint, {kSel0, kSelX, kSel0, kSel1}, kFormatDepth | kFormatStencil);
            return t;
        }();

        // GFX10 image formats -> the Vulkan format a view reads them as (component order comes from DST_SEL).
        VkFormat vkFormatFromGfx10Image(uint32_t fmt) noexcept
        {
            switch (fmt)
            {
            case 130: return VK_FORMAT_R8G8B8A8_SRGB;
            case 129: return VK_FORMAT_R8G8_SRGB;
            case 128: return VK_FORMAT_R8_SRGB;
            case 132: return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
            case 133: return VK_FORMAT_R5G6B5_UNORM_PACK16;
            case 134: return VK_FORMAT_A1R5G5B5_UNORM_PACK16;
            case 136: return VK_FORMAT_A4R4G4B4_UNORM_PACK16;
            case 140: return VK_FORMAT_R32_SFLOAT;
            case 169: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
            case 170: return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
            case 171: return VK_FORMAT_BC2_UNORM_BLOCK;
            case 172: return VK_FORMAT_BC2_SRGB_BLOCK;
            case 173: return VK_FORMAT_BC3_UNORM_BLOCK;
            case 174: return VK_FORMAT_BC3_SRGB_BLOCK;
            case 175: return VK_FORMAT_BC4_UNORM_BLOCK;
            case 176: return VK_FORMAT_BC4_SNORM_BLOCK;
            case 177: return VK_FORMAT_BC5_UNORM_BLOCK;
            case 178: return VK_FORMAT_BC5_SNORM_BLOCK;
            case 179: return VK_FORMAT_BC6H_UFLOAT_BLOCK;
            case 180: return VK_FORMAT_BC6H_SFLOAT_BLOCK;
            case 181: return VK_FORMAT_BC7_UNORM_BLOCK;
            case 182: return VK_FORMAT_BC7_SRGB_BLOCK;
            default: return vkFormatFromGfx10(fmt);
            }
        }

        VkComponentSwizzle swizzleFromSel(uint8_t sel) noexcept
        {
            switch (sel)
            {
            case kSel0: return VK_COMPONENT_SWIZZLE_ZERO;
            case kSel1: return VK_COMPONENT_SWIZZLE_ONE;
            case kSelX: return VK_COMPONENT_SWIZZLE_R;
            case kSelY: return VK_COMPONENT_SWIZZLE_G;
            case kSelZ: return VK_COMPONENT_SWIZZLE_B;
            default: return VK_COMPONENT_SWIZZLE_A;
            }
        }

        uint32_t bits(uint32_t v, uint32_t lo, uint32_t count) noexcept
        {
            return (v >> lo) & ((1u << count) - 1u);
        }

        uint32_t unsignedFixed8(float v, float max) noexcept
        {
            return static_cast<uint32_t>(std::lround(std::clamp(v, 0.0f, max) * 256.0f));
        }

        int32_t signedFixed8(float v, float min, float max) noexcept
        {
            return static_cast<int32_t>(std::lround(std::clamp(v, min, max) * 256.0f));
        }

        // D3D12_TEXTURE_ADDRESS_MODE -> SQ_TEX_CLAMP.
        uint32_t clampFromD3d(uint32_t mode) noexcept
        {
            switch (mode)
            {
            case 1: return 0; // WRAP
            case 2: return 1; // MIRROR
            case 3: return 2; // CLAMP -> CLAMP_LAST_TEXEL
            case 4: return 6; // BORDER -> CLAMP_BORDER
            case 5: return 3; // MIRROR_ONCE -> MIRROR_ONCE_LAST_TEXEL
            case 6: return 4; // HALF_BORDER
            case 7: return 7; // MIRROR_ONCE_BORDER
            default: return 0;
            }
        }

        VkSamplerAddressMode vkAddressFromClamp(uint32_t clamp) noexcept
        {
            switch (clamp)
            {
            case 0: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
            case 1: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
            case 2: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            case 3:
            case 5:
            case 7: return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
            default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
            }
        }

        VkCompareOp vkCompareFromHw(uint32_t f) noexcept
        {
            // SQ_TEX_DEPTH_COMPARE: never, less, equal, lequal, greater, notequal, gequal, always == VkCompareOp order.
            return static_cast<VkCompareOp>(f & 7u);
        }
    } // namespace

    const DxgiFormatInfo& dxgiFormat(uint32_t dxgi) noexcept
    {
        static constexpr DxgiFormatInfo kUnknown{};
        return dxgi < kDxgiFormats.size() ? kDxgiFormats[dxgi] : kUnknown;
    }

    uint32_t dxgiFormatForGfx10(uint32_t gfx10) noexcept
    {
        for (uint32_t i = 1; i < kDxgiFormats.size(); ++i)
        {
            const DxgiFormatInfo& f = kDxgiFormats[i];
            if (f.gfx10 == gfx10 && f.bytes != 0 && (f.flags & kFormatDepth) == 0)
            {
                return i;
            }
        }
        return 0;
    }

    VkFormat depthFormatFor(uint32_t dxgi) noexcept
    {
        const DxgiFormatInfo& f = dxgiFormat(dxgi);
        if (f.flags & kFormatDepth)
        {
            return f.vk;
        }
        switch (dxgi)
        {
        case 39: return VK_FORMAT_D32_SFLOAT; // R32_TYPELESS
        case 41: return VK_FORMAT_D32_SFLOAT; // R32_FLOAT
        case 53: return VK_FORMAT_D16_UNORM;  // R16_TYPELESS
        case 56: return VK_FORMAT_D16_UNORM;  // R16_UNORM
        default: return VK_FORMAT_UNDEFINED;
        }
    }

    VkFormat numericViewFormat(VkFormat f, FormatClass want) noexcept
    {
        struct Family
        {
            VkFormat fp, u, s;
        };
        static constexpr Family kFamilies[] = {
            {VK_FORMAT_R8_UNORM, VK_FORMAT_R8_UINT, VK_FORMAT_R8_SINT},
            {VK_FORMAT_R8_SNORM, VK_FORMAT_R8_UINT, VK_FORMAT_R8_SINT},
            {VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_SINT},
            {VK_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_SINT},
            {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT},
            {VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT},
            {VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT},
            {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT},
            {VK_FORMAT_R16_UNORM, VK_FORMAT_R16_UINT, VK_FORMAT_R16_SINT},
            {VK_FORMAT_R16_SNORM, VK_FORMAT_R16_UINT, VK_FORMAT_R16_SINT},
            {VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_UINT, VK_FORMAT_R16_SINT},
            {VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_SINT},
            {VK_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_SINT},
            {VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_SINT},
            {VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_SINT},
            {VK_FORMAT_R16G16B16A16_SNORM, VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_SINT},
            {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_SINT},
            {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT},
            {VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32_SINT},
            {VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_SINT},
            {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UINT_PACK32, VK_FORMAT_R32_SINT},
            {VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT},
        };
        for (const Family& fam : kFamilies)
        {
            if (fam.fp == f || fam.u == f || fam.s == f)
            {
                switch (want)
                {
                case FormatClass::uint: return fam.u;
                case FormatClass::sint: return fam.s;
                case FormatClass::fp: return fam.fp == f || f == fam.u || f == fam.s ? (f == fam.u || f == fam.s ? fam.fp : f) : f;
                }
            }
        }
        return f;
    }

    FormatClass narrowIntegerClass(VkFormat f) noexcept
    {
        switch (f)
        {
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32: return FormatClass::uint;
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8B8A8_SINT:
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16B16A16_SINT: return FormatClass::sint;
        default: return FormatClass::fp;
        }
    }

    std::optional<FormatClass> requiredViewClass(VkFormat f) noexcept
    {
        switch (f)
        {
        case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT: return std::nullopt;
        default: return narrowIntegerClass(f);
        }
    }

    VkClearColorValue floatClearColorValue(VkFormat f, const float* color) noexcept
    {
        VkClearColorValue value{};
        std::copy(color, color + 4, value.float32);
        bool is_signed = false;
        std::array<uint32_t, 4> bits{};
        switch (f)
        {
        case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8B8A8_SINT: is_signed = true; [[fallthrough]];
        case VK_FORMAT_R8_UINT:
        case VK_FORMAT_R8G8_UINT:
        case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_B8G8R8A8_UINT: bits = {8, 8, 8, 8}; break;
        case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16B16A16_SINT: is_signed = true; [[fallthrough]];
        case VK_FORMAT_R16_UINT:
        case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16B16A16_UINT: bits = {16, 16, 16, 16}; break;
        case VK_FORMAT_R32_SINT:
        case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32B32_SINT:
        case VK_FORMAT_R32G32B32A32_SINT: is_signed = true; [[fallthrough]];
        case VK_FORMAT_R32_UINT:
        case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32B32_UINT:
        case VK_FORMAT_R32G32B32A32_UINT: bits = {32, 32, 32, 32}; break;
        case VK_FORMAT_A2B10G10R10_UINT_PACK32: bits = {10, 10, 10, 2}; break;
        default: return value;
        }
        // TinyD3DX::FloatToUFixed / FloatToSFixed with no fraction bits and no rounding.
        for (int i = 0; i < 4; ++i)
        {
            const double x = color[i];
            if (std::isnan(x))
            {
                value.uint32[i] = 0;
            }
            else if (is_signed)
            {
                const double hi = std::ldexp(1.0, static_cast<int>(bits[i]) - 1) - 1.0;
                const double lo = -hi - 1.0;
                value.int32[i] = static_cast<int32_t>(std::clamp(x, lo, hi));
            }
            else
            {
                const double hi = std::ldexp(1.0, static_cast<int>(bits[i])) - 1.0;
                value.uint32[i] = static_cast<uint32_t>(std::clamp(x, 0.0, hi));
            }
        }
        return value;
    }

    void encodeTextureDescriptor(uint32_t* d, const TextureDescriptor& t) noexcept
    {
        std::fill(d, d + 8, 0u);
        d[0] = static_cast<uint32_t>(t.va >> 8);
        d[1] = static_cast<uint32_t>((t.va >> 40) & 0xFFu) | ((t.format & 0x1FFu) << 20) | (((t.width - 1) & 3u) << 30);
        d[2] = (((t.width - 1) >> 2) & 0xFFFu) | (((t.height - 1) & 0x3FFFu) << 14) | (1u << 31);
        d[3] = (t.dst_sel[0] & 7u) | ((t.dst_sel[1] & 7u) << 3) | ((t.dst_sel[2] & 7u) << 6) | ((t.dst_sel[3] & 7u) << 9) |
               ((t.base_level & 0xFu) << 12) | ((t.last_level & 0xFu) << 16) | ((t.sw_mode & 0x1Fu) << 20) |
               ((t.type & 0xFu) << 28);
        d[4] = (t.depth & 0x1FFFu) | ((t.base_array & 0x1FFFu) << 16);
        d[5] = ((t.max_mip & 0xFu) << 4) | (4u << 20); // PERF_MOD 4, as Mesa programs it
    }

    namespace
    {
        // TinyD3D::Image::GetBaseAlignmentInBytes (xgs12_pc_xs.dll): swizzle-mode base alignment used to mask
        // pipe/bank XOR bits out of T# word 0/1 when recovering the registered resource VA (N2).
        uint64_t swizzleBaseAlignment(uint32_t sw_mode) noexcept
        {
            static constexpr uint8_t kKind[32] = {
                0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
                2, 2, 2, 2, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
            };
            switch (kKind[sw_mode & 0x1Fu])
            {
            case 0: return 256u;
            case 1: return 4096u;
            case 2: return 65536u;
            default: return 512u * 1024u;
            }
        }

        // DescriptorValidator::ValidateTextureOrBufferDescriptor (xgs12_pc_xs.dll): valid GFX10 DST_SEL values
        // are 0 (0), 1 (1), 4 (X), 5 (Y), 6 (Z), 7 (W); 2 and 3 are reserved/invalid.
        bool validDstSel(uint32_t word3) noexcept
        {
            for (uint32_t shift = 0; shift < 12; shift += 3)
            {
                const uint32_t sel = (word3 >> shift) & 7u;
                if (sel == 2u || sel == 3u)
                {
                    return false;
                }
            }
            return true;
        }
    } // namespace

    TextureDescriptor decodeTextureDescriptor(const uint32_t* d) noexcept
    {
        TextureDescriptor t{};
        t.sw_mode = bits(d[3], 20, 5);
        const uint64_t raw_va = (static_cast<uint64_t>(d[0]) << 8) | (static_cast<uint64_t>(bits(d[1], 0, 8)) << 40);
        t.va = raw_va & ~(swizzleBaseAlignment(t.sw_mode) - 1u);
        t.format = bits(d[1], 20, 9);
        t.width = (bits(d[1], 30, 2) | (bits(d[2], 0, 12) << 2)) + 1;
        t.height = bits(d[2], 14, 14) + 1;
        for (uint32_t i = 0; i < 4; ++i)
        {
            t.dst_sel[i] = static_cast<uint8_t>(bits(d[3], 3 * i, 3));
        }
        t.base_level = bits(d[3], 12, 4);
        t.last_level = bits(d[3], 16, 4);
        t.type = bits(d[3], 28, 4);
        t.depth = bits(d[4], 0, 13);
        t.base_array = bits(d[4], 16, 13);
        t.max_mip = bits(d[5], 4, 4);
        return t;
    }

    bool isValidSwizzleMode(uint32_t sw_mode) noexcept
    {
        // RDNA2 (GFX10.3) swizzle modes: 0 (LINEAR), 1..3 (256B), 4..7 (4KB), 8..11 (64KB),
        // 16..19 (64KB_*_T), 20..23 (4KB_*_X), 24..27 (64KB_*_X). Modes 12..15 and 28..31 are unused/VAR.
        return sw_mode <= 11u || (sw_mode >= 16u && sw_mode <= 27u);
    }

    uint32_t maxMipLevels(uint32_t width, uint32_t height, uint32_t depth) noexcept
    {
        const uint32_t m = std::max({width, height, depth, 1u});
        return 32u - static_cast<uint32_t>(std::countl_zero(m));
    }

    std::optional<BufferDrop> checkBufferDescriptor(const uint32_t* d, BufferDescriptor& out) noexcept
    {
        if (!d)
        {
            return BufferDrop::not_buffer;
        }
        out = decodeBufferDescriptor(d);
        if ((d[3] >> 30) != 0u)
        {
            return BufferDrop::not_buffer;
        }
        // An all-zero DST_SEL and FORMAT is the INVALID format, which the hardware keeps for untyped accesses too
        // (an unbound resource). d3d12_xs's own raw and structured V#s carry FORMAT 0 with an XYZW DST_SEL. DST_SEL
        // values 2 and 3, which DescriptorValidator refuses, are ignored by untyped accesses (identity DST_SEL).
        if ((d[3] & 0x7FFFFu) == 0u || ((d[3] >> 12) & 0x7Fu) > 0x4Du)
        {
            return BufferDrop::invalid_format;
        }
        if (out.bytes == 0u)
        {
            return BufferDrop::no_records;
        }
        if (out.va < 0x10000u)
        {
            return BufferDrop::bad_va;
        }
        // NUM_RECORDS only bounds the accesses (an unbounded view is 0xFFFFFFFF records of its stride).
        constexpr uint64_t kMaxBufferBytes = 16ull << 30;
        out.bytes = std::min({out.bytes, kMaxBufferBytes, UINT64_MAX - out.va});
        return std::nullopt;
    }

    bool isPlausibleBufferDescriptor(const uint32_t* d, BufferDescriptor& out) noexcept
    {
        return !checkBufferDescriptor(d, out).has_value();
    }

    void noteBufferDrop(BufferDrop why, uint64_t va) noexcept
    {
        constexpr size_t kReasons = static_cast<size_t>(BufferDrop::count);
        constexpr size_t kSamples = 4;
        static constexpr const char* kNames[kReasons] = {"not a buffer", "invalid format", "no records",
                                                         "bad base",     "unmapped",       "unresolved",
                                                         "misaligned",   "no texel buffer", "clamped to mapped memory",
                                                         "bound below the base with its offset"};
        struct Counts
        {
            std::mutex mutex;
            std::array<uint64_t, kReasons> n{};
            std::array<std::array<uint64_t, kSamples>, kReasons> samples{};
            std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
        };
        static Counts c;
        const auto now = std::chrono::steady_clock::now();
        std::lock_guard lock(c.mutex);
        const size_t r = static_cast<size_t>(why);
        if (c.n[r] < kSamples)
        {
            c.samples[r][c.n[r]] = va;
        }
        ++c.n[r];
        if (now - c.since < std::chrono::seconds(10))
        {
            return;
        }
        std::string line;
        for (size_t i = 0; i < kReasons; ++i)
        {
            if (c.n[i] == 0u)
            {
                continue;
            }
            char buf[192];
            int len = std::snprintf(buf, sizeof(buf), "%s%s %llu (", line.empty() ? "" : ", ", kNames[i],
                                    static_cast<unsigned long long>(c.n[i]));
            for (size_t k = 0; k < std::min<uint64_t>(c.n[i], kSamples) && len > 0 && size_t(len) < sizeof(buf); ++k)
            {
                len += std::snprintf(buf + len, sizeof(buf) - size_t(len), "%s0x%llX", k ? " " : "",
                                     static_cast<unsigned long long>(c.samples[i][k]));
            }
            line += buf;
            line += ")";
        }
        AME_LOG_INFO("d3d12_xs", "buffer descriptors binding less than declared (%.0f s): %s",
                     std::chrono::duration<double>(now - c.since).count(), line.c_str());
        c.n.fill(0u);
        c.since = now;
    }

    bool isPlausibleTextureDescriptor(const uint32_t* d, TextureDescriptor& out) noexcept
    {
        if (!d)
        {
            return false;
        }
        // RDNA2 SQ_IMG_RSRC_WORD3: TYPE [31:28] must be 8..15 (SQ_RSRC_IMG_*), valid DST_SEL, d[7][31:24] == 0,
        // and width/height extension bits d[2][13:12] and d[2][29:28] == 0 (<= 16384; DescriptorValidator).
        if ((d[3] >> 28) < kImgType1D || !validDstSel(d[3]) || (d[7] & 0xFF000000u) != 0u ||
            (d[2] & ((3u << 12) | (3u << 28))) != 0u)
        {
            return false;
        }
        out = decodeTextureDescriptor(d);
        if (out.va < 0x10000u || out.format == 0u || textureViewFormat(out) == VK_FORMAT_UNDEFINED)
        {
            return false;
        }
        if (!isValidSwizzleMode(out.sw_mode))
        {
            return false;
        }
        const bool one_d = out.type == kImgType1D || out.type == kImgType1DArray;
        const bool volume = out.type == kImgType3D;
        const bool cube = out.type == kImgTypeCube;
        const bool msaa = out.type == kImgType2DMsaa || out.type == kImgType2DMsaaArray;
        const bool layered = out.type == kImgType1DArray || out.type == kImgType2DArray ||
                             out.type == kImgType2DMsaaArray || cube;
        if (one_d)
        {
            const uint32_t dxgi = dxgiFormatForGfx10(out.format);
            if (out.height != 1u || (dxgi != 0u && (dxgiFormat(dxgi).flags & kFormatBlockCompressed) != 0u))
            {
                return false;
            }
        }
        if (volume && (out.width > 2048u || out.height > 2048u || out.depth >= 2048u))
        {
            return false;
        }
        if (cube && out.width != out.height)
        {
            return false;
        }
        // Non-render-target texture arrays allow up to 8192 slices (depth + 1 <= 0x2000; xgs12_pc_xs.dll R1).
        if (layered && (out.depth >= 8192u || out.base_array > out.depth))
        {
            return false;
        }
        if (msaa)
        {
            if (out.last_level > 4u || out.max_mip != 0u)
            {
                return false;
            }
        }
        else
        {
            const uint32_t max_m = maxMipLevels(out.width, out.height, volume ? out.depth + 1u : 1u);
            if (out.max_mip + 1u > max_m || out.base_level > out.last_level || out.last_level > out.max_mip)
            {
                return false;
            }
        }
        return true;
    }

    bool isPlausibleSamplerDescriptor(const uint32_t* d) noexcept
    {
        if (!d)
        {
            return false;
        }
        // Invariants guaranteed by xgs12_pc_xs.dll DeviceX_ComposeSamplerState (D9).
        if ((d[0] & (1u << 31)) != 0u || ((d[0] >> 9) & 7u) > 4u || (d[2] & 0xC0000000u) != 0u ||
            (d[3] & 0x3FFFF000u) != 0u)
        {
            return false;
        }
        return true;
    }

    VkFormat textureViewFormat(const TextureDescriptor& t) noexcept
    {
        return vkFormatFromGfx10Image(t.format);
    }

    ResourceDesc tsharpResourceDesc(const TextureDescriptor& t) noexcept
    {
        const bool volume = t.type == kImgType3D;
        const bool msaa = t.type == kImgType2DMsaa || t.type == kImgType2DMsaaArray;
        const bool layered = t.type == kImgType1DArray || t.type == kImgType2DArray || t.type == kImgType2DMsaaArray ||
                             t.type == kImgTypeCube;
        ResourceDesc r{};
        r.dimension = volume ? kResourceDimensionTexture3D
                      : (t.type == kImgType1D || t.type == kImgType1DArray) ? kResourceDimensionTexture1D
                                                                            : kResourceDimensionTexture2D;
        r.width = t.width;
        r.height = t.height;
        r.depth_or_array_size = static_cast<uint16_t>(volume || layered ? t.depth + 1 : 1);
        const uint32_t max_m = maxMipLevels(t.width, t.height, volume ? t.depth + 1u : 1u);
        r.mip_levels = msaa ? 1u : static_cast<uint16_t>(std::min(t.max_mip + 1u, max_m));
        r.sample.count = msaa ? (1u << std::min(t.last_level, 4u)) : 1u;
        r.format = dxgiFormatForGfx10(t.format);
        r.layout = xg::kLayoutSwizzleBase | t.sw_mode;
        return r;
    }

    VkComponentMapping textureViewComponents(const TextureDescriptor& t) noexcept
    {
        return VkComponentMapping{swizzleFromSel(t.dst_sel[0]), swizzleFromSel(t.dst_sel[1]),
                                  swizzleFromSel(t.dst_sel[2]), swizzleFromSel(t.dst_sel[3])};
    }

    bool isStencilTextureView(const TextureDescriptor& t) noexcept
    {
        // The formats the stencil SRV entries of the DXGI table encode: 8_UINT, and X24_8 for D24S8.
        return t.format == 5u || t.format == 142u;
    }

    VkComponentMapping stencilViewComponents(const TextureDescriptor& t) noexcept
    {
        auto sel = [](uint8_t s) {
            return s == kSelX || s == kSelY ? VK_COMPONENT_SWIZZLE_R : swizzleFromSel(s);
        };
        return VkComponentMapping{sel(t.dst_sel[0]), sel(t.dst_sel[1]), sel(t.dst_sel[2]), sel(t.dst_sel[3])};
    }

    void encodeSamplerDescriptor(uint32_t* d, const SamplerDesc& s) noexcept
    {
        // D3D12_FILTER: mip bit 0, mag bit 2, min bit 4, anisotropic 0x40, reduction (comparison/min/max) bits 7-8.
        const bool aniso = (s.filter & 0x40u) != 0;
        const uint32_t reduction = (s.filter >> 7) & 3u;
        const uint32_t min_linear = (s.filter >> 4) & 1u;
        const uint32_t mag_linear = (s.filter >> 2) & 1u;
        const uint32_t mip_linear = s.filter & 1u;
        uint32_t aniso_ratio = 0;
        if (aniso)
        {
            const uint32_t a = std::clamp<uint32_t>(s.max_anisotropy, 1, 16);
            aniso_ratio = a >= 16 ? 4 : a >= 8 ? 3 : a >= 4 ? 2 : a >= 2 ? 1 : 0;
        }
        const uint32_t xy_min = aniso ? 2u + min_linear : min_linear;
        const uint32_t xy_mag = aniso ? 2u + mag_linear : mag_linear;
        const uint32_t compare = reduction == 1 ? ((s.comparison_func ? s.comparison_func : 1u) - 1u) : 0u;
        const uint32_t filter_mode = reduction == 2 ? 1u : reduction == 3 ? 2u : 0u;
        d[0] = clampFromD3d(s.address_u) | (clampFromD3d(s.address_v) << 3) | (clampFromD3d(s.address_w) << 6) |
               (aniso_ratio << 9) | (compare << 12) | ((aniso_ratio >> 1) << 16) | (filter_mode << 29);
        // DEPTH_COMPARE_FUNC is only applied by sample_c; a non-comparison filter still has a valid (never) field.
        d[1] = unsignedFixed8(s.min_lod, 15.0f) | (unsignedFixed8(s.max_lod, 15.0f) << 12);
        d[2] = (static_cast<uint32_t>(signedFixed8(s.mip_lod_bias, -32.0f, 31.0f)) & 0x3FFFu) | (xy_mag << 20) |
               (xy_min << 22) | ((1u + mip_linear) << 26) | (1u << 29);
        const float* c = s.border_color;
        uint32_t border = 0; // transparent black
        if (c[0] == 0.0f && c[1] == 0.0f && c[2] == 0.0f && c[3] == 1.0f)
        {
            border = 1;
        }
        else if (c[0] == 1.0f && c[1] == 1.0f && c[2] == 1.0f && c[3] == 1.0f)
        {
            border = 2;
        }
        d[3] = border << 30;
    }

    void encodeXboxSamplerDescriptor(uint32_t* d, const XboxSamplerDesc& s) noexcept
    {
        SamplerDesc base{};
        base.address_u = s.address_u;
        base.address_v = s.address_v;
        base.address_w = s.address_w;
        base.mip_lod_bias = s.mip_lod_bias;
        base.max_anisotropy = s.max_anisotropy;
        base.comparison_func = s.comparison_func;
        std::copy(std::begin(s.border_color), std::end(s.border_color), base.border_color);
        base.min_lod = s.min_lod;
        base.max_lod = s.max_lod;
        encodeSamplerDescriptor(d, base);
        // The Xbox desc carries the hardware filter fields directly.
        d[0] = (d[0] & ~(3u << 29)) | ((s.filter_mode & 3u) << 29);
        if (s.comparison_func)
        {
            d[0] = (d[0] & ~(7u << 12)) | (((s.comparison_func - 1u) & 7u) << 12);
        }
        d[2] = (d[2] & ~((3u << 20) | (3u << 22) | (3u << 24) | (3u << 26))) | ((s.filter_mag & 3u) << 20) |
               ((s.filter_min & 3u) << 22) | ((s.filter_z & 3u) << 24) | ((s.filter_mip & 3u) << 26);
    }

    VkSamplerCreateInfo samplerInfoFromDescriptor(const uint32_t* d, VkSamplerReductionModeCreateInfo& reduction,
                                                  VkSamplerCustomBorderColorCreateInfoEXT* custom_border,
                                                  const std::array<float, 4>* border_color) noexcept
    {
        VkSamplerCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        ci.addressModeU = vkAddressFromClamp(bits(d[0], 0, 3));
        ci.addressModeV = vkAddressFromClamp(bits(d[0], 3, 3));
        ci.addressModeW = vkAddressFromClamp(bits(d[0], 6, 3));
        const uint32_t aniso_ratio = bits(d[0], 9, 3);
        const uint32_t compare = bits(d[0], 12, 3);
        const uint32_t filter_mode = bits(d[0], 29, 2);
        ci.unnormalizedCoordinates = VK_FALSE;
        ci.minLod = static_cast<float>(bits(d[1], 0, 12)) / 256.0f;
        ci.maxLod = std::max(ci.minLod, static_cast<float>(bits(d[1], 12, 12)) / 256.0f);
        const int32_t bias = static_cast<int32_t>(bits(d[2], 0, 14) << 18) >> 18;
        ci.mipLodBias = std::clamp(static_cast<float>(bias) / 256.0f, -15.0f, 15.0f);
        const uint32_t mag = bits(d[2], 20, 2);
        const uint32_t min = bits(d[2], 22, 2);
        const uint32_t mip = bits(d[2], 26, 2);
        ci.magFilter = (mag & 1u) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        ci.minFilter = (min & 1u) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        ci.mipmapMode = mip == 2 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
        if (mip == 0)
        {
            ci.maxLod = std::max(ci.minLod, std::min(ci.maxLod, 0.25f)); // MIP_FILTER_NONE: base level only
        }
        if ((mag >= 2 || min >= 2) && aniso_ratio > 0)
        {
            ci.anisotropyEnable = VK_TRUE;
            ci.maxAnisotropy = static_cast<float>(1u << std::min(aniso_ratio, 4u));
        }
        // The hardware compares whenever sample_c runs; Vulkan needs compareEnable for those images.
        // xgs12_pc_xs.dll writes (ComparisonFunc - 1) & 7 into every sampler (even non-comparison ones), so
        // ComparisonFunc 0 or ALWAYS (8) yields 7 and NEVER (1) yields 0. Only enable compare for real
        // comparison functions (LESS..GREATER_EQUAL, 1..6) so plain samplers never trigger comparison sampling (N1).
        // Comparison sampling is mutually exclusive with MIN/MAX reduction modes (VUID-VkSamplerCreateInfo-compareEnable-01423, P3).
        ci.compareEnable = (filter_mode == 0u && compare >= 1u && compare <= 6u) ? VK_TRUE : VK_FALSE;
        ci.compareOp = vkCompareFromHw(compare);
        switch (bits(d[3], 30, 2))
        {
        case 1: ci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK; break;
        case 2: ci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE; break;
        case 3:
            if (custom_border && border_color)
            {
                ci.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
                *custom_border = {};
                custom_border->sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT;
                std::memcpy(custom_border->customBorderColor.float32, border_color->data(),
                            sizeof(custom_border->customBorderColor.float32));
                custom_border->format = VK_FORMAT_UNDEFINED;
                custom_border->pNext = ci.pNext;
                ci.pNext = custom_border;
            }
            else
            {
                ci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
            }
            break;
        default: ci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK; break;
        }
        if (filter_mode != 0)
        {
            reduction = {};
            reduction.sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO;
            reduction.reductionMode = filter_mode == 1 ? VK_SAMPLER_REDUCTION_MODE_MIN : VK_SAMPLER_REDUCTION_MODE_MAX;
            reduction.pNext = ci.pNext;
            ci.pNext = &reduction;
        }
        return ci;
    }
} // namespace ame::xbox::d3d12
