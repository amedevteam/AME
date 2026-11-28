// Console texture layouts through xg_xs.dll and the D3D12 sizing rules built on them.

#include "xbox/d3d12/texture_layout.hpp"

#include "common/log.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/hle_modules.hpp"

#include <algorithm>
#include <bit>
#include <map>
#include <memory>
#include <mutex>

namespace ame::xbox::d3d12
{
    namespace
    {
        constexpr uint64_t kDefaultPlacementAlignment = 64 * 1024;      // D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT
        constexpr uint64_t kMsaaPlacementAlignment = 4 * 1024 * 1024;    // D3D12_DEFAULT_MSAA_RESOURCE_PLACEMENT_ALIGNMENT
        constexpr uint64_t kSmallPlacementAlignment = 4 * 1024;          // D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT
        constexpr uint32_t kPitchAlignment = 256;     // D3D12XBOX_TEXTURE_DATA_PITCH_ALIGNMENT
        constexpr uint64_t kPlacementAlignment = 256; // D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT (Xbox)
        constexpr uint32_t kSmallResourceMaxTiles = 16;

        constexpr uint64_t alignUp(uint64_t v, uint64_t a) noexcept
        {
            return (v + a - 1) / a * a;
        }

        using XgCreateTextureComputerFn = Hresult(AME_WINABI*)(const ResourceDesc* desc, void** computer);
        using XgReleaseFn = uint32_t(AME_WINABI*)(void* self);
        using XgGetResourceLayoutFn = Hresult(AME_WINABI*)(void* self, xg::ResourceLayout* layout);
        using LoadLibraryExWFn = uint64_t(AME_WINABI*)(const char16_t* name, uint64_t file, uint32_t flags);

        // XGCreateTextureComputer from the xg_xs.dll in the guest process, loading it when the title has not
        // (it delay-loads it on its first own XG call, after creating its first resources).
        XgCreateTextureComputerFn xgCreateTextureComputer()
        {
            static const XgCreateTextureComputerFn fn = []() -> XgCreateTextureComputerFn {
                const auto& env = environment();
                if (!env.resolve_guest_export)
                {
                    return nullptr;
                }
                uint64_t addr = env.resolve_guest_export("xg_xs.dll", "XGCreateTextureComputer");
                if (!addr)
                {
                    const uint64_t load = env.resolve_guest_export("kernelbase.dll", "LoadLibraryExW");
                    static constexpr char16_t kName[] = u"xg_xs.dll";
                    if (load && callGuest(reinterpret_cast<LoadLibraryExWFn>(load), kName, uint64_t{0}, 0u))
                    {
                        addr = env.resolve_guest_export("xg_xs.dll", "XGCreateTextureComputer");
                    }
                }
                if (!addr)
                {
                    AME_LOG_WARN("d3d12_xs", "xg_xs.dll is not loadable: texture sizes use a 64 KiB-tile estimate");
                }
                return reinterpret_cast<XgCreateTextureComputerFn>(addr);
            }();
            return fn;
        }

        // Layouts do not depend on the requested placement alignment, and XG does not know bank rotation
        // (D3D12XBOX_BANK_ROTATED_SWIZZLE_MODE, layout bits 12..15), which moves addresses but not sizes.
        ResourceDesc layoutKey(const ResourceDesc& d) noexcept
        {
            ResourceDesc k{};
            k.dimension = d.dimension;
            k.width = d.width;
            k.height = d.height;
            k.depth_or_array_size = d.depth_or_array_size;
            k.mip_levels = d.mip_levels;
            k.format = d.format;
            k.sample = d.sample;
            k.layout = d.layout >= xg::kLayoutSwizzleBase ? (d.layout & xg::kLayoutSwizzleMask) : d.layout;
            k.flags = d.flags;
            return k;
        }

        struct KeyLess
        {
            bool operator()(const ResourceDesc& a, const ResourceDesc& b) const noexcept
            {
                return std::memcmp(&a, &b, sizeof(ResourceDesc)) < 0;
            }
        };

        struct LayoutCache
        {
            std::mutex mutex{};
            // Null entries remember descs XG rejected.
            std::map<ResourceDesc, std::unique_ptr<const TextureLayout>, KeyLess> entries{};
        };

        LayoutCache& cache()
        {
            static LayoutCache c;
            return c;
        }

        uint32_t primaryPlaneOf(const xg::ResourceLayout& x) noexcept
        {
            // Depth targets put HTILE first; the texels are in the DEPTH plane.
            for (uint32_t i = 0; i < std::min(x.planes, xg::kMaxPlanes); ++i)
            {
                const uint32_t usage = x.plane[i].usage;
                if (usage == xg::kPlaneUsageDefault || usage == xg::kPlaneUsageDepth || usage == xg::kPlaneUsageLuma)
                {
                    return i;
                }
            }
            return 0;
        }

        std::unique_ptr<TextureLayout> convert(const xg::ResourceLayout& x)
        {
            auto t = std::make_unique<TextureLayout>();
            t->size = x.size_bytes;
            t->base_alignment = x.base_alignment_bytes;
            t->planes = std::min(x.planes, xg::kMaxPlanes);
            t->mips = std::min(x.mip_levels, xg::kMaxMips);
            t->primary_plane = primaryPlaneOf(x);
            const xg::PlaneLayout& p = x.plane[t->primary_plane];
            t->array_slice_bytes = p.slice_size_bytes;
            t->plane_offset = p.base_offset_bytes;
            t->bytes_per_element = p.bytes_per_element;
            for (uint32_t m = 0; m < t->mips; ++m)
            {
                const xg::MipLevelLayout& s = p.mip_layout[m];
                TextureLayout::Mip& o = t->mip_levels[m];
                o.offset = p.base_offset_bytes + s.offset_bytes;
                o.size = s.size_bytes;
                o.slice_2d_bytes = s.slice_2d_size_bytes;
                o.pitch_bytes = s.pitch_bytes;
                o.pitch_elements = p.bytes_per_element ? s.pitch_bytes / p.bytes_per_element : 0;
                o.padded_height_elements = s.padded_height_elements;
                o.swizzle_mode = s.swizzle_mode;
                o.mip_tail = s.is_mip_tail != 0;
                if (o.mip_tail)
                {
                    o.tail_x = s.mip_tail_offset_elements & 0x7FFu;
                    o.tail_y = (s.mip_tail_offset_elements >> 11) & 0x7FFu;
                    o.tail_z = s.mip_tail_offset_elements >> 22;
                }
            }
            return t;
        }

        // One XGTextureAddressComputer, released with the object.
        class XgComputer
        {
          public:
            explicit XgComputer(const ResourceDesc& desc)
            {
                if (const XgCreateTextureComputerFn create = xgCreateTextureComputer())
                {
                    hr_ = callGuest(create, &desc, &self_);
                }
            }
            ~XgComputer()
            {
                if (self_)
                {
                    callGuest(reinterpret_cast<XgReleaseFn>(method(xg::kComputerRelease)), self_);
                }
            }
            XgComputer(const XgComputer&) = delete;
            XgComputer& operator=(const XgComputer&) = delete;

            explicit operator bool() const noexcept { return hr_ >= 0 && self_; }
            Hresult status() const noexcept { return hr_; }

            bool layout(xg::ResourceLayout& out) const
            {
                const Hresult hr = callGuest(
                    reinterpret_cast<XgGetResourceLayoutFn>(method(xg::kComputerGetResourceLayout)), self_, &out);
                return hr >= 0 && out.size_bytes != 0;
            }

            // Mip 0, plane-relative like XG.
            uint64_t texelOffset(uint32_t plane, uint32_t x, uint32_t y, uint32_t z, uint32_t sample) const
            {
                return callGuest(reinterpret_cast<XgTexelOffsetFn>(method(xg::kComputerGetTexelElementOffsetBytes)),
                                  self_, plane, 0u, uint64_t{x}, y, z, sample, static_cast<uint32_t*>(nullptr));
            }

          private:
            using XgTexelOffsetFn = uint64_t(AME_WINABI*)(void* self, uint32_t plane, uint32_t mip, uint64_t x,
                                                              uint32_t y, uint32_t z, uint32_t sample,
                                                              uint32_t* bit_position);

            uint64_t method(uint32_t slot) const { return (*static_cast<const uint64_t* const*>(self_))[slot]; }

            void* self_{nullptr};
            Hresult hr_{-1};
        };

        // Swizzle patterns by what addrlib selects them by (mode, element size, resource type, samples); the format
        // and flags are kept so the probe resource is one XG accepts in that mode.
        struct PatternKey
        {
            uint32_t mode;
            uint32_t format;
            uint32_t dimension;
            uint32_t samples;
            uint32_t flags;
            auto operator<=>(const PatternKey&) const = default;
        };

        struct PatternCache
        {
            std::mutex mutex{};
            std::map<PatternKey, std::unique_ptr<const SwizzlePattern>> entries{}; // null: not probeable
        };

        PatternCache& patterns()
        {
            static PatternCache c;
            return c;
        }

        uint32_t swizzleBlockBits(uint32_t mode) noexcept
        {
            if (mode >= 1 && mode <= 3)
            {
                return 8; // 256B_*
            }
            if ((mode >= 4 && mode <= 7) || (mode >= 20 && mode <= 23))
            {
                return 12; // 4KB_*, 4KB_*_X
            }
            if ((mode >= 8 && mode <= 11) || (mode >= 16 && mode <= 19) || (mode >= 24 && mode <= 27))
            {
                return 16; // 64KB_*, 64KB_*_T, 64KB_*_X
            }
            return 0; // LINEAR, VAR_* (not on RDNA2)
        }

        // Probes the pattern on a resource of the largest size D3D12 allows, so every coordinate bit a texture can
        // have is seen. A bit's offset from the origin is a whole number of blocks (the row-major block index) plus
        // its in-block contribution; the bits whose offset stays inside the first block give the block extent.
        // Pseudo-random coordinates across the resource are then checked against the model.
        std::unique_ptr<const SwizzlePattern> probePattern(const PatternKey& key)
        {
            const uint32_t block_bits = swizzleBlockBits(key.mode);
            if (!block_bits)
            {
                return nullptr;
            }
            ResourceDesc d{};
            d.dimension = key.dimension;
            const bool volume = key.dimension == kResourceDimensionTexture3D;
            const bool one_d = key.dimension == kResourceDimensionTexture1D;
            d.width = volume ? 2048 : 16384;
            d.height = one_d ? 1 : (volume ? 2048 : 16384);
            d.depth_or_array_size = volume ? 2048 : 1;
            d.mip_levels = 1;
            d.format = key.format;
            d.sample = {key.samples, 0};
            d.layout = xg::kLayoutSwizzleBase | key.mode;
            d.flags = key.flags;
            XgComputer c(d);
            auto layout = std::make_unique<xg::ResourceLayout>();
            if (!c || !c.layout(*layout))
            {
                return nullptr;
            }
            const uint32_t plane = primaryPlaneOf(*layout);
            const xg::PlaneLayout& p = layout->plane[plane];
            const xg::MipLevelLayout& m0 = p.mip_layout[0];
            const uint32_t bpe = p.bytes_per_element;
            if (m0.swizzle_mode != key.mode || !std::has_single_bit(bpe) || m0.is_mip_tail)
            {
                return nullptr;
            }
            const uint64_t block = uint64_t{1} << block_bits;
            const uint64_t origin = c.texelOffset(plane, 0, 0, 0, 0);
            if (origin % block)
            {
                return nullptr;
            }
            auto pat = std::make_unique<SwizzlePattern>();
            pat->block_bits = block_bits;
            const uint32_t extents[4] = {m0.width_elements, m0.height_elements, volume ? m0.depth_or_array_size : 1u,
                                         key.samples};
            uint16_t* const offsets[4] = {pat->x_offset.data(), pat->y_offset.data(), pat->z_offset.data(),
                                          pat->s_offset.data()};
            const uint32_t max_bits[4] = {SwizzlePattern::kAxisBits, SwizzlePattern::kAxisBits,
                                          SwizzlePattern::kAxisBits, 4};
            uint32_t* const bits[4] = {&pat->x_bits, &pat->y_bits, &pat->z_bits, &pat->s_bits};
            for (uint32_t axis = 0; axis < 4; ++axis)
            {
                bool inside = true;
                for (uint32_t b = 0; b < max_bits[axis] && (1u << b) < extents[axis]; ++b)
                {
                    const uint32_t v = 1u << b;
                    const uint64_t off = c.texelOffset(plane, axis == 0 ? v : 0, axis == 1 ? v : 0, axis == 2 ? v : 0,
                                                        axis == 3 ? v : 0) -
                                         origin;
                    inside = inside && off < block;
                    if (inside)
                    {
                        ++*bits[axis];
                    }
                    offsets[axis][b] = static_cast<uint16_t>(off & (block - 1));
                }
            }
            if ((uint64_t{bpe} << (pat->x_bits + pat->y_bits + pat->z_bits + pat->s_bits)) != block)
            {
                return nullptr;
            }
            const uint32_t pitch_blocks = (m0.pitch_bytes / bpe) >> pat->x_bits;
            uint32_t seed = 0x9E3779B9u ^ key.mode ^ (key.format << 8);
            auto next = [&seed](uint32_t limit) {
                seed = seed * 1664525u + 1013904223u;
                return limit ? (seed >> 8) % limit : 0u;
            };
            for (int i = 0; i < 256; ++i)
            {
                const uint32_t x = next(m0.width_elements);
                const uint32_t y = next(m0.height_elements);
                const uint32_t z = volume ? next(m0.depth_or_array_size) : 0u;
                const uint32_t s = next(key.samples);
                const uint64_t blocks = uint64_t(y >> pat->y_bits) * pitch_blocks + (x >> pat->x_bits);
                const uint64_t want = origin + uint64_t(z >> pat->z_bits) * p.slice_size_bytes + (blocks << block_bits) +
                                      pat->inBlock(x, y, z, s);
                if (c.texelOffset(plane, x, y, z, s) != want)
                {
                    AME_LOG_WARN("d3d12_xs",
                                 "swizzle mode %u format %u dim %u samples %u: XG addressing at (%u, %u, %u, %u) does "
                                 "not follow the XOR model; such textures upload unswizzled",
                                 key.mode, key.format, key.dimension, key.samples, x, y, z, s);
                    return nullptr;
                }
            }
            return pat;
        }

        const SwizzlePattern* patternFor(const PatternKey& key)
        {
            PatternCache& c = patterns();
            {
                std::lock_guard lock(c.mutex);
                if (const auto it = c.entries.find(key); it != c.entries.end())
                {
                    return it->second.get();
                }
            }
            auto probed = probePattern(key);
            std::lock_guard lock(c.mutex);
            return c.entries.try_emplace(key, std::move(probed)).first->second.get();
        }

        std::unique_ptr<const TextureLayout> computeLayout(const ResourceDesc& key)
        {
            XgComputer computer(key);
            if (!computer)
            {
                if (xgCreateTextureComputer())
                {
                    AME_LOG_WARN("d3d12_xs",
                                 "XGCreateTextureComputer(dim %u %llux%ux%u mips %u format %u layout 0x%X flags 0x%X) "
                                 "-> 0x%08X",
                                 key.dimension, static_cast<unsigned long long>(key.width), key.height,
                                 key.depth_or_array_size, key.mip_levels, key.format, key.layout, key.flags,
                                 static_cast<uint32_t>(computer.status()));
                }
                return nullptr;
            }
            auto layout = std::make_unique<xg::ResourceLayout>();
            if (!computer.layout(*layout))
            {
                return nullptr;
            }
            auto t = convert(*layout);
            t->volume = key.dimension == kResourceDimensionTexture3D;
            for (uint32_t m = 0; m < t->mips; ++m)
            {
                TextureLayout::Mip& lm = t->mip_levels[m];
                if (lm.swizzle_mode != xg::kSwizzleLinear)
                {
                    lm.swizzle = patternFor(
                        {lm.swizzle_mode, key.format, key.dimension, std::max(1u, key.sample.count), key.flags});
                }
            }
            return t;
        }

        // Without xg_xs: the 64KB_R_X tile shapes (128x128 texels at 4 bytes, halving one axis per size doubling).
        // About 2x the console size for small or thin textures.
        uint64_t estimatedTextureSize(const ResourceDesc& d) noexcept
        {
            const DxgiFormatInfo& f = dxgiFormat(d.format);
            const uint32_t bpe = f.bytes ? f.bytes : dxgiFormatBytes(d.format);
            const bool bc = (f.flags & kFormatBlockCompressed) != 0;
            uint32_t tile_w = 256;
            uint32_t tile_h = 256;
            for (uint32_t b = 1; b < bpe; b <<= 1)
            {
                (tile_w > tile_h ? tile_w : tile_h) /= 2;
            }
            const uint32_t mips = d.mip_levels ? d.mip_levels : 1;
            const bool volume = d.dimension == kResourceDimensionTexture3D;
            const uint32_t layers = volume ? 1 : std::max<uint32_t>(1, d.depth_or_array_size);
            uint64_t total = 0;
            for (uint32_t m = 0; m < mips; ++m)
            {
                uint64_t w = std::max<uint64_t>(1, d.width >> m);
                uint64_t h = std::max<uint64_t>(1, uint64_t(d.height) >> m);
                const uint64_t z = volume ? std::max<uint64_t>(1, uint64_t(d.depth_or_array_size) >> m) : 1;
                if (bc)
                {
                    w = (w + 3) / 4;
                    h = (h + 3) / 4;
                }
                total += alignUp(w, tile_w) * alignUp(h, tile_h) * bpe * z;
            }
            return total * layers * std::max<uint32_t>(1, d.sample.count);
        }

        // The documented small-resource rule (D3D12_RESOURCE_DESC, Xbox): a smaller alignment is allowed when the
        // most-detailed mip fits in 16 near-equilateral tiles of that size.
        bool fitsSmallTiles(const ResourceDesc& d, uint64_t tile_bytes) noexcept
        {
            const DxgiFormatInfo& f = dxgiFormat(d.format);
            const uint32_t bpe = std::max(1u, f.bytes ? f.bytes : dxgiFormatBytes(d.format));
            const bool bc = (f.flags & kFormatBlockCompressed) != 0;
            const uint32_t samples = std::max(1u, d.sample.count);
            const uint64_t elements = std::max<uint64_t>(1, tile_bytes / bpe / samples);
            const uint32_t log2 = static_cast<uint32_t>(std::bit_width(elements) - 1);
            const bool volume = d.dimension == kResourceDimensionTexture3D;
            const uint32_t zl = volume ? log2 / 3 : 0;
            const uint32_t yl = (log2 - zl) / 2;
            const uint32_t xl = log2 - zl - yl;
            const uint64_t w = bc ? (d.width + 3) / 4 : d.width;
            const uint64_t h = bc ? (uint64_t(d.height) + 3) / 4 : d.height;
            const uint64_t z = volume ? d.depth_or_array_size : 1;
            const uint64_t tiles = ((std::max<uint64_t>(1, w) + (1ull << xl) - 1) >> xl) *
                                   ((std::max<uint64_t>(1, h) + (1ull << yl) - 1) >> yl) *
                                   ((std::max<uint64_t>(1, z) + (1ull << zl) - 1) >> zl);
            return tiles <= kSmallResourceMaxTiles;
        }

        uint64_t textureAlignment(const ResourceDesc& d, uint64_t required) noexcept
        {
            const bool msaa = d.sample.count > 1;
            const uint64_t fallback = std::max(required, msaa ? kMsaaPlacementAlignment : kDefaultPlacementAlignment);
            if (d.alignment == 0 || d.alignment < required)
            {
                return fallback;
            }
            if (d.alignment == kSmallPlacementAlignment)
            {
                const bool target = (d.flags & (kResourceFlagAllowRenderTarget | kResourceFlagAllowDepthStencil)) != 0;
                return !msaa && !target && fitsSmallTiles(d, kSmallPlacementAlignment) ? d.alignment : fallback;
            }
            if (d.alignment == kDefaultPlacementAlignment && msaa)
            {
                return fitsSmallTiles(d, kDefaultPlacementAlignment) ? d.alignment : fallback;
            }
            return d.alignment;
        }

        // Planar depth/stencil formats split into a depth and a stencil plane for copies, as on PC.
        struct CopyPlane
        {
            uint32_t format;
            uint32_t bytes;
        };

        uint32_t copyPlaneCount(uint32_t format) noexcept
        {
            switch (format)
            {
            case 19:  // R32G8X24_TYPELESS
            case 20:  // D32_FLOAT_S8X24_UINT
            case 44:  // R24G8_TYPELESS
            case 45:  // D24_UNORM_S8_UINT
            case 118: // D16_UNORM_S8_UINT
                return 2;
            default:
                return 1;
            }
        }

        CopyPlane copyPlaneFormat(uint32_t format, uint32_t plane) noexcept
        {
            if (copyPlaneCount(format) == 2)
            {
                if (plane == 1)
                {
                    return {60, 1}; // R8_TYPELESS
                }
                return format == 118 ? CopyPlane{53, 2} : CopyPlane{39, 4}; // R16_TYPELESS / R32_TYPELESS
            }
            const DxgiFormatInfo& f = dxgiFormat(format);
            return {format, f.bytes ? f.bytes : dxgiFormatBytes(format)};
        }
    } // namespace

    uint32_t SwizzlePattern::inBlock(uint32_t x, uint32_t y, uint32_t z, uint32_t sample) const noexcept
    {
        uint32_t off = 0;
        for (uint32_t b = 0; b < kAxisBits; ++b)
        {
            off ^= ((x >> b) & 1u) ? x_offset[b] : 0u;
            off ^= ((y >> b) & 1u) ? y_offset[b] : 0u;
            off ^= ((z >> b) & 1u) ? z_offset[b] : 0u;
        }
        for (uint32_t b = 0; b < s_offset.size(); ++b)
        {
            off ^= ((sample >> b) & 1u) ? s_offset[b] : 0u;
        }
        return off;
    }

    uint64_t TextureLayout::elementOffset(uint32_t mip, uint32_t x, uint32_t y, uint32_t z_or_slice,
                                            uint32_t sample) const noexcept
    {
        const TextureLayout::Mip& m = mip_levels[mip];
        if (!m.swizzle)
        {
            const uint32_t z = volume ? z_or_slice : 0u;
            const uint64_t base = m.offset + (volume ? 0u : uint64_t{z_or_slice} * array_slice_bytes);
            return base + z * m.slice_2d_bytes + uint64_t{y} * m.pitch_bytes + uint64_t{x} * bytes_per_element;
        }
        // Volumes are laid out like arrays of block-deep z slabs: each slab holds a slice of every level.
        const SwizzlePattern& p = *m.swizzle;
        const uint32_t bx = x + m.tail_x;
        const uint32_t by = y + m.tail_y;
        const uint32_t bz = (volume ? z_or_slice : 0u) + m.tail_z;
        const uint64_t slice = volume ? bz >> p.z_bits : z_or_slice;
        const uint64_t blocks = uint64_t{by >> p.y_bits} * (m.pitch_elements >> p.x_bits) + (bx >> p.x_bits);
        return blockBase(mip) + slice * array_slice_bytes + (blocks << p.block_bits) + p.inBlock(bx, by, bz, sample);
    }

    uint64_t TextureLayout::blockBase(uint32_t mip) const noexcept
    {
        const TextureLayout::Mip& m = mip_levels[mip];
        if (!m.swizzle)
        {
            return m.offset;
        }
        // XG reports a 2D mip-tail level at its first texel inside the tail block, a 3D one at the block.
        const uint64_t block = uint64_t{1} << m.swizzle->block_bits;
        return plane_offset + (m.offset - plane_offset) / block * block;
    }

    const TextureLayout* findTextureLayout(const ResourceDesc& desc) noexcept
    {
        if (desc.dimension == kResourceDimensionBuffer)
        {
            return nullptr;
        }
        const ResourceDesc key = layoutKey(desc);
        LayoutCache& c = cache();
        std::lock_guard lock(c.mutex);
        const auto it = c.entries.find(key);
        return it == c.entries.end() ? nullptr : it->second.get();
    }

    const TextureLayout* textureLayoutOf(const ResourceDesc& desc)
    {
        if (desc.dimension == kResourceDimensionBuffer)
        {
            return nullptr;
        }
        const ResourceDesc key = layoutKey(desc);
        LayoutCache& c = cache();
        {
            std::lock_guard lock(c.mutex);
            if (const auto it = c.entries.find(key); it != c.entries.end())
            {
                return it->second.get();
            }
        }
        // XG runs without the lock: it is pure compute, and concurrent computers are fine as long as nobody calls
        // XGSetHardwareVersion (neither the title nor d3d12_xs does).
        auto computed = computeLayout(key);
        std::lock_guard lock(c.mutex);
        return c.entries.try_emplace(key, std::move(computed)).first->second.get();
    }

    ResourceFootprintInfo resourceAllocation(const ResourceDesc& desc)
    {
        ResourceFootprintInfo info{};
        if (desc.dimension == kResourceDimensionBuffer)
        {
            // "Buffers have the same size on all adapters: the smallest multiple of 64KB >= Width."
            info.alignment = kDefaultPlacementAlignment;
            info.size = alignUp(std::max<uint64_t>(desc.width, 1), info.alignment);
            return info;
        }
        info.layout = textureLayoutOf(desc);
        const uint64_t raw = info.layout ? info.layout->size : estimatedTextureSize(desc);
        info.alignment = textureAlignment(desc, info.layout ? info.layout->base_alignment : 0);
        info.size = alignUp(std::max<uint64_t>(raw, 1), info.alignment);
        return info;
    }

    void copyableFootprints(const ResourceDesc& desc, uint32_t first, uint32_t count, uint64_t base_offset,
                             PlacedSubresourceFootprint* layouts, uint32_t* num_rows, uint64_t* row_sizes,
                             uint64_t* total_bytes) noexcept
    {
        if (desc.dimension == kResourceDimensionBuffer)
        {
            if (count && layouts)
            {
                layouts[0] = {base_offset, {0, static_cast<uint32_t>(desc.width), 1, 1,
                                            static_cast<uint32_t>(alignUp(desc.width, kPitchAlignment))}, 0};
            }
            if (count && num_rows)
            {
                num_rows[0] = 1;
            }
            if (count && row_sizes)
            {
                row_sizes[0] = desc.width;
            }
            if (total_bytes)
            {
                *total_bytes = count ? desc.width : 0;
            }
            return;
        }
        const bool volume = desc.dimension == kResourceDimensionTexture3D;
        const uint32_t mips = std::max<uint32_t>(1, desc.mip_levels);
        const uint32_t layers = volume ? 1u : std::max<uint32_t>(1, desc.depth_or_array_size);
        const bool bc = (dxgiFormat(desc.format).flags & kFormatBlockCompressed) != 0;
        const uint32_t block = bc ? 4u : 1u;
        uint64_t offset = base_offset;
        uint64_t end = 0;
        for (uint32_t i = 0; i < count; ++i)
        {
            const uint32_t sub = first + i;
            const uint32_t mip = sub % mips;
            const uint32_t plane = sub / (mips * layers);
            const CopyPlane p = copyPlaneFormat(desc.format, plane);
            const uint32_t w = static_cast<uint32_t>(std::max<uint64_t>(1, desc.width >> mip));
            const uint32_t h = std::max(1u, desc.height >> mip);
            const uint32_t d = volume ? std::max(1u, uint32_t(desc.depth_or_array_size) >> mip) : 1u;
            const uint32_t rows = (h + block - 1) / block;
            const uint64_t row_bytes = uint64_t((w + block - 1) / block) * p.bytes;
            const uint32_t pitch = static_cast<uint32_t>(alignUp(row_bytes, kPitchAlignment));
            offset = alignUp(offset, kPlacementAlignment);
            if (layouts)
            {
                // BC footprints keep texel dimensions, padded to whole blocks.
                layouts[i] = {offset, {p.format, bc ? (w + 3) & ~3u : w, bc ? (h + 3) & ~3u : h, d, pitch}, 0};
            }
            if (num_rows)
            {
                num_rows[i] = rows;
            }
            if (row_sizes)
            {
                row_sizes[i] = row_bytes;
            }
            end = offset + uint64_t(pitch) * rows * (d - 1) + uint64_t(pitch) * (rows - 1) + row_bytes;
            offset += uint64_t(pitch) * rows * d;
        }
        if (total_bytes)
        {
            *total_bytes = count ? end - base_offset : 0;
        }
    }
} // namespace ame::xbox::d3d12
