// Detile against the real xg_xs.dll on a booted GameOS ntdll (bootstrap from test_xg_layout):
//  1. TextureLayout::elementOffset matches XG GetTexelElementOffsetBytes for every mip and slice.
//  2. Data tiled by XG CopyIntoSubresource comes out of VkImageCache::prepare bit-exact.
// Cases cover the swizzle modes the title uses (4KB_S, 64KB_R_X, 4KB/64KB _X) plus other RDNA2 modes, element
// sizes 1..16 bytes, BC1/3/7, arrays, mips with tails and 3D volumes.
//
// Usage: test_xg_detile <sysroot/Windows/System32/ntdll.dll>. Skips without sysroot or native execution; the GPU
// half skips without Vulkan (AME_VK_DEVICE selects a device).

#include "nt/ldr.hpp"
#include "nt/runtime.hpp"
#include "platform/host_vm.hpp"
#include "platform/host_write_tracker.hpp"
#include "platform/native_exec.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/texture_layout.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"
#include "xbox/hle_registry.hpp"

#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#ifndef AME_SEH_WIN64_EXE
#error "AME_SEH_WIN64_EXE (the process image for the ntdll bootstrap) must be defined"
#endif

namespace
{
    namespace d3d = ame::xbox::d3d12;
    namespace xg = ame::xbox::d3d12::xg;

    int g_failures = 0;

#define CHECK(cond)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(cond))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);                                     \
            ++g_failures;                                                                                              \
        }                                                                                                              \
    } while (0)

    template <class Ret, class... Args>
    Ret callWin64(uint64_t fn_va, Args... args) noexcept
    {
        using FnT = Ret(AME_WINABI*)(Args...);
        ame::platform::GuestExecScope scope{};
        return reinterpret_cast<FnT>(fn_va)(args...);
    }

    struct XgComputer
    {
        void* self{nullptr};

        uint64_t method(uint32_t slot) const { return (*static_cast<const uint64_t* const*>(self))[slot]; }
        uint64_t texelOffset(uint32_t plane, uint32_t mip, uint32_t x, uint32_t y, uint32_t z_or_slice) const
        {
            return callWin64<uint64_t>(method(xg::kComputerGetTexelElementOffsetBytes), self, plane, mip, uint64_t{x},
                                        y, z_or_slice, 0u, static_cast<uint32_t*>(nullptr));
        }
        int32_t copyInto(void* tiled, uint32_t plane, uint32_t subresource, const void* linear, uint32_t row_pitch,
                          uint32_t slice_pitch) const
        {
            return callWin64<int32_t>(method(xg::kComputerCopyIntoSubresource), self, tiled, plane, subresource, linear,
                                       row_pitch, slice_pitch);
        }
        ~XgComputer()
        {
            if (self)
            {
                callWin64<uint32_t>(method(xg::kComputerRelease), self);
            }
        }
    };

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };
    using HostBlock = std::unique_ptr<uint8_t[], AlignedFree>;

    constexpr uint64_t alignUp(uint64_t v, uint64_t a) noexcept
    {
        return (v + a - 1) / a * a;
    }

    HostBlock allocBlock(uint64_t bytes)
    {
        return HostBlock(static_cast<uint8_t*>(std::aligned_alloc(64 * 1024, alignUp(std::max<uint64_t>(bytes, 1), 64 * 1024))));
    }

    struct TestCase
    {
        const char* name;
        d3d::ResourceDesc desc;
    };

    d3d::ResourceDesc tex(uint32_t dim, uint64_t w, uint32_t h, uint16_t depth_or_array, uint16_t mips, uint32_t format,
                           uint32_t mode = ~0u, uint32_t flags = 0)
    {
        d3d::ResourceDesc d{};
        d.dimension = dim;
        d.width = w;
        d.height = h;
        d.depth_or_array_size = depth_or_array;
        d.mip_levels = mips;
        d.format = format;
        d.sample = {1, 0};
        d.layout = mode == ~0u ? 0u : (xg::kLayoutSwizzleBase | mode);
        d.flags = flags;
        return d;
    }

    constexpr uint32_t k1D = d3d::kResourceDimensionTexture1D;
    constexpr uint32_t k2D = d3d::kResourceDimensionTexture2D;
    constexpr uint32_t k3D = d3d::kResourceDimensionTexture3D;
    constexpr uint32_t kRT = d3d::kResourceFlagAllowRenderTarget;
    constexpr uint32_t kUAV = d3d::kResourceFlagAllowUnorderedAccess;

    // XG_SWIZZLE_MODE
    constexpr uint32_t k256B_S = 1, k256B_D = 2, k4KB_S = 5, k4KB_D = 6, k64KB_S = 9, k64KB_D = 10,
                       k4KB_S_X = 21, k64KB_S_X = 25, k64KB_D_X = 26, k64KB_R_X = 27;

    struct LevelExtent
    {
        uint32_t w_blocks, h_blocks, depth, layers;
    };

    LevelExtent extentOf(const d3d::ResourceDesc& d, uint32_t mip)
    {
        const bool bc = (d3d::dxgiFormat(d.format).flags & d3d::kFormatBlockCompressed) != 0;
        const uint32_t block = bc ? 4u : 1u;
        const uint32_t w = std::max<uint32_t>(1, static_cast<uint32_t>(d.width >> mip));
        const uint32_t h = std::max(1u, d.height >> mip);
        const bool volume = d.dimension == k3D;
        return {(w + block - 1) / block, (h + block - 1) / block,
                volume ? std::max(1u, uint32_t(d.depth_or_array_size) >> mip) : 1u,
                volume ? 1u : d.depth_or_array_size};
    }

    // 1. The model against GetTexelElementOffsetBytes: every element of small levels, a sample of large ones.
    void checkOffsets(uint64_t create_fn, const TestCase& tc)
    {
        const d3d::TextureLayout* l = d3d::textureLayoutOf(tc.desc);
        if (!l)
        {
            std::fprintf(stderr, "[FAIL] %s: no layout\n", tc.name);
            ++g_failures;
            return;
        }
        XgComputer c{};
        CHECK(callWin64<int32_t>(create_fn, &tc.desc, &c.self) >= 0 && c.self);
        if (!c.self)
        {
            return;
        }
        const int before = g_failures;
        uint64_t checked = 0;
        uint32_t seed = 12345;
        for (uint32_t m = 0; m < l->mips; ++m)
        {
            if (!l->addressable(m))
            {
                std::fprintf(stderr, "[FAIL] %s mip %u (mode %u): no swizzle pattern\n", tc.name, m,
                             l->mip_levels[m].swizzle_mode);
                ++g_failures;
                continue;
            }
            const LevelExtent e = extentOf(tc.desc, m);
            const uint64_t count = uint64_t{e.w_blocks} * e.h_blocks * e.depth * e.layers;
            const uint64_t probes = std::min<uint64_t>(count, 20000);
            int reported = 0;
            for (uint64_t i = 0; i < probes; ++i)
            {
                uint64_t idx = i;
                if (probes < count)
                {
                    seed = seed * 1664525u + 1013904223u;
                    idx = (uint64_t{seed} * 2654435761u) % count;
                }
                const uint32_t x = static_cast<uint32_t>(idx % e.w_blocks);
                const uint32_t y = static_cast<uint32_t>(idx / e.w_blocks % e.h_blocks);
                const uint32_t zs = static_cast<uint32_t>(idx / e.w_blocks / e.h_blocks);
                const uint64_t want = l->plane_offset + c.texelOffset(l->primary_plane, m, x, y, zs);
                const uint64_t got = l->elementOffset(m, x, y, zs);
                ++checked;
                if (want != got && reported++ < 3)
                {
                    const auto& lm = l->mip_levels[m];
                    std::fprintf(stderr,
                                 "[FAIL] %s mip %u (%u, %u, %u): XG 0x%" PRIX64 ", model 0x%" PRIX64
                                 " (level offset 0x%" PRIX64 ", tail %d at %u,%u,%u, pitch %u, padded height %u)\n",
                                 tc.name, m, x, y, zs, want, got, lm.offset, lm.mip_tail, lm.tail_x, lm.tail_y,
                                 lm.tail_z, lm.pitch_elements, lm.padded_height_elements);
                    ++g_failures;
                }
            }
        }
        if (g_failures == before)
        {
            const d3d::SwizzlePattern* p = l->mip_levels[0].swizzle;
            std::printf("[PASS] offsets %-36s mode %2u mips %2u: %7" PRIu64 " elements match XG (block %u x %u x %u)\n",
                        tc.name, l->mip_levels[0].swizzle_mode, l->mips, checked, p ? 1u << p->x_bits : 0u,
                        p ? 1u << p->y_bits : 0u, p ? 1u << p->z_bits : 0u);
        }
    }

    // 3. A T# as CreateShaderResourceView encodes it (GTA 6 derives the T#s of its UI textures from those) maps
    // back to a desc XG lays out exactly like the resource: the image path for T#s without a resource.
    void checkTsharp(const TestCase& tc)
    {
        const d3d::TextureLayout* want = d3d::textureLayoutOf(tc.desc);
        if (!want)
        {
            std::fprintf(stderr, "[FAIL] %s: no layout\n", tc.name);
            ++g_failures;
            return;
        }
        const bool volume = tc.desc.dimension == k3D;
        const bool array = !volume && tc.desc.depth_or_array_size > 1;
        d3d::TextureDescriptor t{};
        t.va = 0x10000;
        t.format = d3d::dxgiFormat(tc.desc.format).gfx10;
        t.width = static_cast<uint32_t>(tc.desc.width);
        t.height = tc.desc.height;
        t.type = volume                ? d3d::kImgType3D
                 : tc.desc.dimension == k1D ? (array ? d3d::kImgType1DArray : d3d::kImgType1D)
                 : array                   ? d3d::kImgType2DArray
                                           : d3d::kImgType2D;
        t.depth = tc.desc.depth_or_array_size - 1u;
        t.max_mip = tc.desc.mip_levels - 1u;
        t.last_level = t.max_mip;
        t.sw_mode = want->mip_levels[0].swizzle_mode;
        uint32_t words[8]{};
        d3d::encodeTextureDescriptor(words, t);
        const d3d::ResourceDesc r = d3d::tsharpResourceDesc(d3d::decodeTextureDescriptor(words));
        const d3d::TextureLayout* got = d3d::textureLayoutOf(r);
        const int before = g_failures;
        CHECK(got != nullptr);
        if (got)
        {
            CHECK(got->size == want->size);
            CHECK(got->bytes_per_element == want->bytes_per_element);
            CHECK(got->array_slice_bytes == want->array_slice_bytes);
            CHECK(got->mips == want->mips);
            for (uint32_t m = 0; m < std::min(got->mips, want->mips); ++m)
            {
                const auto& a = got->mip_levels[m];
                const auto& b = want->mip_levels[m];
                CHECK(a.offset == b.offset && a.pitch_elements == b.pitch_elements &&
                      a.swizzle_mode == b.swizzle_mode && (a.swizzle != nullptr) == (b.swizzle != nullptr));
                if (got->addressable(m) && want->addressable(m))
                {
                    const LevelExtent e = extentOf(tc.desc, m);
                    for (uint32_t i = 0; i < 64; ++i)
                    {
                        const uint32_t x = i * 7919u % e.w_blocks, y = i * 104729u % e.h_blocks;
                        const uint32_t z = i % (e.depth * e.layers);
                        CHECK(got->elementOffset(m, x, y, z) == want->elementOffset(m, x, y, z));
                    }
                }
            }
        }
        if (g_failures == before)
        {
            std::printf("[PASS] T#      %-36s mode %2u: layout of the T# matches the resource\n", tc.name,
                        want->mip_levels[0].swizzle_mode);
        }
        else
        {
            std::fprintf(stderr, "[FAIL] T# round trip %s\n", tc.name);
        }
    }

    uint8_t patternByte(uint32_t mip, uint32_t layer, uint64_t byte_index) noexcept
    {
        uint64_t h = (byte_index + 1) * 0x9E3779B97F4A7C15ull ^ (uint64_t{mip} << 40) ^ (uint64_t{layer} << 52);
        h ^= h >> 29;
        h *= 0xBF58476D1CE4E5B9ull;
        return static_cast<uint8_t>(h >> 32);
    }

    struct Gpu
    {
        std::unique_ptr<d3d::VkBackend> vk;
        std::unique_ptr<d3d::VkImageCache> images;
        // Imported memory outlives its imports, which go only once the GPU has passed them.
        std::vector<HostBlock> keep{};
    };

    // 2. XG tiles known data into guest memory, the GPU detiles it into the shadow image, the image is read back.
    void checkDetile(uint64_t create_fn, Gpu& g, const TestCase& tc, bool timed = false)
    {
        const d3d::TextureLayout* l = d3d::textureLayoutOf(tc.desc);
        const d3d::DxgiFormatInfo& f = d3d::dxgiFormat(tc.desc.format);
        if (!l || f.vk == VK_FORMAT_UNDEFINED)
        {
            std::fprintf(stderr, "[FAIL] %s: no layout or Vulkan format\n", tc.name);
            ++g_failures;
            return;
        }
        XgComputer c{};
        CHECK(callWin64<int32_t>(create_fn, &tc.desc, &c.self) >= 0 && c.self);
        if (!c.self)
        {
            return;
        }
        const uint32_t bpe = l->bytes_per_element;
        const uint32_t mips = l->mips;
        HostBlock tiled = allocBlock(l->size);
        std::memset(tiled.get(), 0xCD, alignUp(l->size, 64 * 1024));
        // Expected linear data per level: rows of w_blocks * bpe bytes, depth slices, then array slices.
        std::vector<uint64_t> level_offset(mips);
        uint64_t linear_bytes = 0;
        for (uint32_t m = 0; m < mips; ++m)
        {
            const LevelExtent e = extentOf(tc.desc, m);
            level_offset[m] = linear_bytes;
            linear_bytes = alignUp(linear_bytes + uint64_t{e.w_blocks} * bpe * e.h_blocks * e.depth * e.layers, 256);
        }
        std::vector<uint8_t> expected(linear_bytes);
        for (uint32_t m = 0; m < mips; ++m)
        {
            const LevelExtent e = extentOf(tc.desc, m);
            const uint32_t row = e.w_blocks * bpe;
            const uint32_t slice = row * e.h_blocks * e.depth;
            for (uint32_t layer = 0; layer < e.layers; ++layer)
            {
                uint8_t* data = expected.data() + level_offset[m] + uint64_t{layer} * slice;
                for (uint32_t i = 0; i < slice; ++i)
                {
                    data[i] = patternByte(m, layer, i);
                }
                const int32_t hr =
                    c.copyInto(tiled.get(), l->primary_plane, m + layer * mips, data, row, row * e.h_blocks);
                CHECK(hr >= 0);
            }
        }

        d3d::VkImageDesc want{};
        want.va = reinterpret_cast<uint64_t>(tiled.get());
        want.type = tc.desc.dimension == k3D   ? VK_IMAGE_TYPE_3D
                    : tc.desc.dimension == k1D ? VK_IMAGE_TYPE_1D
                                               : VK_IMAGE_TYPE_2D;
        want.format = f.vk;
        want.width = static_cast<uint32_t>(tc.desc.width);
        want.height = tc.desc.height;
        want.depth = tc.desc.dimension == k3D ? tc.desc.depth_or_array_size : 1u;
        want.layers = tc.desc.dimension == k3D ? 1u : tc.desc.depth_or_array_size;
        want.mips = mips;
        want.texel_bytes = f.bytes;
        want.block_compressed = (f.flags & d3d::kFormatBlockCompressed) != 0;
        want.layout = l;
        d3d::VkGuestImage* img = g.images->acquire(want);
        CHECK(img != nullptr);
        if (!img)
        {
            return;
        }
        HostBlock readback = allocBlock(linear_bytes);
        std::memset(readback.get(), 0, linear_bytes);
        auto out = g.vk->resolve(reinterpret_cast<uint64_t>(readback.get()), linear_bytes);
        CHECK(out.has_value());
        if (!out)
        {
            return;
        }
        const uint64_t detiled_before = g.images->detiledLevels();
        d3d::VkQueueState& q = g.vk->universalQueue();
        std::vector<std::function<void()>> after;
        const auto start = std::chrono::steady_clock::now();
        {
            std::lock_guard lock(q.submit_mutex);
            VkCommandBuffer cb = g.vk->beginCommands(q);
            g.images->prepare(cb, *img, true, &after);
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
            std::vector<VkBufferImageCopy> regions;
            const uint32_t block = want.block_compressed ? 4u : 1u;
            for (uint32_t m = 0; m < mips; ++m)
            {
                const LevelExtent e = extentOf(tc.desc, m);
                VkBufferImageCopy r{};
                r.bufferOffset = out->offset + level_offset[m];
                r.bufferRowLength = e.w_blocks * block;
                r.bufferImageHeight = e.h_blocks * block;
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, e.layers};
                r.imageExtent = {std::max<uint32_t>(1, want.width >> m), std::max(1u, want.height >> m), e.depth};
                regions.push_back(r);
            }
            vkCmdCopyImageToBuffer(cb, img->image, VK_IMAGE_LAYOUT_GENERAL, out->buffer,
                                   static_cast<uint32_t>(regions.size()), regions.data());
            mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
            mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
            vkCmdPipelineBarrier2(cb, &di);
            vkEndCommandBuffer(cb);
            d3d::VkBackend* vk = g.vk.get();
            g.vk->submit(q, std::span(&cb, 1), {}, {}, [vk, &q, cb] { vk->freeCommands(q, cb); });
        }
        CHECK(g.vk->waitSubmitted(q, 10'000'000'000ull));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        for (auto& fn : after)
        {
            fn();
        }
        uint32_t tiled_levels = 0;
        for (uint32_t m = 0; m < mips; ++m)
        {
            tiled_levels += l->mip_levels[m].swizzle_mode != xg::kSwizzleLinear ? 1u : 0u;
        }
        CHECK(img->zero_copy ? (g.images->detiledLevels() == detiled_before)
                             : (g.images->detiledLevels() - detiled_before == tiled_levels));
        const int before = g_failures;
        for (uint32_t m = 0; m < mips; ++m)
        {
            const LevelExtent e = extentOf(tc.desc, m);
            const uint64_t bytes = uint64_t{e.w_blocks} * bpe * e.h_blocks * e.depth * e.layers;
            const uint8_t* got = readback.get() + level_offset[m];
            const uint8_t* exp = expected.data() + level_offset[m];
            if (std::memcmp(got, exp, bytes) != 0)
            {
                uint64_t i = 0;
                while (got[i] == exp[i])
                {
                    ++i;
                }
                const uint64_t element = i / bpe;
                std::fprintf(stderr,
                             "[FAIL] detile %s mip %u: first difference at element %" PRIu64 " (x %" PRIu64
                             ", y %" PRIu64 ", slice %" PRIu64 ")\n",
                             tc.name, m, element, element % e.w_blocks, element / e.w_blocks % e.h_blocks,
                             element / e.w_blocks / e.h_blocks);
                ++g_failures;
            }
        }
        g.images->forget(want.va, l->size);
        g.vk->forget(want.va, l->size);
        g.vk->forget(reinterpret_cast<uint64_t>(readback.get()), linear_bytes);
        g.keep.push_back(std::move(tiled));
        g.keep.push_back(std::move(readback));
        if (g_failures == before)
        {
            std::printf("[PASS] detile  %-36s mode %2u mips %2u: %9" PRIu64 " bytes bit-exact%s", tc.name,
                        l->mip_levels[0].swizzle_mode, mips, linear_bytes, img->zero_copy ? " (zero-copy)" : "");
            if (timed)
            {
                std::printf(" (%.1f ms for upload + readback)", ms);
            }
            std::printf("\n");
        }
    }

    // 3. CPU writes after the upload: an untouched image is not uploaded again, a written one is, with the new bytes.
    // Pages are watched with the platform write tracker, or fingerprinted under AME_WRITE_TRACKER=off.
    void checkReupload(Gpu& g)
    {
        const d3d::ResourceDesc desc = tex(k2D, 256, 64, 1, 1, 61, xg::kSwizzleLinear);
        const d3d::TextureLayout* l = d3d::textureLayoutOf(desc);
        CHECK(l != nullptr);
        if (!l)
        {
            return;
        }
        const d3d::TextureLayout::Mip& lm = l->mip_levels[0];
        HostBlock guest = allocBlock(l->size);
        std::memset(guest.get(), 1, alignUp(l->size, 64 * 1024));
        d3d::VkImageDesc want{};
        want.va = reinterpret_cast<uint64_t>(guest.get());
        want.format = VK_FORMAT_R8_UNORM;
        want.width = 256;
        want.height = 64;
        want.texel_bytes = 1;
        want.layout = l;
        d3d::VkGuestImage* img = g.images->acquire(want);
        constexpr uint64_t kBytes = 256 * 64;
        HostBlock readback = allocBlock(kBytes);
        auto out = g.vk->resolve(reinterpret_cast<uint64_t>(readback.get()), kBytes);
        CHECK(img && out);
        if (!img || !out)
        {
            return;
        }
        d3d::VkQueueState& q = g.vk->universalQueue();
        auto upload_and_read = [&] {
            std::lock_guard il(g.images->mutex());
            std::vector<std::function<void()>> after;
            {
                std::lock_guard lock(q.submit_mutex);
                VkCommandBuffer cb = g.vk->beginCommands(q);
                g.images->prepare(cb, *img, true, &after);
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
                VkBufferImageCopy r{};
                r.bufferOffset = out->offset;
                r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                r.imageExtent = {256, 64, 1};
                vkCmdCopyImageToBuffer(cb, img->image, VK_IMAGE_LAYOUT_GENERAL, out->buffer, 1, &r);
                mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
                mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
                vkCmdPipelineBarrier2(cb, &di);
                vkEndCommandBuffer(cb);
                d3d::VkBackend* vk = g.vk.get();
                g.vk->submit(q, std::span(&cb, 1), {}, {}, [vk, &q, cb] { vk->freeCommands(q, cb); });
            }
            CHECK(g.vk->waitSubmitted(q, 10'000'000'000ull));
            for (auto& fn : after)
            {
                fn();
            }
        };
        // A frame and a submission boundary, as PresentX and ExecuteCommandLists advance them.
        auto next = [&] {
            g.images->nextFrame();
            g.images->nextSubmission();
        };
        auto needs_upload = [&] {
            std::lock_guard il(g.images->mutex());
            return g.images->needsPrepare(*img, true);
        };
        upload_and_read();
        // RADV imports this private memory as a userptr, whose GPU use reads as writes: fingerprints there.
        const bool zero_copy = img->zero_copy;
        const bool tracked = img->watch != 0;
        CHECK(readback[0] == 1 && readback[kBytes - 1] == 1);
        (void)g.images->takeWriteStats();
        next();
        CHECK(!needs_upload());
        next();
        CHECK(!needs_upload());
        guest[lm.offset + 17 * lm.pitch_bytes + 200] = 0x5A; // one texel, as a glyph added to an atlas
        next();
        if (zero_copy)
        {
            CHECK(!needs_upload());
        }
        else
        {
            CHECK(needs_upload());
        }
        upload_and_read();
        CHECK(readback[17 * 256 + 200] == 0x5A && readback[17 * 256 + 199] == 1);
        next();
        CHECK(!needs_upload());
        const d3d::VkImageCache::WriteStats ws = g.images->takeWriteStats();
        if (zero_copy)
        {
            CHECK(ws.reuploads == 0);
        }
        else
        {
            CHECK(ws.reuploads == 1);
            CHECK(tracked ? ws.watch_checks >= 3 && ws.hashed_bytes == 0 : ws.hashed_bytes > 0);
        }
        {
            std::lock_guard il(g.images->mutex());
            g.images->forget(want.va, l->size);
        }
        g.vk->forget(want.va, l->size);
        g.vk->forget(reinterpret_cast<uint64_t>(readback.get()), kBytes);
        g.keep.push_back(std::move(guest));
        g.keep.push_back(std::move(readback));
        std::printf("[PASS] re-upload after a CPU write (%s)\n",
                    zero_copy ? "zero-copy live coherent"
                              : (tracked ? ame::platform::writeTrackingName(ame::platform::WriteTracker::instance().mode())
                                         : "fingerprints"));
    }

    // Multi-chunk prepareBatch() with PrepareSplit: splits detile waves across multiple submissions on the same queue
    // while reusing staging buffers, exercising both GPU compute detile and parallel CPU detile paths, and verifies
    // VkImageCache::replaceGeneration() ignores brand-new inserts.
    void checkSplitPrepareBatch(Gpu& g, bool allow_cpu_detile)
    {
        const d3d::ResourceDesc rd = tex(k2D, 128, 128, 1, 3, 28, k4KB_S);
        const d3d::TextureLayout* l = d3d::textureLayoutOf(rd);
        if (!l || l->size == 0 || l->mips < 3)
        {
            CHECK(l != nullptr);
            return;
        }

        constexpr size_t kImages = 4;
        const size_t tiled_bytes = alignUp(l->size, 65536);
        const size_t level0_bytes = 128u * 128u * 4u;
        const size_t level2_bytes = 32u * 32u * 4u;
        const size_t readback_bytes = alignUp(level0_bytes + level2_bytes, 65536);

        std::array<HostBlock, kImages> guests{};
        std::array<HostBlock, kImages> readbacks{};
        std::array<d3d::VkGuestImage*, kImages> imgs{};
        std::array<std::pair<d3d::VkGuestImage*, bool>, kImages> batch{};

        const uint64_t replace_before = g.images->replaceGeneration();
        for (size_t i = 0; i < kImages; ++i)
        {
            guests[i] = allocBlock(tiled_bytes);
            readbacks[i] = allocBlock(readback_bytes);
            std::memset(guests[i].get(), 0, tiled_bytes);
            std::memset(readbacks[i].get(), 0, readback_bytes);

            // Fill tiled mip 0 and mip 2 with distinct per-image patterns through TextureLayout::elementOffset().
            for (uint32_t y = 0; y < 128; ++y)
            {
                for (uint32_t x = 0; x < 128; ++x)
                {
                    const uint64_t off = l->elementOffset(0, x, y, 0);
                    const uint32_t v = static_cast<uint32_t>((i + 1) * 0x01000000u + (y << 8) + x);
                    std::memcpy(guests[i].get() + off, &v, 4);
                }
            }
            for (uint32_t y = 0; y < 32; ++y)
            {
                for (uint32_t x = 0; x < 32; ++x)
                {
                    const uint64_t off = l->elementOffset(2, x, y, 0);
                    const uint32_t v = static_cast<uint32_t>((i + 1) * 0x11000000u + (y << 8) + x);
                    std::memcpy(guests[i].get() + off, &v, 4);
                }
            }

            d3d::VkImageDesc want{};
            want.va = reinterpret_cast<uint64_t>(guests[i].get());
            want.type = VK_IMAGE_TYPE_2D;
            want.format = VK_FORMAT_R8G8B8A8_UNORM;
            want.width = 128;
            want.height = 128;
            want.mips = 3;
            want.texel_bytes = 4;
            want.layout = l;

            std::lock_guard il(g.images->mutex());
            imgs[i] = g.images->acquire(want);
            CHECK(imgs[i] != nullptr);
            batch[i] = {imgs[i], true};
        }
        CHECK(g.images->replaceGeneration() == replace_before);

        d3d::VkQueueState& q = g.vk->universalQueue();
        std::vector<std::function<void()>> after;
        uint32_t splits = 0;
        {
            std::lock_guard ql(q.submit_mutex);
            VkCommandBuffer cb = g.vk->beginCommands(q);
            CHECK(cb != VK_NULL_HANDLE);

            d3d::VkBackend* vk = g.vk.get();
            d3d::VkImageCache::PrepareSplit split{};
            split.max_tasks_per_chunk = 3; // 4 images * 3 mips = 12 tasks -> 4 chunks (3 splits)
            split.max_bytes_per_chunk = 64ull << 20;
            split.allow_cpu_detile = allow_cpu_detile;
            split.split_cb = [&]() -> VkCommandBuffer {
                VkMemoryBarrier2 mb{};
                mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
                mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_2_HOST_BIT;
                mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT |
                                   VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT;

                VkDependencyInfo di{};
                di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                di.memoryBarrierCount = 1;
                di.pMemoryBarriers = &mb;

                vkCmdPipelineBarrier2(cb, &di);
                vkEndCommandBuffer(cb);

                const VkCommandBuffer piece = cb;
                VkCommandBuffer next = g.vk->beginCommands(q);
                if (next == VK_NULL_HANDLE)
                {
                    return VK_NULL_HANDLE;
                }
                g.vk->submit(q, std::span(&piece, 1), {}, {}, [vk, &q, piece] { vk->freeCommands(q, piece); });
                cb = next;
                vkCmdPipelineBarrier2(cb, &di);
                ++splits;
                return cb;
            };

            {
                std::lock_guard il(g.images->mutex());
                g.images->prepareBatch(cb, batch, &after, &split);
            }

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

            for (size_t i = 0; i < kImages; ++i)
            {
                auto out = g.vk->resolve(reinterpret_cast<uint64_t>(readbacks[i].get()), readback_bytes);
                CHECK(out.has_value());
                if (out)
                {
                    VkBufferImageCopy copies[2]{};
                    copies[0].bufferOffset = out->offset;
                    copies[0].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    copies[0].imageExtent = {128, 128, 1};

                    copies[1].bufferOffset = out->offset + level0_bytes;
                    copies[1].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 2, 0, 1};
                    copies[1].imageExtent = {32, 32, 1};

                    vkCmdCopyImageToBuffer(cb, imgs[i]->image, VK_IMAGE_LAYOUT_GENERAL, out->buffer, 2, copies);
                }
            }

            mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
            mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
            vkCmdPipelineBarrier2(cb, &di);
            vkEndCommandBuffer(cb);
            g.vk->submit(q, std::span(&cb, 1), {}, {}, [vk, &q, cb] { vk->freeCommands(q, cb); });
        }

        CHECK(splits == 3);
        CHECK(g.vk->waitSubmitted(q, 10'000'000'000ull));
        for (auto& fn : after)
        {
            fn();
        }

        for (size_t i = 0; i < kImages; ++i)
        {
            for (uint32_t y = 0; y < 128; ++y)
            {
                for (uint32_t x = 0; x < 128; ++x)
                {
                    uint32_t got = 0;
                    std::memcpy(&got, readbacks[i].get() + (size_t(y) * 128u + x) * 4u, 4);
                    const uint32_t want = static_cast<uint32_t>((i + 1) * 0x01000000u + (y << 8) + x);
                    if (got != want)
                    {
                        std::fprintf(stderr, "[FAIL] split prepareBatch (%s) img %zu mip 0 (%u,%u): got 0x%08X want 0x%08X\n",
                                     allow_cpu_detile ? "cpu" : "gpu", i, x, y, got, want);
                        ++g_failures;
                        goto done_verify;
                    }
                }
            }
            for (uint32_t y = 0; y < 32; ++y)
            {
                for (uint32_t x = 0; x < 32; ++x)
                {
                    uint32_t got = 0;
                    std::memcpy(&got, readbacks[i].get() + level0_bytes + (size_t(y) * 32u + x) * 4u, 4);
                    const uint32_t want = static_cast<uint32_t>((i + 1) * 0x11000000u + (y << 8) + x);
                    if (got != want)
                    {
                        std::fprintf(stderr, "[FAIL] split prepareBatch (%s) img %zu mip 2 (%u,%u): got 0x%08X want 0x%08X\n",
                                     allow_cpu_detile ? "cpu" : "gpu", i, x, y, got, want);
                        ++g_failures;
                        goto done_verify;
                    }
                }
            }
        }
    done_verify:
        for (size_t i = 0; i < kImages; ++i)
        {
            const uint64_t va = reinterpret_cast<uint64_t>(guests[i].get());
            {
                std::lock_guard il(g.images->mutex());
                g.images->forget(va, l->size);
            }
            g.vk->forget(va, tiled_bytes);
            g.vk->forget(reinterpret_cast<uint64_t>(readbacks[i].get()), readback_bytes);
            g.keep.push_back(std::move(guests[i]));
            g.keep.push_back(std::move(readbacks[i]));
        }
        CHECK(g.images->replaceGeneration() > replace_before);
        std::printf("[PASS] split prepareBatch (%s detile, %zu images across %u chunks)\n",
                    allow_cpu_detile ? "cpu" : "gpu", kImages, splits + 1);
    }

    // Target aliasing safety: acquiring a color target at the VA + extent of a live depth image must retire/replace
    // the depth image instead of returning a depth VkImage for a color RTV, and view() must reject mismatched usage.
    void checkTargetAliasingSafety(Gpu& g)
    {
        HostBlock mem = allocBlock(128u * 128u * 4u);
        const uint64_t va = reinterpret_cast<uint64_t>(mem.get());

        d3d::VkImageDesc depth_desc{};
        depth_desc.va = va;
        depth_desc.type = VK_IMAGE_TYPE_2D;
        depth_desc.format = VK_FORMAT_D32_SFLOAT;
        depth_desc.width = 128;
        depth_desc.height = 128;
        depth_desc.texel_bytes = 4;

        d3d::VkImageDesc color_desc{};
        color_desc.va = va;
        color_desc.type = VK_IMAGE_TYPE_2D;
        color_desc.format = VK_FORMAT_R8G8B8A8_UNORM;
        color_desc.width = 128;
        color_desc.height = 128;
        color_desc.texel_bytes = 4;

        std::lock_guard il(g.images->mutex());
        d3d::VkGuestImage* depth_img = g.images->acquire(depth_desc, d3d::ImageRole::target);
        CHECK(depth_img != nullptr);
        if (!depth_img)
        {
            return;
        }
        CHECK((depth_img->aspects & VK_IMAGE_ASPECT_DEPTH_BIT) != 0);

        // Sampling a depth target via a color format (e.g. R32_FLOAT SRV of D32_FLOAT) reuses the depth image,
        // and requesting COLOR_ATTACHMENT usage on that depth image must fail instead of returning a depth view.
        d3d::VkGuestImage* sampled_alias = g.images->acquire(color_desc, d3d::ImageRole::sampled);
        CHECK(sampled_alias == depth_img);
        const VkImageView bad_rtv = g.images->view(*depth_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                                                   VK_IMAGE_ASPECT_COLOR_BIT, {}, 0, 1, 0, 1,
                                                   VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
        CHECK(bad_rtv == VK_NULL_HANDLE);

        // Acquiring a color render target at the same VA + WxH must replace the depth image cleanly.
        // Pin retired images briefly so depth_img stays live and its handle/pointer cannot be recycled by malloc.
        g.images->pin();
        const VkImage depth_vk_image = depth_img->image;
        const uint64_t gen_before = g.images->replaceGeneration();
        d3d::VkGuestImage* color_img = g.images->acquire(color_desc, d3d::ImageRole::target);
        CHECK(color_img != nullptr && color_img != depth_img && color_img->image != depth_vk_image);
        g.images->unpin();
        if (color_img)
        {
            CHECK(color_img->aspects == VK_IMAGE_ASPECT_COLOR_BIT);
            CHECK(!color_img->zero_copy);
            const VkImageView good_rtv = g.images->view(*color_img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM,
                                                        VK_IMAGE_ASPECT_COLOR_BIT, {}, 0, 1, 0, 1,
                                                        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
            CHECK(good_rtv != VK_NULL_HANDLE);
        }

        uint64_t cur_gen = 0;
        std::vector<std::pair<uint64_t, uint64_t>> retired;
        CHECK(g.images->retiredImageRangesSince(gen_before, cur_gen, retired));
        CHECK(cur_gen > gen_before);
        CHECK(!retired.empty() && retired[0].first == va);

        g.images->forget(va, 128u * 128u * 4u);
        g.keep.push_back(std::move(mem));
        std::printf("[PASS] target aliasing safety (depth->color target replacement + usage check + retired range)\n");
    }

    // Zero-copy UMA dma-buf path (LINEAR, 64KB_S, 64KB_D): binds guest memfd pages directly via udmabuf +
    // VK_EXT_image_drm_format_modifier without shadow VRAM allocation, detiling, or write-tracking re-uploads,
    // and retires cleanly on mappingChanged().
    void checkZeroCopyDmaBuf(Gpu& g)
    {
        if (!g.vk->isIntegratedGpu() || !g.vk->isRadv() || !g.vk->imageDrmFormatModifier())
        {
            return;
        }
        const auto limits = ame::platform::vmDmabufLimits();
        if (limits.max_bytes < (1ull << 20))
        {
            return;
        }
        constexpr uint64_t kPage = 64 * 1024;
        constexpr uint64_t kSectionBytes = 1024 * 1024; // 1 MiB (16 x 64 KiB pages)
        const ame::platform::VmSectionHandle sec = ame::platform::vmSectionCreate(kSectionBytes);
        if (sec == ame::platform::kInvalidVmSection)
        {
            return;
        }
        void* placeholder = ame::platform::vmReservePlaceholder(kSectionBytes, kPage);
        if (!placeholder)
        {
            ame::platform::vmSectionClose(sec);
            return;
        }
        void* view = ame::platform::vmMapView(sec, 0, kSectionBytes, placeholder, ame::platform::VmPlacement::replace,
                                              ame::platform::VmProt::read | ame::platform::VmProt::write);
        if (!view)
        {
            ame::platform::vmReleasePlaceholder(placeholder, kSectionBytes);
            ame::platform::vmSectionClose(sec);
            return;
        }
        const uint64_t view_va = reinterpret_cast<uint64_t>(view);
        g.vk->setPageSource([sec, view_va](uint64_t va, size_t pages, d3d::VkHostPage* out) {
            if (va < view_va || va + pages * kPage > view_va + kSectionBytes)
            {
                return false;
            }
            for (size_t i = 0; i < pages; ++i)
            {
                const uint64_t off = (va - view_va) + i * kPage;
                out[i] = {va + i * kPage, sec, off};
            }
            return true;
        });

        struct ZcCase
        {
            const char* name;
            d3d::ResourceDesc desc;
            VkFormat fmt;
            uint32_t bpe;
        };
        const ZcCase zc_cases[] = {
            {"2D RGBA8 256x256 64KB_S (udmabuf)", tex(k2D, 256, 256, 1, 1, 28, k64KB_S), VK_FORMAT_R8G8B8A8_UNORM, 4},
            {"2D R16 128x128 x2 64KB_D (udmabuf)", tex(k2D, 128, 128, 2, 1, 56, k64KB_D), VK_FORMAT_R16_UNORM, 2},
            {"2D RGBA8 256x64 LINEAR (udmabuf)", tex(k2D, 256, 64, 1, 1, 28, xg::kSwizzleLinear),
             VK_FORMAT_R8G8B8A8_UNORM, 4},
        };
        // Minimal Vulkan 1.3 compute shader: out_val = texelFetch(u_tex, ivec2(7, 5), 0);
        // Samples the zero-copy udmabuf image strictly through VK_EXT_descriptor_buffer in a separate submission
        // (no vkCmd* references VkImage directly), catching missing RADV global_bo_list residency (GPUVM TCP fault).
        static constexpr uint32_t kFetchTexelSpv[] = {
            0x07230203u, 0x00010600u, 0x0008000Bu, 0x0000001Cu, 0x00000000u, 0x00020011u, 0x00000001u, 0x0006000Bu,
            0x00000001u, 0x4C534C47u, 0x6474732Eu, 0x3035342Eu, 0x00000000u, 0x0003000Eu, 0x00000000u, 0x00000001u,
            0x0007000Fu, 0x00000005u, 0x00000004u, 0x6E69616Du, 0x00000000u, 0x0000000Au, 0x0000000Fu, 0x00060010u,
            0x00000004u, 0x00000011u, 0x00000001u, 0x00000001u, 0x00000001u, 0x00030047u, 0x00000008u, 0x00000002u,
            0x00050048u, 0x00000008u, 0x00000000u, 0x00000023u, 0x00000000u, 0x00040047u, 0x0000000Au, 0x00000021u,
            0x00000001u, 0x00040047u, 0x0000000Au, 0x00000022u, 0x00000000u, 0x00040047u, 0x0000000Fu, 0x00000021u,
            0x00000000u, 0x00040047u, 0x0000000Fu, 0x00000022u, 0x00000000u, 0x00020013u, 0x00000002u, 0x00030021u,
            0x00000003u, 0x00000002u, 0x00030016u, 0x00000006u, 0x00000020u, 0x00040017u, 0x00000007u, 0x00000006u,
            0x00000004u, 0x0003001Eu, 0x00000008u, 0x00000007u, 0x00040020u, 0x00000009u, 0x0000000Cu, 0x00000008u,
            0x0004003Bu, 0x00000009u, 0x0000000Au, 0x0000000Cu, 0x00040015u, 0x0000000Bu, 0x00000020u, 0x00000001u,
            0x0004002Bu, 0x0000000Bu, 0x0000000Cu, 0x00000000u, 0x00090019u, 0x0000000Du, 0x00000006u, 0x00000001u,
            0x00000000u, 0x00000000u, 0x00000000u, 0x00000001u, 0x00000000u, 0x00040020u, 0x0000000Eu, 0x00000000u,
            0x0000000Du, 0x0004003Bu, 0x0000000Eu, 0x0000000Fu, 0x00000000u, 0x00040017u, 0x00000011u, 0x0000000Bu,
            0x00000002u, 0x0004002Bu, 0x0000000Bu, 0x00000012u, 0x00000007u, 0x0004002Bu, 0x0000000Bu, 0x00000013u,
            0x00000005u, 0x0005002Cu, 0x00000011u, 0x00000014u, 0x00000012u, 0x00000013u, 0x00040020u, 0x00000016u,
            0x0000000Cu, 0x00000007u, 0x00040015u, 0x00000018u, 0x00000020u, 0x00000000u, 0x00040017u, 0x00000019u,
            0x00000018u, 0x00000003u, 0x0004002Bu, 0x00000018u, 0x0000001Au, 0x00000001u, 0x0006002Cu, 0x00000019u,
            0x0000001Bu, 0x0000001Au, 0x0000001Au, 0x0000001Au, 0x00050036u, 0x00000002u, 0x00000004u, 0x00000000u,
            0x00000003u, 0x000200F8u, 0x00000005u, 0x0004003Du, 0x0000000Du, 0x00000010u, 0x0000000Fu, 0x0007005Fu,
            0x00000007u, 0x00000015u, 0x00000010u, 0x00000014u, 0x00000002u, 0x0000000Cu, 0x00050041u, 0x00000016u,
            0x00000017u, 0x0000000Au, 0x0000000Cu, 0x0003003Eu, 0x00000017u, 0x00000015u, 0x000100FDu, 0x00010038u,
        };
        VkDevice vkdev = g.vk->device();
        VkDescriptorSetLayoutBinding dsl_bindings[2]{};
        dsl_bindings[0] = {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        dsl_bindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo dsl_ci{};
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_ci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        dsl_ci.bindingCount = 2;
        dsl_ci.pBindings = dsl_bindings;
        VkDescriptorSetLayout fetch_dsl = VK_NULL_HANDLE;
        CHECK(vkCreateDescriptorSetLayout(vkdev, &dsl_ci, nullptr, &fetch_dsl) == VK_SUCCESS);
        VkPipelineLayoutCreateInfo pl_ci{};
        pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl_ci.setLayoutCount = 1;
        pl_ci.pSetLayouts = &fetch_dsl;
        VkPipelineLayout fetch_layout = VK_NULL_HANDLE;
        CHECK(vkCreatePipelineLayout(vkdev, &pl_ci, nullptr, &fetch_layout) == VK_SUCCESS);
        VkShaderCreateInfoEXT fetch_sci{};
        fetch_sci.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
        fetch_sci.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        fetch_sci.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
        fetch_sci.codeSize = sizeof(kFetchTexelSpv);
        fetch_sci.pCode = kFetchTexelSpv;
        fetch_sci.pName = "main";
        fetch_sci.setLayoutCount = 1;
        fetch_sci.pSetLayouts = &fetch_dsl;
        VkShaderEXT fetch_shader = VK_NULL_HANDLE;
        CHECK(g.vk->createShader(fetch_sci, 0, &fetch_shader) == VK_SUCCESS);
        VkDeviceSize fetch_set_size = 0, fetch_off0 = 0, fetch_off1 = 0;
        g.vk->vkGetDescriptorSetLayoutSizeEXT(vkdev, fetch_dsl, &fetch_set_size);
        g.vk->vkGetDescriptorSetLayoutBindingOffsetEXT(vkdev, fetch_dsl, 0, &fetch_off0);
        g.vk->vkGetDescriptorSetLayoutBindingOffsetEXT(vkdev, fetch_dsl, 1, &fetch_off1);
        d3d::VkDescriptorArena* fetch_arena = g.vk->acquireArena(fetch_set_size);
        CHECK(fetch_arena != nullptr);
        HostBlock fetch_out = allocBlock(kPage);
        auto fetch_out_gpu = g.vk->resolve(reinterpret_cast<uint64_t>(fetch_out.get()), kPage);
        CHECK(fetch_out_gpu.has_value());
        d3d::VkQueueState& q = g.vk->universalQueue();
        auto* bytes = static_cast<uint8_t*>(view);
        for (const auto& tc : zc_cases)
        {
            const d3d::TextureLayout* l = d3d::textureLayoutOf(tc.desc);
            CHECK(l != nullptr && l->size <= kSectionBytes);
            if (!l || l->size > kSectionBytes)
            {
                continue;
            }
            std::memset(bytes, 0, l->size);
            const uint32_t layers = tc.desc.depth_or_array_size;
            for (uint32_t layer = 0; layer < layers; ++layer)
            {
                for (uint32_t y = 0; y < tc.desc.height; ++y)
                {
                    for (uint32_t x = 0; x < tc.desc.width; ++x)
                    {
                        const uint64_t off = l->elementOffset(0, x, y, layer);
                        const uint32_t v = (layer + 1u) * 0x1000000u + (y << 8) + x;
                        std::memcpy(bytes + off, &v, tc.bpe);
                    }
                }
            }
            d3d::VkImageDesc want{};
            want.va = view_va;
            want.type = VK_IMAGE_TYPE_2D;
            want.format = tc.fmt;
            want.width = static_cast<uint32_t>(tc.desc.width);
            want.height = tc.desc.height;
            want.layers = layers;
            want.mips = 1;
            want.texel_bytes = tc.bpe;
            want.layout = l;

            const uint64_t detiled_before = g.images->detiledLevels();
            const uint64_t zc_before = g.images->zeroCopyImages();
            d3d::VkGuestImage* img = nullptr;
            {
                std::lock_guard il(g.images->mutex());
                img = g.images->acquire(want);
            }
            CHECK(img != nullptr && img->zero_copy);
            CHECK(g.images->zeroCopyImages() == zc_before + 1);
            if (!img)
            {
                continue;
            }
            const size_t rb_bytes = alignUp(uint64_t{want.width} * want.height * layers * tc.bpe, kPage);
            HostBlock rb = allocBlock(rb_bytes);
            auto out = g.vk->resolve(reinterpret_cast<uint64_t>(rb.get()), rb_bytes);
            CHECK(out.has_value());
            auto run_readback = [&] {
                std::vector<std::function<void()>> after;
                std::lock_guard il(g.images->mutex());
                {
                    std::lock_guard ql(q.submit_mutex);
                    VkCommandBuffer cb = g.vk->beginCommands(q);
                    g.images->prepare(cb, *img, true, &after);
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
                    VkBufferImageCopy r{};
                    r.bufferOffset = out->offset;
                    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers};
                    r.imageExtent = {want.width, want.height, 1};
                    vkCmdCopyImageToBuffer(cb, img->image, VK_IMAGE_LAYOUT_GENERAL, out->buffer, 1, &r);
                    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
                    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
                    vkCmdPipelineBarrier2(cb, &di);
                    vkEndCommandBuffer(cb);
                    d3d::VkBackend* vk = g.vk.get();
                    g.vk->submit(q, std::span(&cb, 1), {}, {}, [vk, &q, cb] { vk->freeCommands(q, cb); });
                }
                CHECK(g.vk->waitSubmitted(q, 10'000'000'000ull));
                for (auto& fn : after)
                {
                    fn();
                }
            };
            run_readback();
            CHECK(g.images->detiledLevels() == detiled_before);
            bool ok = true;
            for (uint32_t layer = 0; layer < layers && ok; ++layer)
            {
                for (uint32_t y = 0; y < want.height && ok; ++y)
                {
                    for (uint32_t x = 0; x < want.width; ++x)
                    {
                        uint32_t got = 0;
                        const size_t idx = (size_t(layer) * want.height * want.width + size_t(y) * want.width + x) * tc.bpe;
                        std::memcpy(&got, rb.get() + idx, tc.bpe);
                        const uint32_t mask = tc.bpe == 2 ? 0xFFFFu : 0xFFFFFFFFu;
                        const uint32_t exp = ((layer + 1u) * 0x1000000u + (y << 8) + x) & mask;
                        if (got != exp)
                        {
                            std::fprintf(stderr, "[FAIL] zero-copy %s (%u,%u,L%u): got 0x%X want 0x%X\n", tc.name, x, y,
                                         layer, got, exp);
                            ++g_failures;
                            ok = false;
                            break;
                        }
                    }
                }
            }
            // Live CPU write coherence: write a new texel directly into guest memory and read back without re-upload.
            const uint32_t new_val = tc.bpe == 2 ? 0xBEEFu : 0xDEADBEEFu;
            std::memcpy(bytes + l->elementOffset(0, 7, 5, 0), &new_val, tc.bpe);
            run_readback();
            uint32_t got_live = 0;
            std::memcpy(&got_live, rb.get() + (size_t(5) * want.width + 7) * tc.bpe, tc.bpe);
            CHECK(got_live == new_val);

            // Sample the zero-copy image strictly via VK_EXT_descriptor_buffer in a separate submission (no vkCmd*
            // touches img->image): verifies external BO residency in RADV global_bo_list without GPUVM faults.
            if (fetch_arena && fetch_out_gpu && fetch_shader != VK_NULL_HANDLE)
            {
                VkImageView sampled_view = VK_NULL_HANDLE;
                {
                    std::lock_guard il(g.images->mutex());
                    sampled_view = g.images->view(*img, VK_IMAGE_VIEW_TYPE_2D, tc.fmt, VK_IMAGE_ASPECT_COLOR_BIT, {}, 0,
                                                  1, 0, 1);
                }
                CHECK(sampled_view != VK_NULL_HANDLE);
                if (sampled_view != VK_NULL_HANDLE)
                {
                    std::memset(fetch_out.get(), 0, 16);
                    VkDescriptorImageInfo di{};
                    di.imageView = sampled_view;
                    di.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                    VkDescriptorGetInfoEXT gi0{};
                    gi0.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                    gi0.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
                    gi0.data.pSampledImage = &di;
                    g.vk->vkGetDescriptorEXT(vkdev, &gi0, g.vk->descriptorSizes().sampled_image,
                                             fetch_arena->mapped + fetch_off0);

                    VkDescriptorAddressInfoEXT bai{};
                    bai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                    bai.address = fetch_out_gpu->address;
                    bai.range = 16;
                    VkDescriptorGetInfoEXT gi1{};
                    gi1.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                    gi1.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    gi1.data.pStorageBuffer = &bai;
                    g.vk->vkGetDescriptorEXT(vkdev, &gi1, g.vk->descriptorSizes().storage_buffer,
                                             fetch_arena->mapped + fetch_off1);

                    {
                        std::lock_guard ql(q.submit_mutex);
                        VkCommandBuffer cb = g.vk->beginCommands(q);
                        VkDescriptorBufferBindingInfoEXT dbi{};
                        dbi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
                        dbi.address = fetch_arena->address;
                        dbi.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                                    VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
                        g.vk->vkCmdBindDescriptorBuffersEXT(cb, 1, &dbi);
                        const uint32_t buf_idx = 0;
                        const VkDeviceSize set_off = 0;
                        g.vk->vkCmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, fetch_layout, 0, 1,
                                                                 &buf_idx, &set_off);
                        const VkShaderStageFlagBits stage = VK_SHADER_STAGE_COMPUTE_BIT;
                        g.vk->vkCmdBindShadersEXT(cb, 1, &stage, &fetch_shader);
                        vkCmdDispatch(cb, 1, 1, 1);
                        VkMemoryBarrier2 mb{};
                        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
                        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                        mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                        mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
                        mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
                        VkDependencyInfo di_mb{};
                        di_mb.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                        di_mb.memoryBarrierCount = 1;
                        di_mb.pMemoryBarriers = &mb;
                        vkCmdPipelineBarrier2(cb, &di_mb);
                        vkEndCommandBuffer(cb);
                        d3d::VkBackend* vk = g.vk.get();
                        g.vk->submit(q, std::span(&cb, 1), {}, {}, [vk, &q, cb] { vk->freeCommands(q, cb); });
                    }
                    CHECK(g.vk->waitSubmitted(q, 10'000'000'000ull));
                    float fetched[4]{};
                    std::memcpy(fetched, fetch_out.get(), sizeof(fetched));
                    if (tc.bpe == 4)
                    {
                        const uint32_t packed =
                            (static_cast<uint32_t>(std::lround(fetched[0] * 255.0f)) & 0xFFu) |
                            ((static_cast<uint32_t>(std::lround(fetched[1] * 255.0f)) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(std::lround(fetched[2] * 255.0f)) & 0xFFu) << 16) |
                            ((static_cast<uint32_t>(std::lround(fetched[3] * 255.0f)) & 0xFFu) << 24);
                        CHECK(packed == new_val);
                    }
                    else
                    {
                        const uint32_t r16 = static_cast<uint32_t>(std::lround(fetched[0] * 65535.0f)) & 0xFFFFu;
                        CHECK(r16 == new_val);
                    }
                }
            }

            // mappingChanged() must retire a zero-copy image so a subsequent find() forces fresh page import.
            const uint64_t rep_before = g.images->replaceGeneration();
            g.images->mappingChanged(view_va, l->size);
            {
                std::lock_guard il(g.images->mutex());
                CHECK(g.images->find(view_va, want.width, want.height) == nullptr);
            }
            CHECK(g.images->replaceGeneration() > rep_before);
            g.vk->forget(reinterpret_cast<uint64_t>(rb.get()), rb_bytes);
            g.keep.push_back(std::move(rb));
            if (ok)
            {
                std::printf("[PASS] zero-copy %-38s mode %2u: bit-exact + live coherent + remap-safe\n", tc.name,
                            l->mip_levels[0].swizzle_mode);
            }
        }
        g.vk->waitIdle();
        if (fetch_arena)
        {
            g.vk->releaseArena(fetch_arena);
        }
        g.vk->forget(reinterpret_cast<uint64_t>(fetch_out.get()), kPage);
        g.keep.push_back(std::move(fetch_out));
        if (fetch_shader != VK_NULL_HANDLE)
        {
            g.vk->destroyShader(fetch_shader);
        }
        if (fetch_layout != VK_NULL_HANDLE)
        {
            vkDestroyPipelineLayout(vkdev, fetch_layout, nullptr);
        }
        if (fetch_dsl != VK_NULL_HANDLE)
        {
            vkDestroyDescriptorSetLayout(vkdev, fetch_dsl, nullptr);
        }
        g.vk->setPageSource({});
        ame::platform::vmUnmapView(view, kSectionBytes, true);
        ame::platform::vmReleasePlaceholder(placeholder, kSectionBytes);
        ame::platform::vmSectionClose(sec);
    }
} // namespace

int main(int argc, char** argv)
{
    if (!ame::platform::nativeExecAvailable())
    {
        std::printf("[SKIP] test_xg_detile requires native syscall dispatch\n");
        return 0;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::error_code ec;
    const std::filesystem::path ntdll_path = argc > 1 && argv[1] && argv[1][0] ? argv[1] : "";
    const std::filesystem::path system32 = ntdll_path.parent_path();
    if (ntdll_path.empty() || !std::filesystem::is_regular_file(ntdll_path, ec) ||
        !std::filesystem::is_regular_file(system32 / "xg_xs.dll", ec))
    {
        std::printf("[SKIP] pass sysroot/Windows/System32/ntdll.dll (with xg_xs.dll next to it)\n");
        return 0;
    }
    const std::filesystem::path volume_root = system32.parent_path().parent_path();
    const std::filesystem::path image_path(AME_SEH_WIN64_EXE);

    ame::nt::WindowsRuntime rt;
    if (!rt.initialize())
    {
        std::fprintf(stderr, "[FAIL] windows_runtime::initialize failed\n");
        return 1;
    }
    rt.filesystem().mountDrive('C', volume_root);
    rt.loader().setSysroot(volume_root);
    rt.filesystem().mountPath("C:\\Windows\\System32", system32);
    ame::nt::LdrTable::ProcessLaunchParams params{};
    params.image_path = "C:\\" + image_path.filename().string();
    params.command_line = params.image_path;
    params.current_directory = "C:\\";
    params.dll_path = "C:\\;C:\\Windows\\System32";
    rt.ldr().configureProcessParameters(params);

    std::string err;
    if (!rt.loadNtdll(ntdll_path, &err))
    {
        std::fprintf(stderr, "[FAIL] load_ntdll: %s\n", err.c_str());
        return 1;
    }
    auto* image = rt.loader().loadModule(image_path, {}, &err);
    if (!image)
    {
        std::fprintf(stderr, "[FAIL] load_module(%s): %s\n", image_path.string().c_str(), err.c_str());
        return 1;
    }
    rt.peb().image_base_address = image->base_va;
    if (!rt.bootstrapNtdll(image->base_va))
    {
        std::fprintf(stderr, "[FAIL] ntdll!LdrInitializeThunk bootstrap failed\n");
        return 1;
    }

    ame::xbox::HleEnvironment env{};
    env.memory = &rt.memory();
    env.resolve_guest_export = [&rt](std::string_view dll, std::string_view symbol) {
        return rt.findGuestExport(dll, symbol);
    };
    ame::xbox::hleConfigure(std::move(env));

    CHECK(d3d::textureLayoutOf(tex(k2D, 16, 16, 1, 1, 28)) != nullptr);
    const uint64_t create_fn = rt.findGuestExport("xg_xs.dll", "XGCreateTextureComputer");
    if (!create_fn)
    {
        std::fprintf(stderr, "[FAIL] d3d12_xs did not load xg_xs.dll\n");
        ame::xbox::hleShutdown();
        return 1;
    }

    // DXGI: 2 RGBA32F, 10 RGBA16F, 26 R11G11B10F, 28 RGBA8, 34 RG16F, 41 R32F, 56 R16, 61 R8, 71 BC1, 77 BC3, 98 BC7
    const TestCase cases[] = {
        {"2D RGBA8 512x512 4KB_S mips 10", tex(k2D, 512, 512, 1, 10, 28, k4KB_S)},
        {"2D RGBA8 300x200 x3 4KB_S mips 4", tex(k2D, 300, 200, 3, 4, 28, k4KB_S)},
        {"2D RGBA8 1920x1080 64KB_R_X RT", tex(k2D, 1920, 1080, 1, 1, 28, k64KB_R_X, kRT)},
        {"2D RGBA8 1000x700 RT (XG picks)", tex(k2D, 1000, 700, 1, 1, 28, ~0u, kRT)},
        {"2D RGBA16F 640x360 64KB_R_X RT", tex(k2D, 640, 360, 1, 1, 10, k64KB_R_X, kRT)},
        {"2D RGBA32F 256x256 64KB_R_X RT mips 3", tex(k2D, 256, 256, 1, 3, 2, k64KB_R_X, kRT)},
        {"2D RG16F 960x540 UAV mips 4", tex(k2D, 960, 540, 1, 4, 34, ~0u, kUAV)},
        {"2D RG16F 512x256 4KB_S_X UAV", tex(k2D, 512, 256, 1, 1, 34, k4KB_S_X, kUAV)},
        {"2D RGBA8 512x512 64KB_S_X mips 3", tex(k2D, 512, 512, 1, 3, 28, k64KB_S_X)},
        {"2D RGBA8 512x512 64KB_D_X", tex(k2D, 512, 512, 1, 1, 28, k64KB_D_X)},
        {"2D R8 640x360 64KB_S mips 5", tex(k2D, 640, 360, 1, 5, 61, k64KB_S)},
        {"2D R16 128x128 x2 64KB_D", tex(k2D, 128, 128, 2, 1, 56, k64KB_D)},
        {"2D RGBA32F 200x100 4KB_S", tex(k2D, 200, 100, 1, 1, 2, k4KB_S)},
        {"2D R8 96x64 4KB_D", tex(k2D, 96, 64, 1, 1, 61, k4KB_D)},
        {"2D R32F 64x64 4KB_S_X", tex(k2D, 64, 64, 1, 1, 41, k4KB_S_X)},
        {"2D RGBA8 40x24 256B_S", tex(k2D, 40, 24, 1, 1, 28, k256B_S)},
        {"2D BC1 1024x1024 mips 11 (XG picks)", tex(k2D, 1024, 1024, 1, 11, 71)},
        {"2D BC3 1000x600 4KB_S mips 10", tex(k2D, 1000, 600, 1, 10, 77, k4KB_S)},
        {"2D BC7 256x256 x6 4KB_S mips 9", tex(k2D, 256, 256, 6, 9, 98, k4KB_S)},
        {"2D BC1 2048x2048 64KB_S mips 3", tex(k2D, 2048, 2048, 1, 3, 71, k64KB_S)},
        {"2D RGBA8 300x200 x4 LINEAR mips 3", tex(k2D, 300, 200, 4, 3, 28, xg::kSwizzleLinear)},
        {"3D R11G11B10 160x90x68 (XG picks)", tex(k3D, 160, 90, 68, 1, 26)},
        {"3D RGBA16F 64x64x64 UAV mips 7", tex(k3D, 64, 64, 64, 7, 10, ~0u, kUAV)},
        {"3D RGBA8 128x64x32 64KB_R_X mips 2", tex(k3D, 128, 64, 32, 2, 28, k64KB_R_X)},
        {"3D R8 64x64x64 64KB_S", tex(k3D, 64, 64, 64, 1, 61, k64KB_S)},
        {"3D RGBA8 32x32x16 4KB_S mips 6", tex(k3D, 32, 32, 16, 6, 28, k4KB_S)},
        {"3D BC1 64x64x8 4KB_S mips 4", tex(k3D, 64, 64, 8, 4, 71, k4KB_S)},
    };
    for (const auto& tc : cases)
    {
        checkOffsets(create_fn, tc);
    }
    // What the title samples in the first-boot setup menus (AME_TEXTURE_LOG): Scaleform UI textures through its own
    // T#s (BC 4KB_S icons and artwork, a 64x64x32 R16 dither array, float4 gradient rows), lookup tables and
    // render-target inputs. DXGI: 53 R16_TYPELESS, 70 BC1_TYPELESS, 76 BC3_TYPELESS, 97 BC7_TYPELESS.
    const TestCase title_cases[] = {
        {"title BC1 12x44 4KB_S (Next glyph)", tex(k2D, 12, 44, 1, 1, 70, k4KB_S)},
        {"title BC3 32x64 4KB_S (d-pad arrow)", tex(k2D, 32, 64, 1, 1, 76, k4KB_S)},
        {"title BC3 64x64 4KB_S", tex(k2D, 64, 64, 1, 1, 76, k4KB_S)},
        {"title BC3 512x468 4KB_S", tex(k2D, 512, 468, 1, 1, 76, k4KB_S)},
        {"title BC3 512x512 4KB_S", tex(k2D, 512, 512, 1, 1, 76, k4KB_S)},
        {"title BC7 2048x1024 4KB_S (artwork)", tex(k2D, 2048, 1024, 1, 1, 97, k4KB_S)},
        {"title R16 64x64 x32 LINEAR (dither)", tex(k2D, 64, 64, 32, 1, 53, xg::kSwizzleLinear)},
        {"title RGBA32F 256x1 LINEAR (gradient)", tex(k2D, 256, 1, 1, 1, 2, xg::kSwizzleLinear)},
        {"title RGBA32F 2x2 256B_D", tex(k2D, 2, 2, 1, 1, 2, k256B_D)},
        {"title R32F 4096x1 1D LINEAR", tex(k1D, 4096, 1, 1, 1, 41, xg::kSwizzleLinear)},
        {"title R8 1920x1080 LINEAR", tex(k2D, 1920, 1080, 1, 1, 61, xg::kSwizzleLinear)},
        {"title RGBA16F 33x33x33 4KB_S", tex(k3D, 33, 33, 33, 1, 10, k4KB_S)},
    };
    for (const auto& tc : title_cases)
    {
        checkOffsets(create_fn, tc);
        checkTsharp(tc);
    }

    Gpu g{};
    d3d::VkConfig config{};
    if (const char* device = std::getenv("AME_VK_DEVICE"))
    {
        config.preferred_device = device;
    }
    g.vk = d3d::VkBackend::create(config, &err);
    if (!g.vk)
    {
        std::printf("[SKIP] GPU detile: no Vulkan device: %s\n", err.c_str());
    }
    else
    {
        std::printf("[INFO] GPU detile on %s\n", g.vk->deviceName().c_str());
        g.images = std::make_unique<d3d::VkImageCache>(*g.vk);
        for (const auto& tc : cases)
        {
            if (d3d::textureLayoutOf(tc.desc) && !d3d::textureLayoutOf(tc.desc)->linear())
            {
                checkDetile(create_fn, g, tc);
            }
        }
        for (const auto& tc : title_cases)
        {
            checkDetile(create_fn, g, tc);
        }
        // Throughput: a 64 MiB 4KB_S texture (title streaming sizes), plus 64KB_S multi-mip zero-copy check.
        checkDetile(create_fn, g, {"2D RGBA8 512x512 64KB_S mips 5", tex(k2D, 512, 512, 1, 5, 28, k64KB_S)});
        checkDetile(create_fn, g, {"2D RGBA8 4096x4096 4KB_S (timed)", tex(k2D, 4096, 4096, 1, 1, 28, k4KB_S)}, true);
        checkReupload(g);
        checkSplitPrepareBatch(g, false);
        checkSplitPrepareBatch(g, true);
        checkTargetAliasingSafety(g);
        checkZeroCopyDmaBuf(g);
        g.images.reset();
        g.vk->waitIdle();
    }

    ame::xbox::hleShutdown();
    if (g_failures)
    {
        std::fprintf(stderr, "[FAIL] %d check(s) failed\n", g_failures);
        return 1;
    }
    return 0;
}
