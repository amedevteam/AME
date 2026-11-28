// Console texture layouts through the real xg_xs.dll. Boots the vendored GameOS ntdll, lets d3d12_xs load
// xg_xs.dll itself, and checks every reported number against XG accessors: GetResourceSizeBytes,
// GetResourceBaseAlignmentBytes, GetMipLevelOffsetBytes and GetTexelElementOffsetBytes. Expectations are
// computed by xg_xs at run time. Also covers the D3D12 sizing rules and the GTA 6 resource whose 64 KiB-tile
// estimate overflowed the title GPU heap.
//
// Usage: test_xg_layout <sysroot/Windows/System32/ntdll.dll>. Skips without sysroot or native execution.

#include "nt/ldr.hpp"
#include "nt/runtime.hpp"
#include "platform/native_exec.hpp"
#include "xbox/d3d12/texture_layout.hpp"
#include "xbox/hle_registry.hpp"

#include <cinttypes>
#include <cstdio>
#include <filesystem>
#include <string>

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

    // One XGTextureAddressComputer, called through its method table.
    struct XgComputer
    {
        void* self{nullptr};

        uint64_t method(uint32_t slot) const { return (*static_cast<const uint64_t* const*>(self))[slot]; }
        uint64_t size() const { return callWin64<uint64_t>(method(xg::kComputerGetResourceSizeBytes), self); }
        uint64_t alignment() const
        {
            return callWin64<uint64_t>(method(xg::kComputerGetResourceBaseAlignmentBytes), self);
        }
        uint32_t plane{0};

        uint64_t mipOffset(uint32_t mip) const
        {
            return callWin64<uint64_t>(method(xg::kComputerGetMipLevelOffsetBytes), self, plane, mip);
        }
        uint64_t texelOffset(uint32_t mip, uint64_t x, uint32_t y, uint32_t z_or_slice) const
        {
            return callWin64<uint64_t>(method(xg::kComputerGetTexelElementOffsetBytes), self, plane, mip, x, y,
                                        z_or_slice, 0u, static_cast<uint32_t*>(nullptr));
        }
        ~XgComputer()
        {
            if (self)
            {
                callWin64<uint32_t>(method(xg::kComputerRelease), self);
            }
        }
    };

    constexpr uint64_t alignUp(uint64_t v, uint64_t a) noexcept
    {
        return (v + a - 1) / a * a;
    }

    struct NamedDesc
    {
        const char* name;
        d3d::ResourceDesc desc;
    };

    d3d::ResourceDesc tex(uint32_t dim, uint64_t w, uint32_t h, uint16_t depth_or_array, uint16_t mips, uint32_t format,
                           uint32_t flags = 0, uint32_t layout = 0, uint32_t samples = 1)
    {
        d3d::ResourceDesc d{};
        d.dimension = dim;
        d.width = w;
        d.height = h;
        d.depth_or_array_size = depth_or_array;
        d.mip_levels = mips;
        d.format = format;
        d.sample = {samples, 0};
        d.layout = layout;
        d.flags = flags;
        return d;
    }

    constexpr uint32_t k1D = d3d::kResourceDimensionTexture1D;
    constexpr uint32_t k2D = d3d::kResourceDimensionTexture2D;
    constexpr uint32_t k3D = d3d::kResourceDimensionTexture3D;
    constexpr uint32_t kRT = d3d::kResourceFlagAllowRenderTarget;
    constexpr uint32_t kDS = d3d::kResourceFlagAllowDepthStencil;
    constexpr uint32_t kUAV = d3d::kResourceFlagAllowUnorderedAccess;

    // Our layout against XG's accessors for one desc.
    void checkLayout(uint64_t create_fn, const NamedDesc& nd)
    {
        const d3d::TextureLayout* l = d3d::textureLayoutOf(nd.desc);
        if (!l)
        {
            std::fprintf(stderr, "[FAIL] %s: no layout\n", nd.name);
            ++g_failures;
            return;
        }
        XgComputer c{};
        const int32_t hr = callWin64<int32_t>(create_fn, &nd.desc, &c.self);
        CHECK(hr >= 0 && c.self);
        if (!c.self)
        {
            return;
        }
        c.plane = l->primary_plane;
        const int failures_before = g_failures;
        CHECK(l->size == c.size());
        CHECK(l->base_alignment == c.alignment());
        const uint32_t want_mips = nd.desc.mip_levels ? nd.desc.mip_levels : l->mips;
        CHECK(l->mips == want_mips);
        CHECK(l->bytes_per_element != 0);
        const bool volume = nd.desc.dimension == k3D;
        const uint32_t slices = volume ? 1u : nd.desc.depth_or_array_size;
        for (uint32_t m = 0; m < l->mips; ++m)
        {
            const d3d::TextureLayout::Mip& lm = l->mip_levels[m];
            if (lm.mip_tail)
            {
                continue; // tail mips share the tail's offset; their texels sit at MipTailOffsetElements
            }
            CHECK(lm.offset == c.mipOffset(m));
            CHECK(lm.offset == l->plane_offset + c.texelOffset(m, 0, 0, 0));
            for (uint32_t s = 1; s < slices; s += std::max(1u, slices / 3))
            {
                CHECK(lm.offset + s * l->array_slice_bytes == l->plane_offset + c.texelOffset(m, 0, 0, s));
            }
            if (lm.swizzle_mode == xg::kSwizzleLinear)
            {
                const uint32_t h = std::max(1u, nd.desc.height >> m);
                if (h > 1)
                {
                    CHECK(lm.offset + lm.pitch_bytes + l->bytes_per_element ==
                          l->plane_offset + c.texelOffset(m, 1, 1, 0));
                }
                if (volume && std::max(1u, uint32_t(nd.desc.depth_or_array_size) >> m) > 1)
                {
                    CHECK(lm.offset + lm.slice_2d_bytes == l->plane_offset + c.texelOffset(m, 0, 0, 1));
                }
            }
        }

        const d3d::ResourceFootprintInfo a = d3d::resourceAllocation(nd.desc);
        CHECK(a.layout == l);
        CHECK(a.alignment >= l->base_alignment);
        CHECK(a.alignment >= (nd.desc.sample.count > 1 ? 4u << 20 : 64u << 10));
        CHECK(a.size == alignUp(l->size, a.alignment));
        if (g_failures == failures_before)
        {
            std::printf("[PASS] %-34s size 0x%08" PRIX64 " align 0x%06" PRIX64 " mips %u planes %u/%u mode %u -> "
                        "D3D 0x%08" PRIX64 "/0x%06" PRIX64 "\n",
                        nd.name, l->size, l->base_alignment, l->mips, l->primary_plane, l->planes,
                        l->mip_levels[0].swizzle_mode,
                        a.size, a.alignment);
        }
    }

    void checkD3d12Rules()
    {
        // Buffers: a multiple of 64 KiB, independent of xg_xs.
        d3d::ResourceDesc buf{};
        buf.dimension = d3d::kResourceDimensionBuffer;
        buf.width = 100'000;
        buf.height = 1;
        buf.depth_or_array_size = 1;
        buf.mip_levels = 1;
        buf.sample = {1, 0};
        const auto b = d3d::resourceAllocation(buf);
        CHECK(b.size == 0x20000 && b.alignment == 0x10000 && !b.layout);

        // 4 KiB requests: honoured for a small sampled texture, refused for a render target or a large texture.
        auto small = tex(k2D, 64, 64, 1, 7, 28);
        small.alignment = 4096;
        const auto s = d3d::resourceAllocation(small);
        CHECK(s.layout && (s.layout->base_alignment > 4096 || s.alignment == 4096));
        auto small_rt = small;
        small_rt.flags = kRT;
        CHECK(d3d::resourceAllocation(small_rt).alignment >= 0x10000);
        auto big = tex(k2D, 2048, 2048, 1, 12, 71);
        big.alignment = 4096;
        CHECK(d3d::resourceAllocation(big).alignment >= 0x10000);

        // GetCopyableFootprints: 256-byte pitch and placement, BC rows are block rows.
        d3d::PlacedSubresourceFootprint fp[3]{};
        uint32_t rows[3]{};
        uint64_t row_bytes[3]{};
        uint64_t total = 0;
        d3d::copyableFootprints(tex(k2D, 100, 60, 1, 3, 28), 0, 3, 0, fp, rows, row_bytes, &total);
        CHECK(fp[0].offset == 0 && fp[0].footprint.row_pitch == 512 && rows[0] == 60 && row_bytes[0] == 400);
        CHECK(fp[1].offset == 512 * 60 && fp[1].footprint.width == 50 && fp[1].footprint.row_pitch == 256);
        CHECK(fp[2].offset == alignUp(fp[1].offset + 256 * 30, 256) && rows[2] == 15);
        CHECK(total == fp[2].offset + 256 * 14 + 25 * 4);
        d3d::copyableFootprints(tex(k2D, 256, 256, 1, 1, 71), 0, 1, 0, fp, rows, row_bytes, &total);
        CHECK(rows[0] == 64 && row_bytes[0] == 64 * 8 && fp[0].footprint.row_pitch == 512);
        std::printf("[PASS] D3D12 sizing rules: 64 KiB buffers, 4 KiB small-resource alignment, copyable footprints\n");
    }
} // namespace

int main(int argc, char** argv)
{
    if (!ame::platform::nativeExecAvailable())
    {
        std::printf("[SKIP] test_xg_layout requires native syscall dispatch\n");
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

    // A cache miss loads xg_xs.dll through kernelbase.
    CHECK(rt.findGuestExport("xg_xs.dll", "XGCreateTextureComputer") == 0);
    CHECK(d3d::textureLayoutOf(tex(k2D, 16, 16, 1, 1, 28)) != nullptr);
    const uint64_t create_fn = rt.findGuestExport("xg_xs.dll", "XGCreateTextureComputer");
    if (!create_fn)
    {
        std::fprintf(stderr, "[FAIL] d3d12_xs did not load xg_xs.dll\n");
        ame::xbox::hleShutdown();
        return 1;
    }
    std::printf("[PASS] xg_xs.dll loaded on the first layout query (XGCreateTextureComputer at 0x%016" PRIX64 ")\n",
                create_fn);

    const NamedDesc cases[] = {
        {"2D RGBA8 1920x1080 RT", tex(k2D, 1920, 1080, 1, 1, 28, kRT)},
        {"2D RGBA8 512x512 mips 10", tex(k2D, 512, 512, 1, 10, 28)},
        {"2D RGBA8 300x200 ROW_MAJOR", tex(k2D, 300, 200, 1, 1, 28, 0, 1)},
        {"2D RGBA8 300x200 x4 LINEAR mips 3", tex(k2D, 300, 200, 4, 3, 28, 0, xg::kLayoutSwizzleBase)},
        {"2D RGBA8 512x512 4KB_S mips 10", tex(k2D, 512, 512, 1, 10, 28, 0, xg::kLayoutSwizzleBase | 5)},
        {"2D RGBA8 1024x1024 64KB_R_X", tex(k2D, 1024, 1024, 1, 1, 28, kRT, xg::kLayoutSwizzleBase | 27)},
        {"2D BC1 1024x1024 mips 11", tex(k2D, 1024, 1024, 1, 11, 71)},
        {"2D BC3 1000x600 mips 10", tex(k2D, 1000, 600, 1, 10, 77)},
        {"2D BC7 256x256 x6 mips 9", tex(k2D, 256, 256, 6, 9, 98)},
        {"2D R8 64x64 x4", tex(k2D, 64, 64, 4, 1, 61)},
        {"2D RGBA16F 1280x720 4x MSAA RT", tex(k2D, 1280, 720, 1, 1, 10, kRT, 0, 4)},
        {"2D D32 1920x1080 DS", tex(k2D, 1920, 1080, 1, 1, 40, kDS)},
        {"2D D24S8 1280x720 DS", tex(k2D, 1280, 720, 1, 1, 45, kDS)},
        {"2D R32 typeless 1920x1080 DS", tex(k2D, 1920, 1080, 1, 1, 39, kDS)},
        {"2D RG16F 960x540 UAV mips 4", tex(k2D, 960, 540, 1, 4, 34, kUAV)},
        {"1D R32F 256", tex(k1D, 256, 1, 1, 1, 41)},
        {"3D R11G11B10 160x90x68", tex(k3D, 160, 90, 68, 1, 26)},
        {"3D R10G10B10A2 160x90x68", tex(k3D, 160, 90, 68, 1, 24)},
        {"3D R11G11B10 160x90x68 UAV", tex(k3D, 160, 90, 68, 1, 26, kUAV)},
        {"3D RGBA16F 64x64x64 UAV mips 7", tex(k3D, 64, 64, 64, 7, 10, kUAV)},
        {"3D RGBA8 32x32x32 LINEAR", tex(k3D, 32, 32, 32, 1, 28, 0, xg::kLayoutSwizzleBase)},
    };
    for (const auto& c : cases)
    {
        checkLayout(create_fn, c);
    }

    // The resource that overflowed GTA 6's GPU heap (game+0x2219650): the 64 KiB-tile estimate was 0x880000.
    for (const uint32_t format : {26u, 24u})
    {
        for (const uint32_t flags : {0u, kUAV})
        {
            const auto a = d3d::resourceAllocation(tex(k3D, 160, 90, 68, 1, format, flags));
            CHECK(a.layout && a.size < 0x880000);
            std::printf("[INFO] 3D 160x90x68 format %u flags 0x%X: 0x%" PRIX64 " bytes (estimate was 0x880000)\n",
                        format, flags, a.size);
        }
    }

    checkD3d12Rules();
    ame::xbox::hleShutdown();
    if (g_failures)
    {
        std::fprintf(stderr, "[FAIL] %d check(s) failed\n", g_failures);
        return 1;
    }
    return 0;
}
