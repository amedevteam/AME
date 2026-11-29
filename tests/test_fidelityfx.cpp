// FidelityFX API v2 HLE upscaler stub tests:
// - Opt-in gating via AME_UPSCALER (default native does not intercept or shadow the package DLL)
// - Export registration, synthesized PE image & package-directory VFS shadowing
// - Exact ABI queries (quality ratios, render resolutions, jitter phase count, Halton(2,3) jitter, versions, memory)
// - Context lifecycle, configure, noop dispatch, and passthrough D3D12 blit recording
// - End-to-end Vulkan passthrough blit execution (both graphics vkCmdBlitImage and compute shader fallback paths)

#include "common/pe_image.hpp"
#include "nt/memory_space.hpp"
#include "nt/vfs.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/fidelityfx.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox/hle_registry.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

namespace
{
    namespace ffx = ame::xbox::fidelityfx;
    namespace d3d = ame::xbox::d3d12;
    namespace slots = ame::xbox::d3d12::slots;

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

    bool nearFloat(float a, float b, float eps = 1e-5f) noexcept
    {
        return std::fabs(a - b) <= eps;
    }

    struct EnvGuard
    {
        std::string key;
        bool had_old{false};
        std::string old_val;

        explicit EnvGuard(const char* k) : key(k)
        {
            if (const char* v = std::getenv(k))
            {
                had_old = true;
                old_val = v;
            }
        }

        void set(const char* val) const
        {
            if (val)
            {
                setenv(key.c_str(), val, 1);
            }
            else
            {
                unsetenv(key.c_str());
            }
        }

        ~EnvGuard()
        {
            if (had_old)
            {
                setenv(key.c_str(), old_val.c_str(), 1);
            }
            else
            {
                unsetenv(key.c_str());
            }
        }
    };

    using PfnCreateContext = ffx::ReturnCode(AME_WINABI*)(void** context, ffx::ApiHeader* desc,
                                                          const ffx::AllocationCallbacks* mem_cb);
    using PfnDestroyContext = ffx::ReturnCode(AME_WINABI*)(void** context, const ffx::AllocationCallbacks* mem_cb);
    using PfnConfigure = ffx::ReturnCode(AME_WINABI*)(void** context, const ffx::ApiHeader* desc);
    using PfnQuery = ffx::ReturnCode(AME_WINABI*)(void** context, ffx::ApiHeader* desc);
    using PfnDispatch = ffx::ReturnCode(AME_WINABI*)(void** context, const ffx::ApiHeader* desc);

    struct FfxExports
    {
        PfnConfigure configure{nullptr};
        PfnCreateContext create_context{nullptr};
        PfnDestroyContext destroy_context{nullptr};
        PfnDispatch dispatch{nullptr};
        PfnQuery query{nullptr};
    };

    FfxExports resolveExports(const ame::xbox::HleRegistry& reg)
    {
        auto get = [&](const char* name, uint16_t ord) -> uint64_t {
            ame::pe::ImportSymbol by_name{};
            by_name.name = name;
            const uint64_t a = reg.resolve("amd_fidelityfx_loader_xbox.dll", by_name);
            ame::pe::ImportSymbol by_ord{};
            by_ord.by_ordinal = true;
            by_ord.ordinal = ord;
            const uint64_t b = reg.resolve("AMD_FIDELITYFX_LOADER_XBOX.DLL", by_ord);
            CHECK(a == b);
            return a;
        };
        FfxExports out{};
        out.configure = reinterpret_cast<PfnConfigure>(get("ffxConfigure", 1));
        out.create_context = reinterpret_cast<PfnCreateContext>(get("ffxCreateContext", 2));
        out.destroy_context = reinterpret_cast<PfnDestroyContext>(get("ffxDestroyContext", 3));
        out.dispatch = reinterpret_cast<PfnDispatch>(get("ffxDispatch", 4));
        out.query = reinterpret_cast<PfnQuery>(get("ffxQuery", 5));
        return out;
    }

    template <typename Fn>
    Fn vtableFn(void* obj, uint32_t slot) noexcept
    {
        const auto* vtbl = *reinterpret_cast<const uint64_t* const*>(obj);
        return reinterpret_cast<Fn>(vtbl[slot]);
    }

    template <class I>
    ame::xbox::Guid iidOf() noexcept
    {
        ame::xbox::Guid g{};
        static_assert(sizeof(g) == sizeof(I::kIid));
        std::memcpy(&g, I::kIid, sizeof(g));
        return g;
    }

    uint16_t floatToHalf(float v) noexcept
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        const uint32_t sign = (bits >> 16) & 0x8000u;
        const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
        const uint32_t mant = bits & 0x007FFFFFu;
        if (exp <= 0)
        {
            return static_cast<uint16_t>(sign);
        }
        if (exp >= 31)
        {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    }

    float halfToFloat(uint16_t h) noexcept
    {
        const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
        const uint32_t exp = (h >> 10) & 0x1Fu;
        const uint32_t mant = h & 0x03FFu;
        uint32_t bits = 0;
        if (exp == 0)
        {
            bits = sign;
        }
        else if (exp == 31)
        {
            bits = sign | 0x7F800000u | (mant << 13);
        }
        else
        {
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
        float out = 0.0f;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    }

    void testModeParsing()
    {
        CHECK(ffx::parseUpscalerMode("") == ffx::UpscalerMode::native);
        CHECK(ffx::parseUpscalerMode("native") == ffx::UpscalerMode::native);
        CHECK(ffx::parseUpscalerMode("  NATIVE  ") == ffx::UpscalerMode::native);
        CHECK(ffx::parseUpscalerMode("noop") == ffx::UpscalerMode::noop);
        CHECK(ffx::parseUpscalerMode("NoOp") == ffx::UpscalerMode::noop);
        CHECK(ffx::parseUpscalerMode("passthrough") == ffx::UpscalerMode::passthrough);
        CHECK(ffx::parseUpscalerMode("PASSTHROUGH") == ffx::UpscalerMode::passthrough);
        CHECK(!ffx::parseUpscalerMode("unknown_mode").has_value());

        EnvGuard guard("AME_UPSCALER");
        guard.set(nullptr);
        CHECK(ffx::upscalerModeFromEnv() == ffx::UpscalerMode::native);
        guard.set("invalid_value");
        CHECK(ffx::upscalerModeFromEnv() == ffx::UpscalerMode::native);
        guard.set("noop");
        CHECK(ffx::upscalerModeFromEnv() == ffx::UpscalerMode::noop);
        guard.set("passthrough");
        CHECK(ffx::upscalerModeFromEnv() == ffx::UpscalerMode::passthrough);
    }

    void testOptInRegistryAndVfsShadowing()
    {
        EnvGuard guard("AME_UPSCALER");

        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto tmp_root = std::filesystem::path(AME_TEST_SCRATCH_DIR) / ("vfs_shadow_" + std::to_string(stamp));
        std::error_code ec;
        std::filesystem::remove_all(tmp_root, ec);
        std::filesystem::create_directories(tmp_root / "pkg", ec);
        const auto disk_dll = tmp_root / "pkg" / "amd_fidelityfx_loader_xbox.dll";
        {
            std::ofstream f(disk_dll, std::ios::binary);
            f.write("DISK_PLACEHOLDER", 16);
        }

        // Default (unset) and explicit "native" must NOT intercept amd_fidelityfx_loader_xbox.dll.
        for (const char* val : {static_cast<const char*>(nullptr), "native"})
        {
            guard.set(val);
            ame::xbox::HleRegistry reg;
            CHECK(!reg.handlesDll("amd_fidelityfx_loader_xbox.dll"));
            CHECK(!reg.handlesDll("AMD_FIDELITYFX_LOADER_XBOX.DLL"));
            ame::pe::ImportSymbol sym{};
            sym.name = "ffxCreateContext";
            CHECK(reg.resolve("amd_fidelityfx_loader_xbox.dll", sym) == 0);

            ame::nt::Vfs fs;
            fs.mountDrive('G', tmp_root / "pkg");
            std::string err;
            CHECK(reg.installGuestImages(fs, "C:\\Windows\\System32", {}, &err) > 0);
            const auto sys_res = fs.resolve("C:\\Windows\\System32\\amd_fidelityfx_loader_xbox.dll");
            CHECK(!sys_res || !sys_res->exists);
            const auto pkg_res = fs.resolve("G:\\amd_fidelityfx_loader_xbox.dll");
            CHECK(pkg_res && pkg_res->exists && pkg_res->host_path == disk_dll);
        }

        // Opt-in modes intercept all 5 exports and shadow G:\amd_fidelityfx_loader_xbox.dll in VFS.
        for (const char* mode : {"noop", "passthrough"})
        {
            guard.set(mode);
            ame::xbox::HleRegistry reg;
            CHECK(reg.handlesDll("amd_fidelityfx_loader_xbox.dll"));
            const FfxExports fns = resolveExports(reg);
            CHECK(fns.configure != nullptr);
            CHECK(fns.create_context != nullptr);
            CHECK(fns.destroy_context != nullptr);
            CHECK(fns.dispatch != nullptr);
            CHECK(fns.query != nullptr);

            ame::nt::Vfs fs;
            fs.mountDrive('G', tmp_root / "pkg");
            std::string err;
            CHECK(reg.installGuestImages(fs, "C:\\Windows\\System32", {}, &err) > 0);

            const auto sys_res = fs.resolve("C:\\Windows\\System32\\amd_fidelityfx_loader_xbox.dll");
            const auto pkg_res = fs.resolve("G:\\amd_fidelityfx_loader_xbox.dll");
            CHECK(sys_res && sys_res->exists);
            CHECK(pkg_res && pkg_res->exists);
            CHECK(pkg_res->host_path != disk_dll);
            CHECK(pkg_res->host_path == sys_res->host_path);

            auto img = ame::pe::Image::loadFile(pkg_res->host_path, &err);
            CHECK(img.has_value());
            if (img)
            {
                CHECK(img->findExport("ffxConfigure").has_value());
                CHECK(img->findExport("ffxCreateContext").has_value());
                CHECK(img->findExport("ffxDestroyContext").has_value());
                CHECK(img->findExport("ffxDispatch").has_value());
                CHECK(img->findExport("ffxQuery").has_value());
                CHECK(img->findExportOrdinal(2).has_value());
            }
        }

        std::filesystem::remove_all(tmp_root, ec);
    }

    void testMathAndQueries()
    {
        EnvGuard guard("AME_UPSCALER");
        guard.set("noop");
        ame::xbox::HleRegistry reg;
        const FfxExports fns = resolveExports(reg);

        // Upscale ratios from quality mode (null context).
        const float expected_ratios[] = {1.0f, 1.5f, 1.7f, 2.0f, 3.0f};
        for (uint32_t m = 0; m < 5; ++m)
        {
            float ratio = -1.0f;
            ffx::QueryDescUpscaleGetUpscaleRatioFromQualityMode q{};
            q.header.type = ffx::kDescTypeQueryUpscaleRatioFromQualityMode;
            q.quality_mode = m;
            q.out_upscale_ratio = &ratio;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnOk);
            CHECK(nearFloat(ratio, expected_ratios[m]));
        }
        {
            float ratio = 42.0f;
            ffx::QueryDescUpscaleGetUpscaleRatioFromQualityMode q{};
            q.header.type = ffx::kDescTypeQueryUpscaleRatioFromQualityMode;
            q.quality_mode = 99u;
            q.out_upscale_ratio = &ratio;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnOk);
            CHECK(nearFloat(ratio, 0.0f));
        }

        // Render resolution from quality mode.
        struct ResCase
        {
            uint32_t dw, dh, mode, rw, rh;
        };
        const ResCase cases[] = {
            {3840, 2160, ffx::kQualityModeNativeAa, 3840, 2160},
            {3840, 2160, ffx::kQualityModeQuality, 2560, 1440},
            {3840, 2160, ffx::kQualityModeBalanced, 2258, 1270},
            {3840, 2160, ffx::kQualityModePerformance, 1920, 1080},
            {3840, 2160, ffx::kQualityModeUltraPerformance, 1280, 720},
            {1920, 1080, ffx::kQualityModeQuality, 1280, 720},
        };
        for (const ResCase& tc : cases)
        {
            uint32_t rw = 0, rh = 0;
            ffx::QueryDescUpscaleGetRenderResolutionFromQualityMode q{};
            q.header.type = ffx::kDescTypeQueryUpscaleRenderResolutionFromQualityMode;
            q.display_width = tc.dw;
            q.display_height = tc.dh;
            q.quality_mode = tc.mode;
            q.out_render_width = &rw;
            q.out_render_height = &rh;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnOk);
            CHECK(rw == tc.rw && rh == tc.rh);
        }
        {
            uint32_t rw = 123, rh = 456;
            ffx::QueryDescUpscaleGetRenderResolutionFromQualityMode q{};
            q.header.type = ffx::kDescTypeQueryUpscaleRenderResolutionFromQualityMode;
            q.display_width = 1920;
            q.display_height = 1080;
            q.quality_mode = 42u;
            q.out_render_width = &rw;
            q.out_render_height = &rh;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnErrorParameter);
            CHECK(rw == 0 && rh == 0);
        }

        // Jitter phase count.
        struct PhaseCase
        {
            uint32_t rw, dw;
            int32_t expected;
        };
        const PhaseCase phase_cases[] = {
            {1920, 1920, 8},
            {1280, 1920, 18},
            {1129, 1920, 23},
            {960, 1920, 32},
            {640, 1920, 72},
        };
        for (const PhaseCase& pc : phase_cases)
        {
            int32_t count = -1;
            ffx::QueryDescUpscaleGetJitterPhaseCount q{};
            q.header.type = ffx::kDescTypeQueryUpscaleJitterPhaseCount;
            q.render_width = pc.rw;
            q.display_width = pc.dw;
            q.out_phase_count = &count;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnOk);
            CHECK(count == pc.expected);
        }
        {
            int32_t count = 99;
            ffx::QueryDescUpscaleGetJitterPhaseCount q{};
            q.header.type = ffx::kDescTypeQueryUpscaleJitterPhaseCount;
            q.render_width = 0;
            q.display_width = 1920;
            q.out_phase_count = &count;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnErrorParameter);
            CHECK(count == 0);
        }

        // Halton(2, 3) jitter offsets.
        const float exp_x[] = {0.0f, -0.25f, 0.25f, -0.375f};
        const float exp_y[] = {1.0f / 3.0f - 0.5f, 2.0f / 3.0f - 0.5f, 1.0f / 9.0f - 0.5f, 4.0f / 9.0f - 0.5f};
        for (int32_t i = 0; i < 4; ++i)
        {
            float jx = 0.0f, jy = 0.0f;
            ffx::QueryDescUpscaleGetJitterOffset q{};
            q.header.type = ffx::kDescTypeQueryUpscaleJitterOffset;
            q.index = i;
            q.phase_count = 18;
            q.out_x = &jx;
            q.out_y = &jy;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnOk);
            CHECK(nearFloat(jx, exp_x[i]));
            CHECK(nearFloat(jy, exp_y[i]));
            CHECK(!(nearFloat(jx, 0.0f) && nearFloat(jy, 0.0f)));
        }
        // Wrap-around: index == phase_count matches index == 0.
        {
            float jx0 = 0.0f, jy0 = 0.0f, jx18 = 0.0f, jy18 = 0.0f;
            ffx::QueryDescUpscaleGetJitterOffset q{};
            q.header.type = ffx::kDescTypeQueryUpscaleJitterOffset;
            q.phase_count = 18;
            q.index = 0;
            q.out_x = &jx0;
            q.out_y = &jy0;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnOk);
            q.index = 18;
            q.out_x = &jx18;
            q.out_y = &jy18;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnOk);
            CHECK(nearFloat(jx0, jx18) && nearFloat(jy0, jy18));
        }
        // Invalid phase_count <= 0.
        {
            float jx = 1.0f, jy = 1.0f;
            ffx::QueryDescUpscaleGetJitterOffset q{};
            q.header.type = ffx::kDescTypeQueryUpscaleJitterOffset;
            q.index = 0;
            q.phase_count = 0;
            q.out_x = &jx;
            q.out_y = &jy;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnErrorParameter);
            CHECK(nearFloat(jx, 0.0f) && nearFloat(jy, 0.0f));
        }

        // Version enumeration (null context).
        {
            uint64_t count = 0;
            ffx::QueryDescGetVersions q{};
            q.header.type = ffx::kDescTypeQueryGetVersions;
            q.create_desc_type = ffx::kDescTypeCreateUpscale;
            q.output_count = &count;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnOk);
            CHECK(count == 1u);

            uint64_t ver_id = 0;
            const char* ver_name = nullptr;
            q.version_ids = &ver_id;
            q.version_names = &ver_name;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnOk);
            CHECK(count == 1u && ver_id != 0u && ver_name != nullptr);
            CHECK(std::strncmp(ver_name, "4.1.1", 5) == 0);

            // Non-upscale effect reports 0 versions.
            uint64_t other_count = 4;
            q.create_desc_type = 0x00020000ULL;
            q.output_count = &other_count;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnOk);
            CHECK(other_count == 0u);
        }

        // GPU memory usage V2 & resource requirements (null context).
        {
            ffx::EffectMemoryUsage mem{999, 888};
            ffx::QueryDescUpscaleGetGpuMemoryUsageV2 q{};
            q.header.type = ffx::kDescTypeQueryUpscaleGpuMemoryUsageV2;
            q.max_render_size = {1280, 720};
            q.max_upscale_size = {1920, 1080};
            q.gpu_memory_usage_upscaler = &mem;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnOk);
            CHECK(mem.total_usage_in_bytes == 0u && mem.aliasable_usage_in_bytes == 0u);
        }
        {
            ffx::QueryDescUpscaleGetResourceRequirements q{};
            q.header.type = ffx::kDescTypeQueryUpscaleResourceRequirements;
            CHECK(fns.query(nullptr, &q.header) == ffx::kReturnOk);
            CHECK((q.required_resources & ffx::kQueryResourceInputColor) != 0u);
        }

        // Unknown query type.
        {
            ffx::ApiHeader bogus{0xDEADBEEFULL, nullptr};
            CHECK(fns.query(nullptr, &bogus) == ffx::kReturnErrorUnknownDescType);
        }
    }

    void testLifecycleConfigureAndNoopDispatch()
    {
        EnvGuard guard("AME_UPSCALER");
        guard.set("noop");
        ame::xbox::HleRegistry reg;
        const FfxExports fns = resolveExports(reg);

        int fake_device = 1;
        // Verify DX12 (0x00000002), Xbox legacy (0x01000002), and Xbox (0x02000002) backend descs all work.
        for (uint64_t backend_type :
             {ffx::kDescTypeBackendDx12, ffx::kDescTypeBackendXboxLegacy, ffx::kDescTypeBackendXbox})
        {
            ffx::CreateBackendDesc backend{};
            backend.header.type = backend_type;
            backend.device = &fake_device;

            ffx::OverrideVersionDesc ver_override{};
            ver_override.header.type = ffx::kDescTypeOverrideVersion;
            ver_override.version_id = 0x414D450004010101ULL;
            backend.header.next = &ver_override.header;

            ffx::CreateContextDescUpscale create{};
            create.header.type = ffx::kDescTypeCreateUpscale;
            create.header.next = &backend.header;
            create.flags = 1u;
            create.max_render_size = {1280, 720};
            create.max_upscale_size = {1920, 1080};

            void* ctx = nullptr;
            CHECK(fns.create_context(&ctx, &create.header, nullptr) == ffx::kReturnOk);
            CHECK(ctx != nullptr);

            // Provider version query on live context.
            ffx::QueryGetProviderVersion pv{};
            pv.header.type = ffx::kDescTypeQueryGetProviderVersion;
            CHECK(fns.query(&ctx, &pv.header) == ffx::kReturnOk);
            CHECK(pv.version_id != 0u && pv.version_name != nullptr);

            // GPU memory usage query on live context.
            ffx::EffectMemoryUsage mem{123, 456};
            ffx::QueryDescUpscaleGetGpuMemoryUsage mq{};
            mq.header.type = ffx::kDescTypeQueryUpscaleGpuMemoryUsage;
            mq.gpu_memory_usage_upscaler = &mem;
            CHECK(fns.query(&ctx, &mq.header) == ffx::kReturnOk);
            CHECK(mem.total_usage_in_bytes == 0u && mem.aliasable_usage_in_bytes == 0u);

            // Configure global debug (both null and live context) & key-value.
            ffx::ConfigureDescGlobalDebug dbg{};
            dbg.header.type = ffx::kDescTypeConfigureGlobalDebug;
            dbg.debug_level = 2u;
            CHECK(fns.configure(nullptr, &dbg.header) == ffx::kReturnOk);
            CHECK(fns.configure(&ctx, &dbg.header) == ffx::kReturnOk);

            float velocity = 0.5f;
            ffx::ConfigureDescUpscaleKeyValue kv{};
            kv.header.type = ffx::kDescTypeConfigureUpscaleKeyValue;
            kv.key = 0u;
            kv.ptr = &velocity;
            CHECK(fns.configure(&ctx, &kv.header) == ffx::kReturnOk);
            CHECK(fns.configure(nullptr, &kv.header) == ffx::kReturnErrorParameter);

            // Dispatch in noop mode: validate missing pointers fail, valid pointers succeed.
            int fake_cl = 1, fake_color = 2, fake_out = 3;
            ffx::DispatchDescUpscale disp{};
            disp.header.type = ffx::kDescTypeDispatchUpscale;
            CHECK(fns.dispatch(&ctx, &disp.header) == ffx::kReturnErrorParameter);
            disp.command_list = &fake_cl;
            disp.color.resource = &fake_color;
            disp.output.resource = &fake_out;
            disp.render_size = {1280, 720};
            disp.upscale_size = {1920, 0}; // invalid partial upscale size
            CHECK(fns.dispatch(&ctx, &disp.header) == ffx::kReturnErrorParameter);
            disp.upscale_size = {1920, 1080};
            CHECK(fns.dispatch(&ctx, &disp.header) == ffx::kReturnOk);

            // Reactive mask dispatch succeeds as no-op.
            ffx::DispatchDescUpscaleGenerateReactiveMask react{};
            react.header.type = ffx::kDescTypeDispatchUpscaleGenerateReactiveMask;
            react.command_list = &fake_cl;
            CHECK(fns.dispatch(&ctx, &react.header) == ffx::kReturnOk);

            // Destroy and reject double-destroy.
            CHECK(fns.destroy_context(&ctx, nullptr) == ffx::kReturnOk);
            CHECK(ctx == nullptr);
            CHECK(fns.destroy_context(&ctx, nullptr) == ffx::kReturnErrorParameter);
        }

        // Null device in backend desc must fail.
        {
            ffx::CreateBackendDesc backend{};
            backend.header.type = ffx::kDescTypeBackendXboxLegacy;
            backend.device = nullptr;
            ffx::CreateContextDescUpscale create{};
            create.header.type = ffx::kDescTypeCreateUpscale;
            create.header.next = &backend.header;
            void* ctx = nullptr;
            CHECK(fns.create_context(&ctx, &create.header, nullptr) == ffx::kReturnErrorParameter);
            CHECK(ctx == nullptr);
        }
    }

    void testPassthroughRecording()
    {
        EnvGuard guard("AME_UPSCALER");
        guard.set("passthrough");
        ame::xbox::HleRegistry reg;
        const FfxExports fns = resolveExports(reg);

        int fake_device = 1;
        ffx::CreateBackendDesc backend{};
        backend.header.type = ffx::kDescTypeBackendXboxLegacy;
        backend.device = &fake_device;

        ffx::CreateContextDescUpscale create{};
        create.header.type = ffx::kDescTypeCreateUpscale;
        create.header.next = &backend.header;
        create.max_render_size = {1280, 720};
        create.max_upscale_size = {1920, 1080};

        void* ctx = nullptr;
        CHECK(fns.create_context(&ctx, &create.header, nullptr) == ffx::kReturnOk);

        // Set up real d3d12_xs guest objects (no Vulkan device required to verify command recording).
        d3d::CommandListObj cl{};
        d3d::initObject(cl, nullptr, reinterpret_cast<uint64_t>(d3d::commandListTable()));
        cl.open = true;

        d3d::ResourceObj src_res{};
        d3d::initObject(src_res, nullptr, reinterpret_cast<uint64_t>(d3d::resourceTable()));
        src_res.va = 0x10000000ULL;
        src_res.desc.dimension = d3d::kResourceDimensionTexture2D;
        src_res.desc.width = 1280;
        src_res.desc.height = 720;
        src_res.desc.depth_or_array_size = 1;
        src_res.desc.mip_levels = 1;
        src_res.desc.format = 28u; // R8G8B8A8_UNORM
        src_res.desc.sample = {1, 0};

        d3d::ResourceObj dst_res{};
        d3d::initObject(dst_res, nullptr, reinterpret_cast<uint64_t>(d3d::resourceTable()));
        dst_res.va = 0x20000000ULL;
        dst_res.desc.dimension = d3d::kResourceDimensionTexture2D;
        dst_res.desc.width = 1920;
        dst_res.desc.height = 1080;
        dst_res.desc.depth_or_array_size = 1;
        dst_res.desc.mip_levels = 1;
        dst_res.desc.format = 9u; // R16G16B16A16_TYPELESS
        dst_res.desc.sample = {1, 0};

        ffx::DispatchDescUpscale disp{};
        disp.header.type = ffx::kDescTypeDispatchUpscale;
        disp.command_list = &cl;
        disp.color.resource = &src_res;
        disp.color.description.format = 10u; // FFX_API_SURFACE_FORMAT_R8G8B8A8_UNORM
        disp.output.resource = &dst_res;
        disp.output.description.format = 4u; // FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT
        disp.render_size = {960, 540};
        disp.upscale_size = {0, 0}; // must default to create.max_upscale_size (1920x1080)

        CHECK(fns.dispatch(&ctx, &disp.header) == ffx::kReturnOk);
        CHECK(cl.stream->commands.size() == 1u);
        if (cl.stream->commands.size() == 1u)
        {
            const d3d::RecordedCommand& cmd = cl.stream->commands[0];
            CHECK(cmd.op == d3d::RecordedCommand::Kind::blit_texture);
            CHECK(cmd.data_offset + sizeof(d3d::TextureBlitPayload) <= cl.stream->data.size());
            d3d::TextureBlitPayload p{};
            std::memcpy(&p, cl.stream->data.data() + cmd.data_offset, sizeof(p));
            CHECK(p.src_va == src_res.va);
            CHECK(p.dst_va == dst_res.va);
            CHECK(p.src_width == 960u && p.src_height == 540u);
            CHECK(p.dst_width == 1920u && p.dst_height == 1080u);
            CHECK(p.src_dxgi_format == 28u);
            CHECK(p.dst_dxgi_format == 10u); // DXGI_FORMAT_R16G16B16A16_FLOAT
        }

        // Closed command list must fail cleanly without recording.
        cl.open = false;
        CHECK(fns.dispatch(&ctx, &disp.header) == ffx::kReturnErrorRuntimeError);
        CHECK(cl.stream->commands.size() == 1u);

        // Non-COM pointer must fail cleanly without crashing.
        int bogus = 0;
        disp.command_list = &bogus;
        CHECK(fns.dispatch(&ctx, &disp.header) == ffx::kReturnErrorRuntimeError);

        CHECK(fns.destroy_context(&ctx, nullptr) == ffx::kReturnOk);
    }

    // End-to-end Vulkan verification of passthrough blit (vkCmdBlitImage + compute fallback).
    void testPassthroughVulkanExecution()
    {
        ame::nt::MemorySpace mem;
        ame::xbox::HleEnvironment env{};
        env.memory = &mem;
        ame::xbox::hleConfigure(std::move(env));

        d3d::XboxCreateDeviceParameters dev_params{};
        dev_params.version = 1u;
        const auto iid_dev = iidOf<slots::ID3D12Device11>();
        void* raw_dev = nullptr;
        if (d3d::d3d12XboxCreateDevice(nullptr, &dev_params, &iid_dev, &raw_dev) != ame::xbox::kHrOk || !raw_dev)
        {
            std::printf("[INFO] Skipping Vulkan passthrough execution test (no usable Vulkan device)\n");
            return;
        }
        auto* dev = static_cast<d3d::Device*>(raw_dev);

        EnvGuard guard("AME_UPSCALER");
        guard.set("passthrough");
        ame::xbox::HleRegistry reg;
        const FfxExports fns = resolveExports(reg);

        using FnCreateQueue = ame::xbox::Hresult(AME_WINABI*)(void*, const d3d::CommandQueueDesc*,
                                                              const ame::xbox::Guid*, void**);
        using FnCreateAlloc = ame::xbox::Hresult(AME_WINABI*)(void*, uint32_t, const ame::xbox::Guid*, void**);
        using FnCreateList = ame::xbox::Hresult(AME_WINABI*)(void*, uint32_t, uint32_t, void*, void*,
                                                             const ame::xbox::Guid*, void**);
        using FnCreateCommitted = ame::xbox::Hresult(AME_WINABI*)(void*, const d3d::HeapProperties*, uint32_t,
                                                                  const d3d::ResourceDesc*, uint32_t, const void*,
                                                                  const ame::xbox::Guid*, void**);
        using FnMap = ame::xbox::Hresult(AME_WINABI*)(void*, uint32_t, const void*, void**);
        using FnUnmap = void(AME_WINABI*)(void*, uint32_t, const void*);
        using FnCopyTex = void(AME_WINABI*)(void*, const d3d::TextureCopyLocation*, uint32_t, uint32_t, uint32_t,
                                            const d3d::TextureCopyLocation*, const d3d::Box*);
        using FnClose = ame::xbox::Hresult(AME_WINABI*)(void*);
        using FnExec = void(AME_WINABI*)(void*, uint32_t, void* const*);
        using FnRelease = uint32_t(AME_WINABI*)(void*);

        auto create_buf = [&](uint64_t bytes) -> void* {
            d3d::HeapProperties hp{2u, 0, 0, 1, 1}; // UPLOAD/READBACK compatible on UMA
            d3d::ResourceDesc rd{};
            rd.dimension = d3d::kResourceDimensionBuffer;
            rd.width = bytes;
            rd.height = 1;
            rd.depth_or_array_size = 1;
            rd.mip_levels = 1;
            rd.format = 0;
            rd.sample = {1, 0};
            rd.layout = 1; // ROW_MAJOR
            void* res = nullptr;
            const auto iid = iidOf<slots::ID3D12Resource>();
            const auto hr = vtableFn<FnCreateCommitted>(dev, slots::ID3D12Device::CreateCommittedResource)(
                dev, &hp, 0, &rd, 0, nullptr, &iid, &res);
            CHECK(hr == ame::xbox::kHrOk && res != nullptr);
            return res;
        };

        auto create_tex = [&](uint32_t w, uint32_t h, uint32_t dxgi_fmt) -> void* {
            d3d::HeapProperties hp{1u, 0, 0, 1, 1};
            d3d::ResourceDesc rd{};
            rd.dimension = d3d::kResourceDimensionTexture2D;
            rd.width = w;
            rd.height = h;
            rd.depth_or_array_size = 1;
            rd.mip_levels = 1;
            rd.format = dxgi_fmt;
            rd.sample = {1, 0};
            rd.flags = d3d::kResourceFlagAllowUnorderedAccess | d3d::kResourceFlagAllowRenderTarget;
            void* res = nullptr;
            const auto iid = iidOf<slots::ID3D12Resource>();
            const auto hr = vtableFn<FnCreateCommitted>(dev, slots::ID3D12Device::CreateCommittedResource)(
                dev, &hp, 0, &rd, 0, nullptr, &iid, &res);
            CHECK(hr == ame::xbox::kHrOk && res != nullptr);
            return res;
        };

        std::vector<void*> deferred_release;

        // 1) Graphics queue path (vkCmdBlitImage, VK_FILTER_LINEAR): 4x4 RGBA8 -> 8x8 RGBA8.
        {
            const uint32_t kSrcW = 4, kSrcH = 4, kDstW = 8, kDstH = 8;
            const uint32_t kPitch = 256;
            void* upload = create_buf(kPitch * kSrcH);
            void* readback = create_buf(kPitch * kDstH);
            void* src_tex = create_tex(kSrcW, kSrcH, 28u); // R8G8B8A8_UNORM
            void* dst_tex = create_tex(kDstW, kDstH, 28u);

            uint8_t* up_ptr = nullptr;
            CHECK(vtableFn<FnMap>(upload, slots::ID3D12Resource::Map)(upload, 0, nullptr,
                                                                      reinterpret_cast<void**>(&up_ptr)) ==
                  ame::xbox::kHrOk);
            std::memset(up_ptr, 0, kPitch * kSrcH);
            // 2x2 quadrants: TL=red, TR=green, BL=blue, BR=white.
            for (uint32_t y = 0; y < kSrcH; ++y)
            {
                for (uint32_t x = 0; x < kSrcW; ++x)
                {
                    uint8_t* px = up_ptr + y * kPitch + x * 4;
                    const bool right = x >= 2;
                    const bool bottom = y >= 2;
                    px[0] = (!right && !bottom) || (right && bottom) ? 255 : 0;
                    px[1] = (right && !bottom) || (right && bottom) ? 255 : 0;
                    px[2] = (!right && bottom) || (right && bottom) ? 255 : 0;
                    px[3] = 255;
                }
            }
            vtableFn<FnUnmap>(upload, slots::ID3D12Resource::Unmap)(upload, 0, nullptr);

            void* queue = nullptr;
            void* alloc = nullptr;
            void* list = nullptr;
            d3d::CommandQueueDesc qd{d3d::kCommandListTypeDirect, 0, 0, 0};
            const auto iid_q = iidOf<slots::ID3D12CommandQueue>();
            const auto iid_a = iidOf<slots::ID3D12CommandAllocator>();
            const auto iid_l = iidOf<slots::ID3D12GraphicsCommandList>();
            CHECK(vtableFn<FnCreateQueue>(dev, slots::ID3D12Device::CreateCommandQueue)(dev, &qd, &iid_q, &queue) ==
                  ame::xbox::kHrOk);
            CHECK(vtableFn<FnCreateAlloc>(dev, slots::ID3D12Device::CreateCommandAllocator)(
                      dev, d3d::kCommandListTypeDirect, &iid_a, &alloc) == ame::xbox::kHrOk);
            CHECK(vtableFn<FnCreateList>(dev, slots::ID3D12Device::CreateCommandList)(
                      dev, 0, d3d::kCommandListTypeDirect, alloc, nullptr, &iid_l, &list) == ame::xbox::kHrOk);

            // Upload src_tex from buffer.
            d3d::TextureCopyLocation dst_loc{};
            dst_loc.resource = reinterpret_cast<uint64_t>(src_tex);
            dst_loc.type = d3d::kTextureCopySubresourceIndex;
            dst_loc.subresource_index = 0;
            d3d::TextureCopyLocation src_loc{};
            src_loc.resource = reinterpret_cast<uint64_t>(upload);
            src_loc.type = d3d::kTextureCopyPlacedFootprint;
            src_loc.placed_footprint.offset = 0;
            src_loc.placed_footprint.footprint = {28u, kSrcW, kSrcH, 1u, kPitch};
            vtableFn<FnCopyTex>(list, slots::ID3D12GraphicsCommandList::CopyTextureRegion)(list, &dst_loc, 0, 0, 0,
                                                                                           &src_loc, nullptr);

            // Create FFX context and dispatch passthrough upscale 4x4 -> 8x8.
            ffx::CreateBackendDesc backend{};
            backend.header.type = ffx::kDescTypeBackendXboxLegacy;
            backend.device = dev;
            ffx::CreateContextDescUpscale create{};
            create.header.type = ffx::kDescTypeCreateUpscale;
            create.header.next = &backend.header;
            create.max_render_size = {kSrcW, kSrcH};
            create.max_upscale_size = {kDstW, kDstH};
            void* ctx = nullptr;
            CHECK(fns.create_context(&ctx, &create.header, nullptr) == ffx::kReturnOk);

            ffx::DispatchDescUpscale disp{};
            disp.header.type = ffx::kDescTypeDispatchUpscale;
            disp.command_list = list;
            disp.color.resource = src_tex;
            disp.color.description.format = 10u; // R8G8B8A8_UNORM
            disp.output.resource = dst_tex;
            disp.output.description.format = 10u;
            disp.render_size = {kSrcW, kSrcH};
            disp.upscale_size = {kDstW, kDstH};
            CHECK(fns.dispatch(&ctx, &disp.header) == ffx::kReturnOk);

            // Copy dst_tex to readback buffer.
            d3d::TextureCopyLocation rb_dst{};
            rb_dst.resource = reinterpret_cast<uint64_t>(readback);
            rb_dst.type = d3d::kTextureCopyPlacedFootprint;
            rb_dst.placed_footprint.offset = 0;
            rb_dst.placed_footprint.footprint = {28u, kDstW, kDstH, 1u, kPitch};
            d3d::TextureCopyLocation rb_src{};
            rb_src.resource = reinterpret_cast<uint64_t>(dst_tex);
            rb_src.type = d3d::kTextureCopySubresourceIndex;
            rb_src.subresource_index = 0;
            vtableFn<FnCopyTex>(list, slots::ID3D12GraphicsCommandList::CopyTextureRegion)(list, &rb_dst, 0, 0, 0,
                                                                                           &rb_src, nullptr);

            CHECK(vtableFn<FnClose>(list, slots::ID3D12GraphicsCommandList::Close)(list) == ame::xbox::kHrOk);
            vtableFn<FnExec>(queue, slots::ID3D12CommandQueue::ExecuteCommandLists)(queue, 1, &list);
            dev->vk->waitIdle();

            uint8_t* rb_ptr = nullptr;
            CHECK(vtableFn<FnMap>(readback, slots::ID3D12Resource::Map)(readback, 0, nullptr,
                                                                        reinterpret_cast<void**>(&rb_ptr)) ==
                  ame::xbox::kHrOk);
            auto pixel = [&](uint32_t x, uint32_t y) { return rb_ptr + y * kPitch + x * 4; };
            CHECK(pixel(0, 0)[0] == 255 && pixel(0, 0)[1] == 0 && pixel(0, 0)[2] == 0);
            CHECK(pixel(7, 0)[0] == 0 && pixel(7, 0)[1] == 255 && pixel(7, 0)[2] == 0);
            CHECK(pixel(0, 7)[0] == 0 && pixel(0, 7)[1] == 0 && pixel(0, 7)[2] == 255);
            CHECK(pixel(7, 7)[0] == 255 && pixel(7, 7)[1] == 255 && pixel(7, 7)[2] == 255);
            // Boundary between red (x<4) and green (x>=4) should be linearly filtered.
            CHECK(pixel(3, 0)[0] > 100 && pixel(3, 0)[1] > 20);
            CHECK(pixel(4, 0)[0] > 20 && pixel(4, 0)[1] > 100);
            vtableFn<FnUnmap>(readback, slots::ID3D12Resource::Unmap)(readback, 0, nullptr);

            CHECK(fns.destroy_context(&ctx, nullptr) == ffx::kReturnOk);
            vtableFn<FnRelease>(list, slots::IGraphicsUnknown::Release)(list);
            vtableFn<FnRelease>(alloc, slots::IGraphicsUnknown::Release)(alloc);
            vtableFn<FnRelease>(queue, slots::IGraphicsUnknown::Release)(queue);
            // Keep committed buffers/textures alive until after the second submission so RADV userptr
            // imports are not unmapped before device teardown.
            deferred_release.push_back(dst_tex);
            deferred_release.push_back(src_tex);
            deferred_release.push_back(readback);
            deferred_release.push_back(upload);
        }

        // 2) Compute-blit fallback path (forced via TYPELESS R16G16B16A16 + FFX FLOAT view override on COMPUTE queue).
        {
            const uint32_t kSrcW = 4, kSrcH = 4, kDstW = 8, kDstH = 8;
            const uint32_t kPitch = 256;
            void* upload = create_buf(kPitch * kSrcH);
            void* readback = create_buf(kPitch * kDstH);
            void* src_tex = create_tex(kSrcW, kSrcH, 9u);  // DXGI_FORMAT_R16G16B16A16_TYPELESS
            void* dst_tex = create_tex(kDstW, kDstH, 9u);  // DXGI_FORMAT_R16G16B16A16_TYPELESS

            uint8_t* up_ptr = nullptr;
            CHECK(vtableFn<FnMap>(upload, slots::ID3D12Resource::Map)(upload, 0, nullptr,
                                                                      reinterpret_cast<void**>(&up_ptr)) ==
                  ame::xbox::kHrOk);
            std::memset(up_ptr, 0, kPitch * kSrcH);
            // Fill left half with HDR (2.0, 0.5, 0.0, 1.0) and right half with (0.0, 1.5, 4.0, 1.0).
            for (uint32_t y = 0; y < kSrcH; ++y)
            {
                for (uint32_t x = 0; x < kSrcW; ++x)
                {
                    auto* px = reinterpret_cast<uint16_t*>(up_ptr + y * kPitch + x * 8);
                    const bool right = x >= 2;
                    px[0] = floatToHalf(right ? 0.0f : 2.0f);
                    px[1] = floatToHalf(right ? 1.5f : 0.5f);
                    px[2] = floatToHalf(right ? 4.0f : 0.0f);
                    px[3] = floatToHalf(1.0f);
                }
            }
            vtableFn<FnUnmap>(upload, slots::ID3D12Resource::Unmap)(upload, 0, nullptr);

            void* queue = nullptr;
            void* alloc = nullptr;
            void* list = nullptr;
            d3d::CommandQueueDesc qd{d3d::kCommandListTypeCompute, 0, 0, 0};
            const auto iid_q = iidOf<slots::ID3D12CommandQueue>();
            const auto iid_a = iidOf<slots::ID3D12CommandAllocator>();
            const auto iid_l = iidOf<slots::ID3D12GraphicsCommandList>();
            CHECK(vtableFn<FnCreateQueue>(dev, slots::ID3D12Device::CreateCommandQueue)(dev, &qd, &iid_q, &queue) ==
                  ame::xbox::kHrOk);
            CHECK(vtableFn<FnCreateAlloc>(dev, slots::ID3D12Device::CreateCommandAllocator)(
                      dev, d3d::kCommandListTypeCompute, &iid_a, &alloc) == ame::xbox::kHrOk);
            CHECK(vtableFn<FnCreateList>(dev, slots::ID3D12Device::CreateCommandList)(
                      dev, 0, d3d::kCommandListTypeCompute, alloc, nullptr, &iid_l, &list) == ame::xbox::kHrOk);

            d3d::TextureCopyLocation dst_loc{};
            dst_loc.resource = reinterpret_cast<uint64_t>(src_tex);
            dst_loc.type = d3d::kTextureCopySubresourceIndex;
            d3d::TextureCopyLocation src_loc{};
            src_loc.resource = reinterpret_cast<uint64_t>(upload);
            src_loc.type = d3d::kTextureCopyPlacedFootprint;
            src_loc.placed_footprint.footprint = {10u, kSrcW, kSrcH, 1u, kPitch};
            vtableFn<FnCopyTex>(list, slots::ID3D12GraphicsCommandList::CopyTextureRegion)(list, &dst_loc, 0, 0, 0,
                                                                                           &src_loc, nullptr);

            ffx::CreateBackendDesc backend{};
            backend.header.type = ffx::kDescTypeBackendXboxLegacy;
            backend.device = dev;
            ffx::CreateContextDescUpscale create{};
            create.header.type = ffx::kDescTypeCreateUpscale;
            create.header.next = &backend.header;
            create.max_render_size = {kSrcW, kSrcH};
            create.max_upscale_size = {kDstW, kDstH};
            void* ctx = nullptr;
            CHECK(fns.create_context(&ctx, &create.header, nullptr) == ffx::kReturnOk);

            ffx::DispatchDescUpscale disp{};
            disp.header.type = ffx::kDescTypeDispatchUpscale;
            disp.command_list = list;
            disp.color.resource = src_tex;
            disp.color.description.format = 4u; // FFX_API_SURFACE_FORMAT_R16G16B16A16_FLOAT
            disp.output.resource = dst_tex;
            disp.output.description.format = 4u;
            disp.render_size = {kSrcW, kSrcH};
            disp.upscale_size = {kDstW, kDstH};
            CHECK(fns.dispatch(&ctx, &disp.header) == ffx::kReturnOk);

            d3d::TextureCopyLocation rb_dst{};
            rb_dst.resource = reinterpret_cast<uint64_t>(readback);
            rb_dst.type = d3d::kTextureCopyPlacedFootprint;
            rb_dst.placed_footprint.footprint = {10u, kDstW, kDstH, 1u, kPitch};
            d3d::TextureCopyLocation rb_src{};
            rb_src.resource = reinterpret_cast<uint64_t>(dst_tex);
            rb_src.type = d3d::kTextureCopySubresourceIndex;
            vtableFn<FnCopyTex>(list, slots::ID3D12GraphicsCommandList::CopyTextureRegion)(list, &rb_dst, 0, 0, 0,
                                                                                           &rb_src, nullptr);

            CHECK(vtableFn<FnClose>(list, slots::ID3D12GraphicsCommandList::Close)(list) == ame::xbox::kHrOk);
            vtableFn<FnExec>(queue, slots::ID3D12CommandQueue::ExecuteCommandLists)(queue, 1, &list);
            dev->vk->waitIdle();

            uint8_t* rb_ptr = nullptr;
            CHECK(vtableFn<FnMap>(readback, slots::ID3D12Resource::Map)(readback, 0, nullptr,
                                                                        reinterpret_cast<void**>(&rb_ptr)) ==
                  ame::xbox::kHrOk);
            auto half_px = [&](uint32_t x, uint32_t y) {
                return reinterpret_cast<const uint16_t*>(rb_ptr + y * kPitch + x * 8);
            };
            // HDR values > 1.0 preserved accurately (would have been corrupted if interpreted as UNORM).
            CHECK(nearFloat(halfToFloat(half_px(0, 0)[0]), 2.0f, 0.05f));
            CHECK(nearFloat(halfToFloat(half_px(0, 0)[1]), 0.5f, 0.05f));
            CHECK(nearFloat(halfToFloat(half_px(7, 0)[1]), 1.5f, 0.05f));
            CHECK(nearFloat(halfToFloat(half_px(7, 0)[2]), 4.0f, 0.05f));
            // Transition pixel linearly blended between (2.0, 0.5, 0.0) and (0.0, 1.5, 4.0).
            const float mid_r = halfToFloat(half_px(3, 0)[0]);
            const float mid_b = halfToFloat(half_px(3, 0)[2]);
            CHECK(mid_r > 1.0f && mid_r < 1.9f);
            CHECK(mid_b > 0.5f && mid_b < 2.0f);
            vtableFn<FnUnmap>(readback, slots::ID3D12Resource::Unmap)(readback, 0, nullptr);

            CHECK(fns.destroy_context(&ctx, nullptr) == ffx::kReturnOk);
            vtableFn<FnRelease>(list, slots::IGraphicsUnknown::Release)(list);
            vtableFn<FnRelease>(alloc, slots::IGraphicsUnknown::Release)(alloc);
            vtableFn<FnRelease>(queue, slots::IGraphicsUnknown::Release)(queue);
            // Keep committed buffers/textures alive until after the second submission so RADV userptr
            // imports are not unmapped before device teardown.
            deferred_release.push_back(dst_tex);
            deferred_release.push_back(src_tex);
            deferred_release.push_back(readback);
            deferred_release.push_back(upload);
        }

        for (void* obj : deferred_release)
        {
            vtableFn<FnRelease>(obj, slots::IGraphicsUnknown::Release)(obj);
        }
        vtableFn<FnRelease>(dev, slots::IGraphicsUnknown::Release)(dev);
        ame::xbox::hleShutdown();
    }
} // namespace

int main()
{
    testModeParsing();
    testOptInRegistryAndVfsShadowing();
    testMathAndQueries();
    testLifecycleConfigureAndNoopDispatch();
    testPassthroughRecording();
    testPassthroughVulkanExecution();

    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] test_fidelityfx: %d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] test_fidelityfx\n");
    return 0;
}
