#include "xbox/d3d12/aftermath.hpp"

#include "common/log.hpp"
#include "platform/host_library.hpp"

#include <vulkan/vulkan.h>

#include <atomic>
#include <mutex>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

namespace ame::xbox::d3d12
{
    namespace
    {
        // From the Aftermath SDK headers (GFSDK_Aftermath_Defines.h, GFSDK_Aftermath_GpuCrashDump.h,
        // GFSDK_Aftermath_GpuCrashDumpDecoding.h), version 2.27; the SDK itself is not part of the build.
        constexpr uint32_t kVersionApi = 0x000021B;
        constexpr uint32_t kResultSuccess = 0x1;
        constexpr uint32_t kWatchedApiVulkan = 0x2;
        constexpr uint32_t kFeatureDeferDebugInfoCallbacks = 0x1;
        enum CrashDumpStatus : uint32_t
        {
            kStatusNotStarted = 0,
            kStatusCollectingData,
            kStatusCollectingDataFailed,
            kStatusInvokingCallback,
            kStatusFinished,
            kStatusUnknown,
        };
        struct ShaderDebugInfoIdentifier
        {
            uint64_t id[2];
        };
        using CrashDumpCb = void (*)(const void* dump, uint32_t size, void* user);
        using DebugInfoCb = void (*)(const void* info, uint32_t size, void* user);
        using EnableFn = uint32_t (*)(uint32_t version, uint32_t apis, uint32_t flags, CrashDumpCb dump,
                                       DebugInfoCb debug_info, void* description, void* resolve_marker, void* user);
        using StatusFn = uint32_t (*)(uint32_t* status);
        using IdentifierFn = uint32_t (*)(uint32_t version, const void* info, uint32_t size,
                                           ShaderDebugInfoIdentifier* out);

        struct SpirvCode
        {
            const void* data;
            uint32_t size;
        };
        using SpirvHashFn = uint32_t (*)(uint32_t version, const SpirvCode* code, uint64_t* hash);

        struct State
        {
            std::filesystem::path dir{};
            StatusFn get_status{nullptr};
            IdentifierFn get_identifier{nullptr};
            SpirvHashFn spirv_hash{nullptr};
            std::mutex shaders_mutex{};
            std::FILE* shaders{nullptr};
            std::atomic<bool> enabled{false};
            std::atomic<uint32_t> dumps{0};
        };

        State& aftermath()
        {
            static State s;
            return s;
        }

        void writeFile(const std::filesystem::path& path, const void* data, uint32_t size)
        {
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out.write(static_cast<const char*>(data), size);
        }

        void onCrashDump(const void* dump, uint32_t size, void*)
        {
            State& s = aftermath();
            char name[64];
            std::snprintf(name, sizeof(name), "ame-%u.nv-gpudmp", s.dumps.fetch_add(1));
            writeFile(s.dir / name, dump, size);
            AME_LOG_ERROR("d3d12_xs", "Aftermath: GPU crash dump %s (%u bytes) in %s", name, size, s.dir.string().c_str());
        }

        void onShaderDebugInfo(const void* info, uint32_t size, void*)
        {
            State& s = aftermath();
            ShaderDebugInfoIdentifier id{};
            if (!s.get_identifier || s.get_identifier(kVersionApi, info, size, &id) != kResultSuccess)
            {
                return;
            }
            // The name the Aftermath samples and nv-aftermath-format's search path use.
            char name[64];
            std::snprintf(name, sizeof(name), "shader-%016llX-%016llX.nvdbg", static_cast<unsigned long long>(id.id[0]),
                          static_cast<unsigned long long>(id.id[1]));
            writeFile(s.dir / name, info, size);
        }
    } // namespace

    bool aftermathEnable()
    {
        State& s = aftermath();
        const char* lib_path = std::getenv("AME_AFTERMATH");
        if (!lib_path || !*lib_path || s.enabled.load())
        {
            return s.enabled.load();
        }
        std::string error;
        void* lib = platform::loadHostLibrary(lib_path, &error);
        if (!lib)
        {
            AME_LOG_WARN("d3d12_xs", "Aftermath: cannot load %s: %s", lib_path, error.c_str());
            return false;
        }
        auto enable = reinterpret_cast<EnableFn>(platform::hostLibrarySymbol(lib, "GFSDK_Aftermath_EnableGpuCrashDumps"));
        s.get_status = reinterpret_cast<StatusFn>(platform::hostLibrarySymbol(lib, "GFSDK_Aftermath_GetCrashDumpStatus"));
        s.get_identifier = reinterpret_cast<IdentifierFn>(
            platform::hostLibrarySymbol(lib, "GFSDK_Aftermath_GetShaderDebugInfoIdentifier"));
        s.spirv_hash =
            reinterpret_cast<SpirvHashFn>(platform::hostLibrarySymbol(lib, "GFSDK_Aftermath_GetShaderHashSpirv"));
        if (!enable)
        {
            AME_LOG_WARN("d3d12_xs", "Aftermath: %s has no GFSDK_Aftermath_EnableGpuCrashDumps", lib_path);
            return false;
        }
        const char* dir = std::getenv("AME_AFTERMATH_DIR");
        s.dir = dir && *dir ? std::filesystem::path(dir) : std::filesystem::path("scratch") / "aftermath";
        std::error_code ec;
        std::filesystem::create_directories(s.dir, ec);
        // Debug information only for the shaders a dump names: the title creates tens of thousands.
        const uint32_t r = enable(kVersionApi, kWatchedApiVulkan, kFeatureDeferDebugInfoCallbacks, &onCrashDump,
                                  &onShaderDebugInfo, nullptr, nullptr, nullptr);
        if (r != kResultSuccess)
        {
            AME_LOG_WARN("d3d12_xs", "Aftermath: GFSDK_Aftermath_EnableGpuCrashDumps failed (0x%X)", r);
            return false;
        }
        s.enabled = true;
        AME_LOG_INFO("d3d12_xs", "Aftermath GPU crash dumps on (%s), written to %s", lib_path, s.dir.string().c_str());
        return true;
    }

    bool aftermathEnabled() noexcept
    {
        return aftermath().enabled.load();
    }

    unsigned aftermathDiagnosticsFlags() noexcept
    {
        return VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_DEBUG_INFO_BIT_NV |
               VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_RESOURCE_TRACKING_BIT_NV |
               VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_AUTOMATIC_CHECKPOINTS_BIT_NV |
               VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_ERROR_REPORTING_BIT_NV;
    }

    void aftermathNoteShader(std::span<const uint32_t> spirv, uint64_t program_hash, unsigned stage)
    {
        State& s = aftermath();
        if (!s.enabled.load() || s.spirv_hash == nullptr)
        {
            return;
        }
        const SpirvCode code{spirv.data(), static_cast<uint32_t>(spirv.size_bytes())};
        uint64_t hash = 0;
        if (s.spirv_hash(kVersionApi, &code, &hash) != kResultSuccess)
        {
            return;
        }
        // AME_AFTERMATH_SAVE=<program hash>[,...]: also keep those modules, as <Aftermath hash>.spv, for the dump
        // decoder to map a faulting PC back to the SPIR-V.
        if (const char* save = std::getenv("AME_AFTERMATH_SAVE"); save != nullptr && save[0] != '\0')
        {
            char hex[17];
            std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(program_hash));
            if (std::strstr(save, hex) != nullptr)
            {
                const std::string path = (s.dir / (std::to_string(hash) + ".spv")).string();
                if (std::FILE* f = std::fopen(path.c_str(), "wb"))
                {
                    std::fwrite(spirv.data(), sizeof(uint32_t), spirv.size(), f);
                    std::fclose(f);
                }
            }
        }
        std::lock_guard lock(s.shaders_mutex);
        if (s.shaders == nullptr)
        {
            s.shaders = std::fopen((s.dir / "shaders.txt").string().c_str(), "w");
        }
        if (s.shaders != nullptr)
        {
            std::fprintf(s.shaders, "%llu %016llx 0x%X %zu\n", static_cast<unsigned long long>(hash),
                         static_cast<unsigned long long>(program_hash), stage, spirv.size());
            std::fflush(s.shaders);
        }
    }

    void aftermathWaitForDump()
    {
        State& s = aftermath();
        if (!s.enabled.load() || !s.get_status)
        {
            return;
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        uint32_t status = kStatusUnknown;
        s.get_status(&status);
        while (status != kStatusCollectingDataFailed && status != kStatusFinished &&
               std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            s.get_status(&status);
        }
        AME_LOG_INFO("d3d12_xs", "Aftermath: crash dump status %u after the device loss", status);
    }
} // namespace ame::xbox::d3d12
