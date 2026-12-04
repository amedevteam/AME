#pragma once

#include "common/pe_image.hpp"
#include "common/types.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ame::nt
{
    class Vfs;
    class MemorySpace;
} // namespace ame::nt

namespace ame::platform
{
    class InputHub;
    class HostWindow;
    class HostAudioOutput;
} // namespace ame::platform

namespace ame::xbox
{
    using GuestThreadRoutine = uint64_t(AME_WINABI*)(void* argument);

    // Host services the console HLE modules depend on. Everything is optional; missing pieces degrade to
    // in-memory or host-thread behaviour so the modules stay usable from unit tests.
    // Console the title is told it runs on. Series S makes the title choose its smaller memory budgets and
    // lower-resolution paths, which keeps it within the VRAM of typical PC GPUs.
    enum class ConsoleModel : uint8_t
    {
        series_s, // Lockhart
        series_x, // Anaconda
    };

    // Title memory partition reported by XMemGetWorkingSetStatistics and enforced for physical page allocation.
    // Values are the "Advanced" title memory mode GTA 6 selects in MicrosoftGame.Config (system-memory-tooling.md).
    struct ConsoleMemoryLimits
    {
        uint64_t game_limit_bytes;
        uint64_t gpu_optimal_limit_bytes;
    };

    ConsoleMemoryLimits memoryLimits(ConsoleModel model) noexcept;

    struct HleEnvironment
    {
        ConsoleModel console{ConsoleModel::series_s};
        nt::Vfs* filesystem{nullptr};         // DStorage OpenFile and XPackage paths resolve through it
        nt::MemorySpace* memory{nullptr};    // XMemVirtualAlloc regions stay visible to NtQueryVirtualMemory
        std::filesystem::path save_root{};    // XGameSave host directory; empty keeps saves in memory
        // XPersistentLocalStorageGetPath ("S:\\"); a guest volume the host mounted. Empty: the title has no PLS.
        std::string pls_path{};
        uint64_t pls_size_bytes{0};           // MicrosoftGame.config PersistentLocalStorage/SizeMB
        std::string package_root{"G:\\"};     // Mounted package (title install) as the guest sees it
        std::string package_identifier{};     // XPackageGetCurrentProcessPackageIdentifier
        std::string store_id{};               // MicrosoftGame.config StoreId: the game license SKU's product
        uint32_t title_id{0};                 // XGameGetXboxTitleId
        uint64_t title_image_base{0};         // Scanned for the exported __XMemAllocationHooks__
        platform::InputHub* input{nullptr};  // GameInput devices and readings; null means no devices attached
        // The host window the title's (single) user32 window is shown in; d3d12_xs presents to it. Null = headless.
        platform::HostWindow* window{nullptr};
        // Where the audio endpoint (mmdevapi) plays the title's output. Null discards it.
        platform::HostAudioOutput* audio{nullptr};
        // Runs `routine(argument)` on a new thread that can execute guest code (TEB/GS set up). Task-queue
        // thread-pool ports use it; when unset they fall back to a plain host thread.
        std::function<bool(GuestThreadRoutine routine, void* argument)> start_guest_thread{};
        // Address of an export of a DLL ntdll has loaded ("kernelbase.dll", "RegOpenKeyExW"), or 0. HLE exports
        // that wrap a real system DLL entry point call through it.
        std::function<uint64_t(std::string_view dll, std::string_view symbol)> resolve_guest_export{};
    };

    void hleConfigure(HleEnvironment env);
    // Stops task-queue workers and releases HLE state. Call before the owning WindowsRuntime is torn down.
    void hleShutdown() noexcept;

    class HleRegistry
    {
      public:
        HleRegistry();

        void registerExport(std::string_view dll, std::string_view symbol, uint64_t fn_addr, uint16_t ordinal = 0);
        // Export forwarded by ntdll's loader, e.g. ("advapi32.dll", "RegCloseKey", "kernelbase.RegCloseKey").
        void registerForwarder(std::string_view dll, std::string_view symbol, std::string_view forwarder);
        // An HLE DLL that shadows a package DLL keeps the original reachable as `alias` (mounted next to the
        // synthesized images), so handlers can load it and call through to the code the title shipped.
        void keepPackageOriginal(std::string_view dll, std::string_view alias);
        // A system DLL GameOS ships but the sysroot lacks. Imported names no module implements are forwarded to
        // the first of `forward_hosts` (sysroot DLLs such as "kernelbase.dll") that exports them, and get logging
        // stubs otherwise.
        void registerSystemDll(std::string_view dll, std::vector<std::string> forward_hosts = {});
        uint64_t resolve(std::string_view dll, const pe::ImportSymbol& sym) const noexcept;
        bool handlesDll(std::string_view dll) const noexcept;

        struct CensusResult
        {
            size_t total_imports{};
            size_t hle_handled{};
            size_t system_dll_imports{};
            size_t xbox_missing{};
            std::unordered_map<std::string, size_t> missing_by_dll{};
        };

        CensusResult analyzeImports(const pe::Image& img) const;

        // Synthesizes one PE32+ image per HLE DLL and mounts it in `fs` under `system_dir` (e.g.
        // "C:\\Windows\\System32") so ntdll's own loader finds and maps it. If a registered HLE DLL also exists
        // on disk under `package_dir` (e.g. "G:\\"), that path is shadowed with the same synthesized image so
        // ntdll's executable-directory-first search maps the HLE stub rather than the package copy. Symbols that
        // `importers` take from an HLE DLL but that no module implements get logging stubs returning E_NOTIMPL.
        size_t installGuestImages(nt::Vfs& fs, std::string_view system_dir,
                                  std::span<const pe::Image* const> importers, std::string* error = nullptr,
                                  std::string_view package_dir = "G:\\");

        // Sysroot DLLs that HLE modules load into the guest on first use (BCPack.dll for DirectStorage), parsed
        // from `system_dir`. They import from synthesized DLLs (kernel32.dll), so pass them to
        // installGuestImages as importers too. DLLs missing from the sysroot are skipped.
        static std::vector<pe::Image> onDemandGuestImages(const nt::Vfs& fs, std::string_view system_dir);

      private:
        struct DllExports
        {
            std::string display_name{};
            std::unordered_map<std::string, uint64_t> by_name{};
            std::unordered_map<uint16_t, uint64_t> by_ordinal{};
            std::unordered_map<std::string, uint16_t> ordinal_of{};
            std::unordered_map<std::string, std::string> forwarders{};
            std::vector<std::string> forward_hosts{};
            std::string package_original_alias{};
        };

        static std::string lower(std::string_view s);
        void registerBuiltinXboxExports();

        std::unordered_map<std::string, DllExports> exports_{};
    };
} // namespace ame::xbox
