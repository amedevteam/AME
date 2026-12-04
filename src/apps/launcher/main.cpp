#include "common/config.hpp"
#include "common/log.hpp"
#include "common/mem_stats.hpp"
#include "nt/runtime.hpp"
#include "nt/thread_watch.hpp"
#include "nt/title_quirks.hpp"
#include "platform/host_audio.hpp"
#include "platform/host_input.hpp"
#include "platform/host_input_script.hpp"
#include "platform/host_vm.hpp"
#include "platform/host_window.hpp"
#include "xbox/d3d12/compile_counts.hpp"
#include "xbox/hle_registry.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cinttypes>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace
{
    void printUsage(const char* argv0)
    {
        std::fprintf(stderr,
                     "Usage: %s [options] <title.exe> [-- title args...]\n"
                     "\n"
                     "Options:\n"
                     "  --sysroot <dir>   Path to Windows/GameOS system DLL root\n"
                     "  --save-dir <dir>  Host directory backing XGameSave and persistent local storage (default: ./ame-saves)\n"
                     "  --dry-run         Map executable + dependencies and report bindings without executing\n"
                     "  --no-window       Run headless: no window, no keyboard/mouse/gamepad input, no audio\n"
                     "  --no-audio        Discard the title's audio output\n"
                     "  --console <model> Console the title sees: series-s (default) or series-x\n"
                     "  -v, --verbose     Debug logging (first-chance exceptions, ...)\n"
                     "  -h, --help        Show this help\n",
                     argv0);
    }

    std::filesystem::path findNtdllInSysroot(const std::filesystem::path& sysroot)
    {
        if (sysroot.empty())
        {
            return {};
        }
        std::error_code ec;
        const std::filesystem::path candidates[] = {
            sysroot / "Windows" / "System32" / "ntdll.dll",
            sysroot / "ntdll.dll",
            sysroot / "System32" / "ntdll.dll",
            sysroot / "system32" / "ntdll.dll",
        };
        for (const auto& p : candidates)
        {
            if (std::filesystem::is_regular_file(p, ec))
            {
                return p;
            }
        }
        return {};
    }

    std::string buildCommandLine(const std::string& image_path, const std::vector<std::string>& title_args)
    {
        std::string cmd = "\"" + image_path + "\"";
        for (const auto& a : title_args)
        {
            cmd.push_back(' ');
            if (a.find(' ') != std::string::npos)
            {
                cmd.push_back('"');
                cmd += a;
                cmd.push_back('"');
            }
            else
            {
                cmd += a;
            }
        }
        return cmd;
    }

    bool equalsIgnoreCase(std::string_view a, std::string_view b)
    {
        if (a.size() != b.size())
        {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i)
        {
            auto lower = [](char c) { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; };
            if (lower(a[i]) != lower(b[i]))
            {
                return false;
            }
        }
        return true;
    }

    std::string_view xmlAttr(std::string_view tag, std::string_view name)
    {
        size_t pos = 0;
        while ((pos = tag.find(name, pos)) != std::string_view::npos)
        {
            const bool word_start = pos == 0 || tag[pos - 1] == ' ' || tag[pos - 1] == '\t' || tag[pos - 1] == '\r' ||
                                    tag[pos - 1] == '\n';
            const size_t after = pos + name.size();
            if (word_start && after + 1 < tag.size() && tag[after] == '=' && tag[after + 1] == '"')
            {
                const size_t val_start = after + 2;
                const size_t val_end = tag.find('"', val_start);
                if (val_end != std::string_view::npos)
                {
                    return tag.substr(val_start, val_end - val_start);
                }
            }
            pos = after;
        }
        return {};
    }

    // AME_PEEK=[+]<hex va>[:bytes],...: title globals sampled once a second and logged when they change. A leading
    // '+' makes the address relative to the title image base (an IDA address minus 0x140000000).
    void startGuestPeeks(uint64_t title_base)
    {
        std::vector<std::pair<uint64_t, uint32_t>> peeks;
        for (const ame::PeekList::Peek& p : ame::config().xbox.peek.peeks)
        {
            peeks.emplace_back(p.va + (p.relative ? title_base : 0), std::clamp<uint32_t>(p.bytes, 1, 64));
        }
        if (peeks.empty())
        {
            return;
        }
        std::thread([peeks] {
            std::vector<std::string> last(peeks.size());
            const auto start = std::chrono::steady_clock::now();
            for (;;)
            {
                for (size_t i = 0; i < peeks.size(); ++i)
                {
                    const auto [va, bytes] = peeks[i];
                    uint8_t data[64];
                    std::string hex;
                    if (ame::platform::vmRead(va, data, bytes))
                    {
                        char part[4];
                        for (uint32_t b = 0; b < bytes; ++b)
                        {
                            std::snprintf(part, sizeof(part), "%02x", data[b]);
                            hex += part;
                        }
                    }
                    else
                    {
                        hex = "(unreadable)";
                    }
                    if (hex != last[i])
                    {
                        const auto t = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::steady_clock::now() - start);
                        AME_LOG_INFO("peek", "t=%llds 0x%016" PRIX64 ": %s", static_cast<long long>(t.count()), va,
                                     hex.c_str());
                        last[i] = std::move(hex);
                    }
                }
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
        }).detach();
    }

    struct GameConfig
    {
        uint32_t title_id{0};
        std::string display_name{};
        uint32_t pls_size_mb{0}; // <PersistentLocalStorage><SizeMB>; 0 when the title asks for none
        std::string store_id{};  // <StoreId>
    };

    // Lightweight scan of MicrosoftGame.Config for <TitleId>, <StoreId>, <Executable OverrideDisplayName="..."> matching
    // `exe_path`, and <ShellVisuals DefaultDisplayName="...">.
    GameConfig readGameConfig(const std::filesystem::path& exe_path)
    {
        GameConfig cfg{};
        std::error_code ec;
        const std::filesystem::path abs_exe = std::filesystem::absolute(exe_path, ec);
        const std::filesystem::path exe_dir = abs_exe.parent_path();
        std::ifstream f(exe_dir / "MicrosoftGame.Config");
        if (!f)
        {
            f.open(exe_dir / "MicrosoftGame.config");
        }
        if (!f)
        {
            return cfg;
        }
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        const std::string_view sv = text;

        constexpr std::string_view kTitleOpen = "<TitleId>";
        if (const size_t begin = sv.find(kTitleOpen); begin != std::string_view::npos)
        {
            if (const size_t end = sv.find('<', begin + kTitleOpen.size()); end != std::string_view::npos)
            {
                const std::string value(sv.substr(begin + kTitleOpen.size(), end - begin - kTitleOpen.size()));
                cfg.title_id = static_cast<uint32_t>(std::strtoul(value.c_str(), nullptr, 16));
            }
        }

        constexpr std::string_view kStoreOpen = "<StoreId>";
        if (const size_t begin = sv.find(kStoreOpen); begin != std::string_view::npos)
        {
            if (const size_t end = sv.find('<', begin + kStoreOpen.size()); end != std::string_view::npos)
            {
                cfg.store_id.assign(sv.substr(begin + kStoreOpen.size(), end - begin - kStoreOpen.size()));
            }
        }

        constexpr std::string_view kPlsOpen = "<PersistentLocalStorage>";
        constexpr std::string_view kSizeOpen = "<SizeMB>";
        if (const size_t pls = sv.find(kPlsOpen); pls != std::string_view::npos)
        {
            const size_t pls_end = sv.find("</PersistentLocalStorage>", pls);
            const size_t begin = sv.find(kSizeOpen, pls);
            if (begin != std::string_view::npos && begin < pls_end)
            {
                const std::string value(sv.substr(begin + kSizeOpen.size(), 16));
                cfg.pls_size_mb = static_cast<uint32_t>(std::strtoul(value.c_str(), nullptr, 10));
            }
        }

        const std::string exe_name = abs_exe.filename().string();
        std::string_view default_name;
        size_t pos = 0;
        while ((pos = sv.find('<', pos)) != std::string_view::npos)
        {
            const size_t close = sv.find('>', pos + 1);
            if (close == std::string_view::npos)
            {
                break;
            }
            const std::string_view tag = sv.substr(pos + 1, close - pos - 1);
            if (tag.starts_with("Executable ") || tag.starts_with("Executable\t"))
            {
                const std::string_view name = xmlAttr(tag, "Name");
                const std::string_view override_name = xmlAttr(tag, "OverrideDisplayName");
                if (!override_name.empty() && equalsIgnoreCase(name, exe_name))
                {
                    cfg.display_name.assign(override_name);
                    break;
                }
            }
            else if (default_name.empty() && (tag.starts_with("ShellVisuals ") || tag.starts_with("ShellVisuals\t")))
            {
                default_name = xmlAttr(tag, "DefaultDisplayName");
            }
            pos = close + 1;
        }
        if (cfg.display_name.empty() && !default_name.empty())
        {
            cfg.display_name.assign(default_name);
        }
        return cfg;
    }

    bool isNtdllName(std::string_view name)
    {
        return equalsIgnoreCase(name, "ntdll.dll");
    }

    struct LaunchOptions
    {
        std::filesystem::path exe_path;
        std::filesystem::path sysroot;
        std::filesystem::path save_dir;
        std::vector<std::string> title_args;
        bool dry_run;
        ame::xbox::ConsoleModel console;
    };

    int runHeadless(const LaunchOptions& options);
    int runWindowed(const LaunchOptions& options, bool audio);

    // Sets the per-category sanity bounds from the console profile and checks them every few seconds for the
    // whole run. AME_MEM_STATS=<seconds> (1 means 5) also logs the counters with the host process figures.
    void startMemoryMonitor(ame::xbox::ConsoleModel console)
    {
        using ame::mem_stats::Category;
        constexpr int64_t kGiB = int64_t{1} << 30;
        const auto game_limit = static_cast<int64_t>(ame::xbox::memoryLimits(console).game_limit_bytes);
        // Guest commits and physical pages are title memory, capped at the title partition. The host side (GPU
        // copies, driver compiles) gets fixed allowances. Resident private memory stays below the partition once
        // nothing is cached.
        ame::mem_stats::setBound(Category::guest_private, game_limit);
        ame::mem_stats::setBound(Category::xmem_physical, game_limit);
        ame::mem_stats::setBound(Category::xmem_default, game_limit);
        ame::mem_stats::setBound(Category::vk_imports, 2 * game_limit);
        ame::mem_stats::setBound(Category::vk_sparse_pages, game_limit);
        ame::mem_stats::setBound(Category::vk_retired, 2 * kGiB);
        ame::mem_stats::setBound(Category::vk_images, game_limit);
        ame::mem_stats::setBound(Category::vk_arenas, kGiB);
        ame::mem_stats::setBound(Category::vk_compiles, 7 * kGiB);
        ame::mem_stats::setBound(Category::host_private, game_limit + 4 * kGiB);

        int report_seconds = 0;
        if (const uint32_t n = ame::config().debug.mem_stats; n != 0)
        {
            report_seconds = n <= 1 ? 5 : static_cast<int>(n);
        }
        std::thread([report_seconds] {
            constexpr int kCheckSeconds = 5;
            const auto start = std::chrono::steady_clock::now();
            for (int tick = 1;; ++tick)
            {
                std::this_thread::sleep_for(std::chrono::seconds(1));
                const bool report = report_seconds > 0 && tick % report_seconds == 0;
                const bool check = tick % kCheckSeconds == 0;
                ame::platform::VmProcessUsage usage{};
                if ((report || check) && ame::platform::vmQueryProcessUsage(usage))
                {
                    ame::mem_stats::set(Category::host_private, static_cast<int64_t>(usage.private_resident));
                }
                if (report)
                {
                    const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                        std::chrono::steady_clock::now() - start);
                    char prefix[224];
                    std::snprintf(prefix, sizeof(prefix),
                                  "t=%llds host: virtual %.0f MiB, private %.0f MiB, shared %.0f MiB, %llu maps, "
                                  "heap %.0f MiB in use + %.0f MiB free;",
                                  static_cast<long long>(elapsed.count()),
                                  static_cast<double>(usage.virtual_bytes) / (1 << 20),
                                  static_cast<double>(usage.private_resident) / (1 << 20),
                                  static_cast<double>(usage.shared_resident) / (1 << 20),
                                  static_cast<unsigned long long>(usage.mappings),
                                  static_cast<double>(usage.heap_in_use) / (1 << 20),
                                  static_cast<double>(usage.heap_free) / (1 << 20));
                    ame::mem_stats::logSummary(prefix);
                }
                if (check)
                {
                    ame::mem_stats::checkBounds();
                }
            }
        }).detach();
    }
} // namespace

int main(int argc, char** argv)
{
    std::filesystem::path exe_path;
    std::filesystem::path sysroot;
    std::filesystem::path save_dir = "ame-saves";
    std::vector<std::string> title_args;
    bool dry_run = false;
    bool no_window = false;
    bool no_audio = false;
    ame::xbox::ConsoleModel console = ame::xbox::ConsoleModel::series_s;

    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        if (arg == "-h" || arg == "--help")
        {
            printUsage(argv[0]);
            return 0;
        }
        if (arg == "--dry-run")
        {
            dry_run = true;
            continue;
        }
        if (arg == "--no-window")
        {
            no_window = true;
            continue;
        }
        if (arg == "--no-audio")
        {
            no_audio = true;
            continue;
        }
        if (arg == "-v" || arg == "--verbose")
        {
            ame::log::minLevel() = ame::log::Level::debug;
            continue;
        }
        if (arg == "--console" && i + 1 < argc)
        {
            const std::string_view model = argv[++i];
            if (model == "series-s")
            {
                console = ame::xbox::ConsoleModel::series_s;
            }
            else if (model == "series-x")
            {
                console = ame::xbox::ConsoleModel::series_x;
            }
            else
            {
                std::fprintf(stderr, "error: --console expects series-s or series-x, got '%.*s'\n",
                             static_cast<int>(model.size()), model.data());
                return 1;
            }
            continue;
        }
        if (arg == "--sysroot" && i + 1 < argc)
        {
            sysroot = argv[++i];
            continue;
        }
        if (arg == "--save-dir" && i + 1 < argc)
        {
            save_dir = argv[++i];
            continue;
        }
        if (arg == "--")
        {
            for (int j = i + 1; j < argc; ++j)
            {
                title_args.emplace_back(argv[j]);
            }
            break;
        }
        if (exe_path.empty())
        {
            exe_path = arg;
        }
    }

    if (exe_path.empty())
    {
        printUsage(argc > 0 ? argv[0] : "ame");
        return 1;
    }

    const LaunchOptions options{exe_path, sysroot, save_dir, title_args, dry_run, console};
    if (!dry_run)
    {
        startMemoryMonitor(console);
    }
    if (dry_run || no_window)
    {
        return runHeadless(options);
    }
    return runWindowed(options, !no_audio);
}

// Everything from runtime initialization to the title's exit, on the calling thread. The runtime attaches its main
// TEB to this thread, so the whole sequence (and rt.shutdown()) must stay on it.
static int runTitle(const LaunchOptions& options, ame::nt::WindowsRuntime& rt, ame::platform::InputHub* input,
                     ame::platform::HostWindow* window, ame::platform::HostAudioOutput* audio)
{
    const auto& [exe_path, sysroot, save_dir, title_args, dry_run, console] = options;
    std::error_code ec;
    const std::filesystem::path abs_exe = std::filesystem::absolute(exe_path, ec);
    const std::filesystem::path exe_dir = abs_exe.parent_path();

    if (!rt.initialize())
    {
        std::fprintf(stderr, "error: failed to initialize native x86_64 Windows runtime\n");
        return 1;
    }
    ame::nt::thread_watch::start(rt);

    // Xbox One / Series X|S mounts the title XVD at G:\ and GameOS system DLLs at C:\Windows\System32.
    if (!exe_dir.empty())
    {
        rt.filesystem().mountDrive('G', exe_dir);
    }
    if (!sysroot.empty())
    {
        // sysroot is laid out as a Windows volume root: sysroot/Windows/System32/*.dll, *.nls, etc.
        rt.filesystem().mountDrive('C', std::filesystem::absolute(sysroot, ec));
    }
    const GameConfig game_cfg = readGameConfig(exe_path);
    const std::string window_title =
        game_cfg.display_name.empty() ? abs_exe.stem().string() : game_cfg.display_name;
    const std::string win_image_path = "G:\\" + abs_exe.filename().string();
    ame::nt::LdrTable::ProcessLaunchParams launch_params{};
    launch_params.image_path = win_image_path;
    launch_params.command_line = buildCommandLine(win_image_path, title_args);
    launch_params.current_directory = "G:\\";
    launch_params.dll_path = "G:\\;C:\\Windows\\System32";
    launch_params.window_title = window_title;
    rt.ldr().configureProcessParameters(launch_params);

    // Load real ntdll.dll first when --sysroot is provided.
    std::string err;
    if (!sysroot.empty())
    {
        const auto ntdll_path = findNtdllInSysroot(sysroot);
        if (!ntdll_path.empty())
        {
            if (!rt.loadNtdll(ntdll_path, &err))
            {
                std::fprintf(stderr, "error: failed to load %s: %s\n", ntdll_path.string().c_str(), err.c_str());
                return 1;
            }
        }
        else
        {
            std::fprintf(stderr, "warning: ntdll.dll not found under sysroot %s\n", sysroot.string().c_str());
        }
    }

    // Configure DLL search order: title directory first, then sysroot.
    if (!exe_dir.empty())
    {
        rt.loader().addSearchPath(exe_dir);
    }
    if (!sysroot.empty())
    {
        rt.loader().setSysroot(sysroot);
    }

    ame::xbox::HleRegistry hle;
    auto resolver = [&](std::string_view dll, const ame::pe::ImportSymbol& sym) -> uint64_t {
        return hle.resolve(dll, sym);
    };

    auto* mod = rt.loader().loadModule(abs_exe, resolver, &err);
    if (!mod)
    {
        std::fprintf(stderr, "error: failed to load %s: %s\n", abs_exe.string().c_str(), err.c_str());
        return 1;
    }

    rt.peb().image_base_address = mod->base_va;
    if (const auto* quirks = ame::nt::findTitleQuirks(mod->parsed))
    {
        namespace wd = ame::nt::watchdog_hold;
        wd::arm(*quirks, mod->base_va, wd::modeFromEnv(), [] {
            const auto c = ame::xbox::d3d12::psoCompileCounts();
            return wd::WorkCounts{c.requested, c.finished};
        });
    }

    // ntdll's own loader resolves the title's imports again during LdrInitializeThunk, searching the DLL path for
    // real files, so the console DLLs must exist as mappable images under C:\Windows\System32.
    std::vector<const ame::pe::Image*> importers;
    for (const auto& m : rt.loader().loadedModules())
    {
        importers.push_back(&m->parsed);
    }
    const auto on_demand = ame::xbox::HleRegistry::onDemandGuestImages(rt.filesystem(), "C:\\Windows\\System32");
    for (const auto& img : on_demand)
    {
        importers.push_back(&img);
    }
    if (hle.installGuestImages(rt.filesystem(), "C:\\Windows\\System32", importers, &err) == 0)
    {
        std::fprintf(stderr, "warning: failed to install HLE DLL images: %s\n", err.c_str());
    }

    ame::xbox::HleEnvironment hle_env{};
    hle_env.filesystem = &rt.filesystem();
    hle_env.memory = &rt.memory();
    hle_env.save_root = std::filesystem::absolute(save_dir, ec);
    if (game_cfg.pls_size_mb != 0 && !hle_env.save_root.empty())
    {
        // Each title gets its own PLS volume, as on the console.
        char title_dir[16];
        std::snprintf(title_dir, sizeof(title_dir), "%08X", game_cfg.title_id);
        const std::filesystem::path pls_dir = hle_env.save_root / "PersistentLocalStorage" / title_dir;
        std::filesystem::create_directories(pls_dir, ec);
        if (ec)
        {
            std::fprintf(stderr, "warning: cannot create persistent local storage %s: %s\n", pls_dir.string().c_str(),
                         ec.message().c_str());
        }
        else
        {
            rt.filesystem().mountDrive('S', pls_dir);
            hle_env.pls_path = "S:\\";
            hle_env.pls_size_bytes = static_cast<uint64_t>(game_cfg.pls_size_mb) << 20;
        }
    }
    hle_env.title_id = game_cfg.title_id;
    hle_env.store_id = game_cfg.store_id;
    hle_env.console = console;
    hle_env.title_image_base = mod->base_va;
    hle_env.input = input;
    hle_env.window = window;
    hle_env.audio = audio;
    hle_env.start_guest_thread = [&rt](ame::xbox::GuestThreadRoutine routine, void* arg) {
        return rt.createGuestThread(reinterpret_cast<uint64_t>(routine), reinterpret_cast<uint64_t>(arg), false) !=
               nullptr;
    };
    hle_env.resolve_guest_export = [&rt](std::string_view dll, std::string_view symbol) {
        return rt.findGuestExport(dll, symbol);
    };
    ame::xbox::hleConfigure(std::move(hle_env));
    // GDK's inline XSystemGetDeviceType reads HKLM\Software\Microsoft\Windows NT\CurrentVersion\OEM\ConsoleMode:
    // 0x60 = XboxScarlettLockhart (Series S), 0x64 = XboxScarlettAnaconda (Series X).
    rt.registry().seedDword(u"\\REGISTRY\\MACHINE\\SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\OEM",
                            u"ConsoleMode", console == ame::xbox::ConsoleModel::series_x ? 0x64u : 0x60u);

    std::printf("Mapped %s at 0x%016" PRIX64 " (size=0x%" PRIX64 ", entry=0x%016" PRIX64 ", modules=%zu)\n",
                mod->name.c_str(), mod->base_va, mod->size, mod->entry_point_va, rt.loader().loadedModules().size());

    if (!dry_run)
    {
        startGuestPeeks(mod->base_va);
    }

    if (dry_run)
    {
        std::map<std::string, size_t> missing_by_dll;
        size_t total_unresolved = 0;

        std::printf("\nLoaded modules (%zu):\n", rt.loader().loadedModules().size());
        for (const auto& m : rt.loader().loadedModules())
        {
            std::printf("  %-34s base=0x%016" PRIX64 " size=0x%08" PRIX64 " tls_cb=%zu unresolved=%zu\n",
                        m->name.c_str(), m->base_va, m->size, m->tls_callbacks.size(), m->unresolved_imports.size());
            for (const auto& u : m->unresolved_imports)
            {
                ++missing_by_dll[u.dll];
                ++total_unresolved;
            }
        }

        if (total_unresolved > 0)
        {
            std::vector<std::pair<std::string, size_t>> ranked(missing_by_dll.begin(), missing_by_dll.end());
            std::sort(ranked.begin(), ranked.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });
            std::printf("\nUnresolved imports across all loaded modules (%zu total across %zu DLLs):\n",
                        total_unresolved, ranked.size());
            for (const auto& [dll, count] : ranked)
            {
                std::printf("  %-44s %zu\n", dll.c_str(), count);
            }
        }
        else
        {
            std::printf("\nAll imports resolved cleanly across all loaded modules!\n");
        }
        return 0;
    }

    if (!sysroot.empty() && !rt.bootstrapNtdll(mod->base_va))
    {
        std::fprintf(stderr, "error: ntdll!LdrInitializeThunk bootstrap failed\n");
        ame::xbox::hleShutdown();
        return 1;
    }

    // With ntdll, LdrpInitializeProcess already mapped the title's imports itself (the DLL copies the host loader
    // mapped above only feed the HLE import census), ran their DllMains and called the executable's TLS callbacks.
    // Without it, the host loader's modules are the real ones and get initialized here.
    if (sysroot.empty())
    {
        // Run DLL TLS callbacks & DllMain(DLL_PROCESS_ATTACH) in topological dependency order (dependencies first).
        for (auto* m : rt.loader().initOrder())
        {
            if (m == mod || isNtdllName(m->name))
            {
                continue;
            }
            std::printf("Initializing %s...\n", m->name.c_str());
            std::fflush(stdout);
            ame::nt::PeLoader::invokeTlsCallbacks(*m, 1u /*DLL_PROCESS_ATTACH*/);
            if (!ame::nt::PeLoader::invokeDllMain(*m, 1u /*DLL_PROCESS_ATTACH*/))
            {
                std::fprintf(stderr, "warning: DllMain(DLL_PROCESS_ATTACH) returned FALSE for %s\n", m->name.c_str());
            }
        }

        // Invoke main executable TLS callbacks before entering entry point.
        ame::nt::PeLoader::invokeTlsCallbacks(*mod, 1u /*DLL_PROCESS_ATTACH*/);
    }

    if (mod->entry_point_va == 0)
    {
        std::fprintf(stderr, "error: %s has no entry point\n", mod->name.c_str());
        return 1;
    }

    const uint64_t rc = rt.executeEntry(mod->entry_point_va);
    ame::xbox::hleShutdown();
    std::printf("Title exited with code 0x%" PRIX64 "\n", rc);
    return static_cast<int>(rc);
}

namespace
{
    int runHeadless(const LaunchOptions& options)
    {
        ame::nt::WindowsRuntime rt;
        // Without a window the title only sees input when a script provides it.
        ame::platform::InputHub input;
        auto script = ame::platform::InputScriptPlayer::fromEnvironment(input);
        return runTitle(options, rt, script ? &input : nullptr, nullptr, nullptr);
    }

    // Guest threads cannot be unwound from outside, so once the title is gone (window closed, or the process
    // terminated but its thread still running) the process ends with _Exit. The window is left to the process exit:
    // present and compile threads still use its surface, and destroying it under them corrupted the heap.
    [[noreturn]] void exitNow(int code)
    {
        ame::log::flush();
        std::fflush(stdout);
        std::fflush(stderr);
        std::_Exit(code);
    }

    // The UI thread (this one) owns the window and its event loop; the title runs on a separate host thread.
    int runWindowed(const LaunchOptions& options, bool audio)
    {
        ame::platform::InputHub input;
        const GameConfig game_cfg = readGameConfig(options.exe_path);
        const std::string display_name =
            game_cfg.display_name.empty() ? options.exe_path.stem().string() : game_cfg.display_name;
        ame::platform::HostWindowDesc desc{};
        desc.title = "ame - " + display_name;
        std::string err;
        auto window = ame::platform::HostWindow::create(desc, input, &err);
        if (!window)
        {
            std::fprintf(stderr, "warning: cannot open a window (%s); running headless as with --no-window\n",
                         err.c_str());
            return runHeadless(options);
        }
        std::unique_ptr<ame::platform::HostAudioOutput> audio_out;
        if (audio)
        {
            audio_out = ame::platform::HostAudioOutput::create({}, &err);
            if (!audio_out)
            {
                std::fprintf(stderr, "warning: cannot open an audio device (%s); audio is discarded\n", err.c_str());
            }
        }

        auto recorder = ame::platform::InputScriptRecorder::fromEnvironment(input);
        auto script = ame::platform::InputScriptPlayer::fromEnvironment(input);

        // Constructed here so the UI thread can see NtTerminateProcess; initialized and shut down by the guest thread.
        ame::nt::WindowsRuntime rt;
        std::atomic<bool> guest_done{false};
        int guest_rc = 0;
        std::thread guest([&] {
            guest_rc = runTitle(options, rt, &input, window.get(), audio_out.get());
            rt.shutdown();
            guest_done.store(true, std::memory_order_release);
        });

        // NtTerminateProcess returns to its caller here (it never does on Windows), so give the title a moment to
        // finish on its own before treating the terminate as the process exit.
        constexpr auto kTerminateGrace = std::chrono::seconds(2);
        std::chrono::steady_clock::time_point terminated_at{};
        while (!guest_done.load(std::memory_order_acquire))
        {
            if (!window->pumpEvents(4))
            {
                std::fprintf(stderr, "Window closed; terminating the title\n");
                exitNow(0);
            }
            if (rt.isTerminated())
            {
                const auto now = std::chrono::steady_clock::now();
                if (terminated_at == std::chrono::steady_clock::time_point{})
                {
                    terminated_at = now;
                }
                else if (now - terminated_at > kTerminateGrace)
                {
                    const int status = static_cast<int>(rt.exitStatus());
                    std::fprintf(stderr, "Title terminated with status 0x%08X\n", static_cast<uint32_t>(status));
                    exitNow(status);
                }
            }
        }
        guest.join();
        audio_out.reset();
        window.reset();
        return guest_rc;
    }
} // namespace
