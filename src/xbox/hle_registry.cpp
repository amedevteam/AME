#include "xbox/hle_registry.hpp"
#include "xbox/hle_com.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox/hle_image.hpp"

#include "nt/vfs.hpp"
#include "platform/host_file.hpp"

#include <algorithm>
#include <cctype>
#include <deque>
#include <mutex>
#include <optional>
#include <set>

namespace ame::xbox
{
    namespace
    {
        bool isWindowsSystemDll(std::string_view lower_dll) noexcept
        {
            return lower_dll.starts_with("api-ms-win-") || lower_dll.starts_with("ext-ms-win-") ||
                   lower_dll == "ntdll.dll" || lower_dll == "kernel32.dll" || lower_dll == "kernelbase.dll" ||
                   lower_dll == "advapi32.dll" || lower_dll == "ws2_32.dll" || lower_dll == "bcrypt.dll" ||
                   lower_dll == "winhttp.dll" || lower_dll == "mfplat.dll" || lower_dll == "mfreadwrite.dll" ||
                   lower_dll.starts_with("msvcp140") || lower_dll.starts_with("vcruntime140") ||
                   lower_dll == "ucrtbase.dll";
        }

        Hresult AME_WINABI hleUnimplementedExport(const char* name)
        {
            AME_LOG_WARN("xbox", "HLE export not implemented: %s", name ? name : "?");
            return kHrNotImpl;
        }

        // Stub names must outlive the images that embed pointers to them.
        std::deque<std::string>& stubNames()
        {
            static std::deque<std::string> names;
            return names;
        }

        // Spread synthesized images out in a region host allocations rarely touch; a taken base only means the
        // image lands elsewhere, which is harmless because thunks carry absolute targets.
        constexpr uint64_t kImageBaseStart = 0x00006FF000000000ULL;
        constexpr uint64_t kImageBaseStride = 0x0000000001000000ULL;
    } // namespace

    std::string HleRegistry::lower(std::string_view s)
    {
        std::string out;
        out.reserve(s.size());
        for (char c : s)
        {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
        return out;
    }

    HleRegistry::HleRegistry()
    {
        registerBuiltinXboxExports();
    }

    void HleRegistry::registerBuiltinXboxExports()
    {
        registerXmemExports(*this);
        registerXgameruntimeExports(*this);
        registerDstorageExports(*this);
        registerGameinputExports(*this);
        registerAudioExports(*this);
        registerGraphicsExports(*this);
        registerAppcoreExports(*this);
        registerCombaseExports(*this);
        registerWs232Exports(*this);
        registerSystemDllExports(*this);
        registerUser32Exports(*this);
        registerFidelityfxExports(*this);
        registerBvhBuilderExports(*this);
    }

    void HleRegistry::keepPackageOriginal(std::string_view dll, std::string_view alias)
    {
        auto& mod = exports_[lower(dll)];
        if (mod.display_name.empty())
        {
            mod.display_name = std::string(dll);
        }
        mod.package_original_alias = std::string(alias);
    }

    void HleRegistry::registerExport(std::string_view dll, std::string_view symbol, uint64_t fn_addr,
                                       uint16_t ordinal)
    {
        auto& mod = exports_[lower(dll)];
        if (mod.display_name.empty())
        {
            mod.display_name = std::string(dll);
        }
        if (!symbol.empty())
        {
            mod.by_name[std::string(symbol)] = fn_addr;
        }
        if (ordinal != 0)
        {
            mod.by_ordinal[ordinal] = fn_addr;
            if (!symbol.empty())
            {
                mod.ordinal_of[std::string(symbol)] = ordinal;
            }
        }
    }

    void HleRegistry::registerForwarder(std::string_view dll, std::string_view symbol, std::string_view forwarder)
    {
        auto& mod = exports_[lower(dll)];
        if (mod.display_name.empty())
        {
            mod.display_name = std::string(dll);
        }
        mod.forwarders[std::string(symbol)] = std::string(forwarder);
    }

    void HleRegistry::registerSystemDll(std::string_view dll, std::vector<std::string> forward_hosts)
    {
        auto& mod = exports_[lower(dll)];
        if (mod.display_name.empty())
        {
            mod.display_name = std::string(dll);
        }
        mod.forward_hosts = std::move(forward_hosts);
    }

    bool HleRegistry::handlesDll(std::string_view dll) const noexcept
    {
        return exports_.contains(lower(dll));
    }

    uint64_t HleRegistry::resolve(std::string_view dll, const pe::ImportSymbol& sym) const noexcept
    {
        auto mod_it = exports_.find(lower(dll));
        if (mod_it == exports_.end())
        {
            return 0;
        }
        if (sym.by_ordinal)
        {
            auto ord_it = mod_it->second.by_ordinal.find(sym.ordinal);
            return ord_it != mod_it->second.by_ordinal.end() ? ord_it->second : 0;
        }
        auto sym_it = mod_it->second.by_name.find(sym.name);
        return sym_it != mod_it->second.by_name.end() ? sym_it->second : 0;
    }

    HleRegistry::CensusResult HleRegistry::analyzeImports(const pe::Image& img) const
    {
        CensusResult res{};
        for (const auto& mod : img.imports)
        {
            const std::string dll_l = lower(mod.dll_name);
            const bool sys_dll = isWindowsSystemDll(dll_l);
            for (const auto& sym : mod.symbols)
            {
                ++res.total_imports;
                if (resolve(mod.dll_name, sym) != 0)
                {
                    ++res.hle_handled;
                }
                else if (sys_dll)
                {
                    ++res.system_dll_imports;
                }
                else
                {
                    ++res.xbox_missing;
                    ++res.missing_by_dll[mod.dll_name];
                }
            }
        }
        return res;
    }

    std::vector<pe::Image> HleRegistry::onDemandGuestImages(const nt::Vfs& fs, std::string_view system_dir)
    {
        static constexpr std::string_view kDlls[] = {"BCPack.dll"};
        std::vector<pe::Image> images;
        for (const std::string_view dll : kDlls)
        {
            const auto resolved = fs.resolve(std::string(system_dir) + "\\" + std::string(dll));
            if (!resolved || !resolved->exists)
            {
                continue;
            }
            if (auto img = pe::Image::loadFile(resolved->host_path))
            {
                images.push_back(std::move(*img));
            }
        }
        return images;
    }

    size_t HleRegistry::installGuestImages(nt::Vfs& fs, std::string_view system_dir,
                                           std::span<const pe::Image* const> importers, std::string* error,
                                           std::string_view package_dir)
    {
        static std::mutex install_mutex;
        std::lock_guard lock(install_mutex);

        // Collect what importers want from each HLE DLL but nobody implements.
        std::unordered_map<std::string, std::set<std::string>> missing_names;
        std::unordered_map<std::string, std::set<uint16_t>> missing_ordinals;
        for (const pe::Image* img : importers)
        {
            if (!img)
            {
                continue;
            }
            for (const auto& mod : img->imports)
            {
                const std::string dll_l = lower(mod.dll_name);
                if (!exports_.contains(dll_l))
                {
                    continue;
                }
                for (const auto& sym : mod.symbols)
                {
                    if (resolve(mod.dll_name, sym) != 0)
                    {
                        continue;
                    }
                    if (sym.by_ordinal)
                    {
                        missing_ordinals[dll_l].insert(sym.ordinal);
                    }
                    else
                    {
                        missing_names[dll_l].insert(sym.name);
                    }
                }
            }
        }

        std::vector<std::string> dlls;
        dlls.reserve(exports_.size());
        for (const auto& [name, mod] : exports_)
        {
            dlls.push_back(name);
        }
        std::sort(dlls.begin(), dlls.end());

        std::string dir(system_dir);
        while (!dir.empty() && (dir.back() == '\\' || dir.back() == '/'))
        {
            dir.pop_back();
        }
        std::string pkg_dir(package_dir);
        while (!pkg_dir.empty() && (pkg_dir.back() == '\\' || pkg_dir.back() == '/'))
        {
            pkg_dir.pop_back();
        }
        const bool check_pkg_shadow = !pkg_dir.empty() && lower(pkg_dir) != lower(dir);

        // Export tables of the sysroot DLLs that forwarding DLLs point at, loaded on first use.
        std::unordered_map<std::string, std::optional<pe::Image>> host_images;
        auto host_image = [&](const std::string& host) -> const pe::Image* {
            auto [it, inserted] = host_images.try_emplace(lower(host));
            if (inserted)
            {
                if (auto resolved = fs.resolve(dir + "\\" + host); resolved && resolved->exists)
                {
                    it->second = pe::Image::loadFile(resolved->host_path);
                }
            }
            return it->second ? &*it->second : nullptr;
        };
        auto forward_target = [&](const DllExports& mod, const std::string& name) -> std::string {
            for (const auto& host : mod.forward_hosts)
            {
                const pe::Image* img = host_image(host);
                if (img && img->findExport(name))
                {
                    return host.substr(0, host.rfind('.')) + "." + name;
                }
            }
            return {};
        };

        size_t installed = 0;
        uint64_t next_base = kImageBaseStart;
        for (const auto& dll_l : dlls)
        {
            const auto& mod = exports_.at(dll_l);
            std::vector<HleImageExport> list;
            for (const auto& [name, addr] : mod.by_name)
            {
                HleImageExport e{};
                e.name = name;
                e.target = addr;
                if (auto it = mod.ordinal_of.find(name); it != mod.ordinal_of.end())
                {
                    e.ordinal = it->second;
                }
                list.push_back(std::move(e));
            }
            for (const auto& [ordinal, addr] : mod.by_ordinal)
            {
                const bool named = std::any_of(list.begin(), list.end(),
                                               [ord = ordinal](const auto& e) { return e.ordinal == ord; });
                if (!named)
                {
                    list.push_back(HleImageExport{{}, ordinal, addr, nullptr});
                }
            }
            for (const auto& [name, forwarder] : mod.forwarders)
            {
                list.push_back(HleImageExport{.name = name, .forwarder = forwarder});
            }
            for (const auto& name : missing_names[dll_l])
            {
                if (mod.forwarders.contains(name))
                {
                    continue;
                }
                if (auto forwarder = forward_target(mod, name); !forwarder.empty())
                {
                    list.push_back(HleImageExport{.name = name, .forwarder = std::move(forwarder)});
                    continue;
                }
                stubNames().push_back(mod.display_name + "!" + name);
                list.push_back(HleImageExport{name, 0, entryAddr<&hleUnimplementedExport>(), stubNames().back().c_str()});
                AME_LOG_WARN("xbox", "unimplemented import %s", stubNames().back().c_str());
            }
            for (const uint16_t ordinal : missing_ordinals[dll_l])
            {
                stubNames().push_back(mod.display_name + "!#" + std::to_string(ordinal));
                list.push_back(HleImageExport{{}, ordinal, entryAddr<&hleUnimplementedExport>(),
                                                stubNames().back().c_str()});
                AME_LOG_WARN("xbox", "Synthesizing logging stub for unimplemented import %s", stubNames().back().c_str());
            }
            // Deterministic layout: sort by name (ordinal-only entries last).
            std::sort(list.begin(), list.end(), [](const auto& a, const auto& b) {
                if (a.name.empty() != b.name.empty())
                {
                    return b.name.empty();
                }
                return a.name != b.name ? a.name < b.name : a.ordinal < b.ordinal;
            });

            const auto bytes = buildHleImage(mod.display_name, std::move(list), next_base);
            next_base += kImageBaseStride;
            if (bytes.empty())
            {
                if (error)
                {
                    *error = "failed to synthesize PE image for " + mod.display_name;
                }
                return installed;
            }
            const auto host_path = platform::hostFileCreateEphemeral(mod.display_name, bytes);
            if (host_path.empty())
            {
                if (error)
                {
                    *error = "failed to create host file for " + mod.display_name;
                }
                return installed;
            }
            fs.mountPath(dir + "\\" + mod.display_name, host_path);
            if (check_pkg_shadow)
            {
                const std::string pkg_path = pkg_dir + "\\" + mod.display_name;
                if (auto existing = fs.resolve(pkg_path); existing && existing->exists && !existing->is_directory)
                {
                    if (!mod.package_original_alias.empty())
                    {
                        fs.mountPath(dir + "\\" + mod.package_original_alias, existing->host_path);
                        AME_LOG_INFO("xbox", "Package DLL %s stays loadable as %s", pkg_path.c_str(),
                                     mod.package_original_alias.c_str());
                    }
                    fs.mountPath(pkg_path, host_path);
                    AME_LOG_INFO("xbox", "Shadowing package DLL %s with synthesized HLE image", pkg_path.c_str());
                }
            }
            ++installed;
        }
        AME_LOG_INFO("xbox", "Installed %zu synthesized HLE DLL images under %s", installed, dir.c_str());
        return installed;
    }
} // namespace ame::xbox
