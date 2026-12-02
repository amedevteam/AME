// XPersistentLocalStorage: the title's PLS drive, a guest volume the launcher mounts on a host directory.

#include "xbox/xgameruntime_areas.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox/xasync.hpp"

#include "nt/vfs.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <optional>
#include <system_error>

namespace ame::xbox
{
    namespace
    {
        using SelfT = HleObject*;

        // XPersistentLocalStorageSpaceInfo (XPersistentLocalStorage.h)
        struct XPersistentLocalStorageSpaceInfo
        {
            uint64_t availableFreeBytes;
            uint64_t totalFreeBytes;
            uint64_t usedBytes;
            uint64_t totalBytes;
        };
        static_assert(sizeof(XPersistentLocalStorageSpaceInfo) == 32);
        static_assert(offsetof(XPersistentLocalStorageSpaceInfo, usedBytes) == 16);

        const char kPromptIdentity[] = "XPersistentLocalStoragePromptUserForSpaceAsync";

        const std::string& plsPath()
        {
            return environment().pls_path;
        }

        uint64_t usedBytes(const std::filesystem::path& root)
        {
            uint64_t n = 0;
            std::error_code ec;
            for (auto it = std::filesystem::recursive_directory_iterator(root, ec);
                 !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec))
            {
                std::error_code size_ec;
                if (it->is_regular_file(size_ec))
                {
                    const uint64_t size = it->file_size(size_ec);
                    n += size_ec ? 0 : size;
                }
            }
            return n;
        }

        // pathSize counts the terminator, as the GDK sample allocates exactly that many chars.
        Hresult AME_WINABI plsGetPathSize(SelfT, size_t* path_size)
        {
            if (!path_size)
            {
                return kHrInvalidArg;
            }
            if (plsPath().empty())
            {
                return kHrFail;
            }
            *path_size = plsPath().size() + 1;
            return kHrOk;
        }

        Hresult AME_WINABI plsGetPath(SelfT, size_t path_size, char* path, size_t* path_used)
        {
            const std::string& p = plsPath();
            if (!path)
            {
                return kHrInvalidArg;
            }
            if (p.empty())
            {
                AME_LOG_WARN("xpls", "XPersistentLocalStorageGetPath: no PLS volume configured");
                return kHrFail;
            }
            // xpersistentlocalstoragegetpath.md: a buffer shorter than the path fails with E_FAIL on Xbox.
            if (path_size < p.size() + 1)
            {
                return kHrFail;
            }
            std::memcpy(path, p.c_str(), p.size() + 1);
            if (path_used)
            {
                *path_used = p.size() + 1;
            }
            AME_LOG_INFO("xpls", "XPersistentLocalStorageGetPath -> %s", p.c_str());
            return kHrOk;
        }

        Hresult AME_WINABI plsGetSpaceInfo(SelfT, XPersistentLocalStorageSpaceInfo* info)
        {
            if (!info)
            {
                return kHrInvalidArg;
            }
            const HleEnvironment& env = environment();
            std::optional<nt::Vfs::ResolvedPath> resolved;
            if (!env.pls_path.empty() && env.filesystem)
            {
                resolved = env.filesystem->resolve(env.pls_path);
            }
            if (!resolved || !resolved->is_directory)
            {
                AME_LOG_WARN("xpls", "XPersistentLocalStorageGetSpaceInfo: PLS volume %s is not mounted",
                             env.pls_path.c_str());
                return kHrFail;
            }
            const uint64_t used = usedBytes(resolved->host_path);
            const uint64_t total = env.pls_size_bytes;
            const uint64_t free = total > used ? total - used : 0;
            std::error_code ec;
            const auto host = std::filesystem::space(resolved->host_path, ec);
            *info = XPersistentLocalStorageSpaceInfo{
                .availableFreeBytes = ec ? free : std::min<uint64_t>(free, host.available),
                .totalFreeBytes = free,
                .usedBytes = used,
                .totalBytes = total,
            };
            AME_LOG_INFO("xpls", "XPersistentLocalStorageGetSpaceInfo -> available %llu, used %llu of %llu bytes",
                         static_cast<unsigned long long>(info->availableFreeBytes),
                         static_cast<unsigned long long>(used), static_cast<unsigned long long>(total));
            return kHrOk;
        }

        // There is no shell to free space in; the request completes as if the user acted on it.
        Hresult AME_WINABI plsPromptUserForSpaceAsync(SelfT, uint64_t requested_bytes, XasyncBlock* block)
        {
            AME_LOG_INFO("xpls", "XPersistentLocalStoragePromptUserForSpaceAsync(%llu bytes)",
                         static_cast<unsigned long long>(requested_bytes));
            return xasyncBeginHostWork(block, kPromptIdentity, kPromptIdentity,
                                       [](std::vector<uint8_t>&) { return kHrOk; });
        }

        Hresult AME_WINABI plsPromptUserForSpaceResult(SelfT, XasyncBlock* block)
        {
            return xasyncGetStatus(block, false);
        }
    } // namespace

    HleObject* xplsRuntimeObject()
    {
        // Slot order is XPersistentLocalStorage.h declaration order, starting at 0x18. MountForPackage (0x40) is
        // left to the missing-slot stub.
        static const auto table = [] {
            auto t = makeVtable<9>();
            t[0x18 / 8] = entryAddr<&plsGetPathSize>();
            t[0x20 / 8] = entryAddr<&plsGetPath>();
            t[0x28 / 8] = entryAddr<&plsGetSpaceInfo>();
            t[0x30 / 8] = entryAddr<&plsPromptUserForSpaceAsync>();
            t[0x38 / 8] = entryAddr<&plsPromptUserForSpaceResult>();
            return t;
        }();
        static HleObject obj{table.data(), "persistent local storage"};
        return &obj;
    }
} // namespace ame::xbox
