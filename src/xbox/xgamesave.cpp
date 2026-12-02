// XGameSave: per-user containers of named blobs, persisted under save_root when set.

#include "xbox/xgameruntime_areas.hpp"
#include "xbox/hle_modules.hpp"
#include "xbox/xasync.hpp"

#include "common/byte_writer.hpp"
#include "common/file_util.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <system_error>
#include <unordered_map>

namespace ame::xbox
{
    namespace
    {
        using SelfT = HleObject*;

        constexpr Hresult kHrGsInvalidContainerName = static_cast<Hresult>(0x80830001);
        constexpr Hresult kHrGsUpdateTooBig = static_cast<Hresult>(0x80830005);
        constexpr Hresult kHrGsQuotaExceeded = static_cast<Hresult>(0x80830006);
        constexpr Hresult kHrGsBufferTooSmall = static_cast<Hresult>(0x80830007);
        constexpr Hresult kHrGsBlobNotFound = static_cast<Hresult>(0x80830008);
        constexpr Hresult kHrGsHandleExpired = static_cast<Hresult>(0x8083000D);

        constexpr size_t kMaxConfigurationIdSize = 65;   // GS_MAX_CONFIGURATION_ID_SIZE (incl. NUL)
        constexpr size_t kMaxContainerNameSize = 256;    // GS_MAX_CONTAINER_NAME_SIZE (incl. NUL)
        constexpr size_t kMaxDisplayNameSize = 128;      // GS_MAX_CONTAINER_DISPLAY_NAME_SIZE (incl. NUL)
        constexpr size_t kMaxBlobNameSize = 65;          // GS_MAX_BLOB_NAME_SIZE (incl. NUL)
        // GS_MAX_BLOB_SIZE; xgamesavesubmitblobwrite.md: it also caps the sum of one update's writes.
        constexpr size_t kMaxBlobSize = 16 * 1024 * 1024;
        constexpr int64_t kQuotaBytes = 256LL * 1024 * 1024;
        constexpr uint64_t kLocalUserXuid = 0x0009000000000001ULL;

        // XGameSaveBlobInfo / XGameSaveBlob / XGameSaveContainerInfo (XGameSave.h)
        struct XgamesaveBlobInfo
        {
            const char* name;
            uint32_t size;
        };
        static_assert(sizeof(XgamesaveBlobInfo) == 16);

        struct XgamesaveBlob
        {
            XgamesaveBlobInfo info;
            uint8_t* data;
        };
        static_assert(sizeof(XgamesaveBlob) == 24);
        static_assert(offsetof(XgamesaveBlob, data) == 16);

        struct XgamesaveContainerInfo
        {
            const char* name;
            const char* display_name;
            uint32_t blob_count;
            uint64_t total_size;
            int64_t last_modified_time; // time_t
            bool needs_sync;
        };
        static_assert(sizeof(XgamesaveContainerInfo) == 48);
        static_assert(offsetof(XgamesaveContainerInfo, total_size) == 24);
        static_assert(offsetof(XgamesaveContainerInfo, needs_sync) == 40);

        using BlobInfoCallback = bool(AME_WINABI*)(const XgamesaveBlobInfo* info, void* context);
        using ContainerInfoCallback = bool(AME_WINABI*)(const XgamesaveContainerInfo* info, void* context);

        struct ContainerData
        {
            std::string display_name{};
            std::map<std::string, std::vector<uint8_t>> blobs{};
            int64_t modified{0};

            uint64_t totalSize() const
            {
                uint64_t n = 0;
                for (const auto& [name, data] : blobs)
                {
                    n += data.size();
                }
                return n;
            }
        };

        struct ProviderState
        {
            uint32_t magic{0x56505347}; // 'GSPV'
            std::mutex mutex{};
            std::string configuration_id{};
            std::filesystem::path dir{}; // empty: in-memory only
            std::map<std::string, ContainerData> containers{};

            uint64_t usedBytesLocked() const
            {
                uint64_t n = 0;
                for (const auto& [name, c] : containers)
                {
                    n += c.totalSize();
                }
                return n;
            }
        };

        struct ContainerHandle
        {
            uint32_t magic{0x4E435347}; // 'GSCN'
            ProviderState* provider{};
            std::string name{};
        };

        struct UpdateHandle
        {
            uint32_t magic{0x50555347}; // 'GSUP'
            ContainerHandle* container{};
            std::string display_name{};
            std::vector<std::pair<std::string, std::optional<std::vector<uint8_t>>>> ops{};
        };

        ProviderState* asProvider(void* h)
        {
            auto* p = static_cast<ProviderState*>(h);
            return (p && p->magic == 0x56505347) ? p : nullptr;
        }
        ContainerHandle* asContainer(void* h)
        {
            auto* c = static_cast<ContainerHandle*>(h);
            return (c && c->magic == 0x4E435347) ? c : nullptr;
        }
        UpdateHandle* asUpdate(void* h)
        {
            auto* u = static_cast<UpdateHandle*>(h);
            return (u && u->magic == 0x50555347) ? u : nullptr;
        }

        std::string encodeName(std::string_view name)
        {
            static constexpr char kHex[] = "0123456789ABCDEF";
            std::string out;
            for (size_t i = 0; i < name.size(); ++i)
            {
                const auto c = static_cast<unsigned char>(name[i]);
                const bool plain = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') ||
                                   c == '_' || c == '-' || (c == '.' && i != 0);
                if (plain)
                {
                    out.push_back(static_cast<char>(c));
                }
                else
                {
                    out.push_back('%');
                    out.push_back(kHex[c >> 4]);
                    out.push_back(kHex[c & 0xF]);
                }
            }
            return out;
        }

        std::optional<std::string> decodeName(std::string_view enc)
        {
            std::string out;
            for (size_t i = 0; i < enc.size(); ++i)
            {
                if (enc[i] != '%')
                {
                    out.push_back(enc[i]);
                    continue;
                }
                if (i + 2 >= enc.size())
                {
                    return std::nullopt;
                }
                auto hex = [](char h) -> int {
                    if (h >= '0' && h <= '9') return h - '0';
                    if (h >= 'A' && h <= 'F') return h - 'A' + 10;
                    if (h >= 'a' && h <= 'f') return h - 'a' + 10;
                    return -1;
                };
                const int hi = hex(enc[i + 1]);
                const int lo = hex(enc[i + 2]);
                if (hi < 0 || lo < 0)
                {
                    return std::nullopt;
                }
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
            }
            return out;
        }

        // '@' is always percent-encoded, so these never collide with an encoded blob name.
        constexpr std::string_view kDisplayNameFile = "@display";
        constexpr std::string_view kTempSuffix = "@tmp";

        void loadContainers(ProviderState& p)
        {
            std::error_code ec;
            if (p.dir.empty() || !std::filesystem::is_directory(p.dir, ec))
            {
                return;
            }
            for (const auto& entry : std::filesystem::directory_iterator(p.dir, ec))
            {
                if (!entry.is_directory())
                {
                    continue;
                }
                auto name = decodeName(entry.path().filename().string());
                if (!name)
                {
                    continue;
                }
                ContainerData c{};
                for (const auto& blob : std::filesystem::directory_iterator(entry.path(), ec))
                {
                    const std::string file = blob.path().filename().string();
                    if (file == kDisplayNameFile)
                    {
                        const auto bytes = readFile(blob.path()).value_or(std::vector<uint8_t>{});
                        c.display_name.assign(bytes.begin(), bytes.end());
                        continue;
                    }
                    if (file.ends_with(kTempSuffix) || !blob.is_regular_file())
                    {
                        continue;
                    }
                    if (auto blob_name = decodeName(file))
                    {
                        c.blobs[*blob_name] = readFile(blob.path()).value_or(std::vector<uint8_t>{});
                    }
                }
                const auto mtime = std::filesystem::last_write_time(entry.path(), ec);
                c.modified = ec ? 0
                                : std::chrono::duration_cast<std::chrono::seconds>(
                                      std::chrono::file_clock::to_sys(mtime).time_since_epoch())
                                      .count();
                p.containers[*name] = std::move(c);
            }
        }

        // xgamesavecreatecontainer.md: an optional path of [A-Za-z0-9_/] up to the last '/', then a non-empty file
        // name of [A-Za-z0-9_.-] that neither ends in '.' nor contains "..".
        bool validContainerName(const char* name)
        {
            if (!name)
            {
                return false;
            }
            const std::string_view s{name};
            if (s.empty() || s.size() >= kMaxContainerNameSize)
            {
                return false;
            }
            auto alnum_underscore = [](char c) {
                return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
            };
            const size_t slash = s.rfind('/');
            const std::string_view path = slash == std::string_view::npos ? std::string_view{} : s.substr(0, slash + 1);
            const std::string_view file = s.substr(path.size());
            if (!std::all_of(path.begin(), path.end(), [&](char c) { return alnum_underscore(c) || c == '/'; }))
            {
                return false;
            }
            if (file.empty() || file.back() == '.' || file.find("..") != std::string_view::npos)
            {
                return false;
            }
            return std::all_of(file.begin(), file.end(),
                               [&](char c) { return alnum_underscore(c) || c == '.' || c == '-'; });
        }

        bool validBlobName(const char* name)
        {
            if (!name)
            {
                return false;
            }
            const size_t len = std::strlen(name);
            return len > 0 && len < kMaxBlobNameSize;
        }

        bool validConfigurationId(const char* configuration_id)
        {
            return configuration_id && *configuration_id && std::strlen(configuration_id) < kMaxConfigurationIdSize;
        }

        Hresult initializeProvider(const char* configuration_id, void** out)
        {
            if (!validConfigurationId(configuration_id) || !out)
            {
                return kHrInvalidArg;
            }
            auto* p = new ProviderState();
            p->configuration_id = configuration_id;
            const auto& root = environment().save_root;
            if (!root.empty())
            {
                char xuid[24];
                std::snprintf(xuid, sizeof(xuid), "%016llX", static_cast<unsigned long long>(kLocalUserXuid));
                p->dir = root / xuid / encodeName(configuration_id);
                std::error_code ec;
                std::filesystem::create_directories(p->dir, ec);
                if (ec)
                {
                    AME_LOG_WARN("xgamesave", "Cannot create save directory %s: %s", p->dir.string().c_str(),
                                 ec.message().c_str());
                    p->dir.clear();
                }
            }
            loadContainers(*p);
            AME_LOG_INFO("xgamesave", "XGameSaveInitializeProvider(%s): %zu containers in %s", configuration_id,
                         p->containers.size(), p->dir.empty() ? "memory" : p->dir.string().c_str());
            *out = p;
            return kHrOk;
        }

        const char kInitIdentity[] = "XGameSaveInitializeProviderAsync";
        const char kQuotaIdentity[] = "XGameSaveGetRemainingQuotaAsync";
        const char kDeleteIdentity[] = "XGameSaveDeleteContainerAsync";
        const char kReadIdentity[] = "XGameSaveReadBlobDataAsync";
        const char kSubmitIdentity[] = "XGameSaveSubmitUpdateAsync";

        Hresult AME_WINABI gs_initialize_provider(SelfT, void* user, const char* configuration_id,
                                                  bool /*sync_on_demand*/, void** provider)
        {
            // _Outptr_result_nullonfailure_
            if (provider)
            {
                *provider = nullptr;
            }
            if (!xuserIsValidHandle(user))
            {
                return kHrInvalidArg;
            }
            return initializeProvider(configuration_id, provider);
        }

        Hresult AME_WINABI gs_initialize_provider_async(SelfT, void* user, const char* configuration_id,
                                                        bool /*sync_on_demand*/, XasyncBlock* block)
        {
            if (!xuserIsValidHandle(user) || !validConfigurationId(configuration_id))
            {
                AME_LOG_WARN("xgamesave", "XGameSaveInitializeProviderAsync: invalid %s",
                             xuserIsValidHandle(user) ? "configuration id" : "user");
                return kHrInvalidArg;
            }
            std::string id = configuration_id;
            return xasyncBeginHostWork(block, kInitIdentity, kInitIdentity, [id](std::vector<uint8_t>& out) {
                void* provider = nullptr;
                const Hresult hr = initializeProvider(id.c_str(), &provider);
                out.resize(sizeof(provider));
                std::memcpy(out.data(), &provider, sizeof(provider));
                return hr;
            });
        }

        Hresult AME_WINABI gs_initialize_provider_result(SelfT, XasyncBlock* block, void** provider)
        {
            if (!provider)
            {
                return kHrInvalidArg;
            }
            *provider = nullptr;
            return xasyncGetResult(block, kInitIdentity, sizeof(void*), provider, nullptr);
        }

        void AME_WINABI gs_close_provider(SelfT, void* handle)
        {
            if (auto* p = asProvider(handle))
            {
                p->magic = 0;
                delete p;
            }
        }

        Hresult remainingQuota(void* handle, int64_t* quota)
        {
            auto* p = asProvider(handle);
            if (!p || !quota)
            {
                return kHrInvalidArg;
            }
            std::lock_guard lock(p->mutex);
            *quota = kQuotaBytes - static_cast<int64_t>(p->usedBytesLocked());
            return kHrOk;
        }

        Hresult AME_WINABI gs_get_remaining_quota(SelfT, void* provider, int64_t* quota)
        {
            return remainingQuota(provider, quota);
        }

        Hresult AME_WINABI gs_get_remaining_quota_async(SelfT, void* provider, XasyncBlock* block)
        {
            if (!asProvider(provider))
            {
                return kHrInvalidArg;
            }
            return xasyncBeginHostWork(block, kQuotaIdentity, kQuotaIdentity, [provider](std::vector<uint8_t>& out) {
                int64_t quota = 0;
                const Hresult hr = remainingQuota(provider, &quota);
                out.resize(sizeof(quota));
                std::memcpy(out.data(), &quota, sizeof(quota));
                return hr;
            });
        }

        Hresult AME_WINABI gs_get_remaining_quota_result(SelfT, XasyncBlock* block, int64_t* quota)
        {
            if (!quota)
            {
                return kHrInvalidArg;
            }
            return xasyncGetResult(block, kQuotaIdentity, sizeof(*quota), quota, nullptr);
        }

        Hresult deleteContainer(void* handle, const std::string& name)
        {
            auto* p = asProvider(handle);
            if (!p)
            {
                return kHrInvalidArg;
            }
            AME_LOG_INFO("xgamesave", "XGameSaveDeleteContainer(%s)", name.c_str());
            std::lock_guard lock(p->mutex);
            p->containers.erase(name);
            if (!p->dir.empty())
            {
                std::error_code ec;
                std::filesystem::remove_all(p->dir / encodeName(name), ec);
            }
            return kHrOk;
        }

        Hresult AME_WINABI gs_delete_container(SelfT, void* provider, const char* name)
        {
            return validContainerName(name) ? deleteContainer(provider, name) : kHrGsInvalidContainerName;
        }

        Hresult AME_WINABI gs_delete_container_async(SelfT, void* provider, const char* name, XasyncBlock* block)
        {
            if (!validContainerName(name))
            {
                return kHrGsInvalidContainerName;
            }
            std::string n = name;
            return xasyncBeginHostWork(block, kDeleteIdentity, kDeleteIdentity,
                                          [provider, n](std::vector<uint8_t>&) { return deleteContainer(provider, n); });
        }

        // No-payload calls finish through the status: XAsyncGetResult rejects them (xasyncgetresult.md).
        Hresult AME_WINABI gs_delete_container_result(SelfT, XasyncBlock* block)
        {
            return xasyncGetStatus(block, false);
        }

        // Calls `cb` for containers whose name starts with `prefix`; the info strings stay valid during the call.
        Hresult enumerateContainers(void* handle, std::string_view prefix, bool exact, void* context,
                                     ContainerInfoCallback cb)
        {
            auto* p = asProvider(handle);
            if (!p || !cb)
            {
                return kHrInvalidArg;
            }
            struct Snapshot
            {
                std::string name;
                std::string display_name;
                uint32_t blob_count;
                uint64_t total_size;
                int64_t modified;
            };
            std::vector<Snapshot> list;
            {
                std::lock_guard lock(p->mutex);
                for (const auto& [name, c] : p->containers)
                {
                    if (exact ? name != prefix : !name.starts_with(prefix))
                    {
                        continue;
                    }
                    list.push_back({name, c.display_name, static_cast<uint32_t>(c.blobs.size()), c.totalSize(),
                                    c.modified});
                }
            }
            for (const auto& s : list)
            {
                const XgamesaveContainerInfo info{
                    .name = s.name.c_str(),
                    .display_name = s.display_name.c_str(),
                    .blob_count = s.blob_count,
                    .total_size = s.total_size,
                    .last_modified_time = s.modified,
                    .needs_sync = false,
                };
                if (!callGuest(cb, &info, context))
                {
                    break;
                }
            }
            return kHrOk;
        }

        Hresult AME_WINABI gs_get_container_info(SelfT, void* provider, const char* name, void* context,
                                                 ContainerInfoCallback cb)
        {
            if (!validContainerName(name))
            {
                return kHrGsInvalidContainerName;
            }
            return enumerateContainers(provider, name, true, context, cb);
        }

        Hresult AME_WINABI gs_enumerate_container_info(SelfT, void* provider, void* context,
                                                       ContainerInfoCallback cb)
        {
            return enumerateContainers(provider, {}, false, context, cb);
        }

        Hresult AME_WINABI gsEnumerateContainerInfoByName(SelfT, void* provider, const char* prefix,
                                                               void* context, ContainerInfoCallback cb)
        {
            return enumerateContainers(provider, prefix ? prefix : "", false, context, cb);
        }

        Hresult AME_WINABI gs_create_container(SelfT, void* provider, const char* name, void** container)
        {
            auto* p = asProvider(provider);
            if (!container)
            {
                return kHrInvalidArg;
            }
            *container = nullptr; // _Outptr_result_nullonfailure_
            if (!p)
            {
                return kHrInvalidArg;
            }
            if (!validContainerName(name))
            {
                AME_LOG_WARN("xgamesave", "XGameSaveCreateContainer: invalid name \"%s\"", name ? name : "(null)");
                return kHrGsInvalidContainerName;
            }
            // The container itself only appears in storage once an update with at least one blob is submitted.
            *container = new ContainerHandle{.magic = 0x4E435347, .provider = p, .name = name};
            return kHrOk;
        }

        void AME_WINABI gs_close_container(SelfT, void* handle)
        {
            if (auto* c = asContainer(handle))
            {
                c->magic = 0;
                delete c;
            }
        }

        Hresult enumerateBlobs(void* handle, std::string_view prefix, void* context, BlobInfoCallback cb)
        {
            auto* c = asContainer(handle);
            if (!c || !cb)
            {
                return kHrInvalidArg;
            }
            std::vector<std::pair<std::string, uint32_t>> list;
            {
                std::lock_guard lock(c->provider->mutex);
                auto it = c->provider->containers.find(c->name);
                if (it != c->provider->containers.end())
                {
                    for (const auto& [name, data] : it->second.blobs)
                    {
                        if (name.starts_with(prefix))
                        {
                            list.emplace_back(name, static_cast<uint32_t>(data.size()));
                        }
                    }
                }
            }
            for (const auto& [name, size] : list)
            {
                const XgamesaveBlobInfo info{.name = name.c_str(), .size = size};
                if (!callGuest(cb, &info, context))
                {
                    break;
                }
            }
            return kHrOk;
        }

        Hresult AME_WINABI gs_enumerate_blob_info(SelfT, void* container, void* context, BlobInfoCallback cb)
        {
            return enumerateBlobs(container, {}, context, cb);
        }

        Hresult AME_WINABI gs_enumerate_blob_info_by_name(SelfT, void* container, const char* prefix, void* context,
                                                          BlobInfoCallback cb)
        {
            return enumerateBlobs(container, prefix ? prefix : "", context, cb);
        }

        // Packs the requested blobs as the API returns them: an XGameSaveBlob array, then names, then data, all
        // inside one caller buffer. Pointers are stored relative to the buffer start and rebased by the caller.
        Hresult packBlobs(ContainerHandle* c, const std::vector<std::string>* names, std::vector<uint8_t>& out,
                           uint32_t& count)
        {
            std::vector<std::pair<std::string, std::vector<uint8_t>>> picked;
            {
                std::lock_guard lock(c->provider->mutex);
                auto it = c->provider->containers.find(c->name);
                if (names)
                {
                    for (const auto& n : *names)
                    {
                        if (it == c->provider->containers.end() || !it->second.blobs.contains(n))
                        {
                            AME_LOG_INFO("xgamesave", "XGameSaveReadBlobData(%s): no blob %s", c->name.c_str(),
                                         n.c_str());
                            return kHrGsBlobNotFound;
                        }
                        picked.emplace_back(n, it->second.blobs.at(n));
                    }
                }
                else if (it != c->provider->containers.end())
                {
                    for (const auto& [n, data] : it->second.blobs)
                    {
                        picked.emplace_back(n, data);
                    }
                }
            }
            size_t total = picked.size() * sizeof(XgamesaveBlob);
            for (const auto& [n, data] : picked)
            {
                total += n.size() + 1 + data.size();
            }
            out.assign(total, 0);
            ByteWriter w(out);
            size_t cursor = picked.size() * sizeof(XgamesaveBlob);
            for (size_t i = 0; i < picked.size(); ++i)
            {
                const auto& [n, data] = picked[i];
                const size_t name_off = cursor;
                (void)w.writeCstr(name_off, n);
                cursor += n.size() + 1;
                const size_t data_off = cursor;
                (void)w.writeBytes(data_off, data);
                cursor += data.size();
                const XgamesaveBlob blob{
                    .info = {.name = reinterpret_cast<const char*>(name_off), .size = static_cast<uint32_t>(data.size())},
                    .data = reinterpret_cast<uint8_t*>(data_off),
                };
                (void)w.writeAt(i * sizeof(XgamesaveBlob), blob);
            }
            count = static_cast<uint32_t>(picked.size());
            AME_LOG_INFO("xgamesave", "XGameSaveReadBlobData(%s): %u blobs, %zu bytes", c->name.c_str(), count,
                         total);
            return kHrOk;
        }

        void rebaseBlobs(void* buffer, uint32_t count)
        {
            auto* blobs = static_cast<XgamesaveBlob*>(buffer);
            const auto base = reinterpret_cast<uintptr_t>(buffer);
            for (uint32_t i = 0; i < count; ++i)
            {
                blobs[i].info.name = reinterpret_cast<const char*>(base + reinterpret_cast<uintptr_t>(blobs[i].info.name));
                blobs[i].data = reinterpret_cast<uint8_t*>(base + reinterpret_cast<uintptr_t>(blobs[i].data));
            }
        }

        std::optional<std::vector<std::string>> collectNames(const char** names, uint32_t count)
        {
            if (!names)
            {
                return std::nullopt;
            }
            std::vector<std::string> out;
            for (uint32_t i = 0; i < count; ++i)
            {
                out.emplace_back(names[i] ? names[i] : "");
            }
            return out;
        }

        Hresult AME_WINABI gs_read_blob_data(SelfT, void* container, const char** blob_names, uint32_t* count,
                                             size_t blobs_size, XgamesaveBlob* blob_data)
        {
            auto* c = asContainer(container);
            if (!c || !count)
            {
                return kHrInvalidArg;
            }
            const auto names = collectNames(blob_names, *count);
            std::vector<uint8_t> packed;
            uint32_t n = 0;
            const Hresult hr = packBlobs(c, names ? &*names : nullptr, packed, n);
            if (hrFailed(hr))
            {
                return hr;
            }
            if (!blob_data || blobs_size < packed.size())
            {
                return kHrGsBufferTooSmall;
            }
            std::memcpy(blob_data, packed.data(), packed.size());
            rebaseBlobs(blob_data, n);
            *count = n;
            return kHrOk;
        }

        std::mutex& readCountsMutex()
        {
            static std::mutex m;
            return m;
        }

        std::unordered_map<XasyncBlock*, uint32_t>& readCounts()
        {
            static std::unordered_map<XasyncBlock*, uint32_t> counts;
            return counts;
        }

        Hresult AME_WINABI gs_read_blob_data_async(SelfT, void* container, const char** blob_names, uint32_t count,
                                                   XasyncBlock* block)
        {
            auto* c = asContainer(container);
            if (!c)
            {
                return kHrInvalidArg;
            }
            auto names = collectNames(blob_names, count);
            return xasyncBeginHostWork(block, kReadIdentity, kReadIdentity,
                                          [c, names, block](std::vector<uint8_t>& out) {
                                              uint32_t n = 0;
                                              const Hresult hr = packBlobs(c, names ? &*names : nullptr, out, n);
                                              std::lock_guard lock(readCountsMutex());
                                              readCounts()[block] = n;
                                              return hr;
                                          });
        }

        Hresult AME_WINABI gs_read_blob_data_result(SelfT, XasyncBlock* block, size_t blobs_size,
                                                    XgamesaveBlob* blob_data, uint32_t* count)
        {
            if (!count)
            {
                return kHrInvalidArg;
            }
            size_t needed = 0;
            const Hresult size_hr = xasyncGetResultSize(block, &needed);
            if (hrFailed(size_hr))
            {
                return size_hr;
            }
            if (needed > 0 && (!blob_data || blobs_size < needed))
            {
                return kHrGsBufferTooSmall;
            }
            // An empty read has no payload, and XAsyncGetResult refuses those with E_NOT_SUPPORTED.
            const Hresult hr = needed == 0 ? xasyncGetStatus(block, false)
                                           : xasyncGetResult(block, kReadIdentity, blobs_size, blob_data, nullptr);
            uint32_t n = 0;
            {
                std::lock_guard lock(readCountsMutex());
                n = readCounts()[block];
                readCounts().erase(block);
            }
            if (hrFailed(hr))
            {
                return hr;
            }
            rebaseBlobs(blob_data, n);
            *count = n;
            return kHrOk;
        }

        Hresult AME_WINABI gs_create_update(SelfT, void* container, const char* display_name, void** update)
        {
            auto* c = asContainer(container);
            if (!update)
            {
                return kHrInvalidArg;
            }
            *update = nullptr; // _Outptr_result_nullonfailure_
            if (!c || (display_name && std::strlen(display_name) >= kMaxDisplayNameSize))
            {
                return kHrInvalidArg;
            }
            *update = new UpdateHandle{.magic = 0x50555347,
                                        .container = c,
                                        .display_name = display_name ? display_name : "",
                                        .ops = {}};
            return kHrOk;
        }

        void AME_WINABI gs_close_update(SelfT, void* handle)
        {
            if (auto* u = asUpdate(handle))
            {
                u->magic = 0;
                delete u;
            }
        }

        Hresult AME_WINABI gs_submit_blob_write(SelfT, void* update, const char* blob_name, const uint8_t* data,
                                                size_t byte_count)
        {
            auto* u = asUpdate(update);
            if (!u || !validBlobName(blob_name) || (byte_count && !data))
            {
                return kHrInvalidArg;
            }
            if (byte_count > kMaxBlobSize)
            {
                return kHrGsUpdateTooBig;
            }
            u->ops.emplace_back(blob_name, std::vector<uint8_t>(data, data + byte_count));
            return kHrOk;
        }

        Hresult AME_WINABI gs_submit_blob_delete(SelfT, void* update, const char* blob_name)
        {
            auto* u = asUpdate(update);
            if (!u || !validBlobName(blob_name))
            {
                return kHrInvalidArg;
            }
            u->ops.emplace_back(blob_name, std::nullopt);
            return kHrOk;
        }

        Hresult applyUpdate(UpdateHandle* u, size_t written)
        {
            if (written > kMaxBlobSize)
            {
                return kHrGsUpdateTooBig;
            }
            ProviderState& p = *u->container->provider;
            std::lock_guard lock(p.mutex);
            ContainerData next = p.containers.contains(u->container->name) ? p.containers.at(u->container->name)
                                                                            : ContainerData{};
            if (!u->display_name.empty())
            {
                next.display_name = u->display_name;
            }
            for (const auto& [name, data] : u->ops)
            {
                if (data)
                {
                    next.blobs[name] = *data;
                }
                else
                {
                    next.blobs.erase(name);
                }
            }
            next.modified = static_cast<int64_t>(std::time(nullptr));
            const uint64_t current = p.containers.contains(u->container->name)
                                         ? p.containers.at(u->container->name).totalSize()
                                         : 0;
            if (p.usedBytesLocked() - current + next.totalSize() > static_cast<uint64_t>(kQuotaBytes))
            {
                return kHrGsQuotaExceeded;
            }
            if (!p.dir.empty())
            {
                // Write everything the update touches before publishing it in memory.
                const auto dir = p.dir / encodeName(u->container->name);
                std::error_code ec;
                std::filesystem::create_directories(dir, ec);
                bool ok = !ec;
                const std::string_view display = next.display_name;
                ok = ok && writeFileAtomic(dir / std::string(kDisplayNameFile),
                                             {reinterpret_cast<const uint8_t*>(display.data()), display.size()},
                                             kTempSuffix);
                for (const auto& [name, data] : u->ops)
                {
                    const auto file = dir / encodeName(name);
                    if (data)
                    {
                        ok = ok && writeFileAtomic(file, *data, kTempSuffix);
                    }
                    else
                    {
                        std::filesystem::remove(file, ec);
                    }
                }
                if (!ok)
                {
                    AME_LOG_WARN("xgamesave", "Failed to write container %s", u->container->name.c_str());
                    return kHrFail;
                }
            }
            p.containers[u->container->name] = std::move(next);
            return kHrOk;
        }

        Hresult submitUpdate(UpdateHandle* u)
        {
            if (!u || !asContainer(u->container) || !asProvider(u->container->provider))
            {
                AME_LOG_WARN("xgamesave", "XGameSaveSubmitUpdate: expired handle");
                return kHrGsHandleExpired;
            }
            size_t written = 0;
            for (const auto& [name, data] : u->ops)
            {
                written += data ? data->size() : 0;
            }
            const Hresult hr = applyUpdate(u, written);
            if (hrFailed(hr))
            {
                AME_LOG_WARN("xgamesave", "XGameSaveSubmitUpdate(%s): %zu ops, %zu bytes -> 0x%08X",
                             u->container->name.c_str(), u->ops.size(), written, static_cast<uint32_t>(hr));
            }
            else
            {
                AME_LOG_INFO("xgamesave", "XGameSaveSubmitUpdate(%s, \"%s\"): %zu ops, %zu bytes",
                             u->container->name.c_str(), u->display_name.c_str(), u->ops.size(), written);
            }
            return hr;
        }

        Hresult AME_WINABI gs_submit_update(SelfT, void* update)
        {
            return submitUpdate(asUpdate(update));
        }

        Hresult AME_WINABI gs_submit_update_async(SelfT, void* update, XasyncBlock* block)
        {
            auto* u = asUpdate(update);
            if (!u)
            {
                return kHrInvalidArg;
            }
            return xasyncBeginHostWork(block, kSubmitIdentity, kSubmitIdentity,
                                          [u](std::vector<uint8_t>&) { return submitUpdate(u); });
        }

        Hresult AME_WINABI gs_submit_update_result(SelfT, XasyncBlock* block)
        {
            return xasyncGetStatus(block, false);
        }
    } // namespace

    HleObject* xgamesaveRuntimeObject()
    {
        // Slot order is XGameSave.h declaration order, starting at 0x18.
        static const auto table = [] {
            auto t = makeVtable<30>();
            t[0x18 / 8] = entryAddr<&gs_initialize_provider>();
            t[0x20 / 8] = entryAddr<&gs_initialize_provider_async>();
            t[0x28 / 8] = entryAddr<&gs_initialize_provider_result>();
            t[0x30 / 8] = entryAddr<&gs_close_provider>();
            t[0x38 / 8] = entryAddr<&gs_get_remaining_quota>();
            t[0x40 / 8] = entryAddr<&gs_get_remaining_quota_async>();
            t[0x48 / 8] = entryAddr<&gs_get_remaining_quota_result>();
            t[0x50 / 8] = entryAddr<&gs_delete_container>();
            t[0x58 / 8] = entryAddr<&gs_delete_container_async>();
            t[0x60 / 8] = entryAddr<&gs_delete_container_result>();
            t[0x68 / 8] = entryAddr<&gs_get_container_info>();
            t[0x70 / 8] = entryAddr<&gs_enumerate_container_info>();
            t[0x78 / 8] = entryAddr<&gsEnumerateContainerInfoByName>();
            t[0x80 / 8] = entryAddr<&gs_create_container>();
            t[0x88 / 8] = entryAddr<&gs_close_container>();
            t[0x90 / 8] = entryAddr<&gs_enumerate_blob_info>();
            t[0x98 / 8] = entryAddr<&gs_enumerate_blob_info_by_name>();
            t[0xA0 / 8] = entryAddr<&gs_read_blob_data>();
            t[0xA8 / 8] = entryAddr<&gs_read_blob_data_async>();
            t[0xB0 / 8] = entryAddr<&gs_read_blob_data_result>();
            t[0xB8 / 8] = entryAddr<&gs_create_update>();
            t[0xC0 / 8] = entryAddr<&gs_close_update>();
            t[0xC8 / 8] = entryAddr<&gs_submit_blob_write>();
            t[0xD0 / 8] = entryAddr<&gs_submit_blob_delete>();
            t[0xD8 / 8] = entryAddr<&gs_submit_update>();
            t[0xE0 / 8] = entryAddr<&gs_submit_update_async>();
            t[0xE8 / 8] = entryAddr<&gs_submit_update_result>();
            return t;
        }();
        static HleObject obj{table.data(), "game save"};
        return &obj;
    }
} // namespace ame::xbox
