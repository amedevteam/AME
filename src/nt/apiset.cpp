#include "nt/apiset.hpp"
#include "common/pe_image.hpp"
#include "common/types.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <unordered_map>

namespace ame::nt
{
    namespace
    {
        constexpr uint32_t kApiSetVersion6 = 6;
        constexpr uint32_t kApiSetHashFactor = 31;

        std::u16string asciiToUtf16(std::string_view s)
        {
            std::u16string out;
            out.reserve(s.size());
            for (char c : s)
            {
                out.push_back(static_cast<char16_t>(static_cast<unsigned char>(c)));
            }
            return out;
        }

        std::string utf16ToAsciiLower(const char16_t* data, size_t count)
        {
            std::string out;
            out.reserve(count);
            for (size_t i = 0; i < count; ++i)
            {
                const char16_t ch = data[i];
                if (ch < 0x80u)
                {
                    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
                }
                else
                {
                    out.push_back('?');
                }
            }
            return out;
        }

        size_t hashedCharCount(std::u16string_view name) noexcept
        {
            const size_t dash = name.rfind(u'-');
            return (dash != std::u16string_view::npos) ? dash : name.size();
        }
    } // namespace

    uint32_t ApisetSchema::computeHash(std::u16string_view prefix, uint32_t factor) noexcept
    {
        uint32_t hash = 0;
        for (char16_t ch : prefix)
        {
            if (ch >= u'A' && ch <= u'Z')
            {
                ch = static_cast<char16_t>(ch - u'A' + u'a');
            }
            hash = hash * factor + static_cast<uint32_t>(ch);
        }
        return hash;
    }

    std::string ApisetSchema::normalizeContract(std::string_view name)
    {
        const size_t slash = name.find_last_of("\\/");
        if (slash != std::string_view::npos)
        {
            name = name.substr(slash + 1);
        }
        std::string out;
        out.reserve(name.size());
        for (char c : name)
        {
            out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        }
        if (out.ends_with(".dll"))
        {
            out.resize(out.size() - 4);
        }
        return out;
    }

    uint32_t ApisetSchema::entryCount() const noexcept
    {
        if (buffer_.size() < sizeof(ApiSetNamespaceV6))
        {
            return 0;
        }
        ApiSetNamespaceV6 hdr{};
        std::memcpy(&hdr, buffer_.data(), sizeof(hdr));
        return hdr.count;
    }

    void ApisetSchema::serializeV6(std::vector<EntrySpec> entries)
    {
        // Windows API_SET_NAMESPACE v6 stores one canonical entry per hashed prefix
        // (everything before the final '-<rev>') using the highest revision number,
        // because ntdll!ApiSetpSearchForApiSet binary-searches unique prefix hashes.
        std::unordered_map<std::string, EntrySpec> by_prefix;
        by_prefix.reserve(entries.size());
        for (auto& e : entries)
        {
            std::string norm = normalizeContract(e.contract);
            const size_t dash = norm.rfind('-');
            std::string prefix = (dash != std::string::npos) ? norm.substr(0, dash) : norm;
            auto it = by_prefix.find(prefix);
            if (it == by_prefix.end() || norm > it->second.contract)
            {
                by_prefix[std::move(prefix)] = EntrySpec{std::move(norm), std::move(e.host_dll)};
            }
        }

        std::vector<EntrySpec> sorted;
        sorted.reserve(by_prefix.size());
        for (auto& [prefix, spec] : by_prefix)
        {
            sorted.push_back(std::move(spec));
        }
        std::sort(sorted.begin(), sorted.end(), [](const EntrySpec& a, const EntrySpec& b) {
            return a.contract < b.contract;
        });

        const uint32_t count = static_cast<uint32_t>(sorted.size());
        const uint32_t entry_offset = static_cast<uint32_t>(sizeof(ApiSetNamespaceV6));
        const uint32_t hash_offset =
            entry_offset + count * static_cast<uint32_t>(sizeof(ApiSetNamespaceEntryV6));
        const uint32_t values_offset =
            hash_offset + count * static_cast<uint32_t>(sizeof(ApiSetHashEntryV6));
        const uint32_t strings_start =
            values_offset + count * static_cast<uint32_t>(sizeof(ApiSetValueEntryV6));

        buffer_.clear();
        buffer_.resize(strings_start, 0);

        auto append_utf16 = [this](const std::u16string& s) -> uint32_t {
            // Keep UTF-16 strings 4-byte aligned.
            while ((buffer_.size() & 3u) != 0)
            {
                buffer_.push_back(0);
            }
            const uint32_t offset = static_cast<uint32_t>(buffer_.size());
            const size_t byte_len = s.size() * sizeof(char16_t);
            buffer_.resize(offset + byte_len + sizeof(char16_t), 0);
            if (byte_len > 0)
            {
                std::memcpy(buffer_.data() + offset, s.data(), byte_len);
            }
            return offset;
        };

        std::vector<ApiSetNamespaceEntryV6> ns_entries(count);
        std::vector<ApiSetValueEntryV6> val_entries(count);
        std::vector<ApiSetHashEntryV6> hash_entries(count);
        std::unordered_map<std::string, std::pair<uint32_t, uint32_t>> host_string_pool;

        for (uint32_t i = 0; i < count; ++i)
        {
            const std::u16string contract_u16 = asciiToUtf16(sorted[i].contract);
            const size_t hashed_chars = hashedCharCount(contract_u16);
            const uint32_t name_off = append_utf16(contract_u16);

            uint32_t host_off = 0;
            uint32_t host_len = 0;
            if (auto it = host_string_pool.find(sorted[i].host_dll); it != host_string_pool.end())
            {
                host_off = it->second.first;
                host_len = it->second.second;
            }
            else
            {
                const std::u16string host_u16 = asciiToUtf16(sorted[i].host_dll);
                host_off = append_utf16(host_u16);
                host_len = static_cast<uint32_t>(host_u16.size() * sizeof(char16_t));
                host_string_pool.emplace(sorted[i].host_dll, std::make_pair(host_off, host_len));
            }

            const uint32_t val_off = values_offset + i * static_cast<uint32_t>(sizeof(ApiSetValueEntryV6));

            auto& ns = ns_entries[i];
            ns.flags = 0;
            ns.name_offset = name_off;
            ns.name_length = static_cast<uint32_t>(contract_u16.size() * sizeof(char16_t));
            ns.hashed_length = static_cast<uint32_t>(hashed_chars * sizeof(char16_t));
            ns.value_offset = val_off;
            ns.value_count = 1;

            auto& val = val_entries[i];
            val.flags = 0;
            val.name_offset = 0;
            val.name_length = 0;
            val.value_offset = host_off;
            val.value_length = host_len;

            auto& he = hash_entries[i];
            he.hash = computeHash(std::u16string_view(contract_u16.data(), hashed_chars), kApiSetHashFactor);
            he.index = i;
        }

        // Windows ntdll!ApiSetpSearchForApiSet binary-searches hash_entries by ascending hash.
        std::sort(hash_entries.begin(), hash_entries.end(),
                  [](const ApiSetHashEntryV6& a, const ApiSetHashEntryV6& b) {
                      if (a.hash != b.hash)
                      {
                          return a.hash < b.hash;
                      }
                      return a.index < b.index;
                  });

        ApiSetNamespaceV6 hdr{};
        hdr.version = kApiSetVersion6;
        hdr.size = static_cast<uint32_t>(buffer_.size());
        hdr.flags = 0;
        hdr.count = count;
        hdr.entry_offset = entry_offset;
        hdr.hash_offset = hash_offset;
        hdr.hash_factor = kApiSetHashFactor;

        std::memcpy(buffer_.data(), &hdr, sizeof(hdr));
        if (count > 0)
        {
            std::memcpy(buffer_.data() + entry_offset, ns_entries.data(),
                        ns_entries.size() * sizeof(ApiSetNamespaceEntryV6));
            std::memcpy(buffer_.data() + hash_offset, hash_entries.data(),
                        hash_entries.size() * sizeof(ApiSetHashEntryV6));
            std::memcpy(buffer_.data() + values_offset, val_entries.data(),
                        val_entries.size() * sizeof(ApiSetValueEntryV6));
        }
    }

    void ApisetSchema::buildDefault()
    {
        // Core Windows 11 / Xbox GameOS Build 26100 API-Set contracts used by kernelbase,
        // kernel32legacy, combase, ucrtbase, and Xbox Series titles.
        std::vector<EntrySpec> entries = {
            // ntdll-hosted API sets
            {"api-ms-win-core-apiquery-l1-1-0", "ntdll.dll"},
            {"api-ms-win-core-apiquery-l1-1-1", "ntdll.dll"},
            {"api-ms-win-core-apiquery-l1-1-2", "ntdll.dll"},
            {"api-ms-win-core-apiquery-l2-1-0", "ntdll.dll"},
            {"api-ms-win-core-rtlsupport-l1-1-0", "ntdll.dll"},
            {"api-ms-win-core-rtlsupport-l1-2-0", "ntdll.dll"},
            {"api-ms-win-core-rtlsupport-l1-2-1", "ntdll.dll"},
            {"api-ms-win-eventing-provider-l1-1-0", "kernelbase.dll"},

            // kernelbase-hosted API sets
            {"api-ms-win-core-appcompat-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-appinit-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-atoms-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-com-l1-1-0", "combase.dll"},
            {"api-ms-win-core-com-l1-1-1", "combase.dll"},
            {"api-ms-win-core-com-l1-1-2", "combase.dll"},
            {"api-ms-win-core-com-l1-1-3", "combase.dll"},
            {"api-ms-win-core-comm-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-console-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-console-l1-2-0", "kernelbase.dll"},
            {"api-ms-win-core-console-l2-1-0", "kernelbase.dll"},
            {"api-ms-win-core-console-l2-2-0", "kernelbase.dll"},
            {"api-ms-win-core-console-l3-2-0", "kernelbase.dll"},
            {"api-ms-win-core-datetime-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-datetime-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-datetime-l1-1-2", "kernelbase.dll"},
            {"api-ms-win-core-debug-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-debug-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-debug-l1-1-2", "kernelbase.dll"},
            {"api-ms-win-core-delayload-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-delayload-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-enclave-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-errorhandling-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-errorhandling-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-errorhandling-l1-1-2", "kernelbase.dll"},
            {"api-ms-win-core-errorhandling-l1-1-3", "kernelbase.dll"},
            {"api-ms-win-core-featurestaging-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-fibers-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-fibers-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-fibers-l2-1-0", "kernelbase.dll"},
            {"api-ms-win-core-fibers-l2-1-1", "kernelbase.dll"},
            {"api-ms-win-core-file-ansi-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-file-fromapp-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-file-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-file-l1-2-0", "kernelbase.dll"},
            {"api-ms-win-core-file-l1-2-1", "kernelbase.dll"},
            {"api-ms-win-core-file-l1-2-2", "kernelbase.dll"},
            {"api-ms-win-core-file-l1-2-3", "kernelbase.dll"},
            {"api-ms-win-core-file-l2-1-0", "kernelbase.dll"},
            {"api-ms-win-core-file-l2-1-1", "kernelbase.dll"},
            {"api-ms-win-core-file-l2-1-2", "kernelbase.dll"},
            {"api-ms-win-core-file-l2-1-3", "kernelbase.dll"},
            {"api-ms-win-core-firmware-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-handle-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-heap-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-heap-l1-2-0", "kernelbase.dll"},
            {"api-ms-win-core-heap-l2-1-0", "kernelbase.dll"},
            {"api-ms-win-core-heap-obsolete-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-interlocked-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-interlocked-l1-2-0", "kernelbase.dll"},
            {"api-ms-win-core-io-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-io-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-job-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-job-l2-1-0", "kernelbase.dll"},
            {"api-ms-win-core-kernel32-legacy-l1-1-0", "kernel32legacy.dll"},
            {"api-ms-win-core-kernel32-legacy-l1-1-1", "kernel32legacy.dll"},
            {"api-ms-win-core-kernel32-legacy-l1-1-2", "kernel32legacy.dll"},
            {"api-ms-win-core-kernel32-legacy-l1-1-5", "kernel32legacy.dll"},
            {"api-ms-win-core-kernel32-legacy-l1-1-6", "kernel32legacy.dll"},
            {"api-ms-win-core-largeinteger-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-libraryloader-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-libraryloader-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-libraryloader-l1-2-0", "kernelbase.dll"},
            {"api-ms-win-core-libraryloader-l1-2-1", "kernelbase.dll"},
            {"api-ms-win-core-libraryloader-l1-2-2", "kernelbase.dll"},
            {"api-ms-win-core-libraryloader-l2-1-0", "kernelbase.dll"},
            {"api-ms-win-core-localization-l1-2-0", "kernelbase.dll"},
            {"api-ms-win-core-localization-l1-2-1", "kernelbase.dll"},
            {"api-ms-win-core-localization-l1-2-2", "kernelbase.dll"},
            {"api-ms-win-core-localization-l2-1-0", "kernelbase.dll"},
            {"api-ms-win-core-localization-obsolete-l1-2-0", "kernelbase.dll"},
            {"api-ms-win-core-marshal-l1-1-0", "combase.dll"},
            {"api-ms-win-core-memory-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-memory-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-memory-l1-1-2", "kernelbase.dll"},
            {"api-ms-win-core-memory-l1-1-3", "kernelbase.dll"},
            {"api-ms-win-core-memory-l1-1-4", "kernelbase.dll"},
            {"api-ms-win-core-memory-l1-1-5", "kernelbase.dll"},
            {"api-ms-win-core-memory-l1-1-6", "kernelbase.dll"},
            {"api-ms-win-core-memory-l1-1-7", "kernelbase.dll"},
            {"api-ms-win-core-namedpipe-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-namedpipe-l1-2-0", "kernelbase.dll"},
            {"api-ms-win-core-namedpipe-l1-2-1", "kernelbase.dll"},
            {"api-ms-win-core-namedpipe-l1-2-2", "kernelbase.dll"},
            {"api-ms-win-core-namespace-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-normalization-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-path-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-privateprofile-l1-1-0", "kernel32legacy.dll"},
            {"api-ms-win-core-processenvironment-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-processenvironment-l1-2-0", "kernelbase.dll"},
            {"api-ms-win-core-processsnapshot-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-processthreads-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-processthreads-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-processthreads-l1-1-2", "kernelbase.dll"},
            {"api-ms-win-core-processthreads-l1-1-3", "kernelbase.dll"},
            {"api-ms-win-core-processthreads-l1-1-4", "kernelbase.dll"},
            {"api-ms-win-core-processtopology-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-processtopology-l1-2-0", "kernelbase.dll"},
            {"api-ms-win-core-processtopology-obsolete-l1-1-0", "kernel32legacy.dll"},
            {"api-ms-win-core-profile-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-psapi-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-psm-appnotify-l1-1-0", "kernel.appcore.dll"},
            {"api-ms-win-core-psm-appnotify-l1-1-1", "kernel.appcore.dll"},
            {"api-ms-win-core-quirks-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-realtime-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-realtime-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-registry-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-registry-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-registry-l2-1-0", "kernelbase.dll"},
            {"api-ms-win-core-shlwapi-legacy-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-shutdown-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-sidebyside-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-string-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-string-l2-1-0", "kernelbase.dll"},
            {"api-ms-win-core-string-obsolete-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-stringansi-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-synch-ansi-l1-1-0", "kernel32legacy.dll"},
            {"api-ms-win-core-synch-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-synch-l1-2-0", "kernelbase.dll"},
            {"api-ms-win-core-synch-l1-2-1", "kernelbase.dll"},
            {"api-ms-win-core-sysinfo-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-sysinfo-l1-2-0", "kernelbase.dll"},
            {"api-ms-win-core-sysinfo-l1-2-1", "kernelbase.dll"},
            {"api-ms-win-core-sysinfo-l1-2-2", "kernelbase.dll"},
            {"api-ms-win-core-sysinfo-l1-2-3", "kernelbase.dll"},
            {"api-ms-win-core-sysinfo-l1-2-4", "kernelbase.dll"},
            {"api-ms-win-core-sysinfo-l1-2-5", "kernelbase.dll"},
            {"api-ms-win-core-sysinfo-l1-2-6", "kernelbase.dll"},
            {"api-ms-win-core-systemtopology-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-systemtopology-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-threadpool-l1-2-0", "kernelbase.dll"},
            {"api-ms-win-core-threadpool-legacy-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-timezone-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-timezone-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-util-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-version-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-version-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-windowsceip-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-windowserrorreporting-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-winrt-error-l1-1-0", "combase.dll"},
            {"api-ms-win-core-winrt-error-l1-1-1", "combase.dll"},
            {"api-ms-win-core-winrt-l1-1-0", "combase.dll"},
            {"api-ms-win-core-winrt-string-l1-1-0", "combase.dll"},
            {"api-ms-win-core-wow64-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-wow64-l1-1-1", "kernelbase.dll"},
            {"api-ms-win-core-xstate-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-core-xstate-l2-1-0", "kernelbase.dll"},
            {"api-ms-win-eventing-classicprovider-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-mm-time-l1-1-0", "kernel32legacy.dll"},
            {"api-ms-win-appmodel-runtime-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-appmodel-runtime-l1-1-1", "kernelbase.dll"},
            {"ext-ms-win-appmodel-state-ext-l1-2-0", "kernelbase.dll"},
            {"ext-ms-win-kernel32-datetime-l1-1-0", "kernel32legacy.dll"},
            {"ext-ms-win-kernel32-package-current-l1-1-0", "kernelbase.dll"},
            {"ext-ms-win-kernel32-package-l1-1-0", "kernelbase.dll"},
            {"ext-ms-win-kernel32-package-l1-1-2", "kernelbase.dll"},
            {"ext-ms-win-rtcore-ntuser-message-ansi-l1-1-0", "user32.dll"},
            {"ext-ms-win-rtcore-ntuser-message-l1-1-0", "user32.dll"},
            {"ext-ms-win-rtcore-ntuser-window-ansi-l1-1-0", "user32.dll"},
            {"ext-ms-win-rtcore-ntuser-window-l1-1-0", "user32.dll"},
            {"api-ms-win-security-base-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-security-base-l1-2-0", "kernelbase.dll"},
            {"api-ms-win-security-sddl-l1-1-0", "kernelbase.dll"},
            {"api-ms-win-security-systemfunctions-l1-1-0", "advapi32.dll"},

            // UCRT API sets
            {"api-ms-win-crt-conio-l1-1-0", "ucrtbase.dll"},
            {"api-ms-win-crt-convert-l1-1-0", "ucrtbase.dll"},
            {"api-ms-win-crt-environment-l1-1-0", "ucrtbase.dll"},
            {"api-ms-win-crt-filesystem-l1-1-0", "ucrtbase.dll"},
            {"api-ms-win-crt-heap-l1-1-0", "ucrtbase.dll"},
            {"api-ms-win-crt-locale-l1-1-0", "ucrtbase.dll"},
            {"api-ms-win-crt-math-l1-1-0", "ucrtbase.dll"},
            {"api-ms-win-crt-multibyte-l1-1-0", "ucrtbase.dll"},
            {"api-ms-win-crt-private-l1-1-0", "ucrtbase.dll"},
            {"api-ms-win-crt-process-l1-1-0", "ucrtbase.dll"},
            {"api-ms-win-crt-runtime-l1-1-0", "ucrtbase.dll"},
            {"api-ms-win-crt-stdio-l1-1-0", "ucrtbase.dll"},
            {"api-ms-win-crt-string-l1-1-0", "ucrtbase.dll"},
            {"api-ms-win-crt-time-l1-1-0", "ucrtbase.dll"},
            {"api-ms-win-crt-utility-l1-1-0", "ucrtbase.dll"},
        };

        serializeV6(std::move(entries));
    }

    bool ApisetSchema::loadFromSchemaDll(const std::filesystem::path& path, std::string* error)
    {
        auto img = pe::Image::loadFile(path, error);
        if (!img)
        {
            return false;
        }
        for (const auto& sec : img->sections)
        {
            if (sec.name == ".apiset")
            {
                if (sec.raw_size < sizeof(ApiSetNamespaceV6) ||
                    static_cast<size_t>(sec.raw_offset) + sec.raw_size > img->raw_bytes.size())
                {
                    if (error)
                    {
                        *error = ".apiset section truncated";
                    }
                    return false;
                }
                ApiSetNamespaceV6 hdr{};
                std::memcpy(&hdr, img->raw_bytes.data() + sec.raw_offset, sizeof(hdr));
                if (hdr.version != kApiSetVersion6 || hdr.size < sizeof(ApiSetNamespaceV6) ||
                    hdr.size > sec.raw_size)
                {
                    if (error)
                    {
                        *error = "unsupported or invalid API_SET_NAMESPACE header";
                    }
                    return false;
                }
                buffer_.assign(img->raw_bytes.begin() + sec.raw_offset,
                               img->raw_bytes.begin() + sec.raw_offset + hdr.size);
                return true;
            }
        }
        if (error)
        {
            *error = "apisetschema.dll has no .apiset section";
        }
        return false;
    }

    std::optional<std::string> ApisetSchema::resolve(std::string_view contract_name) const
    {
        if (buffer_.size() < sizeof(ApiSetNamespaceV6))
        {
            return std::nullopt;
        }

        const std::string norm = normalizeContract(contract_name);
        if (!norm.starts_with("api-") && !norm.starts_with("ext-"))
        {
            return std::nullopt;
        }

        ApiSetNamespaceV6 hdr{};
        std::memcpy(&hdr, buffer_.data(), sizeof(hdr));
        if (hdr.version != kApiSetVersion6 || hdr.count == 0)
        {
            return std::nullopt;
        }

        const std::u16string query_u16 = asciiToUtf16(norm);
        const size_t prefix_chars = hashedCharCount(query_u16);
        const uint32_t target_hash =
            computeHash(std::u16string_view(query_u16.data(), prefix_chars), hdr.hash_factor);

        if (static_cast<uint64_t>(hdr.hash_offset) +
                static_cast<uint64_t>(hdr.count) * sizeof(ApiSetHashEntryV6) >
            buffer_.size())
        {
            return std::nullopt;
        }
        if (static_cast<uint64_t>(hdr.entry_offset) +
                static_cast<uint64_t>(hdr.count) * sizeof(ApiSetNamespaceEntryV6) >
            buffer_.size())
        {
            return std::nullopt;
        }

        const auto* hashes =
            reinterpret_cast<const ApiSetHashEntryV6*>(buffer_.data() + hdr.hash_offset);
        const auto* entries =
            reinterpret_cast<const ApiSetNamespaceEntryV6*>(buffer_.data() + hdr.entry_offset);

        // Binary search for lower_bound of target_hash.
        uint32_t lo = 0;
        uint32_t hi = hdr.count;
        while (lo < hi)
        {
            const uint32_t mid = lo + (hi - lo) / 2;
            if (hashes[mid].hash < target_hash)
            {
                lo = mid + 1;
            }
            else
            {
                hi = mid;
            }
        }

        for (uint32_t i = lo; i < hdr.count && hashes[i].hash == target_hash; ++i)
        {
            const uint32_t idx = hashes[i].index;
            if (idx >= hdr.count)
            {
                continue;
            }
            const auto& ns = entries[idx];
            if (ns.hashed_length != prefix_chars * sizeof(char16_t))
            {
                continue;
            }
            if (static_cast<uint64_t>(ns.name_offset) + ns.name_length > buffer_.size())
            {
                continue;
            }
            const auto* entry_chars = reinterpret_cast<const char16_t*>(buffer_.data() + ns.name_offset);
            const std::string entry_prefix = utf16ToAsciiLower(entry_chars, prefix_chars);
            if (entry_prefix != norm.substr(0, prefix_chars))
            {
                continue;
            }
            if (ns.value_count == 0 ||
                static_cast<uint64_t>(ns.value_offset) +
                        static_cast<uint64_t>(ns.value_count) * sizeof(ApiSetValueEntryV6) >
                    buffer_.size())
            {
                return std::nullopt;
            }
            // Value entry 0 is the default host DLL (when name_length == 0).
            const auto* vals =
                reinterpret_cast<const ApiSetValueEntryV6*>(buffer_.data() + ns.value_offset);
            const auto& v = vals[0];
            if (v.value_length == 0 ||
                static_cast<uint64_t>(v.value_offset) + v.value_length > buffer_.size())
            {
                return std::nullopt;
            }
            const auto* host_chars = reinterpret_cast<const char16_t*>(buffer_.data() + v.value_offset);
            return utf16ToAsciiLower(host_chars, v.value_length / sizeof(char16_t));
        }

        return std::nullopt;
    }
} // namespace ame::nt
