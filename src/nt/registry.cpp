#include "nt/registry.hpp"
#include "nt/vfs.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <span>

namespace ame::nt
{
    struct Registry::KeyNode
    {
        std::u16string name{};
        std::weak_ptr<KeyNode> parent{};
        std::vector<std::shared_ptr<KeyNode>> children{}; // sorted case-insensitively, as hive indexes are
        std::vector<RegistryValue> values{};              // insertion order
        int64_t last_write_time{};
        bool deleted{false};
    };

    namespace
    {
        char16_t upcase(char16_t c) noexcept
        {
            if ((c >= u'a' && c <= u'z') || (c >= 0xE0 && c <= 0xFE && c != 0xF7))
            {
                return static_cast<char16_t>(c - 0x20);
            }
            return c;
        }

        int icompare(std::u16string_view a, std::u16string_view b) noexcept
        {
            const size_t n = std::min(a.size(), b.size());
            for (size_t i = 0; i < n; ++i)
            {
                const char16_t ca = upcase(a[i]);
                const char16_t cb = upcase(b[i]);
                if (ca != cb)
                {
                    return ca < cb ? -1 : 1;
                }
            }
            if (a.size() == b.size())
            {
                return 0;
            }
            return a.size() < b.size() ? -1 : 1;
        }

        int64_t nowFiletime() noexcept
        {
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::system_clock::now().time_since_epoch())
                                .count();
            return unixTimeToFiletime(ns / 1'000'000'000LL, ns % 1'000'000'000LL);
        }

        // Splits on '\' and drops empty components (leading/trailing/double separators).
        std::vector<std::u16string_view> splitPath(std::u16string_view path)
        {
            std::vector<std::u16string_view> parts;
            size_t start = 0;
            while (start <= path.size())
            {
                const size_t end = path.find(u'\\', start);
                const size_t stop = end == std::u16string_view::npos ? path.size() : end;
                if (stop > start)
                {
                    parts.push_back(path.substr(start, stop - start));
                }
                if (end == std::u16string_view::npos)
                {
                    break;
                }
                start = end + 1;
            }
            return parts;
        }

        std::vector<uint8_t> utf16Bytes(std::u16string_view s, bool terminate)
        {
            std::vector<uint8_t> out((s.size() + (terminate ? 1 : 0)) * sizeof(char16_t), 0);
            if (!s.empty())
            {
                std::memcpy(out.data(), s.data(), s.size() * sizeof(char16_t));
            }
            return out;
        }

        struct SeedEntry
        {
            std::u16string_view key{};  // relative to the hive root
            std::u16string_view name{}; // empty name + kRegNone: the key only
            uint32_t type{kRegNone};
            std::u16string_view text{}; // REG_SZ / REG_EXPAND_SZ
            uint32_t dword{};           // REG_DWORD
        };

        // HKLM keys Windows user-mode code queries during process start. Hive roots are upper case because a key
        // keeps the case it was created with. Keys a stock install lacks (SafeBoot\Option, Srp\GP\DLL, Session
        // Manager\Segment Heap, Safer\CodeIdentifiers, IFEO\<image>) are left out so those lookups stay not-found.
        constexpr SeedEntry kMachineSeed[] = {
            {u"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", u"ProcessorNameString", kRegSz, u"AMD Custom APU 0405"},
            {u"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", u"Identifier", kRegSz, u"AMD64 Family 23 Model 71 Stepping 0"},
            {u"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", u"VendorIdentifier", kRegSz, u"AuthenticAMD"},
            {u"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", u"~MHz", kRegDword, {}, 3800},
            {u"SAM"},
            {u"SECURITY"},
            {u"SOFTWARE\\Classes"},
            {u"SOFTWARE\\Microsoft\\Cryptography", u"MachineGuid", kRegSz, u"6f1c9a5e-3b2d-4c7a-9e41-a0d2c3b4e5f6"},
            {u"SOFTWARE\\Microsoft\\Windows\\CurrentVersion", u"ProgramFilesDir", kRegSz, u"C:\\Program Files"},
            {u"SOFTWARE\\Microsoft\\Windows\\CurrentVersion", u"CommonFilesDir", kRegSz, u"C:\\Program Files\\Common Files"},
            {u"SOFTWARE\\Microsoft\\Windows\\CurrentVersion", u"ProgramDataDir", kRegSz, u"C:\\ProgramData"},
            {u"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", u"ProductName", kRegSz, u"Windows 10 Pro"},
            {u"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", u"EditionID", kRegSz, u"Professional"},
            {u"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", u"InstallationType", kRegSz, u"Client"},
            {u"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", u"CurrentVersion", kRegSz, u"6.3"},
            {u"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", u"CurrentBuild", kRegSz, u"26100"},
            {u"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", u"CurrentBuildNumber", kRegSz, u"26100"},
            {u"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", u"CurrentMajorVersionNumber", kRegDword, {}, 10},
            {u"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", u"CurrentMinorVersionNumber", kRegDword, {}, 0},
            {u"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", u"UBR", kRegDword, {}, 0},
            {u"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", u"DisplayVersion", kRegSz, u"24H2"},
            {u"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", u"SystemRoot", kRegSz, u"C:\\Windows"},
            {u"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\Image File Execution Options"},
            // GDK's inline XSystemGetDeviceType reads HKLM\...\CurrentVersion\OEM\ConsoleMode:
            // 0x60 = XboxScarlettLockhart (Series S, 6), 0x64 = XboxScarlettAnaconda (Series X, 7).
            {u"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion\\OEM", u"ConsoleMode", kRegDword, {}, 0x60u},
            {u"SOFTWARE\\Policies\\Microsoft"},
            {u"SYSTEM\\CurrentControlSet\\Control\\FileSystem", u"LongPathsEnabled", kRegDword, {}, 0},
            // GameOS ntdll!RtlpQueryNlsSystemCodePages falls back to CP_UTF8 when these are absent; seed the same.
            {u"SYSTEM\\CurrentControlSet\\Control\\Nls\\CodePage", u"ACP", kRegSz, u"65001"},
            {u"SYSTEM\\CurrentControlSet\\Control\\Nls\\CodePage", u"OEMCP", kRegSz, u"65001"},
            {u"SYSTEM\\CurrentControlSet\\Control\\Nls\\CodePage", u"MACCP", kRegSz, u"10000"},
            {u"SYSTEM\\CurrentControlSet\\Control\\Nls\\Language", u"Default", kRegSz, u"0409"},
            {u"SYSTEM\\CurrentControlSet\\Control\\Nls\\Language", u"InstallLanguage", kRegSz, u"0409"},
            {u"SYSTEM\\CurrentControlSet\\Control\\Nls\\Locale", u"", kRegSz, u"00000409"},
            // Session Manager: only values equal to the stock Windows defaults.
            {u"SYSTEM\\CurrentControlSet\\Control\\Session Manager", u"GlobalFlag", kRegDword, {}, 0},
            {u"SYSTEM\\CurrentControlSet\\Control\\Session Manager", u"CriticalSectionTimeout", kRegDword, {}, 2592000},
            {u"SYSTEM\\CurrentControlSet\\Control\\Session Manager", u"SafeDllSearchMode", kRegDword, {}, 1},
            {u"SYSTEM\\CurrentControlSet\\Control\\Session Manager", u"ProtectionMode", kRegDword, {}, 1},
            {u"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment", u"ComSpec", kRegExpandSz, u"%SystemRoot%\\system32\\cmd.exe"},
            {u"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment", u"OS", kRegSz, u"Windows_NT"},
            {u"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment", u"Path", kRegExpandSz, u"%SystemRoot%\\system32;%SystemRoot%"},
            {u"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment", u"PROCESSOR_ARCHITECTURE", kRegSz, u"AMD64"},
            {u"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment", u"TEMP", kRegExpandSz, u"%SystemRoot%\\TEMP"},
            {u"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment", u"TMP", kRegExpandSz, u"%SystemRoot%\\TEMP"},
            {u"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Environment", u"windir", kRegExpandSz, u"%SystemRoot%"},
            {u"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Kernel"},
            {u"SYSTEM\\CurrentControlSet\\Control\\Session Manager\\Memory Management"},
            {u"SYSTEM\\CurrentControlSet\\Services"},
        };

        // Seeded into both \REGISTRY\USER\.DEFAULT and the token user's hive (HKEY_CURRENT_USER).
        constexpr SeedEntry kUserSeed[] = {
            {u"Control Panel\\International", u"LocaleName", kRegSz, u"en-US"},
            {u"Control Panel\\International", u"Locale", kRegSz, u"00000409"},
            {u"Software\\Microsoft\\Windows\\CurrentVersion"},
        };
    } // namespace

    Registry::Registry()
        : root_(std::make_shared<KeyNode>())
    {
        seedDefaults();
    }

    Registry::~Registry() = default;

    bool Registry::iequals(std::u16string_view a, std::u16string_view b) noexcept
    {
        return a.size() == b.size() && icompare(a, b) == 0;
    }

    std::shared_ptr<Registry::KeyNode> Registry::findChildLocked(const KeyNode& parent,
                                                                     std::u16string_view name) const
    {
        auto it = std::lower_bound(parent.children.begin(), parent.children.end(), name,
                                   [](const std::shared_ptr<KeyNode>& child, std::u16string_view n) {
                                       return icompare(child->name, n) < 0;
                                   });
        if (it != parent.children.end() && icompare((*it)->name, name) == 0)
        {
            return *it;
        }
        return nullptr;
    }

    std::shared_ptr<Registry::KeyNode> Registry::walkLocked(const std::shared_ptr<KeyNode>& start,
                                                               std::u16string_view path,
                                                               std::u16string_view* missing_leaf) const
    {
        const auto parts = splitPath(path);
        std::shared_ptr<KeyNode> cur = start ? start : root_;
        for (size_t i = 0; i < parts.size(); ++i)
        {
            auto next = findChildLocked(*cur, parts[i]);
            if (!next)
            {
                if (missing_leaf && i + 1 == parts.size())
                {
                    *missing_leaf = parts[i];
                    return cur;
                }
                return nullptr;
            }
            cur = std::move(next);
        }
        return cur;
    }

    std::shared_ptr<Registry::KeyNode> Registry::openKey(const std::shared_ptr<KeyNode>& parent,
                                                            std::u16string_view path) const
    {
        std::lock_guard lock(mutex_);
        if (parent && parent->deleted)
        {
            return nullptr;
        }
        return walkLocked(parent, path, nullptr);
    }

    Ntstatus Registry::createKey(const std::shared_ptr<KeyNode>& parent, std::u16string_view path,
                                  std::shared_ptr<KeyNode>& out, uint32_t& disposition)
    {
        std::lock_guard lock(mutex_);
        if (parent && parent->deleted)
        {
            return kStatusKeyDeleted;
        }
        std::u16string_view leaf{};
        auto node = walkLocked(parent, path, &leaf);
        if (!node)
        {
            return kStatusObjectNameNotFound;
        }
        if (leaf.empty())
        {
            out = std::move(node);
            disposition = kRegOpenedExistingKey;
            return kStatusSuccess;
        }
        auto child = std::make_shared<KeyNode>();
        child->name = std::u16string(leaf);
        child->parent = node;
        child->last_write_time = nowFiletime();
        auto pos = std::lower_bound(node->children.begin(), node->children.end(), leaf,
                                    [](const std::shared_ptr<KeyNode>& c, std::u16string_view n) {
                                        return icompare(c->name, n) < 0;
                                    });
        node->children.insert(pos, child);
        node->last_write_time = child->last_write_time;
        out = std::move(child);
        disposition = kRegCreatedNewKey;
        return kStatusSuccess;
    }

    Ntstatus Registry::deleteKey(const std::shared_ptr<KeyNode>& key)
    {
        std::lock_guard lock(mutex_);
        if (!key || key->deleted)
        {
            return kStatusSuccess;
        }
        auto parent = key->parent.lock();
        if (!parent || parent == root_ || !key->children.empty())
        {
            return kStatusCannotDelete;
        }
        std::erase(parent->children, key);
        key->deleted = true;
        return kStatusSuccess;
    }

    bool Registry::isDeleted(const KeyNode& key) const
    {
        std::lock_guard lock(mutex_);
        return key.deleted;
    }

    std::u16string Registry::keyName(const KeyNode& key) const
    {
        std::lock_guard lock(mutex_);
        return key.name;
    }

    std::u16string Registry::fullPath(const KeyNode& key) const
    {
        std::lock_guard lock(mutex_);
        std::vector<const KeyNode*> chain;
        for (const KeyNode* cur = &key; cur && cur != root_.get();)
        {
            chain.push_back(cur);
            auto p = cur->parent.lock();
            cur = p.get();
        }
        std::u16string out;
        for (auto it = chain.rbegin(); it != chain.rend(); ++it)
        {
            out.push_back(u'\\');
            out += (*it)->name;
        }
        return out.empty() ? std::u16string(u"\\") : out;
    }

    Registry::KeyInfo Registry::queryInfo(const KeyNode& key) const
    {
        std::lock_guard lock(mutex_);
        KeyInfo info{};
        info.sub_keys = static_cast<uint32_t>(key.children.size());
        info.values = static_cast<uint32_t>(key.values.size());
        info.last_write_time = key.last_write_time;
        for (const auto& c : key.children)
        {
            info.max_name_len = std::max(info.max_name_len, static_cast<uint32_t>(c->name.size() * sizeof(char16_t)));
        }
        for (const auto& v : key.values)
        {
            info.max_value_name_len =
                std::max(info.max_value_name_len, static_cast<uint32_t>(v.name.size() * sizeof(char16_t)));
            info.max_value_data_len = std::max(info.max_value_data_len, static_cast<uint32_t>(v.data.size()));
        }
        return info;
    }

    std::optional<Registry::SubKeyEntry> Registry::enumSubKey(const KeyNode& key, uint32_t index) const
    {
        std::lock_guard lock(mutex_);
        if (index >= key.children.size())
        {
            return std::nullopt;
        }
        return SubKeyEntry{key.children[index]->name, key.children[index]->last_write_time};
    }

    std::optional<RegistryValue> Registry::enumValue(const KeyNode& key, uint32_t index) const
    {
        std::lock_guard lock(mutex_);
        if (index >= key.values.size())
        {
            return std::nullopt;
        }
        return key.values[index];
    }

    std::optional<RegistryValue> Registry::queryValue(const KeyNode& key, std::u16string_view name) const
    {
        std::lock_guard lock(mutex_);
        for (const auto& v : key.values)
        {
            if (iequals(v.name, name))
            {
                return v;
            }
        }
        return std::nullopt;
    }

    Ntstatus Registry::setValue(const std::shared_ptr<KeyNode>& key, std::u16string_view name, uint32_t type,
                                 const void* data, size_t size)
    {
        std::lock_guard lock(mutex_);
        if (!key || key->deleted)
        {
            return kStatusKeyDeleted;
        }
        std::vector<uint8_t> bytes(size);
        if (size != 0)
        {
            std::memcpy(bytes.data(), data, size);
        }
        key->last_write_time = nowFiletime();
        for (auto& v : key->values)
        {
            if (iequals(v.name, name))
            {
                v.type = type;
                v.data = std::move(bytes);
                return kStatusSuccess;
            }
        }
        key->values.push_back(RegistryValue{std::u16string(name), type, std::move(bytes)});
        return kStatusSuccess;
    }

    Ntstatus Registry::deleteValue(const std::shared_ptr<KeyNode>& key, std::u16string_view name)
    {
        std::lock_guard lock(mutex_);
        if (!key || key->deleted)
        {
            return kStatusKeyDeleted;
        }
        const auto removed =
            std::erase_if(key->values, [&](const RegistryValue& v) { return iequals(v.name, name); });
        if (removed == 0)
        {
            return kStatusObjectNameNotFound;
        }
        key->last_write_time = nowFiletime();
        return kStatusSuccess;
    }

    std::shared_ptr<Registry::KeyNode> Registry::ensureKey(std::u16string_view path)
    {
        std::shared_ptr<KeyNode> cur = root_;
        for (const auto part : splitPath(path))
        {
            std::shared_ptr<KeyNode> next;
            uint32_t disposition = 0;
            if (createKey(cur, part, next, disposition) != kStatusSuccess)
            {
                return nullptr;
            }
            cur = std::move(next);
        }
        return cur;
    }

    void Registry::seedString(std::u16string_view key_path, std::u16string_view name, std::u16string_view value,
                               uint32_t type)
    {
        const auto bytes = utf16Bytes(value, true);
        (void)setValue(ensureKey(key_path), name, type, bytes.data(), bytes.size());
    }

    void Registry::seedDword(std::u16string_view key_path, std::u16string_view name, uint32_t value)
    {
        (void)setValue(ensureKey(key_path), name, kRegDword, &value, sizeof(value));
    }

    void Registry::seedDefaults()
    {
        const auto apply = [this](const std::u16string& hive_root, std::span<const SeedEntry> entries) {
            for (const auto& e : entries)
            {
                const std::u16string path = hive_root + u"\\" + std::u16string(e.key);
                switch (e.type)
                {
                case kRegNone: (void)ensureKey(path); break;
                case kRegDword: seedDword(path, e.name, e.dword); break;
                default: seedString(path, e.name, e.text, e.type); break;
                }
            }
        };

        apply(u"\\REGISTRY\\MACHINE", kMachineSeed);
        apply(u"\\REGISTRY\\USER\\.DEFAULT", kUserSeed);
        apply(u"\\REGISTRY\\USER\\" + std::u16string(kRegistryUserSid), kUserSeed);
    }
} // namespace ame::nt
