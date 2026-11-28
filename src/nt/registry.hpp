#pragma once

#include "nt/handle_table.hpp"
#include "nt/nt_types.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ame::nt
{
    // Registry value types (REG_*).
    constexpr uint32_t kRegNone = 0;
    constexpr uint32_t kRegSz = 1;
    constexpr uint32_t kRegExpandSz = 2;
    constexpr uint32_t kRegBinary = 3;
    constexpr uint32_t kRegDword = 4;
    constexpr uint32_t kRegMultiSz = 7;
    constexpr uint32_t kRegQword = 11;

    // SID of the primary token user; HKEY_CURRENT_USER resolves to \Registry\User\<this SID>.
    inline constexpr std::u16string_view kRegistryUserSid = u"S-1-5-21-1004336348-1177238915-682003330-1001";
    inline constexpr uint32_t kRegistryUserSidSubAuthorities[5] = {21u, 1004336348u, 1177238915u, 682003330u, 1001u};

    // NtCreateKey disposition.
    constexpr uint32_t kRegCreatedNewKey = 1;
    constexpr uint32_t kRegOpenedExistingKey = 2;

    struct RegistryValue
    {
        std::u16string name{};
        uint32_t type{kRegNone};
        std::vector<uint8_t> data{};
    };

    // In-memory registry tree seeded with the keys Windows user-mode code queries during process start.
    // Paths are NT object paths ("\Registry\Machine\..."); lookups are case-insensitive and keys keep the
    // case they were created with. Nodes are reference counted so open handles survive key deletion
    // (operations on them then report STATUS_KEY_DELETED).
    class Registry
    {
      public:
        struct KeyNode;

        struct KeyInfo
        {
            uint32_t sub_keys{};
            uint32_t values{};
            uint32_t max_name_len{};       // bytes, longest subkey name
            uint32_t max_value_name_len{}; // bytes
            uint32_t max_value_data_len{};
            int64_t last_write_time{};
        };

        struct SubKeyEntry
        {
            std::u16string name{};
            int64_t last_write_time{};
        };

        Registry();
        ~Registry();

        Registry(const Registry&) = delete;
        Registry& operator=(const Registry&) = delete;

        // Resolves `path` relative to `parent` (nullptr = absolute from the object root).
        std::shared_ptr<KeyNode> openKey(const std::shared_ptr<KeyNode>& parent, std::u16string_view path) const;
        // Opens or creates the leaf key; intermediate keys must already exist (as on Windows).
        Ntstatus createKey(const std::shared_ptr<KeyNode>& parent, std::u16string_view path,
                            std::shared_ptr<KeyNode>& out, uint32_t& disposition);
        Ntstatus deleteKey(const std::shared_ptr<KeyNode>& key);

        bool isDeleted(const KeyNode& key) const;
        std::u16string keyName(const KeyNode& key) const;
        std::u16string fullPath(const KeyNode& key) const;
        KeyInfo queryInfo(const KeyNode& key) const;

        std::optional<SubKeyEntry> enumSubKey(const KeyNode& key, uint32_t index) const;
        std::optional<RegistryValue> enumValue(const KeyNode& key, uint32_t index) const;
        std::optional<RegistryValue> queryValue(const KeyNode& key, std::u16string_view name) const;
        Ntstatus setValue(const std::shared_ptr<KeyNode>& key, std::u16string_view name, uint32_t type,
                           const void* data, size_t size);
        Ntstatus deleteValue(const std::shared_ptr<KeyNode>& key, std::u16string_view name);

        // Seeding helpers for embedders adding keys (absolute paths, e.g. u"\\REGISTRY\\MACHINE\\SOFTWARE\\Foo").
        std::shared_ptr<KeyNode> ensureKey(std::u16string_view path);
        void seedString(std::u16string_view key_path, std::u16string_view name, std::u16string_view value,
                         uint32_t type = kRegSz);
        void seedDword(std::u16string_view key_path, std::u16string_view name, uint32_t value);

        static bool iequals(std::u16string_view a, std::u16string_view b) noexcept;

      private:
        void seedDefaults();
        std::shared_ptr<KeyNode> findChildLocked(const KeyNode& parent, std::u16string_view name) const;
        std::shared_ptr<KeyNode> walkLocked(const std::shared_ptr<KeyNode>& start, std::u16string_view path,
                                              std::u16string_view* missing_leaf) const;

        mutable std::mutex mutex_{};
        std::shared_ptr<KeyNode> root_{};
    };

    class NtRegistryKey final : public NtObject
    {
      public:
        explicit NtRegistryKey(std::shared_ptr<Registry::KeyNode> node)
            : NtObject(ObjectType::key),
              node_(std::move(node))
        {
        }

        const std::shared_ptr<Registry::KeyNode>& node() const noexcept { return node_; }

      private:
        std::shared_ptr<Registry::KeyNode> node_{};
    };
} // namespace ame::nt
