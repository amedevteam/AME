#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ame::nt
{
    // Exact Windows 10/11 API_SET_NAMESPACE v6 binary structures (PEB->ApiSetMap).
    struct ApiSetNamespaceV6
    {
        uint32_t version{};      // 6
        uint32_t size{};         // Total byte size of schema block
        uint32_t flags{};        // 0 or 1 (API_SET_SCHEMA_FLAGS_SEALED)
        uint32_t count{};        // Number of namespace entries
        uint32_t entry_offset{}; // Offset to ApiSetNamespaceEntryV6[count]
        uint32_t hash_offset{};  // Offset to ApiSetHashEntryV6[count]
        uint32_t hash_factor{};  // 31 (0x1F)
    };
    static_assert(sizeof(ApiSetNamespaceV6) == 0x1C);

    struct ApiSetNamespaceEntryV6
    {
        uint32_t flags{};         // 0 or 1 (sealed)
        uint32_t name_offset{};   // UTF-16LE contract name without ".dll"
        uint32_t name_length{};   // Byte length of name (excluding NUL)
        uint32_t hashed_length{}; // Byte length of prefix before last '-'
        uint32_t value_offset{};  // Offset to ApiSetValueEntryV6[value_count]
        uint32_t value_count{};   // Number of host mappings
    };
    static_assert(sizeof(ApiSetNamespaceEntryV6) == 0x18);

    struct ApiSetValueEntryV6
    {
        uint32_t flags{};        // 0
        uint32_t name_offset{};  // Optional host override name offset (0 = default)
        uint32_t name_length{};  // 0 = default
        uint32_t value_offset{}; // UTF-16LE target DLL name (with ".dll")
        uint32_t value_length{}; // Byte length of target DLL name (excluding NUL)
    };
    static_assert(sizeof(ApiSetValueEntryV6) == 0x14);

    struct ApiSetHashEntryV6
    {
        uint32_t hash{};  // Hash of lowercased prefix (hashed_length bytes) with hash_factor
        uint32_t index{}; // Index into ApiSetNamespaceEntryV6[]
    };
    static_assert(sizeof(ApiSetHashEntryV6) == 0x08);

    // Manages a live Windows 10/11 API_SET_NAMESPACE v6 binary table mapped into PEB->ApiSetMap.
    class ApisetSchema
    {
      public:
        ApisetSchema() = default;

        // Builds the default Xbox GameOS / Windows 11 API-Set v6 schema in memory.
        void buildDefault();

        // Loads the `.apiset` section from a real Windows `apisetschema.dll`.
        bool loadFromSchemaDll(const std::filesystem::path& path, std::string* error = nullptr);

        // Resolves an API-Set contract name (with or without `.dll`, case-insensitive) to its host DLL.
        std::optional<std::string> resolve(std::string_view contract_name) const;

        uint64_t rawVa() const noexcept
        {
            return buffer_.empty() ? 0 : reinterpret_cast<uint64_t>(buffer_.data());
        }
        const void* rawData() const noexcept { return buffer_.empty() ? nullptr : buffer_.data(); }
        size_t rawSize() const noexcept { return buffer_.size(); }
        uint32_t entryCount() const noexcept;

      private:
        struct EntrySpec
        {
            std::string contract; // lowercase, without ".dll"
            std::string host_dll; // lowercase, with ".dll"
        };

        void serializeV6(std::vector<EntrySpec> entries);
        static uint32_t computeHash(std::u16string_view prefix, uint32_t factor) noexcept;
        static std::string normalizeContract(std::string_view name);

        std::vector<uint8_t> buffer_{};
    };
} // namespace ame::nt
