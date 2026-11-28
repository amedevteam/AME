#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ame::pe
{
    struct DataDirectory
    {
        uint32_t rva{};
        uint32_t size{};
    };

    struct SectionHeader
    {
        std::string name{};
        uint32_t virtual_size{};
        uint32_t virtual_address{};
        uint32_t raw_size{};
        uint32_t raw_offset{};
        uint32_t characteristics{};
    };

    struct ImportSymbol
    {
        bool by_ordinal{false};
        uint16_t ordinal{};
        uint16_t hint{};
        std::string name{};
        uint32_t iat_rva{};
    };

    struct ImportModule
    {
        std::string dll_name{};
        std::vector<ImportSymbol> symbols{};
    };

    struct ExportSymbol
    {
        uint32_t ordinal{};
        uint32_t rva{};
        std::string name{};
        std::string forwarder{};
    };

    struct RelocationEntry
    {
        uint32_t rva{};
        uint8_t type{};
    };

    struct TlsDirectory
    {
        uint64_t raw_data_start{};
        uint64_t raw_data_end{};
        uint64_t index_va{};
        uint64_t callbacks_va{};
        uint32_t zero_fill_size{};
        uint32_t characteristics{};
    };

    struct Image
    {
        uint16_t machine{};
        uint16_t characteristics{};
        uint32_t time_date_stamp{};
        uint64_t image_base{};
        uint32_t entry_point_rva{};
        uint32_t size_of_image{};
        uint32_t size_of_headers{};
        uint32_t check_sum{};
        uint32_t section_alignment{};
        uint32_t file_alignment{};
        uint16_t subsystem{};
        uint16_t dll_characteristics{};
        uint64_t size_of_stack_reserve{};
        uint64_t size_of_stack_commit{};
        uint64_t size_of_heap_reserve{};
        uint64_t size_of_heap_commit{};

        std::vector<DataDirectory> directories{};
        std::vector<SectionHeader> sections{};
        std::vector<ImportModule> imports{};
        std::vector<ExportSymbol> exports{};
        std::vector<RelocationEntry> relocations{};
        std::optional<TlsDirectory> tls{};
        std::vector<uint8_t> raw_bytes{};

        std::optional<size_t> rvaToFileOffset(uint32_t rva) const noexcept;
        std::optional<const ExportSymbol*> findExport(std::string_view name) const noexcept;
        std::optional<const ExportSymbol*> findExportOrdinal(uint32_t ordinal) const noexcept;

        static std::optional<Image> parse(std::span<const uint8_t> data, std::string* error = nullptr);
        static std::optional<Image> loadFile(const std::filesystem::path& path, std::string* error = nullptr);
    };

    // Looks up a named export of an image already mapped at `image_base` (headers and export directory resident).
    // Returns the export's absolute address, or 0. Forwarders are returned as-is (their address is the string).
    uint64_t findMappedExport(uint64_t image_base, std::string_view name) noexcept;
} // namespace ame::pe
