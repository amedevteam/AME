#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ame::dev
{
    struct ArchiveShader
    {
        size_t file_offset{0};
        // Shader name recovered from the length-prefixed string preceding a shaders.rpf record (empty for raw DXBC).
        std::string name{};
        std::vector<uint8_t> dxbc{};
    };

    std::optional<std::vector<uint8_t>> readWholeFile(const std::filesystem::path& path, std::string* error = nullptr);

    // Extracts every DXBC container from a shaders.rpf archive (raw-deflate 0x000DDCE7 records) or, when no such
    // records exist, from any file embedding plain DXBC blobs (DLL/EXE/.dxbc). Results are in file order.
    std::vector<ArchiveShader> collectDxbcContainers(std::span<const uint8_t> buf);

    // The shaders.rpf record named `name` (e.g. "GpuParticleSort:CS_GpuSorting_Flip_c9a64187_Wrapped"), without
    // inflating the rest of the archive.
    std::optional<ArchiveShader> findNamedDxbc(std::span<const uint8_t> buf, std::string_view name);

    // "0x<HEX>", as archive offsets appear in labels and dump file names.
    std::string hexOffset(size_t off);
    // The body of a JSON string literal for `s`.
    std::string jsonEscape(std::string_view s);
} // namespace ame::dev
