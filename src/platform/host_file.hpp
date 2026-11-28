#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <span>
#include <string_view>

namespace ame::platform
{
    // Thin host file primitives. Implementing these per-OS keeps <io.h>/<unistd.h> and
    // large-file quirks out of the NT VFS layer.

    int64_t hostFileSeek(std::FILE* file, int64_t offset, int origin) noexcept;
    int64_t hostFileTell(std::FILE* file) noexcept;
    bool hostFileTruncate(std::FILE* file, int64_t new_size) noexcept;

    struct HostFileStatInfo
    {
        int64_t creation_seconds{};
        int64_t creation_nanoseconds{};
        int64_t access_seconds{};
        int64_t access_nanoseconds{};
        int64_t write_seconds{};
        int64_t write_nanoseconds{};
        bool is_directory{false};
    };

    bool hostFileStat(const std::filesystem::path& path, HostFileStatInfo& out) noexcept;

    // Stores `bytes` in an unnamed host file and returns a path that std::FILE and stat can open for the rest of
    // the process lifetime (memfd on Linux, a per-process temp file elsewhere). Empty path on failure.
    std::filesystem::path hostFileCreateEphemeral(std::string_view name, std::span<const uint8_t> bytes) noexcept;
} // namespace ame::platform
