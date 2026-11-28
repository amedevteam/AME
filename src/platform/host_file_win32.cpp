#include "platform/host_file.hpp"

#include <io.h>
#include <process.h>
#include <sys/stat.h>

#include <string>
#include <system_error>

namespace ame::platform
{
    int64_t hostFileSeek(std::FILE* file, int64_t offset, int origin) noexcept
    {
        return _fseeki64(file, offset, origin);
    }

    int64_t hostFileTell(std::FILE* file) noexcept
    {
        return _ftelli64(file);
    }

    bool hostFileTruncate(std::FILE* file, int64_t new_size) noexcept
    {
        return _chsize_s(_fileno(file), new_size) == 0;
    }

    bool hostFileStat(const std::filesystem::path& path, HostFileStatInfo& out) noexcept
    {
        struct _stat64 st{};
        if (_wstat64(path.c_str(), &st) != 0)
        {
            return false;
        }
        out.creation_seconds = static_cast<int64_t>(st.st_ctime);
        out.access_seconds = static_cast<int64_t>(st.st_atime);
        out.write_seconds = static_cast<int64_t>(st.st_mtime);
        out.is_directory = (st.st_mode & _S_IFDIR) != 0;
        return true;
    }

    std::filesystem::path hostFileCreateEphemeral(std::string_view name, std::span<const uint8_t> bytes) noexcept
    {
        std::error_code ec;
        const auto dir = std::filesystem::temp_directory_path(ec) / ("ame-" + std::to_string(_getpid()));
        std::filesystem::create_directories(dir, ec);
        const auto path = dir / std::string(name);
        std::FILE* f = _wfopen(path.c_str(), L"wb");
        if (!f)
        {
            return {};
        }
        const bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
        std::fclose(f);
        return ok ? path : std::filesystem::path{};
    }
} // namespace ame::platform
