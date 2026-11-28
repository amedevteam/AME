#include "platform/host_file.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include <string>
#include <system_error>

namespace ame::platform
{
    int64_t hostFileSeek(std::FILE* file, int64_t offset, int origin) noexcept
    {
        return static_cast<int64_t>(::fseeko(file, static_cast<off_t>(offset), origin));
    }

    int64_t hostFileTell(std::FILE* file) noexcept
    {
        return static_cast<int64_t>(::ftello(file));
    }

    bool hostFileTruncate(std::FILE* file, int64_t new_size) noexcept
    {
        return ::ftruncate(::fileno(file), static_cast<off_t>(new_size)) == 0;
    }

    bool hostFileStat(const std::filesystem::path& path, HostFileStatInfo& out) noexcept
    {
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0)
        {
            return false;
        }
#if defined(__APPLE__)
        out.creation_seconds = static_cast<int64_t>(st.st_ctimespec.tv_sec);
        out.creation_nanoseconds = static_cast<int64_t>(st.st_ctimespec.tv_nsec);
        out.access_seconds = static_cast<int64_t>(st.st_atimespec.tv_sec);
        out.access_nanoseconds = static_cast<int64_t>(st.st_atimespec.tv_nsec);
        out.write_seconds = static_cast<int64_t>(st.st_mtimespec.tv_sec);
        out.write_nanoseconds = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
#else
        out.creation_seconds = static_cast<int64_t>(st.st_ctim.tv_sec);
        out.creation_nanoseconds = static_cast<int64_t>(st.st_ctim.tv_nsec);
        out.access_seconds = static_cast<int64_t>(st.st_atim.tv_sec);
        out.access_nanoseconds = static_cast<int64_t>(st.st_atim.tv_nsec);
        out.write_seconds = static_cast<int64_t>(st.st_mtim.tv_sec);
        out.write_nanoseconds = static_cast<int64_t>(st.st_mtim.tv_nsec);
#endif
        out.is_directory = S_ISDIR(st.st_mode);
        return true;
    }

    namespace
    {
        bool writeAll(int fd, std::span<const uint8_t> bytes) noexcept
        {
            size_t done = 0;
            while (done < bytes.size())
            {
                const ssize_t n = ::write(fd, bytes.data() + done, bytes.size() - done);
                if (n <= 0)
                {
                    return false;
                }
                done += static_cast<size_t>(n);
            }
            return true;
        }
    } // namespace

    std::filesystem::path hostFileCreateEphemeral(std::string_view name, std::span<const uint8_t> bytes) noexcept
    {
        const std::string name_str(name);
#if defined(__linux__)
        // The fd stays open for the process lifetime; /proc/self/fd/N reopens it with a fresh file offset.
        const int fd = ::memfd_create(name_str.c_str(), MFD_CLOEXEC);
        if (fd < 0)
        {
            return {};
        }
        if (!writeAll(fd, bytes))
        {
            ::close(fd);
            return {};
        }
        return std::filesystem::path("/proc/self/fd") / std::to_string(fd);
#else
        std::error_code ec;
        const auto dir = std::filesystem::temp_directory_path(ec) / ("ame-" + std::to_string(::getpid()));
        std::filesystem::create_directories(dir, ec);
        const auto path = dir / name_str;
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        if (fd < 0)
        {
            return {};
        }
        const bool ok = write_all(fd, bytes);
        ::close(fd);
        return ok ? path : std::filesystem::path{};
#endif
    }
} // namespace ame::platform
