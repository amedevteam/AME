#pragma once

#include "nt/handle_table.hpp"
#include "nt/nt_types.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ame::nt
{
    int64_t unixTimeToFiletime(int64_t unix_seconds, int64_t unix_nanoseconds = 0) noexcept;

    class NtFile final : public NtObject
    {
      public:
        NtFile(std::string win_path, std::filesystem::path host_path, std::FILE* file, uint32_t access_mask,
                bool delete_on_close = false);
        NtFile(std::string win_path, std::filesystem::path host_path, uint32_t access_mask,
                bool delete_on_close = false); // Directory handle
        ~NtFile() override;

        Ntstatus read(void* buffer, size_t length, std::optional<int64_t> byte_offset, size_t& bytes_read);
        Ntstatus write(const void* buffer, size_t length, std::optional<int64_t> byte_offset, size_t& bytes_written);
        Ntstatus seek(int64_t offset);
        int64_t position() const;
        Ntstatus setEndOfFile(int64_t new_size);

        void setDeleteOnClose(bool value) noexcept;
        bool deleteOnClose() const noexcept;

        Ntstatus queryStandardInfo(FileStandardInformation& out) const;
        Ntstatus queryBasicInfo(FileBasicInformation& out) const;

        static Ntstatus queryBasicInfoForPath(const std::filesystem::path& host_path, FileBasicInformation& out);

        const std::string& winPath() const noexcept { return win_path_; }
        const std::filesystem::path& hostPath() const noexcept { return host_path_; }
        bool isDirectory() const noexcept { return is_directory_; }
        uint32_t accessMask() const noexcept { return access_mask_; }

      private:
        std::string win_path_{};
        std::filesystem::path host_path_{};
        std::FILE* file_{nullptr};
        bool is_directory_{false};
        bool delete_on_close_{false};
        uint32_t access_mask_{0};
        mutable std::mutex mutex_{};
    };

    class Vfs
    {
      public:
        struct ResolvedPath
        {
            std::filesystem::path host_path{};
            std::string normalized_win_path{};
            bool exists{false};
            bool parent_exists{false};
            bool is_directory{false};
        };

        Vfs() = default;
        ~Vfs() = default;

        Vfs(const Vfs&) = delete;
        Vfs& operator=(const Vfs&) = delete;

        void mountDrive(char drive_letter, std::filesystem::path host_root);
        void unmountDrive(char drive_letter);
        void mountPath(std::string_view windows_prefix, std::filesystem::path host_root);
        std::optional<std::filesystem::path> driveRoot(char drive_letter) const;

        std::optional<ResolvedPath> resolve(std::string_view windows_path) const;

        Ntstatus openFile(std::string_view windows_path, uint32_t desired_access, uint32_t create_disposition,
                           uint32_t create_options, std::shared_ptr<NtFile>& out_file, uint64_t& out_info) const;

        static std::string stripNtPrefix(std::string_view path);
        static std::string utf16ToUtf8(std::u16string_view utf16);
        static std::optional<std::string> readUnicodeString(const UnicodeString* us);
        static std::optional<std::string> resolveObjectPath(const ObjectAttributes* oa, const HandleTable& handles);

      private:
        struct PathMount
        {
            char drive{};
            std::vector<std::string> components{};
            std::filesystem::path host_root{};
        };

        static char normalizeDrive(char d) noexcept;
        static bool iequalsAscii(std::string_view a, std::string_view b) noexcept;

        mutable std::mutex mutex_{};
        std::unordered_map<char, std::filesystem::path> mounts_{};
        std::vector<PathMount> path_mounts_{};
    };
} // namespace ame::nt
