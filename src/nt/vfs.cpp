#include "nt/vfs.hpp"
#include "common/types.hpp"
#include "platform/host_file.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <system_error>
#include <vector>

namespace ame::nt
{
    namespace
    {
        constexpr int64_t kWindowsEpochOffset100ns = 116444736000000000LL;

        int seek64(std::FILE* f, int64_t offset, int origin) noexcept
        {
            return platform::hostFileSeek(f, offset, origin);
        }

        int64_t tell64(std::FILE* f) noexcept
        {
            return platform::hostFileTell(f);
        }

        bool truncate64(std::FILE* f, int64_t new_size) noexcept
        {
            if (std::fflush(f) != 0)
            {
                return false;
            }
            return platform::hostFileTruncate(f, new_size);
        }

        bool startsWithIcase(std::string_view text, std::string_view prefix) noexcept
        {
            if (text.size() < prefix.size())
            {
                return false;
            }
            for (size_t i = 0; i < prefix.size(); ++i)
            {
                const auto a = static_cast<unsigned char>(text[i]);
                const auto b = static_cast<unsigned char>(prefix[i]);
                if (std::tolower(a) != std::tolower(b))
                {
                    return false;
                }
            }
            return true;
        }
    } // namespace

    int64_t unixTimeToFiletime(int64_t unix_seconds, int64_t unix_nanoseconds) noexcept
    {
        return unix_seconds * 10'000'000LL + (unix_nanoseconds / 100LL) + kWindowsEpochOffset100ns;
    }

    NtFile::NtFile(std::string win_path, std::filesystem::path host_path, std::FILE* file, uint32_t access_mask,
                     bool delete_on_close)
        : NtObject(ObjectType::file, win_path),
          win_path_(std::move(win_path)),
          host_path_(std::move(host_path)),
          file_(file),
          is_directory_(false),
          delete_on_close_(delete_on_close),
          access_mask_(access_mask)
    {
    }

    NtFile::NtFile(std::string win_path, std::filesystem::path host_path, uint32_t access_mask, bool delete_on_close)
        : NtObject(ObjectType::file, win_path),
          win_path_(std::move(win_path)),
          host_path_(std::move(host_path)),
          file_(nullptr),
          is_directory_(true),
          delete_on_close_(delete_on_close),
          access_mask_(access_mask)
    {
    }

    NtFile::~NtFile()
    {
        std::lock_guard lock(mutex_);
        if (file_)
        {
            std::fclose(file_);
            file_ = nullptr;
        }
        if (delete_on_close_ && !host_path_.empty())
        {
            std::error_code ec;
            std::filesystem::remove(host_path_, ec);
        }
    }

    Ntstatus NtFile::read(void* buffer, size_t length, std::optional<int64_t> byte_offset, size_t& bytes_read)
    {
        bytes_read = 0;
        if (length > 0 && !buffer)
        {
            return kStatusInvalidParameter;
        }
        std::lock_guard lock(mutex_);
        if (is_directory_)
        {
            return kStatusFileIsADirectory;
        }
        if (!file_)
        {
            return kStatusInvalidHandle;
        }
        if (byte_offset.has_value() && *byte_offset >= 0)
        {
            if (seek64(file_, *byte_offset, SEEK_SET) != 0)
            {
                return kStatusInvalidParameter;
            }
        }
        if (length == 0)
        {
            return kStatusSuccess;
        }
        std::clearerr(file_);
        const size_t n = std::fread(buffer, 1, length, file_);
        bytes_read = n;
        if (n == 0)
        {
            if (std::feof(file_))
            {
                std::clearerr(file_);
                return kStatusEndOfFile;
            }
            return kStatusAccessDenied;
        }
        return kStatusSuccess;
    }

    Ntstatus NtFile::write(const void* buffer, size_t length, std::optional<int64_t> byte_offset, size_t& bytes_written)
    {
        bytes_written = 0;
        if (length > 0 && !buffer)
        {
            return kStatusInvalidParameter;
        }
        std::lock_guard lock(mutex_);
        if (is_directory_)
        {
            return kStatusFileIsADirectory;
        }
        if (!file_)
        {
            return kStatusInvalidHandle;
        }
        if (byte_offset.has_value())
        {
            if (*byte_offset == -1)
            {
                if (seek64(file_, 0, SEEK_END) != 0)
                {
                    return kStatusInvalidParameter;
                }
            }
            else if (*byte_offset >= 0)
            {
                if (seek64(file_, *byte_offset, SEEK_SET) != 0)
                {
                    return kStatusInvalidParameter;
                }
            }
        }
        if (length == 0)
        {
            return kStatusSuccess;
        }
        std::clearerr(file_);
        const size_t n = std::fwrite(buffer, 1, length, file_);
        std::fflush(file_);
        bytes_written = n;
        if (n < length && std::ferror(file_))
        {
            return kStatusAccessDenied;
        }
        return kStatusSuccess;
    }

    Ntstatus NtFile::seek(int64_t offset)
    {
        if (offset < 0)
        {
            return kStatusInvalidParameter;
        }
        std::lock_guard lock(mutex_);
        if (is_directory_ || !file_)
        {
            return kStatusInvalidParameter;
        }
        return seek64(file_, offset, SEEK_SET) == 0 ? kStatusSuccess : kStatusInvalidParameter;
    }

    int64_t NtFile::position() const
    {
        std::lock_guard lock(mutex_);
        if (is_directory_ || !file_)
        {
            return 0;
        }
        const int64_t pos = tell64(file_);
        return pos >= 0 ? pos : 0;
    }

    Ntstatus NtFile::setEndOfFile(int64_t new_size)
    {
        if (new_size < 0)
        {
            return kStatusInvalidParameter;
        }
        std::lock_guard lock(mutex_);
        if (is_directory_ || !file_)
        {
            return kStatusInvalidParameter;
        }
        return truncate64(file_, new_size) ? kStatusSuccess : kStatusAccessDenied;
    }

    void NtFile::setDeleteOnClose(bool value) noexcept
    {
        std::lock_guard lock(mutex_);
        delete_on_close_ = value;
    }

    bool NtFile::deleteOnClose() const noexcept
    {
        std::lock_guard lock(mutex_);
        return delete_on_close_;
    }

    Ntstatus NtFile::queryStandardInfo(FileStandardInformation& out) const
    {
        std::lock_guard lock(mutex_);
        out = {};
        out.number_of_links = 1;
        out.delete_pending = delete_on_close_ ? 1 : 0;
        out.directory = is_directory_ ? 1 : 0;
        if (is_directory_)
        {
            out.allocation_size = 0;
            out.end_of_file = 0;
            return kStatusSuccess;
        }
        if (file_)
        {
            std::fflush(file_);
        }
        std::error_code ec;
        const auto sz = std::filesystem::file_size(host_path_, ec);
        if (ec)
        {
            return kStatusObjectNameNotFound;
        }
        out.end_of_file = static_cast<int64_t>(sz);
        out.allocation_size = static_cast<int64_t>(alignUp(static_cast<uint64_t>(sz), kPageSize));
        return kStatusSuccess;
    }

    Ntstatus NtFile::queryBasicInfo(FileBasicInformation& out) const
    {
        std::lock_guard lock(mutex_);
        if (file_)
        {
            std::fflush(file_);
        }
        return queryBasicInfoForPath(host_path_, out);
    }

    Ntstatus NtFile::queryBasicInfoForPath(const std::filesystem::path& host_path, FileBasicInformation& out)
    {
        out = {};
        platform::HostFileStatInfo st{};
        if (!platform::hostFileStat(host_path, st))
        {
            return kStatusObjectNameNotFound;
        }
        out.creation_time = unixTimeToFiletime(st.creation_seconds, st.creation_nanoseconds);
        out.last_access_time = unixTimeToFiletime(st.access_seconds, st.access_nanoseconds);
        out.last_write_time = unixTimeToFiletime(st.write_seconds, st.write_nanoseconds);
        out.change_time = out.last_write_time;
        out.file_attributes = st.is_directory ? kFileAttributeDirectory : kFileAttributeNormal;
        return kStatusSuccess;
    }

    char Vfs::normalizeDrive(char drive_letter) noexcept
    {
        return static_cast<char>(std::toupper(static_cast<unsigned char>(drive_letter)));
    }

    bool Vfs::iequalsAscii(std::string_view a, std::string_view b) noexcept
    {
        if (a.size() != b.size())
        {
            return false;
        }
        for (size_t i = 0; i < a.size(); ++i)
        {
            if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
            {
                return false;
            }
        }
        return true;
    }

    void Vfs::mountDrive(char drive_letter, std::filesystem::path host_root)
    {
        const char key = normalizeDrive(drive_letter);
        std::lock_guard lock(mutex_);
        mounts_[key] = std::move(host_root);
    }

    void Vfs::unmountDrive(char drive_letter)
    {
        const char key = normalizeDrive(drive_letter);
        std::lock_guard lock(mutex_);
        mounts_.erase(key);
    }

    void Vfs::mountPath(std::string_view windows_prefix, std::filesystem::path host_root)
    {
        std::string stripped = stripNtPrefix(windows_prefix);
        if (stripped.size() < 2 || !std::isalpha(static_cast<unsigned char>(stripped[0])) || stripped[1] != ':')
        {
            return;
        }
        PathMount pm{};
        pm.drive = normalizeDrive(stripped[0]);
        pm.host_root = std::move(host_root);
        size_t pos = 2;
        while (pos < stripped.size())
        {
            while (pos < stripped.size() && stripped[pos] == '\\')
            {
                ++pos;
            }
            if (pos >= stripped.size())
            {
                break;
            }
            size_t end = stripped.find('\\', pos);
            if (end == std::string::npos)
            {
                end = stripped.size();
            }
            std::string comp = stripped.substr(pos, end - pos);
            if (!comp.empty() && comp != ".")
            {
                pm.components.push_back(std::move(comp));
            }
            pos = end;
        }
        std::lock_guard lock(mutex_);
        path_mounts_.push_back(std::move(pm));
    }

    std::optional<std::filesystem::path> Vfs::driveRoot(char drive_letter) const
    {
        const char key = normalizeDrive(drive_letter);
        std::lock_guard lock(mutex_);
        auto it = mounts_.find(key);
        if (it == mounts_.end())
        {
            return std::nullopt;
        }
        return it->second;
    }

    std::string Vfs::stripNtPrefix(std::string_view path)
    {
        std::string s(path);
        std::replace(s.begin(), s.end(), '/', '\\');

        std::string_view sv = s;
        static constexpr std::string_view kPrefixes[] = {
            "\\GLOBAL??\\",
            "\\DosDevices\\",
            "\\??\\",
            "\\\\?\\",
            "\\\\.\\",
        };
        for (const auto prefix : kPrefixes)
        {
            if (startsWithIcase(sv, prefix))
            {
                sv.remove_prefix(prefix.size());
                break;
            }
        }
        // Handle leading backslash before drive letter (e.g. "\C:\foo")
        if (sv.size() >= 3 && sv[0] == '\\' && std::isalpha(static_cast<unsigned char>(sv[1])) && sv[2] == ':')
        {
            sv.remove_prefix(1);
        }
        return std::string(sv);
    }

    std::string Vfs::utf16ToUtf8(std::u16string_view utf16)
    {
        std::string out;
        out.reserve(utf16.size());
        for (size_t i = 0; i < utf16.size(); ++i)
        {
            uint32_t cp = utf16[i];
            if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < utf16.size())
            {
                const uint32_t low = utf16[i + 1];
                if (low >= 0xDC00 && low <= 0xDFFF)
                {
                    cp = 0x10000 + (((cp - 0xD800) << 10) | (low - 0xDC00));
                    ++i;
                }
            }
            if (cp < 0x80)
            {
                out.push_back(static_cast<char>(cp));
            }
            else if (cp < 0x800)
            {
                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            else if (cp < 0x10000)
            {
                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            else
            {
                out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
        }
        return out;
    }

    std::optional<std::string> Vfs::readUnicodeString(const UnicodeString* us)
    {
        if (!us)
        {
            return std::nullopt;
        }
        if (us->length == 0)
        {
            return std::string{};
        }
        if (!us->buffer || (us->length & 1u) != 0)
        {
            return std::nullopt;
        }
        const auto* chars = reinterpret_cast<const char16_t*>(us->buffer);
        const size_t count = us->length / sizeof(char16_t);
        return utf16ToUtf8(std::u16string_view(chars, count));
    }

    std::optional<std::string> Vfs::resolveObjectPath(const ObjectAttributes* oa, const HandleTable& handles)
    {
        if (!oa || !oa->object_name)
        {
            return std::nullopt;
        }
        auto name = readUnicodeString(reinterpret_cast<const UnicodeString*>(oa->object_name));
        if (!name)
        {
            return std::nullopt;
        }
        if (oa->root_directory != 0)
        {
            auto root = handles.lookupAs<NtFile>(oa->root_directory);
            if (!root)
            {
                return std::nullopt;
            }
            std::string combined = root->winPath();
            if (!combined.empty() && combined.back() != '\\' && combined.back() != '/')
            {
                combined.push_back('\\');
            }
            combined.append(*name);
            return combined;
        }
        return name;
    }

    std::optional<Vfs::ResolvedPath> Vfs::resolve(std::string_view windows_path) const
    {
        std::string stripped = stripNtPrefix(windows_path);
        if (stripped.size() < 2 || !std::isalpha(static_cast<unsigned char>(stripped[0])) || stripped[1] != ':')
        {
            return std::nullopt;
        }

        const char drive = normalizeDrive(stripped[0]);

        // Split relative components and normalize "." and ".." without escaping root.
        std::vector<std::string> components;
        size_t pos = 2;
        while (pos < stripped.size())
        {
            while (pos < stripped.size() && stripped[pos] == '\\')
            {
                ++pos;
            }
            if (pos >= stripped.size())
            {
                break;
            }
            size_t end = stripped.find('\\', pos);
            if (end == std::string::npos)
            {
                end = stripped.size();
            }
            std::string comp = stripped.substr(pos, end - pos);
            if (comp == ".")
            {
                // skip
            }
            else if (comp == "..")
            {
                if (!components.empty())
                {
                    components.pop_back();
                }
            }
            else if (!comp.empty())
            {
                components.push_back(std::move(comp));
            }
            pos = end;
        }

        // Select longest matching sub-path mount, falling back to drive mount.
        std::filesystem::path host_base;
        size_t start_comp = 0;
        {
            std::lock_guard lock(mutex_);
            size_t best_len = 0;
            bool found_submount = false;
            for (const auto& pm : path_mounts_)
            {
                if (pm.drive != drive || pm.components.size() > components.size() || pm.components.size() < best_len)
                {
                    continue;
                }
                bool match = true;
                for (size_t i = 0; i < pm.components.size(); ++i)
                {
                    if (!iequalsAscii(pm.components[i], components[i]))
                    {
                        match = false;
                        break;
                    }
                }
                if (match)
                {
                    best_len = pm.components.size();
                    host_base = pm.host_root;
                    start_comp = best_len;
                    found_submount = true;
                }
            }
            if (!found_submount)
            {
                auto it = mounts_.find(drive);
                if (it == mounts_.end())
                {
                    return std::nullopt;
                }
                host_base = it->second;
            }
        }

        // Build normalized Windows path
        std::string norm_win;
        norm_win.push_back(drive);
        norm_win.push_back(':');
        if (components.empty())
        {
            norm_win.push_back('\\');
        }
        else
        {
            for (const auto& c : components)
            {
                norm_win.push_back('\\');
                norm_win.append(c);
            }
        }

        // Walk host filesystem with case-insensitive fallback on each component.
        std::filesystem::path current = std::move(host_base);
        std::error_code ec;
        bool parent_exists = std::filesystem::exists(current, ec) && std::filesystem::is_directory(current, ec);
        if (start_comp != 0 && start_comp == components.size())
        {
            // The mount names this exact path (e.g. a single synthesized DLL), so its parent is the mount point's.
            parent_exists = true;
        }

        for (size_t i = start_comp; i < components.size(); ++i)
        {
            const bool is_last = (i + 1 == components.size());
            const auto& comp = components[i];
            std::filesystem::path direct = current / comp;

            if (std::filesystem::exists(direct, ec))
            {
                current = std::move(direct);
                if (!is_last)
                {
                    parent_exists = std::filesystem::is_directory(current, ec);
                }
                continue;
            }

            // Case-insensitive directory scan
            bool matched = false;
            if (parent_exists && std::filesystem::is_directory(current, ec))
            {
                for (const auto& entry : std::filesystem::directory_iterator(current, ec))
                {
                    const auto fname = entry.path().filename().string();
                    if (iequalsAscii(fname, comp))
                    {
                        current = entry.path();
                        matched = true;
                        break;
                    }
                }
            }

            if (matched)
            {
                if (!is_last)
                {
                    parent_exists = std::filesystem::is_directory(current, ec);
                }
            }
            else
            {
                current /= comp;
                if (!is_last)
                {
                    parent_exists = false;
                }
            }
        }

        ResolvedPath res{};
        res.host_path = std::move(current);
        res.normalized_win_path = std::move(norm_win);
        res.exists = std::filesystem::exists(res.host_path, ec);
        res.parent_exists = parent_exists;
        res.is_directory = res.exists && std::filesystem::is_directory(res.host_path, ec);
        return res;
    }

    Ntstatus Vfs::openFile(std::string_view windows_path, uint32_t desired_access, uint32_t create_disposition,
                            uint32_t create_options, std::shared_ptr<NtFile>& out_file, uint64_t& out_info) const
    {
        out_file.reset();
        out_info = 0;

        auto resolved = resolve(windows_path);
        if (!resolved)
        {
            return kStatusObjectPathNotFound;
        }
        if (!resolved->parent_exists)
        {
            return kStatusObjectPathNotFound;
        }

        const bool want_dir = (create_options & kFileDirectoryFile) != 0;
        const bool forbid_dir = (create_options & kFileNonDirectoryFile) != 0;
        const bool delete_on_close = (create_options & kFileDeleteOnClose) != 0;

        if (resolved->exists && resolved->is_directory)
        {
            if (forbid_dir)
            {
                return kStatusFileIsADirectory;
            }
            if (create_disposition == kFileCreate)
            {
                return kStatusObjectNameCollision;
            }
            if (create_disposition != kFileOpen && create_disposition != kFileOpenIf)
            {
                return kStatusAccessDenied;
            }
            out_file = std::make_shared<NtFile>(resolved->normalized_win_path, resolved->host_path, desired_access,
                                                 delete_on_close);
            out_info = kFileOpened;
            return kStatusSuccess;
        }

        if (want_dir)
        {
            if (resolved->exists)
            {
                return kStatusNotADirectory;
            }
            if (create_disposition != kFileCreate && create_disposition != kFileOpenIf)
            {
                return kStatusObjectNameNotFound;
            }
            std::error_code ec;
            if (!std::filesystem::create_directory(resolved->host_path, ec))
            {
                return kStatusAccessDenied;
            }
            out_file = std::make_shared<NtFile>(resolved->normalized_win_path, resolved->host_path, desired_access,
                                                 delete_on_close);
            out_info = kFileCreated;
            return kStatusSuccess;
        }

        // Regular file disposition rules
        if (create_disposition == kFileCreate && resolved->exists)
        {
            out_info = kFileExists;
            return kStatusObjectNameCollision;
        }
        if ((create_disposition == kFileOpen || create_disposition == kFileOverwrite) && !resolved->exists)
        {
            out_info = kFileDoesNotExist;
            return kStatusObjectNameNotFound;
        }

        const bool wants_write =
            (desired_access & (kGenericWrite | kGenericAll | kFileWriteData | kFileAppendData)) != 0;
        const bool truncating = (create_disposition == kFileSupersede || create_disposition == kFileOverwrite ||
                                 create_disposition == kFileOverwriteIf);
        const bool creating = (create_disposition == kFileCreate || create_disposition == kFileOpenIf ||
                               create_disposition == kFileSupersede || create_disposition == kFileOverwriteIf);

        const char* mode = "rb";
        if (truncating || (creating && !resolved->exists))
        {
            mode = "w+b";
        }
        else if (wants_write)
        {
            mode = "r+b";
        }
        else
        {
            mode = "rb";
        }

        std::FILE* fp = std::fopen(resolved->host_path.string().c_str(), mode);
        if (!fp)
        {
            if (errno == ENOENT)
            {
                return kStatusObjectNameNotFound;
            }
            return kStatusAccessDenied;
        }

        if (resolved->exists)
        {
            if (create_disposition == kFileSupersede)
            {
                out_info = kFileSuperseded;
            }
            else if (create_disposition == kFileOverwrite || create_disposition == kFileOverwriteIf)
            {
                out_info = kFileOverwritten;
            }
            else
            {
                out_info = kFileOpened;
            }
        }
        else
        {
            out_info = kFileCreated;
        }

        out_file = std::make_shared<NtFile>(resolved->normalized_win_path, resolved->host_path, fp, desired_access,
                                             delete_on_close);
        return kStatusSuccess;
    }
} // namespace ame::nt
