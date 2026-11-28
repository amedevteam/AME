#include "nt/syscalls/syscalls_internal.hpp"
#include "nt/sync_objects.hpp"
#include "common/log.hpp"
#include "nt/guest_info.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <string_view>

namespace ame::nt::syscalls
{
    namespace
    {
        Ntstatus openFileCommon(WindowsRuntime& rt, uint64_t* file_handle_out, uint32_t desired_access,
                                  const ObjectAttributes* oa, IoStatusBlock* iosb, uint32_t create_disposition,
                                  uint32_t create_options)
        {
            if (!file_handle_out || !oa || !iosb)
            {
                return kStatusInvalidParameter;
            }

            auto win_path = Vfs::resolveObjectPath(oa, rt.handles());
            if (!win_path || win_path->empty())
            {
                iosb->status = kStatusObjectNameInvalid;
                iosb->information = 0;
                return kStatusObjectNameInvalid;
            }

            std::shared_ptr<NtFile> file;
            uint64_t info = 0;
            const Ntstatus st =
                rt.filesystem().openFile(*win_path, desired_access, create_disposition, create_options, file, info);

            iosb->status = st;
            iosb->information = info;
            if (st != kStatusSuccess)
            {
                AME_LOG_DEBUG("nt", "open '%s' (access=0x%X disposition=%u options=0x%X) -> 0x%08X", win_path->c_str(),
                              desired_access, create_disposition, create_options, static_cast<uint32_t>(st));
                return st;
            }

            *file_handle_out = rt.handles().insert(std::move(file));
            AME_LOG_DEBUG("nt", "open '%s' (access=0x%X disposition=%u options=0x%X) -> handle 0x%llX", win_path->c_str(),
                          desired_access, create_disposition, create_options,
                          static_cast<unsigned long long>(*file_handle_out));
            return kStatusSuccess;
        }
    } // namespace

    Ntstatus sysNtCreateFile(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto* file_handle_out = reinterpret_cast<uint64_t*>(f.arg(0));
        const uint32_t desired_access = static_cast<uint32_t>(f.arg(1));
        const auto* oa = reinterpret_cast<const ObjectAttributes*>(f.arg(2));
        auto* iosb = reinterpret_cast<IoStatusBlock*>(f.arg(3));
        const uint32_t create_disposition = static_cast<uint32_t>(f.arg(7));
        const uint32_t create_options = static_cast<uint32_t>(f.arg(8));
        return openFileCommon(rt, file_handle_out, desired_access, oa, iosb, create_disposition, create_options);
    }

    Ntstatus sysNtOpenFile(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto* file_handle_out = reinterpret_cast<uint64_t*>(f.arg(0));
        const uint32_t desired_access = static_cast<uint32_t>(f.arg(1));
        const auto* oa = reinterpret_cast<const ObjectAttributes*>(f.arg(2));
        auto* iosb = reinterpret_cast<IoStatusBlock*>(f.arg(3));
        const uint32_t open_options = static_cast<uint32_t>(f.arg(5));
        return openFileCommon(rt, file_handle_out, desired_access, oa, iosb, kFileOpen, open_options);
    }

    Ntstatus sysNtReadFile(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint64_t file_handle = f.arg(0);
        const uint64_t event_handle = f.arg(1);
        auto* iosb = reinterpret_cast<IoStatusBlock*>(f.arg(4));
        void* buffer = reinterpret_cast<void*>(f.arg(5));
        const uint32_t length = static_cast<uint32_t>(f.arg(6));
        const auto* byte_offset_ptr = reinterpret_cast<const int64_t*>(f.arg(7));

        if (!iosb)
        {
            return kStatusInvalidParameter;
        }
        auto file = rt.handles().lookupAs<NtFile>(file_handle);
        if (!file)
        {
            return kStatusInvalidHandle;
        }

        std::shared_ptr<NtEvent> ev;
        if (event_handle != 0)
        {
            ev = rt.handles().lookupAs<NtEvent>(event_handle);
            if (!ev)
            {
                return kStatusInvalidHandle;
            }
            ev->reset();
        }

        std::optional<int64_t> offset;
        if (byte_offset_ptr)
        {
            offset = *byte_offset_ptr;
        }

        size_t bytes_read = 0;
        const Ntstatus st = file->read(buffer, length, offset, bytes_read);
        iosb->status = st;
        iosb->information = bytes_read;
        if (ev)
        {
            ev->set();
        }
        return st;
    }

    Ntstatus sysNtWriteFile(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint64_t file_handle = f.arg(0);
        const uint64_t event_handle = f.arg(1);
        auto* iosb = reinterpret_cast<IoStatusBlock*>(f.arg(4));
        const void* buffer = reinterpret_cast<const void*>(f.arg(5));
        const uint32_t length = static_cast<uint32_t>(f.arg(6));
        const auto* byte_offset_ptr = reinterpret_cast<const int64_t*>(f.arg(7));

        if (!iosb)
        {
            return kStatusInvalidParameter;
        }
        auto file = rt.handles().lookupAs<NtFile>(file_handle);
        if (!file)
        {
            return kStatusInvalidHandle;
        }

        std::shared_ptr<NtEvent> ev;
        if (event_handle != 0)
        {
            ev = rt.handles().lookupAs<NtEvent>(event_handle);
            if (!ev)
            {
                return kStatusInvalidHandle;
            }
            ev->reset();
        }

        std::optional<int64_t> offset;
        if (byte_offset_ptr)
        {
            offset = *byte_offset_ptr;
        }

        size_t bytes_written = 0;
        const Ntstatus st = file->write(buffer, length, offset, bytes_written);
        iosb->status = st;
        iosb->information = bytes_written;
        if (ev)
        {
            ev->set();
        }
        return st;
    }

    Ntstatus sysNtQueryInformationFile(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint64_t file_handle = f.arg(0);
        auto* iosb = reinterpret_cast<IoStatusBlock*>(f.arg(1));
        void* buffer = reinterpret_cast<void*>(f.arg(2));
        const uint32_t length = static_cast<uint32_t>(f.arg(3));
        const uint32_t info_class = static_cast<uint32_t>(f.arg(4));

        if (!iosb || !buffer)
        {
            return kStatusInvalidParameter;
        }
        auto file = rt.handles().lookupAs<NtFile>(file_handle);
        if (!file)
        {
            return kStatusInvalidHandle;
        }

        Ntstatus st = kStatusInvalidInfoClass;
        uint64_t written = 0;

        switch (info_class)
        {
        case kFileBasicInformation: {
            if (length < sizeof(FileBasicInformation))
            {
                return kStatusInfoLengthMismatch;
            }
            FileBasicInformation info{};
            st = file->queryBasicInfo(info);
            if (st == kStatusSuccess)
            {
                std::memcpy(buffer, &info, sizeof(info));
                written = sizeof(info);
            }
            break;
        }
        case kFileStandardInformation: {
            if (length < sizeof(FileStandardInformation))
            {
                return kStatusInfoLengthMismatch;
            }
            FileStandardInformation info{};
            st = file->queryStandardInfo(info);
            if (st == kStatusSuccess)
            {
                std::memcpy(buffer, &info, sizeof(info));
                written = sizeof(info);
            }
            break;
        }
        case kFilePositionInformation: {
            if (length < sizeof(FilePositionInformation))
            {
                return kStatusInfoLengthMismatch;
            }
            FilePositionInformation info{};
            info.current_byte_offset = file->position();
            std::memcpy(buffer, &info, sizeof(info));
            written = sizeof(info);
            st = kStatusSuccess;
            break;
        }
        default:
            st = kStatusNotSupported;
            break;
        }

        iosb->status = st;
        iosb->information = written;
        return st;
    }

    Ntstatus sysNtSetInformationFile(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint64_t file_handle = f.arg(0);
        auto* iosb = reinterpret_cast<IoStatusBlock*>(f.arg(1));
        const void* buffer = reinterpret_cast<const void*>(f.arg(2));
        const uint32_t length = static_cast<uint32_t>(f.arg(3));
        const uint32_t info_class = static_cast<uint32_t>(f.arg(4));

        if (!iosb || !buffer)
        {
            return kStatusInvalidParameter;
        }
        auto file = rt.handles().lookupAs<NtFile>(file_handle);
        if (!file)
        {
            return kStatusInvalidHandle;
        }

        Ntstatus st = kStatusNotSupported;
        switch (info_class)
        {
        case kFileBasicInformation:
            if (length < sizeof(FileBasicInformation))
            {
                return kStatusInfoLengthMismatch;
            }
            st = kStatusSuccess;
            break;
        case kFileDispositionInformation: {
            if (length < sizeof(FileDispositionInformation))
            {
                return kStatusInfoLengthMismatch;
            }
            FileDispositionInformation info{};
            std::memcpy(&info, buffer, sizeof(info));
            file->setDeleteOnClose(info.delete_file != 0);
            st = kStatusSuccess;
            break;
        }
        case kFilePositionInformation: {
            if (length < sizeof(FilePositionInformation))
            {
                return kStatusInfoLengthMismatch;
            }
            FilePositionInformation info{};
            std::memcpy(&info, buffer, sizeof(info));
            st = file->seek(info.current_byte_offset);
            break;
        }
        case kFileEndOfFileInformation: {
            if (length < sizeof(FileEndOfFileInformation))
            {
                return kStatusInfoLengthMismatch;
            }
            FileEndOfFileInformation info{};
            std::memcpy(&info, buffer, sizeof(info));
            st = file->setEndOfFile(info.end_of_file);
            break;
        }
        default:
            st = kStatusNotSupported;
            break;
        }

        iosb->status = st;
        iosb->information = 0;
        return st;
    }

    Ntstatus sysNtQueryAttributesFile(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const auto* oa = reinterpret_cast<const ObjectAttributes*>(f.arg(0));
        auto* out_info = reinterpret_cast<FileBasicInformation*>(f.arg(1));
        if (!oa || !out_info)
        {
            return kStatusInvalidParameter;
        }
        auto win_path = Vfs::resolveObjectPath(oa, rt.handles());
        if (!win_path || win_path->empty())
        {
            return kStatusObjectNameInvalid;
        }
        auto resolved = rt.filesystem().resolve(*win_path);
        if (!resolved || !resolved->exists)
        {
            AME_LOG_DEBUG("nt", "query attributes '%s' -> not found", win_path->c_str());
            return kStatusObjectNameNotFound;
        }
        return NtFile::queryBasicInfoForPath(resolved->host_path, *out_info);
    }

    Ntstatus sysNtQueryVolumeInformationFile(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        // FS_INFORMATION_CLASS
        constexpr uint32_t kFileFsVolumeInformation = 1;
        constexpr uint32_t kFileFsSizeInformation = 3;
        constexpr uint32_t kFileFsDeviceInformation = 4;
        constexpr uint32_t kFileFsAttributeInformation = 5;
        constexpr uint32_t kFileFsFullSizeInformation = 7;
        constexpr uint32_t kFileFsSectorSizeInformation = 11;

        constexpr uint32_t kFileDeviceDisk = 7;
        constexpr uint32_t kFileDeviceIsMounted = 0x20;
        // FILE_CASE_SENSITIVE_SEARCH | FILE_CASE_PRESERVED_NAMES | FILE_UNICODE_ON_DISK | FILE_NAMED_STREAMS
        constexpr uint32_t kNtfsAttributes = 0x00040007u;
        constexpr std::u16string_view kFsName = u"NTFS";
        constexpr int64_t kTotalUnits = 0x4000000;     // 256 GiB of 4 KiB clusters
        constexpr int64_t kAvailableUnits = 0x2000000; // 128 GiB free
        constexpr uint32_t kSectorsPerUnit = 8;
        constexpr uint32_t kBytesPerSector = 512;

        auto* iosb = reinterpret_cast<IoStatusBlock*>(f.arg(1));
        void* buffer = reinterpret_cast<void*>(f.arg(2));
        const uint32_t length = static_cast<uint32_t>(f.arg(3));
        const uint32_t info_class = static_cast<uint32_t>(f.arg(4));
        if (!iosb)
        {
            return kStatusInvalidParameter;
        }
        if (!rt.handles().lookupAs<NtFile>(f.arg(0)))
        {
            return kStatusInvalidHandle;
        }

        uint64_t required = 0;
        Ntstatus st = kStatusSuccess;
        switch (info_class)
        {
        case kFileFsVolumeInformation: {
            GuestInfoBuilder<FileFsVolumeInformation> out(offsetof(FileFsVolumeInformation, volume_label));
            out.fixed.volume_serial_number = 0x1A2B3C4Du;
            st = out.write(buffer, length, kStatusInfoLengthMismatch, &required);
            break;
        }
        case kFileFsSizeInformation:
            st = writeGuestStruct(buffer, length,
                                    FileFsSizeInformation{
                                        .total_allocation_units = kTotalUnits,
                                        .available_allocation_units = kAvailableUnits,
                                        .sectors_per_allocation_unit = kSectorsPerUnit,
                                        .bytes_per_sector = kBytesPerSector,
                                    },
                                    kStatusInfoLengthMismatch, &required);
            break;
        case kFileFsDeviceInformation:
            st = writeGuestStruct(buffer, length,
                                    FileFsDeviceInformation{
                                        .device_type = kFileDeviceDisk,
                                        .characteristics = kFileDeviceIsMounted,
                                    },
                                    kStatusInfoLengthMismatch, &required);
            break;
        case kFileFsAttributeInformation: {
            GuestInfoBuilder<FileFsAttributeInformation> out(
                offsetof(FileFsAttributeInformation, file_system_name));
            out.fixed.file_system_attributes = kNtfsAttributes;
            out.fixed.maximum_component_name_length = 255;
            out.fixed.file_system_name_length = static_cast<uint32_t>(kFsName.size() * sizeof(char16_t));
            out.append(kFsName);
            st = out.write(buffer, length, kStatusInfoLengthMismatch, &required);
            break;
        }
        case kFileFsFullSizeInformation:
            st = writeGuestStruct(buffer, length,
                                    FileFsFullSizeInformation{
                                        .total_allocation_units = kTotalUnits,
                                        .caller_available_allocation_units = kAvailableUnits,
                                        .actual_available_allocation_units = kAvailableUnits,
                                        .sectors_per_allocation_unit = kSectorsPerUnit,
                                        .bytes_per_sector = kBytesPerSector,
                                    },
                                    kStatusInfoLengthMismatch, &required);
            break;
        case kFileFsSectorSizeInformation:
            st = writeGuestStruct(buffer, length,
                                    FileFsSectorSizeInformation{
                                        .logical_bytes_per_sector = kBytesPerSector,
                                        .physical_bytes_per_sector_for_atomicity = 4096,
                                        .physical_bytes_per_sector_for_performance = 4096,
                                        .file_system_effective_physical_bytes_per_sector_for_atomicity = 4096,
                                    },
                                    kStatusInfoLengthMismatch, &required);
            break;
        default:
            AME_LOG_WARN("nt", "NtQueryVolumeInformationFile: unsupported info_class=%u", info_class);
            return kStatusInvalidInfoClass;
        }

        if (st == kStatusSuccess || st == kStatusBufferOverflow)
        {
            iosb->status = st;
            iosb->information = std::min<uint64_t>(required, length);
        }
        return st;
    }
} // namespace ame::nt::syscalls

