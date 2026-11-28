#include "nt/syscalls/syscalls_internal.hpp"
#include "common/log.hpp"
#include "common/pe_image.hpp"
#include "common/types.hpp"
#include "nt/guest_info.hpp"
#include "platform/host_vm.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>

namespace ame::nt::syscalls
{
    namespace
    {
        constexpr uint32_t kMemoryWorkingSetExInformation = 4;
        constexpr uint32_t kMemoryImageExtensionInformation = 14;

        constexpr uint32_t kSectionBasicInformation = 0;
        constexpr uint32_t kSectionImageInformation = 1;
        constexpr uint32_t kSectionOriginalBaseInformation = 3;

        constexpr uint32_t kObjOpenIf = 0x00000080u;

        constexpr uint64_t kCsrSharedSectionSize = 0x10000;
        constexpr uint32_t kTimeZoneIdInvalid = 0xFFFFFFFFu;

        // There is no CSRSS: NtConnectPort hands back an all-zero CSR_API_CONNECTINFO, so the "server" maps
        // \Windows\SharedSection at address 0 and every server address below is a plain section offset. The
        // section starts with the per-server-DLL table (PEB->ReadOnlyStaticServerData points at it) and
        // BaseSrv's BASE_STATIC_SERVER_DATA follows, trailed by its strings.
        Ntstatus populateCsrSharedSection(NtSection& sec)
        {
            constexpr uint64_t kBaseDataOffset = sizeof(CsrStaticServerDataTable64);

            GuestInfoBuilder<BaseStaticServerData64> base;
            auto& data = base.fixed;
            auto server_string = [&](UnicodeString& out, std::u16string_view text) {
                const uint32_t rel = base.append(text.data(), text.size() * sizeof(char16_t), alignof(char16_t));
                const char16_t terminator = 0;
                base.append(&terminator, sizeof(terminator));
                out.length = static_cast<uint16_t>(text.size() * sizeof(char16_t));
                out.maximum_length = static_cast<uint16_t>(out.length + sizeof(char16_t));
                out.buffer = kBaseDataOffset + rel;
            };
            // Must agree with KUSER_SHARED_DATA.NtSystemRoot and the C:\ mount; combase's DllMain refuses to
            // run unless it was loaded from GetSystemDirectoryW().
            server_string(data.windows_directory, u"C:\\Windows");
            server_string(data.windows_system_directory, u"C:\\Windows\\System32");
            // Session 1 matches TokenSessionId; kernelbase opens this for every named Create/Open*W.
            server_string(data.named_object_directory, u"\\Sessions\\1\\BaseNamedObjects");
            server_string(data.app_container_named_objects_directory, u"\\Sessions\\1\\AppContainerNamedObjects");
            server_string(data.restricted_named_objects_directory, u"\\Sessions\\1\\BaseNamedObjects\\Restricted");
            data.windows_major_version = 10;
            data.windows_minor_version = 0;
            data.build_number = 26100;
            data.termsrv_client_time_zone_id = kTimeZoneIdInvalid;
            data.base_address = kBaseDataOffset;

            CsrStaticServerDataTable64 table{};
            table.server_data[kBasesrvServerDllIndex] = kBaseDataOffset;

            const size_t total = kBaseDataOffset + base.size();
            if (total > kCsrSharedSectionSize)
            {
                return kStatusBufferTooSmall;
            }
            void* view = platform::vmMapView(sec.hostSection(), 0, kCsrSharedSectionSize, nullptr,
                                               platform::VmPlacement::anywhere,
                                               platform::VmProt::read | platform::VmProt::write);
            if (!view)
            {
                return kStatusNoMemory;
            }
            std::memcpy(view, &table, sizeof(table));
            uint64_t written = 0;
            const Ntstatus st = base.write(static_cast<uint8_t*>(view) + kBaseDataOffset,
                                           kCsrSharedSectionSize - kBaseDataOffset, kStatusBufferTooSmall, &written);
            platform::vmUnmapView(view, kCsrSharedSectionSize);
            return st;
        }

        std::string toLowerAscii(std::string_view in)
        {
            std::string out;
            out.reserve(in.size());
            for (char c : in)
            {
                out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
            }
            return out;
        }

        // Section names are matched on their full object path so a name created relative to a
        // BaseNamedObjects directory handle can be reopened by absolute path and vice versa.
        std::optional<std::string> sectionObjectName(WindowsRuntime& rt, const ObjectAttributes* oa)
        {
            auto name = readOptionalObjectName(oa);
            if (!name || name->empty())
            {
                return std::nullopt;
            }
            if (oa->root_directory != 0)
            {
                if (auto dir = rt.handles().lookup(oa->root_directory); dir && !dir->name().empty())
                {
                    std::string full = dir->name();
                    if (!full.ends_with('\\'))
                    {
                        full.push_back('\\');
                    }
                    full += *name;
                    return toLowerAscii(full);
                }
            }
            return toLowerAscii(*name);
        }

        constexpr std::string_view kKnownDllsPrefix = "\\knowndlls\\";

        // GameOS provides the VC++ runtime itself, so a title's bundled copy (GTA 6 ships 14.29) must not win over
        // it: components built with VS 17.10+ (libHttpClient) constexpr-construct std::mutex, which 14.29's
        // _Mtx_lock dereferences as a null vtable. Serving these as KnownDlls makes ntdll's loader take the
        // System32 copy before searching the DllPath, as it does on Windows.
        constexpr std::array<std::string_view, 10> kSystemProvidedDlls = {
            "msvcp140.dll",      "msvcp140_1.dll",    "msvcp140_2.dll", "msvcp140_atomic_wait.dll",
            "msvcp140_codecvt_ids.dll", "vcruntime140.dll", "vcruntime140_1.dll", "concrt140.dll",
            "vccorlib140.dll",   "vcomp140.dll",
        };

        Ntstatus openKnownDllSection(WindowsRuntime& rt, const std::string& name, uint64_t* handle_out)
        {
            const std::string_view dll = std::string_view(name).substr(kKnownDllsPrefix.size());
            if (std::find(kSystemProvidedDlls.begin(), kSystemProvidedDlls.end(), dll) == kSystemProvidedDlls.end())
            {
                return kStatusObjectNameNotFound;
            }
            std::shared_ptr<NtFile> file;
            uint64_t info = 0;
            const std::string path = "C:\\Windows\\System32\\" + std::string(dll);
            if (rt.filesystem().openFile(path, kFileReadData | kSynchronize, kFileOpen, 0, file, info) !=
                    kStatusSuccess ||
                !file)
            {
                return kStatusObjectNameNotFound;
            }
            auto parsed = pe::Image::loadFile(file->hostPath(), nullptr);
            if (!parsed)
            {
                return kStatusInvalidImageFormat;
            }
            const uint64_t size = alignUp(parsed->size_of_image, kPageSize);
            auto image = std::make_shared<const pe::Image>(std::move(*parsed));
            auto sec = std::make_shared<NtSection>(std::move(file), size, kPageExecute, kSecImage, name, std::move(image));
            *handle_out = rt.handles().insert(std::move(sec));
            return kStatusSuccess;
        }

        uint32_t peSectionProtection(uint32_t characteristics) noexcept
        {
            const bool r = (characteristics & 0x40000000u) != 0;
            const bool w = (characteristics & 0x80000000u) != 0;
            const bool x = (characteristics & 0x20000000u) != 0;
            if (x && w) return kPageExecuteReadWrite;
            if (x && r) return kPageExecuteRead;
            if (x) return kPageExecute;
            if (w) return kPageReadWrite;
            if (r) return kPageReadOnly;
            return kPageNoAccess;
        }

        Ntstatus createSectionCommon(WindowsRuntime& rt, uint64_t* handle_out, const ObjectAttributes* oa,
                                       const int64_t* max_size_ptr, uint32_t page_prot, uint32_t alloc_attrs,
                                       uint64_t file_handle)
        {
            if (!handle_out)
            {
                return kStatusInvalidParameter;
            }

            const auto name = sectionObjectName(rt, oa);
            if (name)
            {
                if (auto existing = rt.handles().findByName(ObjectType::section, *name))
                {
                    if ((oa->attributes & kObjOpenIf) == 0)
                    {
                        return kStatusObjectNameCollision;
                    }
                    *handle_out = rt.handles().insert(std::move(existing));
                    return kStatusObjectNameExists;
                }
            }

            std::shared_ptr<NtFile> backing_file;
            if (file_handle != 0)
            {
                backing_file = rt.handles().lookupAs<NtFile>(file_handle);
                if (!backing_file)
                {
                    return kStatusInvalidHandle;
                }
            }

            std::shared_ptr<const pe::Image> image;
            uint64_t max_size = 0;
            if ((alloc_attrs & kSecImage) != 0)
            {
                if (!backing_file)
                {
                    return kStatusInvalidParameter;
                }
                auto parsed = pe::Image::loadFile(backing_file->hostPath(), nullptr);
                if (!parsed)
                {
                    return kStatusInvalidImageFormat;
                }
                max_size = alignUp(parsed->size_of_image, kPageSize);
                image = std::make_shared<const pe::Image>(std::move(*parsed));
            }
            else if (backing_file)
            {
                FileStandardInformation std_info{};
                if (backing_file->queryStandardInfo(std_info) != kStatusSuccess)
                {
                    return kStatusInvalidParameter;
                }
                const uint64_t file_size = static_cast<uint64_t>(std::max<int64_t>(std_info.end_of_file, 0));
                const uint64_t requested = (max_size_ptr && *max_size_ptr > 0) ? static_cast<uint64_t>(*max_size_ptr)
                                                                                : file_size;
                if (requested == 0)
                {
                    return kStatusMappedFileSizeZero;
                }
                // Views map the host file directly, so the file must cover the section: a writable section
                // extends it (as on Windows), a read-only one larger than the file is refused.
                const uint32_t prot_base = (page_prot ? page_prot : kPageReadWrite) & 0xFF;
                const bool writable = prot_base == kPageReadWrite || prot_base == kPageExecuteReadWrite;
                if (requested > file_size)
                {
                    if (!writable)
                    {
                        return kStatusSectionTooBig;
                    }
                    if (const Ntstatus st = backing_file->setEndOfFile(static_cast<int64_t>(requested));
                        st != kStatusSuccess)
                    {
                        return st;
                    }
                }
                max_size = alignUp(requested, kPageSize);
            }
            else if (max_size_ptr && *max_size_ptr > 0)
            {
                max_size = alignUp(static_cast<uint64_t>(*max_size_ptr), kPageSize);
            }
            else
            {
                return kStatusInvalidParameter;
            }

            auto sec = std::make_shared<NtSection>(std::move(backing_file), max_size,
                                                    page_prot ? page_prot : kPageReadWrite,
                                                    alloc_attrs ? alloc_attrs : kSecCommit, name.value_or(std::string{}),
                                                    std::move(image));
            if (!sec->isImage() && sec->hostSection() == platform::kInvalidVmSection)
            {
                return kStatusNoMemory;
            }
            *handle_out = rt.handles().insert(std::move(sec));
            return kStatusSuccess;
        }

        Ntstatus mapImageView(WindowsRuntime& rt, const std::shared_ptr<NtSection>& sec, uint64_t& base_inout,
                                uint64_t& size_out)
        {
            const pe::Image& img = *sec->image();
            const uint64_t size = alignUp(img.size_of_image, kPageSize);
            uint64_t base = base_inout != 0 ? base_inout : img.image_base;
            uint64_t alloc_size = size;
            if (rt.memory().allocate(base, alloc_size, kMemReserve | kMemCommit, kPageReadWrite) != kStatusSuccess)
            {
                if (base_inout != 0)
                {
                    return kStatusConflictingAddresses;
                }
                base = 0;
                alloc_size = size;
                const Ntstatus st = rt.memory().allocate(base, alloc_size, kMemReserve | kMemCommit, kPageReadWrite);
                if (st != kStatusSuccess)
                {
                    return st;
                }
            }

            auto* dst = reinterpret_cast<uint8_t*>(base);
            const size_t hdr_bytes = std::min<size_t>(img.size_of_headers, img.raw_bytes.size());
            std::memcpy(dst, img.raw_bytes.data(), hdr_bytes);
            for (const auto& s : img.sections)
            {
                if (s.raw_size == 0 || static_cast<size_t>(s.raw_offset) + s.raw_size > img.raw_bytes.size() ||
                    static_cast<uint64_t>(s.virtual_address) + s.raw_size > size)
                {
                    continue;
                }
                const uint32_t copy = s.virtual_size != 0 ? std::min(s.raw_size, s.virtual_size) : s.raw_size;
                std::memcpy(dst + s.virtual_address, img.raw_bytes.data() + s.raw_offset, copy);
            }

            const int64_t delta = static_cast<int64_t>(base - img.image_base);
            if (delta != 0)
            {
                for (const auto& rel : img.relocations)
                {
                    if (rel.type == 10 && static_cast<uint64_t>(rel.rva) + 8 <= size)
                    {
                        uint64_t val = 0;
                        std::memcpy(&val, dst + rel.rva, 8);
                        val = static_cast<uint64_t>(static_cast<int64_t>(val) + delta);
                        std::memcpy(dst + rel.rva, &val, 8);
                    }
                }
                // Like the kernel's image relocation, rebase OptionalHeader.ImageBase so ntdll sees a zero delta.
                ImageDosHeader dos{};
                std::memcpy(&dos, dst, std::min(sizeof(dos), hdr_bytes));
                ImageNtHeaders64Prefix nt{};
                if (static_cast<uint64_t>(dos.e_lfanew) + sizeof(nt) <= hdr_bytes)
                {
                    std::memcpy(&nt, dst + dos.e_lfanew, sizeof(nt));
                    nt.optional_header.image_base = base;
                    std::memcpy(dst + dos.e_lfanew, &nt, sizeof(nt));
                }
            }

            uint64_t hdr_base = base;
            uint64_t hdr_size = kPageSize;
            uint32_t old_p = 0;
            (void)rt.memory().protect(hdr_base, hdr_size, kPageReadOnly, old_p);
            for (const auto& s : img.sections)
            {
                const uint64_t s_size = alignUp(std::max(s.virtual_size, s.raw_size), kPageSize);
                if (s_size == 0 || s.virtual_address + s_size > size)
                {
                    continue;
                }
                uint64_t pb = base + s.virtual_address;
                uint64_t ps = s_size;
                (void)rt.memory().protect(pb, ps, peSectionProtection(s.characteristics), old_p);
            }
            rt.memory().setRegionType(base, kMemImage);
            rt.registerSectionView(base, size, sec);
            base_inout = base;
            size_out = size;
            return kStatusSuccess;
        }

        Ntstatus mapViewCommon(WindowsRuntime& rt, uint64_t section_handle, uint64_t process_handle,
                                 uint64_t* base_ptr, uint64_t commit_size, int64_t* section_offset_ptr,
                                 uint64_t* view_size_ptr, uint32_t win32_protect)
        {
            if (!isCurrentProcess(process_handle))
            {
                return kStatusInvalidHandle;
            }
            if (!base_ptr || !view_size_ptr)
            {
                return kStatusInvalidParameter;
            }

            auto sec = rt.handles().lookupAs<NtSection>(section_handle);
            if (!sec)
            {
                return kStatusInvalidHandle;
            }

            if (sec->isImage())
            {
                uint64_t base = *base_ptr;
                uint64_t size = 0;
                const Ntstatus st = mapImageView(rt, sec, base, size);
                if (st == kStatusSuccess)
                {
                    *base_ptr = base;
                    *view_size_ptr = size;
                    AME_LOG_DEBUG("nt", "Mapped image section %s at 0x%llX (size 0x%llX)",
                                  sec->backingFile() ? sec->backingFile()->winPath().c_str() : "?",
                                  static_cast<unsigned long long>(base), static_cast<unsigned long long>(size));
                }
                return st;
            }

            uint64_t offset = 0;
            if (section_offset_ptr && *section_offset_ptr > 0)
            {
                offset = alignDown(static_cast<uint64_t>(*section_offset_ptr), kPageSize);
            }
            const uint64_t max_size = sec->maximumSize();
            if (offset >= max_size)
            {
                return kStatusInvalidViewSize;
            }

            uint64_t map_size = *view_size_ptr;
            if (map_size == 0)
            {
                map_size = max_size - offset;
            }
            else
            {
                map_size = alignUp(map_size, kPageSize);
                if (offset + map_size > max_size)
                {
                    return kStatusInvalidViewSize;
                }
            }

            const uint32_t target_prot = win32_protect ? win32_protect : sec->pageProtection();
            const uint32_t prot_base = target_prot & 0xFF;
            const bool copy_on_write = prot_base == kPageWriteCopy || prot_base == kPageExecuteWriteCopy;
            const bool wants_write = prot_base == kPageReadWrite || prot_base == kPageExecuteReadWrite;
            if (wants_write && !sec->backingWritable())
            {
                return kStatusSectionProtection;
            }
            const bool reserve_only = (sec->allocationAttributes() & kSecReserve) != 0;

            uint64_t base = *base_ptr;
            const Ntstatus st = rt.memory().mapShared(sec->hostSection(), offset, base, map_size, !reserve_only,
                                                       target_prot, kMemMapped, copy_on_write);
            if (st != kStatusSuccess)
            {
                return st;
            }
            if (reserve_only && commit_size != 0)
            {
                uint64_t commit_base = base;
                uint64_t commit_bytes = std::min(alignUp(commit_size, kPageSize), map_size);
                (void)rt.memory().allocate(commit_base, commit_bytes, kMemCommit, target_prot);
            }

            rt.registerSectionView(base, map_size, sec);
            *base_ptr = base;
            *view_size_ptr = map_size;
            if (section_offset_ptr)
            {
                *section_offset_ptr = static_cast<int64_t>(offset);
            }
            return kStatusSuccess;
        }

        Ntstatus unmapViewCommon(WindowsRuntime& rt, uint64_t process_handle, uint64_t base_address)
        {
            if (!isCurrentProcess(process_handle))
            {
                return kStatusInvalidHandle;
            }
            if (base_address == 0)
            {
                return kStatusNotMappedView;
            }

            uint64_t view_base = 0;
            uint64_t view_size = 0;
            if (!rt.unregisterSectionView(base_address, view_base, view_size))
            {
                return kStatusNotMappedView;
            }
            uint64_t released_base = 0;
            uint64_t released_size = 0;
            return rt.memory().unmapView(view_base, released_base, released_size);
        }
    } // namespace

    Ntstatus sysNtAllocateVirtualMemory(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto* base_ptr = reinterpret_cast<uint64_t*>(f.arg(1));
        auto* size_ptr = reinterpret_cast<uint64_t*>(f.arg(3));
        const uint32_t alloc_type = static_cast<uint32_t>(f.arg(4));
        const uint32_t protect = static_cast<uint32_t>(f.arg(5));
        if (!base_ptr || !size_ptr)
        {
            return kStatusInvalidParameter;
        }
        return rt.memory().allocate(*base_ptr, *size_ptr, alloc_type, protect);
    }

    Ntstatus sysNtAllocateVirtualMemoryEx(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint64_t process_handle = f.arg(0);
        auto* base_ptr = reinterpret_cast<uint64_t*>(f.arg(1));
        auto* size_ptr = reinterpret_cast<uint64_t*>(f.arg(2));
        const uint32_t alloc_type = static_cast<uint32_t>(f.arg(3));
        const uint32_t protect = static_cast<uint32_t>(f.arg(4));
        const auto* ext_params = reinterpret_cast<const MemExtendedParameter64*>(f.arg(5));
        const uint32_t ext_count = static_cast<uint32_t>(f.arg(6));
        if (!isCurrentProcess(process_handle))
        {
            return kStatusInvalidHandle;
        }
        if (!base_ptr || !size_ptr)
        {
            return kStatusInvalidParameter;
        }

        MemAddressRequirements64 req{};
        for (uint32_t i = 0; ext_params && i < ext_count; ++i)
        {
            if (ext_params[i].type == kMemExtendedParameterAddressRequirements && ext_params[i].value != 0)
            {
                std::memcpy(&req, reinterpret_cast<const void*>(ext_params[i].value), sizeof(req));
            }
        }
        return rt.memory().allocateConstrained(*base_ptr, *size_ptr, alloc_type, protect, req.lowest_starting_address,
                                                req.highest_ending_address, req.alignment);
    }

    Ntstatus sysNtFreeVirtualMemory(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto* base_ptr = reinterpret_cast<uint64_t*>(f.arg(1));
        auto* size_ptr = reinterpret_cast<uint64_t*>(f.arg(2));
        const uint32_t free_type = static_cast<uint32_t>(f.arg(3));
        if (!base_ptr || !size_ptr)
        {
            return kStatusInvalidParameter;
        }
        // RtlpInitParameterBlock copies the creator-provided RTL_USER_PROCESS_PARAMETERS into the heap and
        // releases the original. That block is owned by LdrTable (host memory), so accept the release as a no-op.
        if ((free_type & kMemRelease) != 0 && *base_ptr != 0 && *base_ptr == rt.ldr().processParamsVa())
        {
            *size_ptr = 0;
            return kStatusSuccess;
        }
        return rt.memory().free(*base_ptr, *size_ptr, free_type);
    }

    Ntstatus sysNtProtectVirtualMemory(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto* base_ptr = reinterpret_cast<uint64_t*>(f.arg(1));
        auto* size_ptr = reinterpret_cast<uint64_t*>(f.arg(2));
        const uint32_t new_prot = static_cast<uint32_t>(f.arg(3));
        auto* old_prot_ptr = reinterpret_cast<uint32_t*>(f.arg(4));
        if (!base_ptr || !size_ptr || !old_prot_ptr)
        {
            return kStatusInvalidParameter;
        }
        return rt.memory().protect(*base_ptr, *size_ptr, new_prot, *old_prot_ptr);
    }

    Ntstatus sysNtQueryVirtualMemory(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const uint64_t address = f.arg(1);
        const uint32_t info_class = static_cast<uint32_t>(f.arg(2));
        void* buffer = reinterpret_cast<void*>(f.arg(3));
        const uint64_t length = f.arg(4);
        auto* ret_len = reinterpret_cast<uint64_t*>(f.arg(5));

        switch (info_class)
        {
        case kMemoryBasicInformation: {
            MemoryBasicInformation mbi{};
            const Ntstatus st = rt.memory().query(address, mbi);
            if (st != kStatusSuccess)
            {
                return st;
            }
            return writeGuestStruct(buffer, length, mbi, kStatusInfoLengthMismatch, ret_len);
        }
        case kMemoryImageInformation: {
            MemoryImageInformation info{};
            if (const auto* mod = rt.ldr().findByAddress(address))
            {
                info.image_base = mod->dll_base;
                info.size_of_image = mod->size_of_image;
            }
            else
            {
                // Images mapped by ntdll's own loader through NtMapViewOfSection(SEC_IMAGE).
                uint64_t view_base = 0;
                uint64_t view_size = 0;
                auto sec = rt.findSectionView(address, view_base, view_size);
                if (!sec || !sec->isImage())
                {
                    return kStatusInvalidAddress;
                }
                info.image_base = view_base;
                info.size_of_image = view_size;
            }
            return writeGuestStruct(buffer, length, info, kStatusInfoLengthMismatch, ret_len);
        }
        case kMemoryWorkingSetExInformation: {
            // In/out array: the caller fills VirtualAddress, we answer VirtualAttributes for each entry.
            if (!buffer || length < sizeof(MemoryWorkingSetExInformation64))
            {
                return kStatusInfoLengthMismatch;
            }
            auto* entries = static_cast<MemoryWorkingSetExInformation64*>(buffer);
            const size_t count = static_cast<size_t>(length / sizeof(MemoryWorkingSetExInformation64));
            for (size_t i = 0; i < count; ++i)
            {
                WorkingSetExBlock64 attrs{};
                MemoryBasicInformation mbi{};
                if (rt.memory().query(entries[i].virtual_address, mbi) == kStatusSuccess && mbi.state == kMemCommit)
                {
                    attrs.valid = 1;
                    attrs.share_count = 1;
                    attrs.win32_protection = mbi.protect & 0x7FFu;
                    attrs.shared = mbi.type != kMemPrivate ? 1 : 0;
                }
                entries[i].virtual_attributes = attrs;
            }
            if (ret_len)
            {
                *ret_len = count * sizeof(MemoryWorkingSetExInformation64);
            }
            return kStatusSuccess;
        }
        case kMemoryImageExtensionInformation:
            return kStatusNotSupported;
        default:
            AME_LOG_WARN("nt", "NtQueryVirtualMemory: unsupported info_class=%u addr=0x%llX", info_class,
                         static_cast<unsigned long long>(address));
            return kStatusInvalidInfoClass;
        }
    }

    Ntstatus sysNtCreateSection(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        return createSectionCommon(rt, reinterpret_cast<uint64_t*>(f.arg(0)),
                                     reinterpret_cast<const ObjectAttributes*>(f.arg(2)),
                                     reinterpret_cast<const int64_t*>(f.arg(3)), static_cast<uint32_t>(f.arg(4)),
                                     static_cast<uint32_t>(f.arg(5)), f.arg(6));
    }

    Ntstatus sysNtCreateSectionEx(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        // Extended parameters (NUMA node, partition) carry no meaning for a single-node host.
        return createSectionCommon(rt, reinterpret_cast<uint64_t*>(f.arg(0)),
                                     reinterpret_cast<const ObjectAttributes*>(f.arg(2)),
                                     reinterpret_cast<const int64_t*>(f.arg(3)), static_cast<uint32_t>(f.arg(4)),
                                     static_cast<uint32_t>(f.arg(5)), f.arg(6));
    }

    Ntstatus sysNtOpenSection(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto* handle_out = reinterpret_cast<uint64_t*>(f.arg(0));
        const auto* oa = reinterpret_cast<const ObjectAttributes*>(f.arg(2));
        if (!handle_out || !oa)
        {
            return kStatusInvalidParameter;
        }
        const auto name = sectionObjectName(rt, oa);
        if (!name)
        {
            return kStatusObjectNameNotFound;
        }
        if (auto existing = rt.handles().findByName(ObjectType::section, *name))
        {
            *handle_out = rt.handles().insert(std::move(existing));
            return kStatusSuccess;
        }
        if (*name == "\\windows\\sharedsection")
        {
            auto sec = std::make_shared<NtSection>(nullptr, kCsrSharedSectionSize, kPageReadWrite, kSecCommit, *name);
            const Ntstatus st = populateCsrSharedSection(*sec);
            if (st != kStatusSuccess)
            {
                return st;
            }
            *handle_out = rt.handles().insert(std::move(sec));
            return kStatusSuccess;
        }
        if (name->starts_with(kKnownDllsPrefix))
        {
            return openKnownDllSection(rt, *name, handle_out);
        }
        return kStatusObjectNameNotFound;
    }

    Ntstatus sysNtMapViewOfSection(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        return mapViewCommon(rt, f.arg(0), f.arg(1), reinterpret_cast<uint64_t*>(f.arg(2)), f.arg(4),
                               reinterpret_cast<int64_t*>(f.arg(5)), reinterpret_cast<uint64_t*>(f.arg(6)),
                               static_cast<uint32_t>(f.arg(9)));
    }

    Ntstatus sysNtMapViewOfSectionEx(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        return mapViewCommon(rt, f.arg(0), f.arg(1), reinterpret_cast<uint64_t*>(f.arg(2)), 0,
                               reinterpret_cast<int64_t*>(f.arg(3)), reinterpret_cast<uint64_t*>(f.arg(4)),
                               static_cast<uint32_t>(f.arg(6)));
    }

    Ntstatus sysNtUnmapViewOfSection(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        return unmapViewCommon(rt, f.arg(0), f.arg(1));
    }

    Ntstatus sysNtUnmapViewOfSectionEx(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        return unmapViewCommon(rt, f.arg(0), f.arg(1));
    }

    Ntstatus sysNtExtendSection(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto sec = rt.handles().lookupAs<NtSection>(f.arg(0));
        auto* new_size_ptr = reinterpret_cast<int64_t*>(f.arg(1));
        if (!sec)
        {
            return kStatusInvalidHandle;
        }
        if (!new_size_ptr || *new_size_ptr < 0)
        {
            return kStatusInvalidParameter;
        }
        const Ntstatus st = sec->extend(alignUp(static_cast<uint64_t>(*new_size_ptr), kPageSize));
        if (st == kStatusSuccess)
        {
            *new_size_ptr = static_cast<int64_t>(sec->maximumSize());
        }
        return st;
    }

    Ntstatus sysNtQuerySection(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        auto sec = rt.handles().lookupAs<NtSection>(f.arg(0));
        const uint32_t info_class = static_cast<uint32_t>(f.arg(1));
        void* buffer = reinterpret_cast<void*>(f.arg(2));
        const uint64_t length = f.arg(3);
        auto* ret_len = reinterpret_cast<uint64_t*>(f.arg(4));
        if (!sec)
        {
            return kStatusInvalidHandle;
        }

        switch (info_class)
        {
        case kSectionBasicInformation: {
            const SectionBasicInformation64 info{
                .allocation_attributes = sec->allocationAttributes() | (sec->backingFile() ? kSecFile : 0u),
                .maximum_size = static_cast<int64_t>(sec->maximumSize()),
            };
            return writeGuestStruct(buffer, length, info, kStatusInfoLengthMismatch, ret_len);
        }
        case kSectionImageInformation:
            if (!sec->isImage())
            {
                return kStatusSectionNotImage;
            }
            return writeGuestStruct(buffer, length, makeSectionImageInformation(*sec->image()),
                                      kStatusInfoLengthMismatch, ret_len);
        case kSectionOriginalBaseInformation:
            if (!sec->isImage())
            {
                return kStatusSectionNotImage;
            }
            return writeGuestStruct(buffer, length, sec->image()->image_base, kStatusInfoLengthMismatch, ret_len);
        default:
            AME_LOG_WARN("nt", "NtQuerySection: unsupported info_class=%u", info_class);
            return kStatusInvalidInfoClass;
        }
    }

    namespace
    {
        // Host file behind a mapped image or file view: a section view's backing file, or the on-disk image of a
        // module the host loader mapped before ntdll took over.
        std::optional<std::filesystem::path> mappedFileOf(WindowsRuntime& rt, uint64_t address)
        {
            uint64_t view_base = 0;
            uint64_t view_size = 0;
            if (auto sec = rt.findSectionView(address, view_base, view_size))
            {
                if (sec->backingFile())
                {
                    return sec->backingFile()->hostPath();
                }
                return std::nullopt;
            }
            if (const auto* mod = rt.ldr().findByAddress(address))
            {
                const auto name = Vfs::readUnicodeString(&mod->full_dll_name);
                if (!name)
                {
                    return std::nullopt;
                }
                if (auto resolved = rt.filesystem().resolve(*name); resolved && resolved->exists)
                {
                    return resolved->host_path;
                }
            }
            return std::nullopt;
        }
    } // namespace

    Ntstatus sysNtAreMappedFilesTheSame(WindowsRuntime& rt, platform::SyscallFrame& f)
    {
        const auto first = mappedFileOf(rt, f.arg(0));
        const auto second = mappedFileOf(rt, f.arg(1));
        if (!first || !second)
        {
            return kStatusInvalidAddress;
        }
        std::error_code ec;
        return std::filesystem::equivalent(*first, *second, ec) ? kStatusSuccess : kStatusNotSameDevice;
    }

    SectionImageInformation64 makeSectionImageInformation(const pe::Image& img) noexcept
    {
        return SectionImageInformation64{
            .transfer_address = img.image_base + img.entry_point_rva,
            .maximum_stack_size = img.size_of_stack_reserve,
            .committed_stack_size = img.size_of_stack_commit,
            .sub_system_type = img.subsystem,
            .sub_system_major_version = 6,
            .major_operating_system_version = 10,
            .image_characteristics = img.characteristics,
            .dll_characteristics = img.dll_characteristics,
            .machine = img.machine,
            .image_contains_code = 1,
            .image_file_size = static_cast<uint32_t>(img.raw_bytes.size()),
        };
    }
} // namespace ame::nt::syscalls
