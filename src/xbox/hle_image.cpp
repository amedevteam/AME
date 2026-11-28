#include "xbox/hle_image.hpp"

#include "common/byte_writer.hpp"
#include "common/pe_structs.hpp"
#include "common/types.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <map>

namespace ame::xbox
{
    namespace
    {
        constexpr uint32_t kFileAlignment = 0x200;
        constexpr uint32_t kSectionAlignment = 0x1000;
        constexpr uint32_t kHeadersSize = 0x400;

        // jmp qword ptr [rip+2]; int3; int3; dq target
        struct JumpThunk
        {
            uint8_t jmp_rip_indirect[2];
            uint8_t rip_disp32[4];
            uint8_t pad[2];
            uint64_t target;
            uint8_t fill[16];
        };
        static_assert(sizeof(JumpThunk) == 32);
        static_assert(offsetof(JumpThunk, target) == 8);

        // mov rcx, imm64(name); mov rax, imm64(target); jmp rax
        struct NamedStubThunk
        {
            uint8_t mov_rcx_imm64[2];
            uint8_t name[8];
            uint8_t mov_rax_imm64[2];
            uint8_t target[8];
            uint8_t jmp_rax[2];
            uint8_t fill[10];
        };
        static_assert(sizeof(NamedStubThunk) == 32);
        static_assert(offsetof(NamedStubThunk, target) == 12);

        constexpr uint32_t kThunkSize = sizeof(JumpThunk);
        static_assert(sizeof(NamedStubThunk) == kThunkSize);

        JumpThunk makeJumpThunk(uint64_t target)
        {
            JumpThunk t{
                .jmp_rip_indirect = {0xFF, 0x25},
                .rip_disp32 = {0x02, 0x00, 0x00, 0x00},
                .pad = {0xCC, 0xCC},
                .target = target,
                .fill = {},
            };
            std::memset(t.fill, 0xCC, sizeof(t.fill));
            return t;
        }

        NamedStubThunk makeNamedStubThunk(const char* name, uint64_t target)
        {
            NamedStubThunk t{
                .mov_rcx_imm64 = {0x48, 0xB9},
                .name = {},
                .mov_rax_imm64 = {0x48, 0xB8},
                .target = {},
                .jmp_rax = {0xFF, 0xE0},
                .fill = {},
            };
            const uint64_t name_va = reinterpret_cast<uint64_t>(name);
            std::memcpy(t.name, &name_va, sizeof(name_va));
            std::memcpy(t.target, &target, sizeof(target));
            std::memset(t.fill, 0xCC, sizeof(t.fill));
            return t;
        }

        pe::ImageSectionHeader makeSection(const char* name, uint32_t virtual_size, uint32_t rva,
                                              uint32_t raw_size, uint32_t raw_offset, uint32_t characteristics)
        {
            pe::ImageSectionHeader h{
                .name = {},
                .virtual_size = virtual_size,
                .virtual_address = rva,
                .size_of_raw_data = raw_size,
                .pointer_to_raw_data = raw_offset,
                .pointer_to_relocations = 0,
                .pointer_to_linenumbers = 0,
                .number_of_relocations = 0,
                .number_of_linenumbers = 0,
                .characteristics = characteristics,
            };
            std::memcpy(h.name, name, std::min<size_t>(std::strlen(name), sizeof(h.name)));
            return h;
        }

        // ntdll indexes mapped images by (TimeDateStamp, SizeOfImage) and compares headers before asking
        // NtAreMappedFilesTheSame, so give every synthesized DLL its own stamp (FNV-1a of the name).
        uint32_t nameStamp(std::string_view name) noexcept
        {
            uint32_t hash = 0x811C9DC5u;
            for (char c : name)
            {
                hash = (hash ^ static_cast<uint8_t>(std::tolower(static_cast<unsigned char>(c)))) * 0x01000193u;
            }
            return hash;
        }
    } // namespace

    std::vector<uint8_t> buildHleImage(std::string_view dll_name, std::vector<HleImageExport> exports,
                                         uint64_t preferred_base)
    {
        // Explicit ordinals first, then hand out the rest sequentially after the highest explicit one.
        uint16_t next_ordinal = 1;
        for (const auto& e : exports)
        {
            next_ordinal = std::max<uint16_t>(next_ordinal, static_cast<uint16_t>(e.ordinal + 1));
        }
        uint16_t max_ordinal = 0;
        for (auto& e : exports)
        {
            if (e.ordinal == 0)
            {
                e.ordinal = next_ordinal++;
            }
            max_ordinal = std::max(max_ordinal, e.ordinal);
        }
        const uint32_t function_count = max_ordinal;

        // std::map iterates in strcmp order, which ntdll's binary search over AddressOfNames relies on.
        std::map<std::string, uint16_t> by_name;
        for (const auto& e : exports)
        {
            if (!e.name.empty())
            {
                by_name.emplace(e.name, e.ordinal);
            }
        }
        const auto name_count = static_cast<uint32_t>(by_name.size());

        // .text: one fixed-size thunk per export that is not a forwarder.
        const auto thunk_count = static_cast<size_t>(
            std::count_if(exports.begin(), exports.end(), [](const auto& e) { return e.forwarder.empty(); }));
        const uint32_t text_rva = kSectionAlignment;
        const uint32_t text_size = static_cast<uint32_t>(std::max<size_t>(thunk_count, 1) * kThunkSize);
        const auto text_raw = static_cast<uint32_t>(alignUp(text_size, kFileAlignment));

        // .edata: directory, EAT, name pointers, name ordinals, then strings.
        const auto edata_rva = static_cast<uint32_t>(text_rva + alignUp(text_size, kSectionAlignment));
        const uint32_t eat_off = sizeof(pe::ImageExportDirectory);
        const uint32_t names_off = eat_off + function_count * uint32_t{sizeof(uint32_t)};
        const uint32_t ords_off = names_off + name_count * uint32_t{sizeof(uint32_t)};
        const uint32_t strings_off = ords_off + name_count * uint32_t{sizeof(uint16_t)};
        uint32_t strings_size = static_cast<uint32_t>(dll_name.size() + 1);
        for (const auto& [name, ordinal] : by_name)
        {
            strings_size += static_cast<uint32_t>(name.size() + 1);
        }
        for (const auto& e : exports)
        {
            strings_size += e.forwarder.empty() ? 0u : static_cast<uint32_t>(e.forwarder.size() + 1);
        }
        const uint32_t edata_size = strings_off + strings_size;
        const auto edata_raw = static_cast<uint32_t>(alignUp(edata_size, kFileAlignment));
        const auto size_of_image = static_cast<uint32_t>(edata_rva + alignUp(edata_size, kSectionAlignment));

        const uint32_t text_file_off = kHeadersSize;
        const uint32_t edata_file_off = kHeadersSize + text_raw;
        std::vector<uint8_t> image(edata_file_off + edata_raw, 0);
        std::fill(image.begin() + text_file_off, image.begin() + edata_file_off, uint8_t{0xCC});
        ByteWriter out(image);
        bool ok = true;

        uint32_t cursor = strings_off;
        const uint32_t dll_name_rva = edata_rva + cursor;
        ok &= out.writeCstr(edata_file_off + cursor, dll_name);
        cursor += static_cast<uint32_t>(dll_name.size() + 1);

        // Thunks and the export address table. A forwarder's EAT entry points at its "dll.symbol" string inside
        // the export directory, which is how ntdll tells forwarders from code.
        uint32_t thunk_off = 0;
        for (const auto& e : exports)
        {
            uint32_t entry_rva = 0;
            if (!e.forwarder.empty())
            {
                entry_rva = edata_rva + cursor;
                ok &= out.writeCstr(edata_file_off + cursor, e.forwarder);
                cursor += static_cast<uint32_t>(e.forwarder.size() + 1);
            }
            else
            {
                ok &= e.unimplemented_name
                          ? out.writeAt(text_file_off + thunk_off, makeNamedStubThunk(e.unimplemented_name, e.target))
                          : out.writeAt(text_file_off + thunk_off, makeJumpThunk(e.target));
                entry_rva = text_rva + thunk_off;
                thunk_off += kThunkSize;
            }
            ok &= out.writeAt(edata_file_off + eat_off + (e.ordinal - 1u) * uint32_t{sizeof(uint32_t)}, entry_rva);
        }

        // Name pointers, name ordinals and their strings.
        uint32_t name_index = 0;
        for (const auto& [name, ordinal] : by_name)
        {
            ok &= out.writeAt(edata_file_off + names_off + name_index * uint32_t{sizeof(uint32_t)},
                               uint32_t{edata_rva + cursor});
            ok &= out.writeAt(edata_file_off + ords_off + name_index * uint32_t{sizeof(uint16_t)},
                               static_cast<uint16_t>(ordinal - 1));
            ok &= out.writeCstr(edata_file_off + cursor, name);
            cursor += static_cast<uint32_t>(name.size() + 1);
            ++name_index;
        }

        const pe::ImageExportDirectory export_dir{
            .characteristics = 0,
            .time_date_stamp = 0,
            .major_version = 0,
            .minor_version = 0,
            .name = dll_name_rva,
            .base = 1,
            .number_of_functions = function_count,
            .number_of_names = name_count,
            .address_of_functions = edata_rva + eat_off,
            .address_of_names = edata_rva + names_off,
            .address_of_name_ordinals = edata_rva + ords_off,
        };
        ok &= out.writeAt(edata_file_off, export_dir);

        pe::ImageDosHeader dos{};
        dos.e_magic = pe::kImageDosSignature;
        dos.e_lfanew = sizeof(pe::ImageDosHeader);
        ok &= out.writeAt(0, dos);

        pe::ImageNtHeaders64 nt{
            .signature = pe::kImageNtSignature,
            .file_header =
                {
                    .machine = pe::kImageFileMachineAmd64,
                    .number_of_sections = 2,
                    .time_date_stamp = nameStamp(dll_name),
                    .pointer_to_symbol_table = 0,
                    .number_of_symbols = 0,
                    .size_of_optional_header = sizeof(pe::ImageOptionalHeader64),
                    .characteristics = pe::kImageFileExecutableImage | pe::kImageFileLargeAddressAware |
                                       pe::kImageFileDll,
                },
            .optional_header = {},
        };
        auto& opt = nt.optional_header;
        opt.magic = pe::kImageNtOptionalHdr64Magic;
        opt.major_linker_version = 14;
        opt.size_of_code = text_raw;
        opt.size_of_initialized_data = edata_raw;
        opt.address_of_entry_point = 0; // no DllMain
        opt.base_of_code = text_rva;
        opt.image_base = preferred_base;
        opt.section_alignment = kSectionAlignment;
        opt.file_alignment = kFileAlignment;
        opt.major_operating_system_version = 10;
        opt.major_subsystem_version = 10;
        opt.size_of_image = size_of_image;
        opt.size_of_headers = kHeadersSize;
        opt.subsystem = pe::kImageSubsystemWindowsCui;
        opt.dll_characteristics = pe::kImageDllCharacteristicsHighEntropyVa | pe::kImageDllCharacteristicsDynamicBase |
                                  pe::kImageDllCharacteristicsNxCompat;
        opt.size_of_stack_reserve = 0x100000;
        opt.size_of_stack_commit = 0x1000;
        opt.size_of_heap_reserve = 0x100000;
        opt.size_of_heap_commit = 0x1000;
        opt.number_of_rva_and_sizes = pe::kImageNumberOfDirectoryEntries;
        opt.data_directory[pe::kImageDirectoryEntryExport] = {edata_rva, edata_size};
        const size_t nt_off = sizeof(pe::ImageDosHeader);
        ok &= out.writeAt(nt_off, nt);

        const size_t sections_off = nt_off + sizeof(pe::ImageNtHeaders64);
        ok &= out.writeAt(sections_off, makeSection(".text", text_size, text_rva, text_raw, text_file_off,
                                                      pe::kImageScnCntCode | pe::kImageScnMemExecute |
                                                          pe::kImageScnMemRead));
        ok &= out.writeAt(sections_off + sizeof(pe::ImageSectionHeader),
                           makeSection(".edata", edata_size, edata_rva, edata_raw, edata_file_off,
                                        pe::kImageScnCntInitializedData | pe::kImageScnMemRead));
        if (!ok)
        {
            return {};
        }
        return image;
    }
} // namespace ame::xbox
