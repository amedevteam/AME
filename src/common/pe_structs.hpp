#pragma once

// PE32+ on-disk/in-memory structures with fixed-width members (mingw-w64 winnt.h layout).

#include <cstddef>
#include <cstdint>

namespace ame::pe
{
    constexpr uint16_t kImageDosSignature = 0x5A4D;  // "MZ"
    constexpr uint32_t kImageNtSignature = 0x00004550; // "PE\0\0"
    constexpr uint16_t kImageFileMachineAmd64 = 0x8664;
    constexpr uint16_t kImageNtOptionalHdr64Magic = 0x20B;
    constexpr uint32_t kImageNumberOfDirectoryEntries = 16;
    constexpr uint32_t kImageDirectoryEntryExport = 0;
    constexpr uint32_t kImageDirectoryEntryException = 3;

    constexpr uint16_t kImageFileExecutableImage = 0x0002;
    constexpr uint16_t kImageFileLargeAddressAware = 0x0020;
    constexpr uint16_t kImageFileDll = 0x2000;

    constexpr uint16_t kImageSubsystemWindowsCui = 3;
    constexpr uint16_t kImageDllCharacteristicsHighEntropyVa = 0x0020;
    constexpr uint16_t kImageDllCharacteristicsDynamicBase = 0x0040;
    constexpr uint16_t kImageDllCharacteristicsNxCompat = 0x0100;

    constexpr uint32_t kImageScnCntCode = 0x00000020;
    constexpr uint32_t kImageScnCntInitializedData = 0x00000040;
    constexpr uint32_t kImageScnMemExecute = 0x20000000;
    constexpr uint32_t kImageScnMemRead = 0x40000000;

    struct ImageDosHeader
    {
        uint16_t e_magic;
        uint16_t e_cblp;
        uint16_t e_cp;
        uint16_t e_crlc;
        uint16_t e_cparhdr;
        uint16_t e_minalloc;
        uint16_t e_maxalloc;
        uint16_t e_ss;
        uint16_t e_sp;
        uint16_t e_csum;
        uint16_t e_ip;
        uint16_t e_cs;
        uint16_t e_lfarlc;
        uint16_t e_ovno;
        uint16_t e_res[4];
        uint16_t e_oemid;
        uint16_t e_oeminfo;
        uint16_t e_res2[10];
        int32_t e_lfanew;
    };
    static_assert(sizeof(ImageDosHeader) == 0x40);
    static_assert(offsetof(ImageDosHeader, e_lfanew) == 0x3C);

    struct ImageFileHeader
    {
        uint16_t machine;
        uint16_t number_of_sections;
        uint32_t time_date_stamp;
        uint32_t pointer_to_symbol_table;
        uint32_t number_of_symbols;
        uint16_t size_of_optional_header;
        uint16_t characteristics;
    };
    static_assert(sizeof(ImageFileHeader) == 20);

    struct ImageDataDirectory
    {
        uint32_t virtual_address;
        uint32_t size;
    };
    static_assert(sizeof(ImageDataDirectory) == 8);

    struct ImageOptionalHeader64
    {
        uint16_t magic;
        uint8_t major_linker_version;
        uint8_t minor_linker_version;
        uint32_t size_of_code;
        uint32_t size_of_initialized_data;
        uint32_t size_of_uninitialized_data;
        uint32_t address_of_entry_point;
        uint32_t base_of_code;
        uint64_t image_base;
        uint32_t section_alignment;
        uint32_t file_alignment;
        uint16_t major_operating_system_version;
        uint16_t minor_operating_system_version;
        uint16_t major_image_version;
        uint16_t minor_image_version;
        uint16_t major_subsystem_version;
        uint16_t minor_subsystem_version;
        uint32_t win32_version_value;
        uint32_t size_of_image;
        uint32_t size_of_headers;
        uint32_t check_sum;
        uint16_t subsystem;
        uint16_t dll_characteristics;
        uint64_t size_of_stack_reserve;
        uint64_t size_of_stack_commit;
        uint64_t size_of_heap_reserve;
        uint64_t size_of_heap_commit;
        uint32_t loader_flags;
        uint32_t number_of_rva_and_sizes;
        ImageDataDirectory data_directory[kImageNumberOfDirectoryEntries];
    };
    static_assert(sizeof(ImageOptionalHeader64) == 0xF0);
    static_assert(offsetof(ImageOptionalHeader64, image_base) == 24);
    static_assert(offsetof(ImageOptionalHeader64, size_of_image) == 56);
    static_assert(offsetof(ImageOptionalHeader64, dll_characteristics) == 70);
    static_assert(offsetof(ImageOptionalHeader64, data_directory) == 112);

    struct ImageNtHeaders64
    {
        uint32_t signature;
        ImageFileHeader file_header;
        ImageOptionalHeader64 optional_header;
    };
    static_assert(sizeof(ImageNtHeaders64) == 264);
    static_assert(offsetof(ImageNtHeaders64, optional_header) == 24);

    struct ImageSectionHeader
    {
        uint8_t name[8];
        uint32_t virtual_size;
        uint32_t virtual_address;
        uint32_t size_of_raw_data;
        uint32_t pointer_to_raw_data;
        uint32_t pointer_to_relocations;
        uint32_t pointer_to_linenumbers;
        uint16_t number_of_relocations;
        uint16_t number_of_linenumbers;
        uint32_t characteristics;
    };
    static_assert(sizeof(ImageSectionHeader) == 40);
    static_assert(offsetof(ImageSectionHeader, characteristics) == 36);

    struct ImageExportDirectory
    {
        uint32_t characteristics;
        uint32_t time_date_stamp;
        uint16_t major_version;
        uint16_t minor_version;
        uint32_t name;
        uint32_t base;
        uint32_t number_of_functions;
        uint32_t number_of_names;
        uint32_t address_of_functions;
        uint32_t address_of_names;
        uint32_t address_of_name_ordinals;
    };
    static_assert(sizeof(ImageExportDirectory) == 40);
    static_assert(offsetof(ImageExportDirectory, address_of_name_ordinals) == 36);

    // .pdata entry (mingw-w64 winnt.h _IMAGE_RUNTIME_FUNCTION_ENTRY).
    struct ImageRuntimeFunctionEntry
    {
        uint32_t begin_address;
        uint32_t end_address;
        uint32_t unwind_info_address;
    };
    static_assert(sizeof(ImageRuntimeFunctionEntry) == 12);

    // x64 UNWIND_INFO header; not in winnt.h, layout from the Microsoft "x64 exception handling" docs. The
    // header is followed by count_of_codes 16-bit unwind codes, padded to an even count, then the chained
    // ImageRuntimeFunctionEntry when flags has kUnwFlagChainInfo.
    struct UnwindInfoHeader
    {
        uint8_t version_and_flags; // version:3, flags:5
        uint8_t size_of_prolog;
        uint8_t count_of_codes;
        uint8_t frame_register_and_offset; // register:4, offset (scaled by 16):4
    };
    static_assert(sizeof(UnwindInfoHeader) == 4);
    constexpr uint8_t kUnwFlagChainInfo = 0x4;
} // namespace ame::pe
