#pragma once

// x64 guest layouts of the NT information structures returned by syscalls.

#include "nt/nt_types.hpp"

#include <cstddef>
#include <cstdint>

namespace ame::nt
{

    // LOGICAL_PROCESSOR_RELATIONSHIP
    constexpr uint32_t kRelationProcessorCore = 0;
    constexpr uint32_t kRelationNumaNode = 1;
    constexpr uint32_t kRelationCache = 2;
    constexpr uint32_t kRelationProcessorPackage = 3;
    constexpr uint32_t kRelationGroup = 4;

    // PROCESSOR_CACHE_TYPE
    constexpr uint32_t kCacheUnified = 0;
    constexpr uint32_t kCacheInstruction = 1;
    constexpr uint32_t kCacheData = 2;

    constexpr uint8_t kLtpPcSmt = 0x1;

    struct CacheDescriptor
    {
        uint8_t level{};
        uint8_t associativity{};
        uint16_t line_size{};
        uint32_t size{};
        uint32_t type{};
    };
    static_assert(sizeof(CacheDescriptor) == 0x0C);

    // SYSTEM_LOGICAL_PROCESSOR_INFORMATION (class 73 / GetLogicalProcessorInformation)
    struct SystemLogicalProcessorInformation64
    {
        uint64_t processor_mask{};
        uint32_t relationship{};
        uint32_t padding{};
        union
        {
            uint8_t processor_core_flags;
            uint32_t numa_node_number;
            CacheDescriptor cache;
            uint64_t reserved[2]{};
        };
    };
    static_assert(offsetof(SystemLogicalProcessorInformation64, cache) == 0x10);
    static_assert(sizeof(SystemLogicalProcessorInformation64) == 0x20);

    struct ProcessorGroupInfo64
    {
        uint8_t maximum_processor_count{};
        uint8_t active_processor_count{};
        uint8_t reserved[38]{};
        uint64_t active_processor_mask{};
    };
    static_assert(offsetof(ProcessorGroupInfo64, active_processor_mask) == 0x28);
    static_assert(sizeof(ProcessorGroupInfo64) == 0x30);

    struct GroupRelationship64
    {
        uint16_t maximum_group_count{};
        uint16_t active_group_count{};
        uint8_t reserved[20]{};
        ProcessorGroupInfo64 group_info[1]{};
    };
    static_assert(offsetof(GroupRelationship64, group_info) == 0x18);
    static_assert(sizeof(GroupRelationship64) == 0x48);

    struct NumaNodeRelationship64
    {
        uint32_t node_number{};
        uint8_t reserved[18]{};
        uint16_t group_count{};
        GroupAffinity64 group_mask{};
    };
    static_assert(offsetof(NumaNodeRelationship64, group_count) == 0x16);
    static_assert(offsetof(NumaNodeRelationship64, group_mask) == 0x18);
    static_assert(sizeof(NumaNodeRelationship64) == 0x28);

    // SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX with its union fixed to one relationship.
    template <typename Relationship>
    struct SystemLogicalProcessorInformationEx64
    {
        uint32_t relationship{};
        uint32_t size{sizeof(SystemLogicalProcessorInformationEx64)};
        Relationship info{};
    };
    static_assert(offsetof(SystemLogicalProcessorInformationEx64<GroupRelationship64>, info) == 0x08);
    static_assert(sizeof(SystemLogicalProcessorInformationEx64<GroupRelationship64>) == 0x50);
    static_assert(sizeof(SystemLogicalProcessorInformationEx64<NumaNodeRelationship64>) == 0x30);

    struct ClientId64
    {
        uint64_t unique_process{};
        uint64_t unique_thread{};
    };
    static_assert(sizeof(ClientId64) == 0x10);

    struct KeyBasicInformation
    {
        int64_t last_write_time{};
        uint32_t title_index{};
        uint32_t name_length{};
        char16_t name[1]{};
    };
    static_assert(offsetof(KeyBasicInformation, title_index) == 0x08);
    static_assert(offsetof(KeyBasicInformation, name_length) == 0x0C);
    static_assert(offsetof(KeyBasicInformation, name) == 0x10);
    static_assert(sizeof(KeyBasicInformation) == 0x18);

    struct KeyNodeInformation
    {
        int64_t last_write_time{};
        uint32_t title_index{};
        uint32_t class_offset{};
        uint32_t class_length{};
        uint32_t name_length{};
        char16_t name[1]{};
    };
    static_assert(offsetof(KeyNodeInformation, class_offset) == 0x0C);
    static_assert(offsetof(KeyNodeInformation, class_length) == 0x10);
    static_assert(offsetof(KeyNodeInformation, name_length) == 0x14);
    static_assert(offsetof(KeyNodeInformation, name) == 0x18);
    static_assert(sizeof(KeyNodeInformation) == 0x20);

    struct KeyFullInformation
    {
        int64_t last_write_time{};
        uint32_t title_index{};
        uint32_t class_offset{};
        uint32_t class_length{};
        uint32_t sub_keys{};
        uint32_t max_name_len{};
        uint32_t max_class_len{};
        uint32_t values{};
        uint32_t max_value_name_len{};
        uint32_t max_value_data_len{};
        char16_t class_name[1]{};
    };
    static_assert(offsetof(KeyFullInformation, sub_keys) == 0x14);
    static_assert(offsetof(KeyFullInformation, values) == 0x20);
    static_assert(offsetof(KeyFullInformation, max_value_data_len) == 0x28);
    static_assert(offsetof(KeyFullInformation, class_name) == 0x2C);
    static_assert(sizeof(KeyFullInformation) == 0x30);

    struct KeyNameInformation
    {
        uint32_t name_length{};
        char16_t name[1]{};
    };
    static_assert(offsetof(KeyNameInformation, name) == 0x04);
    static_assert(sizeof(KeyNameInformation) == 0x08);

    struct KeyCachedInformation
    {
        int64_t last_write_time{};
        uint32_t title_index{};
        uint32_t sub_keys{};
        uint32_t max_name_len{};
        uint32_t values{};
        uint32_t max_value_name_len{};
        uint32_t max_value_data_len{};
        uint32_t name_length{};
    };
    static_assert(offsetof(KeyCachedInformation, sub_keys) == 0x0C);
    static_assert(offsetof(KeyCachedInformation, name_length) == 0x20);
    static_assert(sizeof(KeyCachedInformation) == 0x28);

    struct KeyFlagsInformation
    {
        uint32_t wow64_flags{};
        uint32_t key_flags{};
        uint32_t control_flags{};
    };
    static_assert(sizeof(KeyFlagsInformation) == 0x0C);

    // KEY_VIRTUALIZATION / KEY_HANDLE_TAGS / KEY_TRUST / KEY_LAYER / KEY_VALUE_LAYER_INFORMATION: one ULONG.
    struct KeyUlongInformation
    {
        uint32_t value{};
    };
    static_assert(sizeof(KeyUlongInformation) == 0x04);

    struct KeyValueBasicInformation
    {
        uint32_t title_index{};
        uint32_t type{};
        uint32_t name_length{};
        char16_t name[1]{};
    };
    static_assert(offsetof(KeyValueBasicInformation, name_length) == 0x08);
    static_assert(offsetof(KeyValueBasicInformation, name) == 0x0C);
    static_assert(sizeof(KeyValueBasicInformation) == 0x10);

    struct KeyValueFullInformation
    {
        uint32_t title_index{};
        uint32_t type{};
        uint32_t data_offset{};
        uint32_t data_length{};
        uint32_t name_length{};
        char16_t name[1]{};
    };
    static_assert(offsetof(KeyValueFullInformation, data_offset) == 0x08);
    static_assert(offsetof(KeyValueFullInformation, data_length) == 0x0C);
    static_assert(offsetof(KeyValueFullInformation, name_length) == 0x10);
    static_assert(offsetof(KeyValueFullInformation, name) == 0x14);
    static_assert(sizeof(KeyValueFullInformation) == 0x18);

    struct KeyValuePartialInformation
    {
        uint32_t title_index{};
        uint32_t type{};
        uint32_t data_length{};
        uint8_t data[1]{};
    };
    static_assert(offsetof(KeyValuePartialInformation, data_length) == 0x08);
    static_assert(offsetof(KeyValuePartialInformation, data) == 0x0C);
    static_assert(sizeof(KeyValuePartialInformation) == 0x10);

    struct KeyValuePartialInformationAlign64
    {
        uint32_t type{};
        uint32_t data_length{};
        uint8_t data[1]{};
    };
    static_assert(offsetof(KeyValuePartialInformationAlign64, data) == 0x08);
    static_assert(sizeof(KeyValuePartialInformationAlign64) == 0x0C);

    struct KeyValueEntry64
    {
        uint64_t value_name{}; // PUNICODE_STRING
        uint32_t data_length{};
        uint32_t data_offset{};
        uint32_t type{};
        uint32_t padding{};
    };
    static_assert(offsetof(KeyValueEntry64, data_length) == 0x08);
    static_assert(offsetof(KeyValueEntry64, data_offset) == 0x0C);
    static_assert(offsetof(KeyValueEntry64, type) == 0x10);
    static_assert(sizeof(KeyValueEntry64) == 0x18);

    struct SectionBasicInformation64
    {
        uint64_t base_address{};
        uint32_t allocation_attributes{};
        uint32_t padding{};
        int64_t maximum_size{};
    };
    static_assert(offsetof(SectionBasicInformation64, allocation_attributes) == 0x08);
    static_assert(offsetof(SectionBasicInformation64, maximum_size) == 0x10);
    static_assert(sizeof(SectionBasicInformation64) == 0x18);

    struct SectionImageInformation64
    {
        uint64_t transfer_address{};
        uint32_t zero_bits{};
        uint32_t padding0{};
        uint64_t maximum_stack_size{};
        uint64_t committed_stack_size{};
        uint32_t sub_system_type{};
        uint16_t sub_system_minor_version{};
        uint16_t sub_system_major_version{};
        uint16_t major_operating_system_version{};
        uint16_t minor_operating_system_version{};
        uint16_t image_characteristics{};
        uint16_t dll_characteristics{};
        uint16_t machine{};
        uint8_t image_contains_code{};
        uint8_t image_flags{};
        uint32_t loader_flags{};
        uint32_t image_file_size{};
        uint32_t check_sum{};
    };
    static_assert(offsetof(SectionImageInformation64, zero_bits) == 0x08);
    static_assert(offsetof(SectionImageInformation64, maximum_stack_size) == 0x10);
    static_assert(offsetof(SectionImageInformation64, committed_stack_size) == 0x18);
    static_assert(offsetof(SectionImageInformation64, sub_system_type) == 0x20);
    static_assert(offsetof(SectionImageInformation64, sub_system_minor_version) == 0x24);
    static_assert(offsetof(SectionImageInformation64, sub_system_major_version) == 0x26);
    static_assert(offsetof(SectionImageInformation64, major_operating_system_version) == 0x28);
    static_assert(offsetof(SectionImageInformation64, image_characteristics) == 0x2C);
    static_assert(offsetof(SectionImageInformation64, dll_characteristics) == 0x2E);
    static_assert(offsetof(SectionImageInformation64, machine) == 0x30);
    static_assert(offsetof(SectionImageInformation64, image_contains_code) == 0x32);
    static_assert(offsetof(SectionImageInformation64, image_flags) == 0x33);
    static_assert(offsetof(SectionImageInformation64, loader_flags) == 0x34);
    static_assert(offsetof(SectionImageInformation64, image_file_size) == 0x38);
    static_assert(offsetof(SectionImageInformation64, check_sum) == 0x3C);
    static_assert(sizeof(SectionImageInformation64) == 0x40);

    // PE headers (winnt.h), only as far as image views need them (rebasing OptionalHeader.ImageBase).
    struct ImageDosHeader
    {
        uint16_t e_magic{};
        uint16_t e_unused[29]{};
        uint32_t e_lfanew{};
    };
    static_assert(offsetof(ImageDosHeader, e_lfanew) == 0x3C);
    static_assert(sizeof(ImageDosHeader) == 0x40);

    struct ImageFileHeader
    {
        uint16_t machine{};
        uint16_t number_of_sections{};
        uint32_t time_date_stamp{};
        uint32_t pointer_to_symbol_table{};
        uint32_t number_of_symbols{};
        uint16_t size_of_optional_header{};
        uint16_t characteristics{};
    };
    static_assert(sizeof(ImageFileHeader) == 0x14);

    // Leading fields of IMAGE_OPTIONAL_HEADER64 through ImageBase.
    struct ImageOptionalHeader64Prefix
    {
        uint16_t magic{};
        uint8_t major_linker_version{};
        uint8_t minor_linker_version{};
        uint32_t size_of_code{};
        uint32_t size_of_initialized_data{};
        uint32_t size_of_uninitialized_data{};
        uint32_t address_of_entry_point{};
        uint32_t base_of_code{};
        uint64_t image_base{};
    };
    static_assert(offsetof(ImageOptionalHeader64Prefix, address_of_entry_point) == 0x10);
    static_assert(offsetof(ImageOptionalHeader64Prefix, image_base) == 0x18);
    static_assert(sizeof(ImageOptionalHeader64Prefix) == 0x20);

    struct ImageNtHeaders64Prefix
    {
        uint32_t signature{};
        ImageFileHeader file_header{};
        ImageOptionalHeader64Prefix optional_header{};
    };
    static_assert(offsetof(ImageNtHeaders64Prefix, file_header) == 0x04);
    static_assert(offsetof(ImageNtHeaders64Prefix, optional_header) == 0x18);
    static_assert(sizeof(ImageNtHeaders64Prefix) == 0x38);

    // PSAPI_WORKING_SET_EX_BLOCK (valid-page view).
    struct WorkingSetExBlock64
    {
        uint64_t valid : 1;
        uint64_t share_count : 3;
        uint64_t win32_protection : 11;
        uint64_t shared : 1;
        uint64_t node : 6;
        uint64_t locked : 1;
        uint64_t large_page : 1;
        uint64_t reserved : 7;
        uint64_t bad : 1;
        uint64_t reserved_ulong : 32;
    };
    static_assert(sizeof(WorkingSetExBlock64) == 0x08);

    struct MemoryWorkingSetExInformation64
    {
        uint64_t virtual_address{};
        WorkingSetExBlock64 virtual_attributes{};
    };
    static_assert(offsetof(MemoryWorkingSetExInformation64, virtual_attributes) == 0x08);
    static_assert(sizeof(MemoryWorkingSetExInformation64) == 0x10);

    // MEM_EXTENDED_PARAMETER_TYPE
    constexpr uint8_t kMemExtendedParameterAddressRequirements = 1;

    struct MemExtendedParameter64
    {
        uint64_t type : 8;
        uint64_t reserved : 56;
        uint64_t value{}; // ULong64 / Pointer / Size / Handle / ULong union
    };
    static_assert(offsetof(MemExtendedParameter64, value) == 0x08);
    static_assert(sizeof(MemExtendedParameter64) == 0x10);

    struct MemAddressRequirements64
    {
        uint64_t lowest_starting_address{};
        uint64_t highest_ending_address{};
        uint64_t alignment{};
    };
    static_assert(offsetof(MemAddressRequirements64, highest_ending_address) == 0x08);
    static_assert(offsetof(MemAddressRequirements64, alignment) == 0x10);
    static_assert(sizeof(MemAddressRequirements64) == 0x18);

    struct FileFsVolumeInformation
    {
        int64_t volume_creation_time{};
        uint32_t volume_serial_number{};
        uint32_t volume_label_length{};
        uint8_t supports_objects{};
        uint8_t padding{};
        char16_t volume_label[1]{};
    };
    static_assert(offsetof(FileFsVolumeInformation, volume_serial_number) == 0x08);
    static_assert(offsetof(FileFsVolumeInformation, supports_objects) == 0x10);
    static_assert(offsetof(FileFsVolumeInformation, volume_label) == 0x12);
    static_assert(sizeof(FileFsVolumeInformation) == 0x18);

    struct FileFsSizeInformation
    {
        int64_t total_allocation_units{};
        int64_t available_allocation_units{};
        uint32_t sectors_per_allocation_unit{};
        uint32_t bytes_per_sector{};
    };
    static_assert(offsetof(FileFsSizeInformation, sectors_per_allocation_unit) == 0x10);
    static_assert(sizeof(FileFsSizeInformation) == 0x18);

    struct FileFsDeviceInformation
    {
        uint32_t device_type{};
        uint32_t characteristics{};
    };
    static_assert(sizeof(FileFsDeviceInformation) == 0x08);

    struct FileFsAttributeInformation
    {
        uint32_t file_system_attributes{};
        int32_t maximum_component_name_length{};
        uint32_t file_system_name_length{};
        char16_t file_system_name[1]{};
    };
    static_assert(offsetof(FileFsAttributeInformation, file_system_name_length) == 0x08);
    static_assert(offsetof(FileFsAttributeInformation, file_system_name) == 0x0C);
    static_assert(sizeof(FileFsAttributeInformation) == 0x10);

    struct FileFsFullSizeInformation
    {
        int64_t total_allocation_units{};
        int64_t caller_available_allocation_units{};
        int64_t actual_available_allocation_units{};
        uint32_t sectors_per_allocation_unit{};
        uint32_t bytes_per_sector{};
    };
    static_assert(offsetof(FileFsFullSizeInformation, sectors_per_allocation_unit) == 0x18);
    static_assert(sizeof(FileFsFullSizeInformation) == 0x20);

    struct FileFsSectorSizeInformation
    {
        uint32_t logical_bytes_per_sector{};
        uint32_t physical_bytes_per_sector_for_atomicity{};
        uint32_t physical_bytes_per_sector_for_performance{};
        uint32_t file_system_effective_physical_bytes_per_sector_for_atomicity{};
        uint32_t flags{};
        uint32_t byte_offset_for_sector_alignment{};
        uint32_t byte_offset_for_partition_alignment{};
    };
    static_assert(sizeof(FileFsSectorSizeInformation) == 0x1C);

    // SID with room for SID_MAX_SUB_AUTHORITIES; only sidLength() bytes are meaningful.
    struct Sid
    {
        uint8_t revision{1};
        uint8_t sub_authority_count{};
        uint8_t identifier_authority[6]{}; // big-endian 48-bit value
        uint32_t sub_authority[15]{};
    };
    static_assert(offsetof(Sid, identifier_authority) == 0x02);
    static_assert(offsetof(Sid, sub_authority) == 0x08);
    static_assert(sizeof(Sid) == 0x44); // SECURITY_MAX_SID_SIZE

    constexpr size_t sidLength(const Sid& s) noexcept
    {
        return offsetof(Sid, sub_authority) + sizeof(uint32_t) * s.sub_authority_count;
    }

    struct SidAndAttributes64
    {
        uint64_t sid{}; // PSID
        uint32_t attributes{};
        uint32_t padding{};
    };
    static_assert(offsetof(SidAndAttributes64, attributes) == 0x08);
    static_assert(sizeof(SidAndAttributes64) == 0x10);

    // TOKEN_USER and TOKEN_MANDATORY_LABEL are a single SID_AND_ATTRIBUTES.
    struct TokenUser64
    {
        SidAndAttributes64 user{};
    };
    static_assert(sizeof(TokenUser64) == 0x10);

    // TOKEN_OWNER / TOKEN_PRIMARY_GROUP / TOKEN_APPCONTAINER_INFORMATION / TOKEN_PROCESS_TRUST_LEVEL.
    struct TokenSidPointer64
    {
        uint64_t sid{};
    };
    static_assert(sizeof(TokenSidPointer64) == 0x08);

    struct TokenGroups64
    {
        uint32_t group_count{};
        uint32_t padding{};
        SidAndAttributes64 groups[1]{};
    };
    static_assert(offsetof(TokenGroups64, groups) == 0x08);
    static_assert(sizeof(TokenGroups64) == 0x18);

    struct Luid
    {
        uint32_t low_part{};
        int32_t high_part{};
    };
    static_assert(sizeof(Luid) == 0x08);

    struct LuidAndAttributes
    {
        Luid id{};
        uint32_t attributes{};
    };
    static_assert(sizeof(LuidAndAttributes) == 0x0C);

    struct TokenPrivileges
    {
        uint32_t privilege_count{};
        LuidAndAttributes privileges[1]{};
    };
    static_assert(offsetof(TokenPrivileges, privileges) == 0x04);
    static_assert(sizeof(TokenPrivileges) == 0x10);

    struct TokenStatistics
    {
        Luid token_id{};
        Luid authentication_id{};
        int64_t expiration_time{};
        uint32_t token_type{};
        uint32_t impersonation_level{};
        uint32_t dynamic_charged{};
        uint32_t dynamic_available{};
        uint32_t group_count{};
        uint32_t privilege_count{};
        Luid modified_id{};
    };
    static_assert(offsetof(TokenStatistics, expiration_time) == 0x10);
    static_assert(offsetof(TokenStatistics, token_type) == 0x18);
    static_assert(offsetof(TokenStatistics, group_count) == 0x28);
    static_assert(offsetof(TokenStatistics, modified_id) == 0x30);
    static_assert(sizeof(TokenStatistics) == 0x38);

    struct TokenBnoIsolationInformation64
    {
        uint64_t isolation_prefix{}; // PWSTR
        uint8_t isolation_enabled{};
        uint8_t padding[7]{};
    };
    static_assert(sizeof(TokenBnoIsolationInformation64) == 0x10);

    struct GenericMapping
    {
        uint32_t generic_read{};
        uint32_t generic_write{};
        uint32_t generic_execute{};
        uint32_t generic_all{};
    };
    static_assert(sizeof(GenericMapping) == 0x10);

    struct PrivilegeSet
    {
        uint32_t privilege_count{};
        uint32_t control{};
        LuidAndAttributes privilege[1]{};
    };
    static_assert(offsetof(PrivilegeSet, privilege) == 0x08);
    static_assert(sizeof(PrivilegeSet) == 0x14);

    constexpr uint16_t kSeDaclPresent = 0x0004;
    constexpr uint16_t kSeSelfRelative = 0x8000;

    struct SecurityDescriptor64
    {
        uint8_t revision{};
        uint8_t sbz1{};
        uint16_t control{};
        uint32_t padding{};
        uint64_t owner{};
        uint64_t group{};
        uint64_t sacl{};
        uint64_t dacl{};
    };
    static_assert(offsetof(SecurityDescriptor64, owner) == 0x08);
    static_assert(offsetof(SecurityDescriptor64, dacl) == 0x20);
    static_assert(sizeof(SecurityDescriptor64) == 0x28);

    struct SecurityDescriptorRelative
    {
        uint8_t revision{};
        uint8_t sbz1{};
        uint16_t control{};
        uint32_t owner{};
        uint32_t group{};
        uint32_t sacl{};
        uint32_t dacl{};
    };
    static_assert(offsetof(SecurityDescriptorRelative, owner) == 0x04);
    static_assert(offsetof(SecurityDescriptorRelative, dacl) == 0x10);
    static_assert(sizeof(SecurityDescriptorRelative) == 0x14);

    struct Acl
    {
        uint8_t acl_revision{};
        uint8_t sbz1{};
        uint16_t acl_size{};
        uint16_t ace_count{};
        uint16_t sbz2{};
    };
    static_assert(sizeof(Acl) == 0x08);

    constexpr uint8_t kAccessAllowedAceType = 0;
    constexpr uint8_t kAccessDeniedAceType = 1;
    constexpr uint8_t kInheritOnlyAce = 0x08;

    struct AceHeader
    {
        uint8_t ace_type{};
        uint8_t ace_flags{};
        uint16_t ace_size{};
    };
    static_assert(sizeof(AceHeader) == 0x04);

    // ACCESS_ALLOWED_ACE / ACCESS_DENIED_ACE: the SID starts at sid_start.
    struct AccessAllowedAce
    {
        AceHeader header{};
        uint32_t mask{};
        uint32_t sid_start{};
    };
    static_assert(offsetof(AccessAllowedAce, mask) == 0x04);
    static_assert(offsetof(AccessAllowedAce, sid_start) == 0x08);
    static_assert(sizeof(AccessAllowedAce) == 0x0C);

    // Not in mingw-w64. CsrClientConnectToServer maps the section read-only and sets
    // PEB->ReadOnlyStaticServerData to the client address of the per-server-DLL pointer table below;
    // kernelbase takes BaseStaticServerData from slot 1 (BASESRV). Offsets are those Build 26100 x64
    // kernelbase dereferences (KernelBaseBaseDllInitialize, BasepGetNamedObjectDirectoryForToken,
    // GetLocalTime/GetClientTimeZoneInformation, QueryDosDeviceW); the rest is reserved.

    constexpr uint32_t kCsrServerDllMax = 4;
    constexpr uint32_t kBasesrvServerDllIndex = 1;

    // CSR_SERVER_DLL::SharedStaticServerData of each loaded server DLL, as server addresses.
    struct CsrStaticServerDataTable64
    {
        uint64_t server_data[kCsrServerDllMax]{};
    };
    static_assert(sizeof(CsrStaticServerDataTable64) == 0x20);

    // BASE_STATIC_SERVER_DATA. UNICODE_STRING buffers are server addresses; kernelbase rebases them by
    // (client address of this structure - base_address).
    struct BaseStaticServerData64
    {
        UnicodeString windows_directory{};
        UnicodeString windows_system_directory{};
        UnicodeString named_object_directory{};
        uint16_t windows_major_version{};
        uint16_t windows_minor_version{};
        uint16_t build_number{};
        uint16_t csd_number{};
        uint16_t rc_number{};
        char16_t csd_version[128]{};
        uint8_t reserved0[0x80C - 0x13A]{}; // SysInfo, TimeOfDay, IniFileMapping, NlsUserInfo, ...
        uint8_t termsrv_client_time_zone[0x1B0]{}; // DYNAMIC_TIME_ZONE_INFORMATION
        KsystemTime termsrv_client_time_zone_bias{};
        uint32_t termsrv_client_time_zone_id{}; // TIME_ZONE_ID_INVALID: use the system time zone
        uint32_t lu_id_device_maps_enabled{};
        uint32_t termsrv_client_time_zone_change_num{};
        uint32_t padding0{};
        UnicodeString app_container_named_objects_directory{};
        uint64_t base_address{}; // server address of this structure
        UnicodeString restricted_named_objects_directory{};
        uint8_t reserved1[0x80]{};
    };
    static_assert(offsetof(BaseStaticServerData64, named_object_directory) == 0x020);
    static_assert(offsetof(BaseStaticServerData64, rc_number) == 0x038);
    static_assert(offsetof(BaseStaticServerData64, csd_version) == 0x03A);
    static_assert(offsetof(BaseStaticServerData64, termsrv_client_time_zone) == 0x80C);
    static_assert(offsetof(BaseStaticServerData64, termsrv_client_time_zone_bias) == 0x9BC);
    static_assert(offsetof(BaseStaticServerData64, termsrv_client_time_zone_id) == 0x9C8);
    static_assert(offsetof(BaseStaticServerData64, lu_id_device_maps_enabled) == 0x9CC);
    static_assert(offsetof(BaseStaticServerData64, app_container_named_objects_directory) == 0x9D8);
    static_assert(offsetof(BaseStaticServerData64, base_address) == 0x9E8);
    static_assert(offsetof(BaseStaticServerData64, restricted_named_objects_directory) == 0x9F0);
    static_assert(sizeof(BaseStaticServerData64) == 0xA80);

    constexpr uint16_t kVtEmpty = 0;
    constexpr uint16_t kVtBstr = 8;
    constexpr uint16_t kVtDispatch = 9;
    constexpr uint16_t kVtUnknown = 13;
    constexpr uint16_t kVtUi4 = 19;
    constexpr uint16_t kVtLpstr = 30;
    constexpr uint16_t kVtLpwstr = 31;
    constexpr uint16_t kVtBlob = 65;
    constexpr uint16_t kVtClsid = 72;
    constexpr uint16_t kVtVector = 0x1000;

    // BLOB { ULONG cbSize; BYTE* pBlobData; }
    struct Blob64
    {
        uint32_t size{};
        uint32_t padding{};
        uint64_t data{};
    };
    static_assert(offsetof(Blob64, data) == 0x08);

    // PROPVARIANT: vt + three reserved words, then a 16-byte union (pointers, BLOB, LARGE_INTEGER, ...).
    struct Propvariant64
    {
        uint16_t vt{};
        uint16_t reserved1{};
        uint16_t reserved2{};
        uint16_t reserved3{};
        union
        {
            uint64_t pointer; // pwszVal, pszVal, puuid, punkVal, bstrVal
            uint32_t ulong_value; // ulVal
            Blob64 blob;
        };
    };
    static_assert(offsetof(Propvariant64, pointer) == 0x08);
    static_assert(sizeof(Propvariant64) == 0x18);

    // WSADATA, _WIN64 member order.
    struct Wsadata64
    {
        uint16_t version{};
        uint16_t high_version{};
        uint16_t max_sockets{};
        uint16_t max_udp_dg{};
        uint64_t vendor_info{};
        char description[257]{};
        char system_status[129]{};
    };
    static_assert(offsetof(Wsadata64, vendor_info) == 0x08);
    static_assert(offsetof(Wsadata64, description) == 0x10);
    static_assert(offsetof(Wsadata64, system_status) == 0x111);
    static_assert(sizeof(Wsadata64) == 0x198);

    // fd_set with FD_SETSIZE = 64 and 64-bit SOCKETs.
    struct FdSet64
    {
        uint32_t fd_count{};
        uint32_t padding{};
        uint64_t fd_array[64]{};
    };
    static_assert(offsetof(FdSet64, fd_array) == 0x08);
    static_assert(sizeof(FdSet64) == 0x208);

    struct Wndclassexa64
    {
        uint32_t cb_size{};
        uint32_t style{};
        uint64_t wnd_proc{};
        int32_t cls_extra{};
        int32_t wnd_extra{};
        uint64_t instance{};
        uint64_t icon{};
        uint64_t cursor{};
        uint64_t background{};
        uint64_t menu_name{};  // LPCSTR
        uint64_t class_name{}; // LPCSTR or MAKEINTATOM
        uint64_t icon_small{};
    };
    static_assert(offsetof(Wndclassexa64, wnd_proc) == 0x08);
    static_assert(offsetof(Wndclassexa64, instance) == 0x18);
    static_assert(offsetof(Wndclassexa64, class_name) == 0x40);
    static_assert(sizeof(Wndclassexa64) == 0x50);

    struct Point32
    {
        int32_t x{};
        int32_t y{};
    };

    struct Msg64
    {
        uint64_t hwnd{};
        uint32_t message{};
        uint64_t wparam{};
        uint64_t lparam{};
        uint32_t time{};
        Point32 pt{};
    };
    static_assert(offsetof(Msg64, wparam) == 0x10);
    static_assert(offsetof(Msg64, time) == 0x20);
    static_assert(offsetof(Msg64, pt) == 0x24);
    static_assert(sizeof(Msg64) == 0x30);

    struct Createstructa64
    {
        uint64_t create_params{};
        uint64_t instance{};
        uint64_t menu{};
        uint64_t parent{};
        int32_t cy{};
        int32_t cx{};
        int32_t y{};
        int32_t x{};
        int32_t style{};
        uint64_t name{};       // LPCSTR
        uint64_t class_name{}; // LPCSTR or MAKEINTATOM
        uint32_t ex_style{};
    };
    static_assert(offsetof(Createstructa64, cy) == 0x20);
    static_assert(offsetof(Createstructa64, style) == 0x30);
    static_assert(offsetof(Createstructa64, name) == 0x38);
    static_assert(offsetof(Createstructa64, ex_style) == 0x48);
    static_assert(sizeof(Createstructa64) == 0x50);
} // namespace ame::nt
