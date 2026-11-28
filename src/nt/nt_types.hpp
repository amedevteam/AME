#pragma once

#include <cstddef>
#include <cstdint>

namespace ame::nt
{
    using Ntstatus = int32_t;

    constexpr Ntstatus kStatusSuccess = 0x00000000;
    constexpr Ntstatus kStatusNotImplemented = static_cast<Ntstatus>(0xC0000002);
    constexpr Ntstatus kStatusInvalidHandle = static_cast<Ntstatus>(0xC0000008);
    constexpr Ntstatus kStatusInvalidParameter = static_cast<Ntstatus>(0xC000000D);
    constexpr Ntstatus kStatusNoMemory = static_cast<Ntstatus>(0xC0000017);
    constexpr Ntstatus kStatusConflictingAddresses = static_cast<Ntstatus>(0xC0000018);
    constexpr Ntstatus kStatusAccessDenied = static_cast<Ntstatus>(0xC0000022);
    constexpr Ntstatus kStatusBufferTooSmall = static_cast<Ntstatus>(0xC0000023);
    constexpr Ntstatus kStatusObjectNameNotFound = static_cast<Ntstatus>(0xC0000034);
    constexpr Ntstatus kStatusNotSupported = static_cast<Ntstatus>(0xC00000BB);

    constexpr Ntstatus kStatusWait0 = 0x00000000;
    constexpr Ntstatus kStatusAbandonedWait0 = 0x00000080;
    constexpr Ntstatus kStatusTimeout = 0x00000102;
    constexpr Ntstatus kStatusPending = 0x00000103;
    constexpr Ntstatus kStatusObjectNameExists = 0x40000000;
    constexpr Ntstatus kStatusInvalidInfoClass = static_cast<Ntstatus>(0xC0000003);
    constexpr Ntstatus kStatusInfoLengthMismatch = static_cast<Ntstatus>(0xC0000004);
    constexpr Ntstatus kStatusAccessViolation = static_cast<Ntstatus>(0xC0000005);
    constexpr Ntstatus kStatusEndOfFile = static_cast<Ntstatus>(0xC0000011);
    constexpr Ntstatus kStatusNotMappedView = static_cast<Ntstatus>(0xC0000019);
    constexpr Ntstatus kStatusIllegalInstruction = static_cast<Ntstatus>(0xC000001D);
    constexpr Ntstatus kStatusObjectTypeMismatch = static_cast<Ntstatus>(0xC0000024);
    constexpr Ntstatus kStatusObjectNameInvalid = static_cast<Ntstatus>(0xC0000033);
    constexpr Ntstatus kStatusObjectNameCollision = static_cast<Ntstatus>(0xC0000035);
    constexpr Ntstatus kStatusObjectPathSyntaxBad = static_cast<Ntstatus>(0xC000003B);
    constexpr Ntstatus kStatusObjectPathNotFound = static_cast<Ntstatus>(0xC000003A);
    constexpr Ntstatus kStatusMutantNotOwned = static_cast<Ntstatus>(0xC0000046);
    constexpr Ntstatus kStatusSemaphoreLimitExceeded = static_cast<Ntstatus>(0xC0000047);
    constexpr Ntstatus kStatusNoToken = static_cast<Ntstatus>(0xC000007C);
    constexpr Ntstatus kStatusFloatInvalidOperation = static_cast<Ntstatus>(0xC0000090);
    constexpr Ntstatus kStatusIntegerDivideByZero = static_cast<Ntstatus>(0xC0000094);
    constexpr Ntstatus kStatusIntegerOverflow = static_cast<Ntstatus>(0xC0000095);
    constexpr Ntstatus kStatusFileIsADirectory = static_cast<Ntstatus>(0xC00000BA);
    constexpr Ntstatus kStatusNotADirectory = static_cast<Ntstatus>(0xC0000103);
    constexpr Ntstatus kStatusFileInvalid = static_cast<Ntstatus>(0xC0000106);
    constexpr Ntstatus kStatusInvalidAddress = static_cast<Ntstatus>(0xC0000141);
    constexpr Ntstatus kStatusNotSameDevice = static_cast<Ntstatus>(0xC00000D4);
    constexpr Ntstatus kStatusStackBufferOverrun = static_cast<Ntstatus>(0xC0000409);
    constexpr Ntstatus kStatusInvalidCid = static_cast<Ntstatus>(0xC000000B);
    constexpr Ntstatus kStatusNotFound = static_cast<Ntstatus>(0xC0000225);
    constexpr Ntstatus kStatusDatatypeMisalignment = static_cast<Ntstatus>(0x80000002);
    constexpr Ntstatus kStatusBreakpoint = static_cast<Ntstatus>(0x80000003);
    constexpr Ntstatus kStatusBufferOverflow = static_cast<Ntstatus>(0x80000005);
    constexpr Ntstatus kStatusNoMoreEntries = static_cast<Ntstatus>(0x8000001A);
    constexpr Ntstatus kStatusUnableToDeleteSection = static_cast<Ntstatus>(0xC000001B);
    constexpr Ntstatus kStatusInvalidViewSize = static_cast<Ntstatus>(0xC000001F);
    constexpr Ntstatus kStatusSectionTooBig = static_cast<Ntstatus>(0xC0000040);
    constexpr Ntstatus kStatusInvalidImageFormat = static_cast<Ntstatus>(0xC000007B);
    constexpr Ntstatus kStatusSectionProtection = static_cast<Ntstatus>(0xC000004E);
    constexpr Ntstatus kStatusSectionNotImage = static_cast<Ntstatus>(0xC0000049);
    constexpr Ntstatus kStatusMappedFileSizeZero = static_cast<Ntstatus>(0xC000011E);
    constexpr Ntstatus kStatusCannotDelete = static_cast<Ntstatus>(0xC0000121);
    constexpr Ntstatus kStatusKeyDeleted = static_cast<Ntstatus>(0xC000017C);
    constexpr Ntstatus kStatusSingleStep = static_cast<Ntstatus>(0x80000004);

    constexpr uint64_t kCurrentProcessHandle = ~0ULL;
    constexpr uint64_t kCurrentThreadHandle = ~1ULL;

    // File CreateDisposition values
    constexpr uint32_t kFileSupersede = 0;
    constexpr uint32_t kFileOpen = 1;
    constexpr uint32_t kFileCreate = 2;
    constexpr uint32_t kFileOpenIf = 3;
    constexpr uint32_t kFileOverwrite = 4;
    constexpr uint32_t kFileOverwriteIf = 5;

    // File IO_STATUS_BLOCK Information values
    constexpr uint64_t kFileSuperseded = 0;
    constexpr uint64_t kFileOpened = 1;
    constexpr uint64_t kFileCreated = 2;
    constexpr uint64_t kFileOverwritten = 3;
    constexpr uint64_t kFileExists = 4;
    constexpr uint64_t kFileDoesNotExist = 5;

    // File attributes & options
    constexpr uint32_t kFileAttributeDirectory = 0x00000010;
    constexpr uint32_t kFileAttributeNormal = 0x00000080;
    constexpr uint32_t kFileDirectoryFile = 0x00000001;
    constexpr uint32_t kFileNonDirectoryFile = 0x00000040;
    constexpr uint32_t kFileDeleteOnClose = 0x00001000;

    // Access masks
    constexpr uint32_t kGenericRead = 0x80000000u;
    constexpr uint32_t kGenericWrite = 0x40000000u;
    constexpr uint32_t kGenericExecute = 0x20000000u;
    constexpr uint32_t kGenericAll = 0x10000000u;
    constexpr uint32_t kFileReadData = 0x00000001u;
    constexpr uint32_t kFileWriteData = 0x00000002u;
    constexpr uint32_t kFileAppendData = 0x00000004u;
    constexpr uint32_t kDeleteAccess = 0x00010000u;
    constexpr uint32_t kSynchronize = 0x00100000u;

    // Section allocation attributes
    constexpr uint32_t kSecFile = 0x00800000u;
    constexpr uint32_t kSecImage = 0x01000000u;
    constexpr uint32_t kSecReserve = 0x04000000u;
    constexpr uint32_t kSecCommit = 0x08000000u;

    // File information classes
    constexpr uint32_t kFileBasicInformation = 4;
    constexpr uint32_t kFileStandardInformation = 5;
    constexpr uint32_t kFileDispositionInformation = 13;
    constexpr uint32_t kFilePositionInformation = 14;
    constexpr uint32_t kFileEndOfFileInformation = 20;

    // System information classes
    constexpr uint32_t kSystemBasicInformation = 0;
    constexpr uint32_t kSystemProcessorInformation = 1;
    constexpr uint32_t kSystemTimeOfDayInformation = 3;
    constexpr uint32_t kSystemRangeStartInformation = 50;
    constexpr uint32_t kSystemNumaProcessorMap = 55;
    constexpr uint32_t kSystemEmulationBasicInformation = 62;
    constexpr uint32_t kSystemLogicalProcessorInformation = 73;
    constexpr uint32_t kSystemLogicalProcessorAndGroupInformation = 107;
    constexpr uint32_t kSystemFlushInformation = 192;
    constexpr uint32_t kSystemHypervisorSharedPageInformation = 197;
    constexpr uint32_t kSystemProcessorFeaturesBitMapInformation = 250;

    // Process information classes
    constexpr uint32_t kProcessBasicInformation = 0;
    constexpr uint32_t kProcessDebugPort = 7;
    constexpr uint32_t kProcessCookie = 36;
    constexpr uint32_t kProcessImageInformation = 37;

    enum class EventType : uint32_t
    {
        notification = 0,
        synchronization = 1,
    };

    enum class WaitType : uint32_t
    {
        wait_all = 0,
        wait_any = 1,
    };

    constexpr uint32_t kMemCommit = 0x00001000;
    constexpr uint32_t kMemReserve = 0x00002000;
    constexpr uint32_t kMemDecommit = 0x00004000;
    constexpr uint32_t kMemRelease = 0x00008000;
    constexpr uint32_t kMemFree = 0x00010000;
    constexpr uint32_t kMemPrivate = 0x00020000;
    constexpr uint32_t kMemMapped = 0x00040000;
    constexpr uint32_t kMemImage = 0x01000000;

    constexpr uint32_t kPageNoAccess = 0x01;
    constexpr uint32_t kPageReadOnly = 0x02;
    constexpr uint32_t kPageReadWrite = 0x04;
    constexpr uint32_t kPageWriteCopy = 0x08;
    constexpr uint32_t kPageExecute = 0x10;
    constexpr uint32_t kPageExecuteRead = 0x20;
    constexpr uint32_t kPageExecuteReadWrite = 0x40;
    constexpr uint32_t kPageExecuteWriteCopy = 0x80;
    constexpr uint32_t kPageGuard = 0x100;

    struct RtlCriticalSection64
    {
        uint64_t debug_info{};      // +0x00 (~0ULL = no debug info)
        int32_t lock_count{-1};     // +0x08 (-1 = unlocked)
        int32_t recursion_count{};  // +0x0C
        uint64_t owning_thread{};   // +0x10
        uint64_t lock_semaphore{};  // +0x18
        uint64_t spin_count{};      // +0x20
    };
    static_assert(sizeof(RtlCriticalSection64) == 0x28);

    struct RtlBitmap64
    {
        uint32_t size_of_bitmap{};
        uint32_t padding{};
        uint64_t buffer{};
    };
    static_assert(sizeof(RtlBitmap64) == 0x10);

    struct MemoryBasicInformation
    {
        uint64_t base_address{};
        uint64_t allocation_base{};
        uint32_t allocation_protect{};
        uint16_t partition_id{};
        uint16_t reserved0{};
        uint64_t region_size{};
        uint32_t state{};
        uint32_t protect{};
        uint32_t type{};
        uint32_t reserved1{};
    };

    struct UnicodeString
    {
        uint16_t length{};         // Bytes, excluding null terminator
        uint16_t maximum_length{}; // Bytes
        uint32_t padding{};
        uint64_t buffer{};         // Pointer to UTF-16LE char16_t array
    };
    static_assert(sizeof(UnicodeString) == 0x10);

    struct ListEntry64
    {
        uint64_t flink{};
        uint64_t blink{};
    };
    static_assert(sizeof(ListEntry64) == 0x10);

    struct GroupAffinity64
    {
        uint64_t mask{};
        uint16_t group{};
        uint16_t reserved[3]{};
    };
    static_assert(offsetof(GroupAffinity64, group) == 0x08);
    static_assert(sizeof(GroupAffinity64) == 0x10);

    // Windows 11 24H2 (Build 26100) x64 PEB (phnt naming), checked against the field offsets ntdll dereferences.
    struct alignas(16) Peb64
    {
        uint8_t inherited_address_space{};
        uint8_t read_image_file_exec_options{};
        uint8_t being_debugged{};
        uint8_t bit_field{};
        uint32_t padding0{};
        uint64_t mutant{};
        uint64_t image_base_address{};
        uint64_t ldr{};
        uint64_t process_parameters{};
        uint64_t sub_system_data{};
        uint64_t process_heap{};
        uint64_t fast_peb_lock{};
        uint64_t atl_thunk_slist_ptr{};
        uint64_t ifeo_key{};
        uint32_t cross_process_flags{};
        uint32_t padding1{};
        uint64_t kernel_callback_table{};
        uint32_t system_reserved{};
        uint32_t atl_thunk_slist_ptr32{};
        uint64_t api_set_map{};
        uint32_t tls_expansion_counter{};
        uint32_t padding2{};
        uint64_t tls_bitmap{}; // PRTL_BITMAP
        uint32_t tls_bitmap_bits[2]{};
        uint64_t read_only_shared_memory_base{};
        uint64_t shared_data{};
        uint64_t read_only_static_server_data{};
        uint64_t ansi_code_page_data{};
        uint64_t oem_code_page_data{};
        uint64_t unicode_case_table_data{};
        uint32_t number_of_processors{};
        uint32_t nt_global_flag{};
        int64_t critical_section_timeout{};
        uint64_t heap_segment_reserve{};
        uint64_t heap_segment_commit{};
        uint64_t heap_decommit_total_free_threshold{};
        uint64_t heap_decommit_free_block_threshold{};
        uint32_t number_of_heaps{};
        uint32_t maximum_number_of_heaps{};
        uint64_t process_heaps{}; // PVOID*
        uint64_t gdi_shared_handle_table{};
        uint64_t process_starter_helper{};
        uint32_t gdi_dc_attribute_list{};
        uint32_t padding3{};
        uint64_t loader_lock{};
        uint32_t os_major_version{};
        uint32_t os_minor_version{};
        uint16_t os_build_number{};
        uint16_t os_csd_version{};
        uint32_t os_platform_id{};
        uint32_t image_subsystem{};
        uint32_t image_subsystem_major_version{};
        uint32_t image_subsystem_minor_version{};
        uint32_t padding4{};
        uint64_t active_process_affinity_mask{};
        uint32_t gdi_handle_buffer[60]{};
        uint64_t post_process_init_routine{};
        uint64_t tls_expansion_bitmap{}; // PRTL_BITMAP
        uint32_t tls_expansion_bitmap_bits[32]{};
        uint32_t session_id{};
        uint32_t padding5{};
        uint64_t app_compat_flags{};
        uint64_t app_compat_flags_user{};
        uint64_t p_shim_data{};
        uint64_t app_compat_info{};
        UnicodeString csd_version{};
        uint64_t activation_context_data{};
        uint64_t process_assembly_storage_map{};
        uint64_t system_default_activation_context_data{};
        uint64_t system_assembly_storage_map{};
        uint64_t minimum_stack_commit{};
        uint64_t spare_pointers[2]{};
        uint64_t patch_loader_data{};
        uint64_t chpe_v2_process_info{};
        uint32_t app_model_feature_state{};
        uint32_t spare_ulongs[2]{};
        uint16_t active_code_page{};
        uint16_t oem_code_page{};
        uint16_t use_case_mapping{};
        uint16_t unused_nls_field{};
        uint32_t padding6{};
        uint64_t wer_registration_data{};
        uint64_t wer_ship_assert_ptr{};
        uint64_t context_data{};
        uint64_t p_image_header_hash{};
        uint32_t tracing_flags{};
        uint32_t padding7{};
        uint64_t csr_server_read_only_shared_memory_base{};
        uint64_t tpp_workerp_list_lock{};
        ListEntry64 tpp_workerp_list{};
        uint64_t wait_on_address_hash_table[128]{};
        uint64_t telemetry_coverage_header{};
        uint32_t cloud_file_flags{};
        uint32_t cloud_file_diag_flags{};
        int8_t placeholder_compatibility_mode{};
        int8_t placeholder_compatibility_mode_reserved[7]{};
        uint64_t leap_second_data{};
        uint32_t leap_second_flags{};
        uint32_t nt_global_flag2{};
        uint64_t extended_feature_disable_mask{};
    };
    static_assert(offsetof(Peb64, ldr) == 0x18);
    static_assert(offsetof(Peb64, process_parameters) == 0x20);
    static_assert(offsetof(Peb64, process_heap) == 0x30);
    static_assert(offsetof(Peb64, fast_peb_lock) == 0x38);
    static_assert(offsetof(Peb64, api_set_map) == 0x68);
    static_assert(offsetof(Peb64, tls_bitmap) == 0x78);
    static_assert(offsetof(Peb64, tls_bitmap_bits) == 0x80);
    static_assert(offsetof(Peb64, unicode_case_table_data) == 0xB0);
    static_assert(offsetof(Peb64, number_of_processors) == 0xB8);
    static_assert(offsetof(Peb64, critical_section_timeout) == 0xC0);
    static_assert(offsetof(Peb64, heap_segment_reserve) == 0xC8);
    static_assert(offsetof(Peb64, heap_segment_commit) == 0xD0);
    static_assert(offsetof(Peb64, heap_decommit_total_free_threshold) == 0xD8);
    static_assert(offsetof(Peb64, heap_decommit_free_block_threshold) == 0xE0);
    static_assert(offsetof(Peb64, number_of_heaps) == 0xE8);
    static_assert(offsetof(Peb64, maximum_number_of_heaps) == 0xEC);
    static_assert(offsetof(Peb64, process_heaps) == 0xF0);
    static_assert(offsetof(Peb64, loader_lock) == 0x110);
    static_assert(offsetof(Peb64, os_major_version) == 0x118);
    static_assert(offsetof(Peb64, os_minor_version) == 0x11C);
    static_assert(offsetof(Peb64, os_build_number) == 0x120);
    static_assert(offsetof(Peb64, os_platform_id) == 0x124);
    static_assert(offsetof(Peb64, image_subsystem) == 0x128);
    static_assert(offsetof(Peb64, image_subsystem_major_version) == 0x12C);
    static_assert(offsetof(Peb64, active_process_affinity_mask) == 0x138);
    static_assert(offsetof(Peb64, gdi_handle_buffer) == 0x140);
    static_assert(offsetof(Peb64, tls_expansion_bitmap) == 0x238);
    static_assert(offsetof(Peb64, tls_expansion_bitmap_bits) == 0x240);
    static_assert(offsetof(Peb64, session_id) == 0x2C0);
    static_assert(offsetof(Peb64, csd_version) == 0x2E8);
    static_assert(offsetof(Peb64, minimum_stack_commit) == 0x318);
    static_assert(offsetof(Peb64, active_code_page) == 0x34C);
    static_assert(offsetof(Peb64, wer_registration_data) == 0x358);
    static_assert(offsetof(Peb64, tpp_workerp_list) == 0x390);
    static_assert(offsetof(Peb64, wait_on_address_hash_table) == 0x3A0);
    static_assert(offsetof(Peb64, telemetry_coverage_header) == 0x7A0);
    static_assert(offsetof(Peb64, extended_feature_disable_mask) == 0x7C8);
    static_assert(sizeof(Peb64) == 0x7D0);

    struct ActivationContextStack64
    {
        uint64_t active_frame{};
        ListEntry64 frame_list_cache{};
        uint32_t flags{};
        uint32_t next_cookie_sequence_number{};
        uint32_t stack_id{};
        uint32_t padding{};
    };
    static_assert(offsetof(ActivationContextStack64, frame_list_cache) == 0x08);
    static_assert(offsetof(ActivationContextStack64, flags) == 0x18);
    static_assert(offsetof(ActivationContextStack64, next_cookie_sequence_number) == 0x1C);
    static_assert(sizeof(ActivationContextStack64) == 0x28);

    struct GdiTebBatch64
    {
        uint32_t offset{};
        uint32_t padding{};
        uint64_t hdc{};
        uint32_t buffer[310]{}; // GDI_BATCH_BUFFER_SIZE
    };
    static_assert(sizeof(GdiTebBatch64) == 0x4E8);

    // Windows 11 24H2 (Build 26100) x64 TEB (phnt naming).
    struct alignas(16) Teb64
    {
        // NT_TIB
        uint64_t exception_list{};
        uint64_t stack_base{};
        uint64_t stack_limit{};
        uint64_t sub_system_tib{};
        uint64_t fiber_data{};
        uint64_t arbitrary_user_ptr{};
        uint64_t self{}; // gs:[0x30] == NtCurrentTeb()

        uint64_t environment_pointer{};
        uint64_t unique_process{}; // ClientId
        uint64_t unique_thread{};
        uint64_t active_rpc_handle{};
        uint64_t thread_local_storage{}; // gs:[0x58]: static TLS array
        uint64_t peb{};                  // gs:[0x60]
        uint32_t last_error_value{};
        uint32_t count_of_owned_cs{};
        uint64_t csr_client_thread{};
        uint64_t win32_thread_info{};
        uint32_t user32_reserved[26]{};
        uint32_t user_reserved[5]{};
        uint32_t padding0{};
        uint64_t wow32_reserved{};
        uint32_t current_locale{};
        uint32_t fp_software_status_register{};
        uint64_t reserved_for_debugger_instrumentation[16]{};
        uint64_t system_reserved1[25]{};
        uint64_t heap_fls_data{};
        uint64_t rng_state[4]{};
        int8_t placeholder_compatibility_mode{};
        uint8_t placeholder_hydration_always_explicit{};
        int8_t placeholder_reserved[10]{};
        uint32_t proxied_process_id{};
        ActivationContextStack64 activation_stack{};
        uint8_t working_on_behalf_ticket[8]{};
        int32_t exception_code{};
        uint32_t padding1{};
        uint64_t activation_context_stack_pointer{}; // PACTIVATION_CONTEXT_STACK
        uint64_t instrumentation_callback_sp{};
        uint64_t instrumentation_callback_previous_pc{};
        uint64_t instrumentation_callback_previous_sp{};
        uint32_t tx_fs_context{};
        uint8_t instrumentation_callback_disabled{};
        uint8_t unaligned_load_store_exceptions{};
        uint16_t padding2{};
        GdiTebBatch64 gdi_teb_batch{};
        uint64_t real_unique_process{}; // RealClientId
        uint64_t real_unique_thread{};
        uint64_t gdi_cached_process_handle{};
        uint32_t gdi_client_pid{};
        uint32_t gdi_client_tid{};
        uint64_t gdi_thread_local_info{};
        uint64_t win32_client_info[62]{};
        uint64_t gl_dispatch_table[233]{};
        uint64_t gl_reserved1[29]{};
        uint64_t gl_reserved2{};
        uint64_t gl_section_info{};
        uint64_t gl_section{};
        uint64_t gl_table{};
        uint64_t gl_current_rc{};
        uint64_t gl_context{};
        int32_t last_status_value{};
        uint32_t padding3{};
        UnicodeString static_unicode_string{};
        char16_t static_unicode_buffer[261]{};
        uint16_t padding4[3]{};
        uint64_t deallocation_stack{};
        uint64_t tls_slots[64]{};
        ListEntry64 tls_links{};
        uint64_t vdm{};
        uint64_t reserved_for_nt_rpc{};
        uint64_t dbg_ss_reserved[2]{};
        uint32_t hard_error_mode{};
        uint32_t padding5{};
        uint64_t instrumentation[11]{};
        uint8_t activity_id[16]{}; // GUID
        uint64_t sub_process_tag{};
        uint64_t perflib_data{};
        uint64_t etw_trace_data{};
        uint64_t win_sock_data{};
        uint32_t gdi_batch_count{};
        uint32_t current_ideal_processor{}; // PROCESSOR_NUMBER
        uint32_t guaranteed_stack_bytes{};
        uint32_t padding6{};
        uint64_t reserved_for_perf{};
        uint64_t reserved_for_ole{};
        uint32_t waiting_on_loader_lock{};
        uint32_t padding7{};
        uint64_t saved_priority_state{};
        uint64_t reserved_for_code_coverage{};
        uint64_t thread_pool_data{};
        uint64_t tls_expansion_slots{}; // PVOID*: 1024 slots allocated by RtlTlsAlloc
        uint64_t chpe_v2_cpu_area_info{};
        uint64_t unused{};
        uint32_t mui_generation{};
        uint32_t is_impersonating{};
        uint64_t nls_cache{};
        uint64_t p_shim_data{};
        uint32_t heap_data{};
        uint32_t padding8{};
        uint64_t current_transaction_handle{};
        uint64_t active_frame{};
        uint64_t fls_data{};
        uint64_t preferred_languages{};
        uint64_t user_pref_languages{};
        uint64_t merged_pref_languages{};
        uint32_t mui_impersonation{};
        uint16_t cross_teb_flags{};
        uint16_t same_teb_flags{};
        uint64_t txn_scope_enter_callback{};
        uint64_t txn_scope_exit_callback{};
        uint64_t txn_scope_context{};
        uint32_t lock_count{};
        int32_t wow_teb_offset{};
        uint64_t resource_ret_value{};
        uint64_t reserved_for_wdf{};
        uint64_t reserved_for_crt{};
        uint8_t effective_container_id[16]{}; // GUID
        uint64_t last_sleep_counter{};
        uint32_t spin_call_count{};
        uint32_t padding9{};
        uint64_t extended_feature_disable_mask{};
        uint64_t scheduler_shared_data_slot{};
        uint64_t heap_walk_context{};
        GroupAffinity64 primary_group_affinity{};
        uint32_t rcu[2]{};
    };
    static_assert(offsetof(Teb64, self) == 0x30);
    static_assert(offsetof(Teb64, unique_process) == 0x40);
    static_assert(offsetof(Teb64, thread_local_storage) == 0x58);
    static_assert(offsetof(Teb64, peb) == 0x60);
    static_assert(offsetof(Teb64, last_error_value) == 0x68);
    static_assert(offsetof(Teb64, user32_reserved) == 0x80);
    static_assert(offsetof(Teb64, wow32_reserved) == 0x100);
    static_assert(offsetof(Teb64, reserved_for_debugger_instrumentation) == 0x110);
    static_assert(offsetof(Teb64, heap_fls_data) == 0x258);
    static_assert(offsetof(Teb64, proxied_process_id) == 0x28C);
    static_assert(offsetof(Teb64, activation_stack) == 0x290);
    static_assert(offsetof(Teb64, exception_code) == 0x2C0);
    static_assert(offsetof(Teb64, activation_context_stack_pointer) == 0x2C8);
    static_assert(offsetof(Teb64, gdi_teb_batch) == 0x2F0);
    static_assert(offsetof(Teb64, real_unique_process) == 0x7D8);
    static_assert(offsetof(Teb64, win32_client_info) == 0x800);
    static_assert(offsetof(Teb64, gl_dispatch_table) == 0x9F0);
    static_assert(offsetof(Teb64, last_status_value) == 0x1250);
    static_assert(offsetof(Teb64, static_unicode_string) == 0x1258);
    static_assert(offsetof(Teb64, static_unicode_buffer) == 0x1268);
    static_assert(offsetof(Teb64, deallocation_stack) == 0x1478);
    static_assert(offsetof(Teb64, tls_slots) == 0x1480);
    static_assert(offsetof(Teb64, tls_links) == 0x1680);
    static_assert(offsetof(Teb64, hard_error_mode) == 0x16B0);
    static_assert(offsetof(Teb64, activity_id) == 0x1710);
    static_assert(offsetof(Teb64, gdi_batch_count) == 0x1740);
    static_assert(offsetof(Teb64, reserved_for_ole) == 0x1758);
    static_assert(offsetof(Teb64, tls_expansion_slots) == 0x1780);
    static_assert(offsetof(Teb64, fls_data) == 0x17C8);
    static_assert(offsetof(Teb64, same_teb_flags) == 0x17EE);
    static_assert(offsetof(Teb64, effective_container_id) == 0x1828);
    static_assert(offsetof(Teb64, primary_group_affinity) == 0x1860);
    static_assert(sizeof(Teb64) == 0x1880); // 0x1878 rounded to alignas(16)

    struct ObjectAttributes
    {
        uint32_t length{};
        uint32_t padding0{};
        uint64_t root_directory{};
        uint64_t object_name{}; // Pointer to UnicodeString
        uint32_t attributes{};
        uint32_t padding1{};
        uint64_t security_descriptor{};
        uint64_t security_quality_of_service{};
    };
    static_assert(sizeof(ObjectAttributes) == 0x30);

    struct IoStatusBlock
    {
        union
        {
            Ntstatus status{};
            uint64_t pointer;
        };
        uint64_t information{};
    };
    static_assert(sizeof(IoStatusBlock) == 0x10);

    struct KsystemTime
    {
        uint32_t low_part{};
        int32_t high1_time{};
        int32_t high2_time{};
    };
    static_assert(sizeof(KsystemTime) == 12);

    struct FileBasicInformation
    {
        int64_t creation_time{};
        int64_t last_access_time{};
        int64_t last_write_time{};
        int64_t change_time{};
        uint32_t file_attributes{};
        uint32_t padding{};
    };
    static_assert(sizeof(FileBasicInformation) == 40);

    struct FileStandardInformation
    {
        int64_t allocation_size{};
        int64_t end_of_file{};
        uint32_t number_of_links{};
        uint8_t delete_pending{};
        uint8_t directory{};
        uint16_t padding{};
    };
    static_assert(sizeof(FileStandardInformation) == 24);

    struct FilePositionInformation
    {
        int64_t current_byte_offset{};
    };
    static_assert(sizeof(FilePositionInformation) == 8);

    struct FileEndOfFileInformation
    {
        int64_t end_of_file{};
    };
    static_assert(sizeof(FileEndOfFileInformation) == 8);

    struct FileDispositionInformation
    {
        uint8_t delete_file{};
    };
    static_assert(sizeof(FileDispositionInformation) == 1);

    struct SystemBasicInformation
    {
        uint32_t reserved{};
        uint32_t timer_resolution{};
        uint32_t page_size{};
        uint32_t number_of_physical_pages{};
        uint32_t lowest_physical_page_number{};
        uint32_t highest_physical_page_number{};
        uint32_t allocation_granularity{};
        uint32_t padding0{};
        uint64_t minimum_user_mode_address{};
        uint64_t maximum_user_mode_address{};
        uint64_t active_processors_affinity_mask{};
        int8_t number_of_processors{};
        uint8_t padding1[7]{};
    };
    static_assert(sizeof(SystemBasicInformation) == 64);

    struct SystemProcessorInformation
    {
        uint16_t processor_architecture{};
        uint16_t processor_level{};
        uint16_t processor_revision{};
        uint16_t maximum_processors{};
        uint32_t processor_feature_bits{};
    };
    static_assert(sizeof(SystemProcessorInformation) == 12);

    struct SystemTimeofdayInformation
    {
        int64_t boot_time{};
        int64_t current_time{};
        int64_t time_zone_bias{};
        uint32_t time_zone_id{};
        uint32_t reserved{};
        uint64_t boot_time_bias{};
        uint64_t sleep_time_bias{};
    };
    static_assert(sizeof(SystemTimeofdayInformation) == 48);

    struct ProcessBasicInformation
    {
        Ntstatus exit_status{};
        uint32_t padding0{};
        uint64_t peb_base_address{};
        uint64_t affinity_mask{};
        int32_t base_priority{};
        uint32_t padding1{};
        uint64_t unique_process_id{};
        uint64_t inherited_from_unique_process_id{};
    };
    static_assert(sizeof(ProcessBasicInformation) == 48);

    // Virtual memory information classes
    constexpr uint32_t kMemoryBasicInformation = 0;
    constexpr uint32_t kMemoryImageInformation = 6;

    struct MemoryImageInformation
    {
        uint64_t image_base{};
        uint64_t size_of_image{};
        uint32_t image_flags{};
        uint32_t reserved{};
    };
    static_assert(sizeof(MemoryImageInformation) == 0x18);

    // Windows x86_64 SEH structures (EXCEPTION_RECORD, CONTEXT, INVERTED_FUNCTION_TABLE)
    constexpr uint32_t kContextAmd64 = 0x00100000u;
    constexpr uint32_t kContextControl = kContextAmd64 | 0x00000001u;
    constexpr uint32_t kContextInteger = kContextAmd64 | 0x00000002u;
    constexpr uint32_t kContextSegments = kContextAmd64 | 0x00000004u;
    constexpr uint32_t kContextFloatingPoint = kContextAmd64 | 0x00000008u;
    constexpr uint32_t kContextDebugRegisters = kContextAmd64 | 0x00000010u;
    constexpr uint32_t kContextFull = kContextControl | kContextInteger | kContextFloatingPoint;

    struct alignas(16) M128a
    {
        uint64_t low{};
        int64_t high{};
    };
    static_assert(sizeof(M128a) == 16);

    struct alignas(16) XmmSaveArea32
    {
        uint16_t control_word{};
        uint16_t status_word{};
        uint8_t tag_word{};
        uint8_t reserved1{};
        uint16_t error_opcode{};
        uint32_t error_offset{};
        uint16_t error_selector{};
        uint16_t reserved2{};
        uint32_t data_offset{};
        uint16_t data_selector{};
        uint16_t reserved3{};
        uint32_t mx_csr{};
        uint32_t mx_csr_mask{};
        M128a float_registers[8]{};
        M128a xmm_registers[16]{};
        uint8_t reserved4[96]{};
    };
    static_assert(sizeof(XmmSaveArea32) == 0x200);
    static_assert(offsetof(XmmSaveArea32, xmm_registers) == 0xA0);

    struct alignas(16) Context64
    {
        uint64_t p1_home{};
        uint64_t p2_home{};
        uint64_t p3_home{};
        uint64_t p4_home{};
        uint64_t p5_home{};
        uint64_t p6_home{};

        uint32_t context_flags{};
        uint32_t mx_csr{};

        uint16_t seg_cs{};
        uint16_t seg_ds{};
        uint16_t seg_es{};
        uint16_t seg_fs{};
        uint16_t seg_gs{};
        uint16_t seg_ss{};
        uint32_t eflags{};

        uint64_t dr0{};
        uint64_t dr1{};
        uint64_t dr2{};
        uint64_t dr3{};
        uint64_t dr6{};
        uint64_t dr7{};

        uint64_t rax{};
        uint64_t rcx{};
        uint64_t rdx{};
        uint64_t rbx{};
        uint64_t rsp{};
        uint64_t rbp{};
        uint64_t rsi{};
        uint64_t rdi{};
        uint64_t r8{};
        uint64_t r9{};
        uint64_t r10{};
        uint64_t r11{};
        uint64_t r12{};
        uint64_t r13{};
        uint64_t r14{};
        uint64_t r15{};

        uint64_t rip{};

        XmmSaveArea32 flt_save{};

        M128a vector_register[26]{};
        uint64_t vector_control{};

        uint64_t debug_control{};
        uint64_t last_branch_to_rip{};
        uint64_t last_branch_from_rip{};
        uint64_t last_exception_to_rip{};
        uint64_t last_exception_from_rip{};
    };
    static_assert(offsetof(Context64, context_flags) == 0x030);
    static_assert(offsetof(Context64, seg_cs) == 0x038);
    static_assert(offsetof(Context64, eflags) == 0x044);
    static_assert(offsetof(Context64, rax) == 0x078);
    static_assert(offsetof(Context64, rsp) == 0x098);
    static_assert(offsetof(Context64, rip) == 0x0F8);
    static_assert(offsetof(Context64, flt_save) == 0x100);
    static_assert(sizeof(Context64) == 0x4D0);

    struct ExceptionRecord64
    {
        uint32_t exception_code{};
        uint32_t exception_flags{};
        uint64_t exception_record{};
        uint64_t exception_address{};
        uint32_t number_parameters{};
        uint32_t padding0{};
        uint64_t exception_information[15]{};
    };
    static_assert(offsetof(ExceptionRecord64, exception_address) == 0x10);
    static_assert(offsetof(ExceptionRecord64, exception_information) == 0x20);
    static_assert(sizeof(ExceptionRecord64) == 0x98);

    // Offsets relative to RSP on entry to ntdll!KiUserExceptionDispatcher:
    //   [RSP + 0x000] = CONTEXT64 (0x4D0 bytes)
    //   [RSP + 0x4F0] = EXCEPTION_RECORD64 (0x98 bytes)
    //   [RSP + 0x590] = MACHINE_FRAME64 (0x28 bytes, consumed by KiUserExceptionDispatcher's UWOP_PUSH_MACHFRAME)
    constexpr uint64_t kKiUserExceptionRecordOffset = 0x4F0;
    constexpr uint64_t kKiUserMachineFrameOffset = 0x590;

    struct MachineFrame64
    {
        uint64_t rip{};
        uint64_t seg_cs{};
        uint64_t eflags{};
        uint64_t rsp{};
        uint64_t seg_ss{};
    };
    static_assert(sizeof(MachineFrame64) == 0x28);

    struct InvertedFunctionTableEntry
    {
        uint64_t function_table{};
        uint64_t image_base{};
        uint32_t size_of_image{};
        uint32_t size_of_table{};
    };
    static_assert(sizeof(InvertedFunctionTableEntry) == 0x18);

    struct InvertedFunctionTableHeader
    {
        uint32_t current_size{};
        uint32_t maximum_size{};
        uint32_t epoch{};
        uint8_t overflow{};
        uint8_t padding[3]{};
    };
    static_assert(sizeof(InvertedFunctionTableHeader) == 0x10);
} // namespace ame::nt
