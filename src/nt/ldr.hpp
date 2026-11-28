#pragma once

#include "nt/nt_types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace ame::nt
{
    // Exact Windows 10/11 x64 PEB_LDR_DATA layout.
    struct PebLdrData64
    {
        uint32_t length{};                                  // +0x00
        uint8_t initialized{};                              // +0x04
        uint8_t padding0[3]{};                              // +0x05
        uint64_t ss_handle{};                               // +0x08
        ListEntry64 in_load_order_module_list{};           // +0x10
        ListEntry64 in_memory_order_module_list{};         // +0x20
        ListEntry64 in_initialization_order_module_list{}; // +0x30
        uint64_t entry_in_progress{};                       // +0x40
        uint8_t shutdown_in_progress{};                     // +0x48
        uint8_t padding1[7]{};                              // +0x49
        uint64_t shutdown_thread_id{};                      // +0x50
    };
    static_assert(offsetof(PebLdrData64, length) == 0x00);
    static_assert(offsetof(PebLdrData64, initialized) == 0x04);
    static_assert(offsetof(PebLdrData64, ss_handle) == 0x08);
    static_assert(offsetof(PebLdrData64, in_load_order_module_list) == 0x10);
    static_assert(offsetof(PebLdrData64, in_memory_order_module_list) == 0x20);
    static_assert(offsetof(PebLdrData64, in_initialization_order_module_list) == 0x30);
    static_assert(sizeof(PebLdrData64) == 0x58);

    // Exact Windows 10/11 x64 LDR_DATA_TABLE_ENTRY layout (Build 26100).
    struct LdrDataTableEntry64
    {
        ListEntry64 in_load_order_links{};           // +0x00
        ListEntry64 in_memory_order_links{};         // +0x10
        ListEntry64 in_initialization_order_links{}; // +0x20
        uint64_t dll_base{};                          // +0x30
        uint64_t entry_point{};                       // +0x38
        uint32_t size_of_image{};                     // +0x40
        uint32_t padding0{};                          // +0x44
        UnicodeString full_dll_name{};               // +0x48
        UnicodeString base_dll_name{};               // +0x58
        uint32_t flags{};                             // +0x68
        uint16_t obsolete_load_count{};               // +0x6C
        uint16_t tls_index{};                         // +0x6E
        ListEntry64 hash_links{};                    // +0x70
        uint32_t time_date_stamp{};                   // +0x80
        uint32_t padding1{};                          // +0x84
        uint64_t entry_point_activation_context{};    // +0x88
        uint64_t lock{};                              // +0x90
        uint64_t ddag_node{};                         // +0x98
        ListEntry64 node_module_link{};              // +0xA0
        uint64_t load_context{};                      // +0xB0
        uint64_t parent_dll_base{};                   // +0xB8
        uint64_t switch_back_context{};               // +0xC0
        uint64_t base_address_index_node[3]{};        // +0xC8
        uint64_t mapping_info_index_node[3]{};        // +0xE0
        uint64_t original_base{};                     // +0xF8
        int64_t load_time{};                          // +0x100
        uint32_t base_name_hash_value{};              // +0x108
        uint32_t load_reason{};                       // +0x10C
        uint32_t implicit_path_options{};             // +0x110
        uint32_t reference_count{};                   // +0x114
        uint32_t dependent_load_flags{};              // +0x118
        uint8_t signing_level{};                      // +0x11C
        uint8_t padding2[3]{};                        // +0x11D
        uint32_t check_sum{};                         // +0x120
        uint32_t padding3{};                          // +0x124
        uint64_t active_patch_image_base{};           // +0x128
        uint32_t hot_patch_state{};                   // +0x130
        uint32_t padding4{};                          // +0x134
    };
    static_assert(offsetof(LdrDataTableEntry64, in_load_order_links) == 0x00);
    static_assert(offsetof(LdrDataTableEntry64, in_memory_order_links) == 0x10);
    static_assert(offsetof(LdrDataTableEntry64, in_initialization_order_links) == 0x20);
    static_assert(offsetof(LdrDataTableEntry64, dll_base) == 0x30);
    static_assert(offsetof(LdrDataTableEntry64, entry_point) == 0x38);
    static_assert(offsetof(LdrDataTableEntry64, size_of_image) == 0x40);
    static_assert(offsetof(LdrDataTableEntry64, full_dll_name) == 0x48);
    static_assert(offsetof(LdrDataTableEntry64, base_dll_name) == 0x58);
    static_assert(offsetof(LdrDataTableEntry64, flags) == 0x68);
    static_assert(offsetof(LdrDataTableEntry64, obsolete_load_count) == 0x6C);
    static_assert(offsetof(LdrDataTableEntry64, tls_index) == 0x6E);
    static_assert(sizeof(LdrDataTableEntry64) == 0x138);

    struct Curdir64
    {
        UnicodeString dos_path{}; // +0x00
        uint64_t handle{};         // +0x10
    };
    static_assert(sizeof(Curdir64) == 0x18);

    // Minimal exact-offset Windows 10/11 x64 RTL_USER_PROCESS_PARAMETERS layout.
    struct RtlUserProcessParameters64
    {
        uint32_t maximum_length{};                        // +0x000
        uint32_t length{};                                // +0x004
        uint32_t flags{};                                 // +0x008
        uint32_t debug_flags{};                           // +0x00C
        uint64_t console_handle{};                        // +0x010
        uint32_t console_flags{};                         // +0x018
        uint32_t padding0{};                              // +0x01C
        uint64_t standard_input{};                        // +0x020
        uint64_t standard_output{};                       // +0x028
        uint64_t standard_error{};                        // +0x030
        Curdir64 current_directory{};                     // +0x038
        UnicodeString dll_path{};                        // +0x050
        UnicodeString image_path_name{};                 // +0x060
        UnicodeString command_line{};                    // +0x070
        uint64_t environment{};                           // +0x080
        uint32_t starting_x{};                            // +0x088
        uint32_t starting_y{};                            // +0x08C
        uint32_t count_x{};                               // +0x090
        uint32_t count_y{};                               // +0x094
        uint32_t count_chars_x{};                         // +0x098
        uint32_t count_chars_y{};                         // +0x09C
        uint32_t fill_attribute{};                        // +0x0A0
        uint32_t window_flags{};                          // +0x0A4
        uint32_t show_window_flags{};                     // +0x0A8
        uint32_t padding1{};                              // +0x0AC
        UnicodeString window_title{};                    // +0x0B0
        UnicodeString desktop_info{};                    // +0x0C0
        UnicodeString shell_info{};                      // +0x0D0
        UnicodeString runtime_data{};                    // +0x0E0
        uint8_t current_directories[32 * 0x18]{};         // +0x0F0
        uint64_t environment_size{};                      // +0x3F0
        uint64_t environment_version{};                   // +0x3F8
        uint64_t package_dependency_data{};               // +0x400
        uint32_t process_group_id{};                      // +0x408
        uint32_t loader_threads{};                        // +0x40C
        UnicodeString redirection_dll_name{};            // +0x410
        UnicodeString heap_partition_name{};             // +0x420
        uint64_t default_threadpool_cpu_set_masks{};      // +0x430
        uint32_t default_threadpool_cpu_set_mask_count{}; // +0x438
        uint32_t default_threadpool_thread_maximum{};     // +0x43C
        uint32_t heap_memory_type_mask{};                 // +0x440
        uint32_t padding2{};                              // +0x444
    };
    static_assert(offsetof(RtlUserProcessParameters64, flags) == 0x008);
    static_assert(offsetof(RtlUserProcessParameters64, current_directory) == 0x038);
    static_assert(offsetof(RtlUserProcessParameters64, dll_path) == 0x050);
    static_assert(offsetof(RtlUserProcessParameters64, image_path_name) == 0x060);
    static_assert(offsetof(RtlUserProcessParameters64, command_line) == 0x070);
    static_assert(offsetof(RtlUserProcessParameters64, environment) == 0x080);
    static_assert(offsetof(RtlUserProcessParameters64, environment_size) == 0x3F0);
    static_assert(sizeof(RtlUserProcessParameters64) == 0x448);

    class LdrTable
    {
      public:
        LdrTable();
        ~LdrTable() = default;

        LdrTable(const LdrTable&) = delete;
        LdrTable& operator=(const LdrTable&) = delete;

        LdrDataTableEntry64* addModule(uint64_t dll_base, uint32_t size_of_image, uint64_t entry_point,
                                           std::string_view base_name, std::string_view full_path,
                                           uint16_t tls_index = 0xFFFF);

        struct ProcessLaunchParams
        {
            std::string image_path{};
            std::string command_line{};
            std::string current_directory{};
            std::string dll_path{};
            std::string window_title{};
            std::vector<std::string> environment{};
        };

        void setProcessImage(std::string_view image_path, std::string_view command_line = {});
        void configureProcessParameters(const ProcessLaunchParams& params);

        // Binds ntdll's 32-bucket LdrpHashTable so LdrGetDllHandle / GetModuleHandleW find loaded modules natively.
        void bindHashTable(ListEntry64* table_32) noexcept;

        const LdrDataTableEntry64* findByAddress(uint64_t address) const noexcept;
        size_t moduleCount() const noexcept;
        void clear();

        uint64_t pebLdrVa() const noexcept { return reinterpret_cast<uint64_t>(peb_ldr_.get()); }
        uint64_t processParamsVa() const noexcept { return reinterpret_cast<uint64_t>(proc_params_buf_.get()); }
        PebLdrData64& pebLdr() noexcept { return *peb_ldr_; }
        RtlUserProcessParameters64& processParams() noexcept
        {
            return *reinterpret_cast<RtlUserProcessParameters64*>(proc_params_buf_.get());
        }

      private:
        struct alignas(4096) ProcessParamsBlock
        {
            uint8_t bytes[0x4000]{};
        };
        static_assert(sizeof(ProcessParamsBlock) >= sizeof(RtlUserProcessParameters64) + 0x2000);

        struct ModuleNode
        {
            LdrDataTableEntry64 entry{};
            std::u16string full_name{};
            std::u16string base_name{};
        };

        void resetListsLocked() noexcept;
        void rebuildProcessParamsLocked() noexcept;
        static void initListHead(ListEntry64& head) noexcept;
        static void insertTailList(ListEntry64& head, ListEntry64& entry) noexcept;
        static std::u16string utf8ToUtf16(std::string_view s);
        static void assignUnicodeString(UnicodeString& dst, const std::u16string& storage) noexcept;

        mutable std::mutex mutex_{};
        std::unique_ptr<PebLdrData64> peb_ldr_{};
        std::unique_ptr<ProcessParamsBlock> proc_params_buf_{};
        std::u16string current_dir_{};
        std::u16string dll_path_{};
        std::u16string image_path_{};
        std::u16string command_line_{};
        std::u16string window_title_{};
        std::u16string environment_block_{};
        ListEntry64* hash_table_{nullptr};
        std::vector<std::unique_ptr<ModuleNode>> nodes_{};
    };
} // namespace ame::nt
