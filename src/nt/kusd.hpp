#pragma once

#include "nt/nt_types.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>

namespace ame::nt
{
    // Windows 10/11 x64 KUSER_SHARED_DATA layout (exact WDK offsets for build 26100).
    struct KuserSharedData
    {
        uint32_t tick_count_low_deprecated{};         // +0x000
        uint32_t tick_count_multiplier{};             // +0x004
        KsystemTime interrupt_time{};                // +0x008
        KsystemTime system_time{};                   // +0x014
        KsystemTime time_zone_bias{};                // +0x020
        uint16_t image_number_low{};                  // +0x02C
        uint16_t image_number_high{};                 // +0x02E
        char16_t nt_system_root[260]{};               // +0x030
        uint32_t max_stack_trace_depth{};             // +0x238
        uint32_t crypto_exponent{};                   // +0x23C
        uint32_t time_zone_id{};                      // +0x240
        uint32_t large_page_minimum{};                // +0x244
        uint32_t ait_sampling_value{};                // +0x248
        uint32_t app_compat_flag{};                   // +0x24C
        uint64_t rng_seed_version{};                  // +0x250
        uint32_t global_validation_runlevel{};        // +0x258
        int32_t time_zone_bias_stamp{};               // +0x25C
        uint32_t nt_build_number{};                   // +0x260
        uint32_t nt_product_type{};                   // +0x264
        uint8_t product_type_is_valid{};              // +0x268
        uint8_t reserved0{};                          // +0x269
        uint16_t native_processor_architecture{};     // +0x26A
        uint32_t nt_major_version{};                  // +0x26C
        uint32_t nt_minor_version{};                  // +0x270
        uint8_t processor_features[64]{};             // +0x274
        uint32_t reserved1{};                         // +0x2B4
        uint32_t reserved3{};                         // +0x2B8
        uint32_t time_slip{};                         // +0x2BC
        uint32_t alternative_architecture{};          // +0x2C0
        uint32_t boot_id{};                           // +0x2C4
        int64_t system_expiration_date{};             // +0x2C8
        uint32_t suite_mask{};                        // +0x2D0
        uint8_t kd_debugger_enabled{};                // +0x2D4
        uint8_t mitigation_policies{};                // +0x2D5
        uint16_t cycles_per_yield{};                  // +0x2D6
        uint32_t active_console_id{};                 // +0x2D8
        uint32_t dismount_count{};                    // +0x2DC
        uint32_t com_plus_package{};                  // +0x2E0
        uint32_t last_system_rit_event_tick_count{};  // +0x2E4
        uint32_t number_of_physical_pages{};          // +0x2E8
        uint8_t safe_boot_mode{};                     // +0x2EC
        uint8_t virtualization_flags{};               // +0x2ED
        uint8_t reserved12[2]{};                      // +0x2EE
        uint32_t shared_data_flags{};                 // +0x2F0
        uint32_t data_flags_pad{};                    // +0x2F4
        uint64_t test_ret_instruction{};              // +0x2F8
        int64_t qpc_frequency{};                      // +0x300
        uint32_t system_call{};                       // +0x308
        uint32_t reserved2{};                         // +0x30C
        uint64_t full_number_of_physical_pages{};     // +0x310
        uint64_t system_call_pad{};                   // +0x318
        union
        {
            KsystemTime tick_count;
            uint64_t tick_count_quad;
        } tick_count{};                               // +0x320 (16 bytes with alignment)
        uint32_t cookie{};                            // +0x330
        uint32_t cookie_pad{};                        // +0x334
        int64_t console_session_foreground_pid{};     // +0x338
        uint64_t time_update_lock{};                  // +0x340
        uint64_t baseline_system_time_qpc{};          // +0x348
        uint64_t baseline_interrupt_time_qpc{};       // +0x350
        uint64_t qpc_system_time_increment{};         // +0x358
        uint64_t qpc_interrupt_time_increment{};      // +0x360
        uint8_t qpc_system_time_increment_shift{};    // +0x368
        uint8_t qpc_interrupt_time_increment_shift{}; // +0x369
        uint16_t unparked_processor_count{};          // +0x36A
        uint32_t enclave_feature_mask[4]{};           // +0x36C
        uint32_t telemetry_coverage_round{};          // +0x37C
        uint16_t user_mode_global_logger[16]{};       // +0x380
        uint32_t image_file_execution_options{};      // +0x3A0
        uint32_t lang_generation_count{};             // +0x3A4
        uint64_t reserved4{};                         // +0x3A8
        uint64_t interrupt_time_bias{};               // +0x3B0
        uint64_t qpc_bias{};                          // +0x3B8
        uint32_t active_processor_count{};            // +0x3C0
        uint8_t active_group_count{};                 // +0x3C4
        uint8_t reserved9{};                          // +0x3C5
        uint16_t qpc_data{};                          // +0x3C6
        int64_t time_zone_bias_effective_start{};     // +0x3C8
        int64_t time_zone_bias_effective_end{};       // +0x3D0
        uint8_t tail_reserved[0x358]{};               // +0x3D8 .. +0x730
    };

    static_assert(offsetof(KuserSharedData, tick_count_multiplier) == 0x004);
    static_assert(offsetof(KuserSharedData, interrupt_time) == 0x008);
    static_assert(offsetof(KuserSharedData, system_time) == 0x014);
    static_assert(offsetof(KuserSharedData, nt_build_number) == 0x260);
    static_assert(offsetof(KuserSharedData, nt_product_type) == 0x264);
    static_assert(offsetof(KuserSharedData, nt_major_version) == 0x26C);
    static_assert(offsetof(KuserSharedData, nt_minor_version) == 0x270);
    static_assert(offsetof(KuserSharedData, processor_features) == 0x274);
    static_assert(offsetof(KuserSharedData, qpc_frequency) == 0x300);
    static_assert(offsetof(KuserSharedData, tick_count) == 0x320);
    static_assert(offsetof(KuserSharedData, active_processor_count) == 0x3C0);
    static_assert(sizeof(KuserSharedData) <= 0x1000);

    class Kusd
    {
      public:
        static constexpr uint64_t kCanonicalAddress = 0x7FFE0000ULL;
        static constexpr int64_t kQpcFrequencyHz = 10'000'000;

        Kusd() = default;
        ~Kusd();

        Kusd(const Kusd&) = delete;
        Kusd& operator=(const Kusd&) = delete;

        bool initialize();
        void shutdown();
        void refresh();

        uint64_t mappedAddress() const noexcept { return reinterpret_cast<uint64_t>(page_); }
        bool isAtCanonicalAddress() const noexcept { return mappedAddress() == kCanonicalAddress; }
        const KuserSharedData* data() const noexcept { return page_; }

      private:
        static void writeKsystemTime(KsystemTime& dst, uint64_t value_100ns) noexcept;

        mutable std::mutex mutex_{};
        KuserSharedData* page_{nullptr};
        uint64_t last_refresh_qpc_{0};
    };
} // namespace ame::nt
