#include "nt/kusd.hpp"
#include "common/log.hpp"
#include "common/types.hpp"
#include "platform/host_cpu.hpp"
#include "platform/host_vm.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>

namespace ame::nt
{
    namespace
    {
        constexpr uint64_t kWindowsEpochOffset100ns = 116444736000000000ULL;
        constexpr uint32_t kTickCountMultiplier = 0x0FA00000u;
        constexpr uint64_t kRefreshInterval100ns = 10000; // 1 ms
        constexpr uint32_t kSimulatedPhysicalPages = 0x00400000u; // 16 GiB

        // Standard Windows PF_* processor feature indices
        constexpr size_t kPfCompareExchangeDouble = 2;
        constexpr size_t kPfMmxInstructionsAvailable = 3;
        constexpr size_t kPfXmmiInstructionsAvailable = 6;   // SSE
        constexpr size_t kPfRdtscInstructionAvailable = 8;
        constexpr size_t kPfXmmi64InstructionsAvailable = 10; // SSE2
        constexpr size_t kPfNxEnabled = 12;
        constexpr size_t kPfSse3InstructionsAvailable = 13;
        constexpr size_t kPfCompareExchange128 = 14;
        constexpr size_t kPfXsaveEnabled = 17;
        constexpr size_t kPfFastFailAvailable = 23;
        constexpr size_t kPfRdtscpInstructionAvailable = 32;
        constexpr size_t kPfSsse3InstructionsAvailable = 36;
        constexpr size_t kPfSse41InstructionsAvailable = 37;
        constexpr size_t kPfSse42InstructionsAvailable = 38;
        constexpr size_t kPfAvxInstructionsAvailable = 39;
        constexpr size_t kPfAvx2InstructionsAvailable = 40;
        constexpr size_t kPfAvx512fInstructionsAvailable = 41;
        constexpr size_t kPfRdrandInstructionAvailable = 28;
    } // namespace

    Kusd::~Kusd()
    {
        shutdown();
    }

    void Kusd::writeKsystemTime(KsystemTime& dst, uint64_t value_100ns) noexcept
    {
        const auto low = static_cast<uint32_t>(value_100ns & 0xFFFFFFFFULL);
        const auto high = static_cast<int32_t>(value_100ns >> 32);

        // Windows lock-free reader protocol: write High2Time, release fence, then LowPart and High1Time.
        dst.high2_time = high;
        std::atomic_thread_fence(std::memory_order_release);
        dst.low_part = low;
        dst.high1_time = high;
        std::atomic_thread_fence(std::memory_order_release);
    }

    bool Kusd::initialize()
    {
        std::lock_guard lock(mutex_);
        if (page_)
        {
            return true;
        }

        void* mapped = platform::vmReserve(reinterpret_cast<void*>(kCanonicalAddress), kPageSize, true);
        if (!mapped)
        {
            AME_LOG_WARN("nt", "Could not reserve canonical KUSER_SHARED_DATA at 0x%llX; falling back to dynamic address",
                          static_cast<unsigned long long>(kCanonicalAddress));
            mapped = platform::vmReserve(nullptr, kPageSize, false);
            if (!mapped)
            {
                AME_LOG_ERROR("nt", "Failed to reserve KUSER_SHARED_DATA page");
                return false;
            }
        }

        if (!platform::vmCommit(mapped, kPageSize, platform::VmProt::read | platform::VmProt::write))
        {
            platform::vmRelease(mapped, kPageSize);
            AME_LOG_ERROR("nt", "Failed to commit KUSER_SHARED_DATA page");
            return false;
        }

        std::memset(mapped, 0, kPageSize);
        page_ = reinterpret_cast<KuserSharedData*>(mapped);

        page_->tick_count_multiplier = kTickCountMultiplier;
        page_->image_number_low = 0x8664;
        page_->image_number_high = 0x8664;

        static constexpr char16_t kSystemRoot[] = u"C:\\Windows";
        std::memcpy(page_->nt_system_root, kSystemRoot, sizeof(kSystemRoot));

        page_->time_zone_id = 0; // TIME_ZONE_ID_UNKNOWN (UTC)
        page_->large_page_minimum = 0x00200000;
        page_->nt_build_number = 26100;
        page_->nt_product_type = 1; // NtProductWinNt
        page_->product_type_is_valid = 1;
        page_->native_processor_architecture = 9; // PROCESSOR_ARCHITECTURE_AMD64
        page_->nt_major_version = 10;
        page_->nt_minor_version = 0;

        const auto& cpu = platform::queryHostCpuFeatures();
        if (!cpu.meetsXboxSeriesBaseline())
        {
            const std::string missing = cpu.missingBaselineFeatures();
            AME_LOG_WARN("nt", "Host CPU is missing Xbox Series (Zen 2 / x86-64-v3) baseline ISA features: %s",
                         missing.c_str());
        }

        page_->processor_features[kPfCompareExchangeDouble] = cpu.cx8 ? 1 : 0;
        page_->processor_features[kPfMmxInstructionsAvailable] = cpu.mmx ? 1 : 0;
        page_->processor_features[kPfXmmiInstructionsAvailable] = cpu.sse ? 1 : 0;
        page_->processor_features[kPfRdtscInstructionAvailable] = cpu.rdtsc ? 1 : 0;
        page_->processor_features[kPfXmmi64InstructionsAvailable] = cpu.sse2 ? 1 : 0;
        page_->processor_features[kPfNxEnabled] = cpu.nx ? 1 : 0;
        page_->processor_features[kPfSse3InstructionsAvailable] = cpu.sse3 ? 1 : 0;
        page_->processor_features[kPfCompareExchange128] = cpu.cx16 ? 1 : 0;
        page_->processor_features[kPfXsaveEnabled] = cpu.osxsave ? 1 : 0;
        page_->processor_features[kPfFastFailAvailable] = 1;
        page_->processor_features[kPfRdrandInstructionAvailable] = cpu.rdrand ? 1 : 0;
        page_->processor_features[kPfRdtscpInstructionAvailable] = cpu.rdtscp ? 1 : 0;
        page_->processor_features[kPfSsse3InstructionsAvailable] = cpu.ssse3 ? 1 : 0;
        page_->processor_features[kPfSse41InstructionsAvailable] = cpu.sse41 ? 1 : 0;
        page_->processor_features[kPfSse42InstructionsAvailable] = cpu.sse42 ? 1 : 0;
        page_->processor_features[kPfAvxInstructionsAvailable] = cpu.avx ? 1 : 0;
        page_->processor_features[kPfAvx2InstructionsAvailable] = cpu.avx2 ? 1 : 0;
        page_->processor_features[kPfAvx512fInstructionsAvailable] = cpu.avx512f ? 1 : 0;

        page_->reserved1 = 0x7FFEFFFFu;
        page_->reserved3 = 0x80000000u;
        page_->cycles_per_yield = 100;
        page_->number_of_physical_pages = kSimulatedPhysicalPages;
        page_->full_number_of_physical_pages = kSimulatedPhysicalPages;
        page_->qpc_frequency = kQpcFrequencyHz;

        // RtlGetSystemTimePrecise / RtlQueryInterruptTimePrecise return the tick's time plus
        // (((QPC - Baseline*Qpc - 1) << shift) * increment >> 64). QPC already counts 100 ns, so the increment is
        // 2^63 with shift 1; the baselines are the QPC of each refresh.
        page_->qpc_system_time_increment = 0x8000000000000000ULL;
        page_->qpc_interrupt_time_increment = 0x8000000000000000ULL;
        page_->qpc_system_time_increment_shift = 1;
        page_->qpc_interrupt_time_increment_shift = 1;

        const uint32_t cpu_count = std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        page_->unparked_processor_count = static_cast<uint16_t>(std::min<uint32_t>(cpu_count, 64u));
        page_->active_processor_count = cpu_count;
        page_->active_group_count = 1;
        page_->qpc_data = 0; // Disable QPC bypass so ntdll calls NtQueryPerformanceCounter directly.

        AME_LOG_INFO("nt", "Mapped KUSER_SHARED_DATA at 0x%llX (build=%u, cpus=%u)",
                      static_cast<unsigned long long>(mappedAddress()), page_->nt_build_number,
                      page_->active_processor_count);

        // Perform initial live timestamp refresh while still holding mutex_? Release and call refresh().
        // Inline update directly to avoid relocking mutex_.
        const auto sys_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch())
                .count();
        const uint64_t sys_100ns = static_cast<uint64_t>(sys_ns / 100LL) + kWindowsEpochOffset100ns;
        const auto mono_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
                .count();
        const uint64_t intr_100ns = std::max<uint64_t>(1ULL, static_cast<uint64_t>(mono_ns / 100LL));
        const uint64_t ms = intr_100ns / 10'000ULL;
        const uint64_t tick_quad = (ms << 24) / kTickCountMultiplier;

        writeKsystemTime(page_->system_time, sys_100ns);
        writeKsystemTime(page_->interrupt_time, intr_100ns);
        page_->baseline_system_time_qpc = static_cast<uint64_t>(mono_ns / 100LL);
        page_->baseline_interrupt_time_qpc = page_->baseline_system_time_qpc;
        last_refresh_qpc_ = page_->baseline_system_time_qpc;
        page_->tick_count.tick_count_quad = tick_quad;
        page_->tick_count.tick_count.high2_time = page_->tick_count.tick_count.high1_time;
        page_->tick_count_low_deprecated = static_cast<uint32_t>(tick_quad & 0xFFFFFFFFULL);

        return true;
    }

    void Kusd::shutdown()
    {
        std::lock_guard lock(mutex_);
        if (page_)
        {
            platform::vmRelease(page_, kPageSize);
            page_ = nullptr;
        }
    }

    void Kusd::refresh()
    {
        std::lock_guard lock(mutex_);
        if (!page_)
        {
            return;
        }

        const auto mono_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
                .count();
        const auto qpc = static_cast<uint64_t>(mono_ns / 100LL);
        // Like the kernel's clock tick, update at most once per millisecond. RtlGetSystemTimePrecise rereads
        // whenever TimeUpdateLock moved across its NtQueryPerformanceCounter call, so bumping the lock on every
        // syscall would livelock it (and anything spinning on GetSystemTimePreciseAsFileTime).
        if (qpc - last_refresh_qpc_ < kRefreshInterval100ns)
        {
            return;
        }
        last_refresh_qpc_ = qpc;

        const auto sys_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch())
                .count();
        const uint64_t sys_100ns = static_cast<uint64_t>(sys_ns / 100LL) + kWindowsEpochOffset100ns;

        const uint64_t intr_100ns = std::max<uint64_t>(1ULL, qpc);
        const uint64_t ms = intr_100ns / 10'000ULL;
        const uint64_t tick_quad = (ms << 24) / page_->tick_count_multiplier;

        ++page_->time_update_lock;
        std::atomic_thread_fence(std::memory_order_release);

        writeKsystemTime(page_->system_time, sys_100ns);
        writeKsystemTime(page_->interrupt_time, intr_100ns);
        page_->baseline_system_time_qpc = qpc;
        page_->baseline_interrupt_time_qpc = qpc;
        page_->tick_count.tick_count.high2_time = static_cast<int32_t>(tick_quad >> 32);
        std::atomic_thread_fence(std::memory_order_release);
        page_->tick_count.tick_count_quad = tick_quad;
        page_->tick_count_low_deprecated = static_cast<uint32_t>(tick_quad & 0xFFFFFFFFULL);

        std::atomic_thread_fence(std::memory_order_release);
        ++page_->time_update_lock;
    }
} // namespace ame::nt
