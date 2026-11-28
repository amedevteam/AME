#pragma once

#include "nt/apiset.hpp"
#include "nt/handle_table.hpp"
#include "nt/kusd.hpp"
#include "nt/ldr.hpp"
#include "nt/memory_space.hpp"
#include "nt/nt_types.hpp"
#include "nt/pe_loader.hpp"
#include "nt/registry.hpp"
#include "nt/sync_objects.hpp"
#include "nt/syscall_dispatcher.hpp"
#include "nt/vfs.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>

namespace ame::nt
{
    class WindowsRuntime
    {
      public:
        WindowsRuntime();
        ~WindowsRuntime();

        WindowsRuntime(const WindowsRuntime&) = delete;
        WindowsRuntime& operator=(const WindowsRuntime&) = delete;

        bool initialize();
        void shutdown();

        MemorySpace& memory() noexcept { return memory_; }
        SyscallDispatcher& syscalls() noexcept { return syscalls_; }
        PeLoader& loader() noexcept { return loader_; }
        LdrTable& ldr() noexcept { return ldr_; }
        ApisetSchema& apiset() noexcept { return apiset_; }
        HandleTable& handles() noexcept { return handles_; }
        Vfs& filesystem() noexcept { return vfs_; }
        Kusd& sharedData() noexcept { return kusd_; }
        nt::Registry& registry() noexcept { return registry_; }

        Peb64& peb() noexcept { return peb_storage_->header; }
        Teb64& mainTeb() noexcept { return teb_storage_->header; }

        MappedModule* loadNtdll(const std::filesystem::path& ntdll_path, std::string* error = nullptr);
        bool bootstrapNtdll(uint64_t image_base_va) noexcept;
        size_t ntdllSyscallCount() const noexcept { return ntdll_syscall_count_; }
        uint64_t kiUserExceptionDispatcherVa() const noexcept { return ki_user_exception_dispatcher_va_; }

        bool dispatchUserException(const ExceptionRecord64& rec, platform::CpuContext& ctx) noexcept;
        void registerModuleExceptionTable(const MappedModule& mod) noexcept;

        // Entry point for DPC-patched ntdll stubs (see platform::dpcTrampoline).
        Ntstatus dispatchDirectSyscall(platform::SyscallFrame& frame) noexcept;
        bool dpcEnabled() const noexcept { return dpc_enabled_; }

        static void cpuContextToWin64(const platform::CpuContext& src, Context64& dst) noexcept;
        static void win64ToCpuContext(const Context64& src, platform::CpuContext& dst) noexcept;

        void registerSectionView(uint64_t base, uint64_t size, std::shared_ptr<NtSection> section);
        bool unregisterSectionView(uint64_t address, uint64_t& out_base, uint64_t& out_size);
        std::shared_ptr<NtSection> findSectionView(uint64_t address, uint64_t& out_base, uint64_t& out_size) const;

        // Address of `symbol` exported by a module in ntdll's PEB->Ldr list (base name match, case-insensitive),
        // or 0. Forwarders are not followed.
        uint64_t findGuestExport(std::string_view module_name, std::string_view symbol) noexcept;
        // "module.dll+0xOFFSET" for an address inside a module in PEB->Ldr, else the bare address. Diagnostics only.
        std::string describeGuestAddress(uint64_t address) noexcept;
        // Base of the PEB->Ldr module containing `address`, or 0.
        uint64_t guestModuleBase(uint64_t address) noexcept;

        std::shared_ptr<NtThread> createGuestThread(uint64_t start_routine, uint64_t start_argument,
                                                       bool suspended);
        // Live thread created through createGuestThread with this client id, or null.
        std::shared_ptr<NtThread> findThread(uint64_t unique_thread) const;

        void markTerminated(Ntstatus exit_status) noexcept;
        bool isTerminated() const noexcept { return terminated_.load(std::memory_order_acquire); }
        Ntstatus exitStatus() const noexcept { return exit_status_.load(std::memory_order_acquire); }

        uint64_t executeEntry(uint64_t entry_va, uint64_t arg0 = 0, uint64_t arg1 = 0, uint64_t arg2 = 0,
                               uint64_t arg3 = 0) noexcept;

      private:
        // Runtime-owned PEB satellites live after the full peb64 so they never overlap PEB fields ntdll owns
        // (e.g. WaitOnAddressHashTable[128] at +0x3A0..+0x7A0, where stray data reads as locked buckets or
        // wait lists and loses wakeups).
        struct alignas(4096) PebPage
        {
            Peb64 header{};
            RtlCriticalSection64 fast_peb_lock{};
            RtlBitmap64 tls_bitmap{};
            RtlBitmap64 tls_expansion_bitmap{};
            uint64_t process_heaps[16]{};
            // Zeroed stand-in for PEB->UnicodeCaseTableData until NtInitializeNlsFiles supplies real tables.
            uint8_t unicode_case_table[0x1000 - sizeof(Peb64) - sizeof(RtlCriticalSection64) -
                                       2 * sizeof(RtlBitmap64) - sizeof(uint64_t) * 16]{};
        };
        static_assert(sizeof(PebPage) == 0x1000);
        static_assert(offsetof(PebPage, fast_peb_lock) >=
                      offsetof(Peb64, wait_on_address_hash_table) + sizeof(Peb64::wait_on_address_hash_table));

        struct alignas(4096) TebPages
        {
            Teb64 header{};
            uint8_t tail[0x2000 - sizeof(Teb64)]{};
        };
        static_assert(sizeof(TebPages) == 0x2000);

        struct SectionView
        {
            uint64_t base{};
            uint64_t size{};
            std::shared_ptr<NtSection> section{};
        };

        static int64_t onNativeSyscall(platform::SyscallFrame& frame, void* user_data);
        static bool onNativeFault(const platform::FaultInfo& info, platform::CpuContext& ctx, void* user_data);

        MemorySpace memory_{};
        SyscallDispatcher syscalls_{};
        LdrTable ldr_{};
        ApisetSchema apiset_{};
        PeLoader loader_;
        HandleTable handles_{};
        Vfs vfs_{};
        Kusd kusd_{};
        nt::Registry registry_{};

        mutable std::mutex views_mutex_{};
        std::map<uint64_t, SectionView> section_views_{};

        mutable std::mutex threads_mutex_{};
        std::vector<std::shared_ptr<NtThread>> threads_{};
        std::atomic<uint64_t> next_tid_{0x1008};

        std::unique_ptr<PebPage> peb_storage_{};
        std::unique_ptr<TebPages> teb_storage_{};
        uint64_t tls_array_[64]{};
        size_t ntdll_syscall_count_{0};
        uint64_t ntdll_base_va_{0};
        uint64_t ki_user_exception_dispatcher_va_{0};
        uint64_t ki_user_inverted_function_table_va_{0};
        bool ntdll_bootstrapped_{false};
        bool dpc_enabled_{false};
        mutable std::mutex exception_table_mutex_{};
        std::atomic<bool> terminated_{false};
        std::atomic<Ntstatus> exit_status_{kStatusSuccess};
        bool initialized_{false};
    };
} // namespace ame::nt
