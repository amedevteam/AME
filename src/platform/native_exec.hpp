#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

namespace ame::platform
{
    struct Xmm128
    {
        uint64_t lo{};
        uint64_t hi{};
    };
    static_assert(sizeof(Xmm128) == 16);

    struct CpuContext
    {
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
        uint64_t rflags{};

        uint16_t seg_cs{0x33};
        uint16_t seg_ds{0x2B};
        uint16_t seg_es{0x2B};
        uint16_t seg_fs{0x53};
        uint16_t seg_gs{0x2B};
        uint16_t seg_ss{0x2B};
        uint16_t fp_cw{0x037F};
        uint16_t fp_sw{};
        uint32_t mxcsr{0x1F80};
        bool has_fp_state{false};
        Xmm128 xmm[16]{};
    };

    struct SyscallFrame
    {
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
        uint64_t rflags{};

        uint32_t mxcsr{0x1F80};
        uint16_t fp_cw{0x037F};
        bool has_fp_state{false};
        bool restore_full_context{false};
        Xmm128 xmm[16]{};

        uint64_t arg(size_t index) const noexcept
        {
            switch (index)
            {
            case 0: return r10;
            case 1: return rdx;
            case 2: return r8;
            case 3: return r9;
            default:
                // Windows x86_64 syscall stack layout: [rsp+0] = return addr, [rsp+8..0x20] = shadow space, [rsp+0x28+] = stack args
                return *reinterpret_cast<const uint64_t*>(rsp + 0x28 + (index - 4) * 8);
            }
        }
    };

    using SyscallCallback = int64_t (*)(SyscallFrame& frame, void* user_data);

    enum class FaultKind : uint32_t
    {
        unknown = 0,
        access_violation,
        illegal_instruction,
        divide_by_zero,
        integer_overflow,
        float_error,
        breakpoint,
        single_step,
        datatype_misalignment,
    };

    struct FaultInfo
    {
        FaultKind kind{FaultKind::unknown};
        uint32_t signal_or_code{};
        uint64_t rip{};
        uint64_t fault_address{};
        bool is_write{false};
        bool is_exec{false};
        bool in_guest{false};
    };

    using FaultCallback = bool (*)(const FaultInfo& info, CpuContext& ctx, void* user_data);

    // Installs process-wide syscall-user-dispatch / exception handlers.
    bool installNativeTraps(SyscallCallback on_syscall, FaultCallback on_fault, void* user_data) noexcept;
    void uninstallNativeTraps() noexcept;

    // "<module>+0x<offset>", plus "(<symbol>+0x<offset>)" when an ELF symbol covers pc: host fault reports.
    void describeHostAddress(uint64_t pc, char* out, size_t size) noexcept;

    // True when the host can trap and dispatch guest syscalls natively (Linux PR_SET_SYSCALL_USER_DISPATCH).
    bool nativeExecAvailable() noexcept;

    // Queries the current OS thread's stack bounds [stack_limit, stack_base).
    bool getCurrentThreadStackBounds(uint64_t& stack_base, uint64_t& stack_limit) noexcept;

    // Configures the current OS thread for Windows guest execution (GS base = teb_address, enables SUD selector).
    bool attachGuestThread(void* teb_address) noexcept;
    void detachGuestThread() noexcept;

    // RAII guard toggling syscall interception on Linux (BLOCK inside guest, ALLOW inside host runtime).
    class GuestExecScope
    {
      public:
        GuestExecScope() noexcept;
        ~GuestExecScope() noexcept;

        GuestExecScope(const GuestExecScope&) = delete;
        GuestExecScope& operator=(const GuestExecScope&) = delete;

      private:
        uint8_t prev_state_{0};
    };

    // Direct procedure call (DPC) syscall patching.
    // Guest ntdll Nt*/Zw* stubs are rewritten to jump straight into the host dispatcher instead of
    // executing a `syscall` instruction. While DPC is active, SUD remains armed but any guest
    // `syscall` that still reaches the kernel is an unpatched stub and is treated as fatal.
    bool dpcAvailable() noexcept;
    void* dpcTrampoline() noexcept;

    // Temporarily flips the current thread's SUD selector to ALLOW for the duration of a DPC handler
    // so host syscalls issued inside the handler are not trapped by SUD. No-op without SUD.
    class SudAllowScope
    {
      public:
        SudAllowScope() noexcept;
        ~SudAllowScope() noexcept;

        SudAllowScope(const SudAllowScope&) = delete;
        SudAllowScope& operator=(const SudAllowScope&) = delete;

      private:
        uint8_t prev_state_{0};
    };

    // Calls a Windows x86_64 entry point (ms_abi) under GuestExecScope.
    uint64_t callGuestEntry(uint64_t entry_va, uint64_t arg0 = 0, uint64_t arg1 = 0, uint64_t arg2 = 0, uint64_t arg3 = 0) noexcept;

    // Calls ntdll!LdrInitializeThunk(PCONTEXT NormalContext, PVOID NtdllBase) under GuestExecScope,
    // preparing NormalContext so NtContinue resumes cleanly back to the caller.
    bool callLdrInitializeThunk(uint64_t ldr_init_va, uint64_t ntdll_base) noexcept;

    void* readGuestGsBase() noexcept;
} // namespace ame::platform
