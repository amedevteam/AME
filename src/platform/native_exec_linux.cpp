#include "platform/native_exec.hpp"
#include "common/log.hpp"
#include "common/types.hpp"

#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <iterator>
#include <link.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <pthread.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>
#include <unwind.h>
#include <asm/prctl.h>
#include <vector>

#ifndef PR_SET_SYSCALL_USER_DISPATCH
#define PR_SET_SYSCALL_USER_DISPATCH 59
#define PR_SYS_DISPATCH_OFF 0
#define PR_SYS_DISPATCH_ON 1
#define SYSCALL_DISPATCH_FILTER_ALLOW 0
#define SYSCALL_DISPATCH_FILTER_BLOCK 1
#endif

#ifndef SYS_USER_DISPATCH
#define SYS_USER_DISPATCH 2
#endif

namespace ame::platform
{
    void describeHostAddress(uint64_t pc, char* out, size_t size) noexcept
    {
        Dl_info info{};
        void* sym_entry = nullptr;
        if (::dladdr1(reinterpret_cast<void*>(pc), &info, &sym_entry, RTLD_DL_SYMENT) == 0 ||
            info.dli_fname == nullptr)
        {
            std::snprintf(out, size, "0x%llX (no module)", static_cast<unsigned long long>(pc));
            return;
        }
        const char* slash = std::strrchr(info.dli_fname, '/');
        const char* name = slash != nullptr ? slash + 1 : info.dli_fname;
        if (*name == 0)
        {
            name = "(main)";
        }
        const uint64_t off = pc - reinterpret_cast<uint64_t>(info.dli_fbase);
        const auto* sym = static_cast<const ElfW(Sym)*>(sym_entry);
        const uint64_t sym_addr = reinterpret_cast<uint64_t>(info.dli_saddr);
        // dladdr names the nearest dynamic symbol below pc, which is another function when pc's own is not
        // exported; only a symbol whose size covers pc is named.
        if (info.dli_sname != nullptr && sym != nullptr && pc >= sym_addr && pc < sym_addr + sym->st_size)
        {
            std::snprintf(out, size, "%s+0x%llX (%s+0x%llX)", name, static_cast<unsigned long long>(off),
                          info.dli_sname, static_cast<unsigned long long>(pc - sym_addr));
            return;
        }
        std::snprintf(out, size, "%s+0x%llX", name, static_cast<unsigned long long>(off));
    }

    // DPC trampoline defined in raw asm below (C linkage symbol).
    extern "C" void ame_dpc_trampoline() noexcept;

    namespace
    {
        struct KernelSigaction
        {
            void (*sa_handler_or_sigaction)(int, siginfo_t*, void*);
            unsigned long sa_flags;
            void (*sa_restorer)(void);
            uint64_t sa_mask;
        };

        constexpr unsigned long kSaRestorer = 0x04000000UL;

        struct TrapGlobals
        {
            SyscallCallback on_syscall{nullptr};
            FaultCallback on_fault{nullptr};
            void* user_data{nullptr};
            KernelSigaction prev_sigsys{};
            KernelSigaction prev_sigsegv{};
            KernelSigaction prev_sigill{};
            KernelSigaction prev_sigfpe{};
            KernelSigaction prev_sigtrap{};
            KernelSigaction prev_sigbus{};
            bool installed{false};
        };

        TrapGlobals g_traps{};

        // User-modifiable x86_64 RFLAGS bits (CF, PF, AF, ZF, SF, TF, DF, OF, NT, RF, AC, ID).
        // Preserves kernel-managed bits (IF, IOPL, VM, VIF, VIP, reserved bit 1) across rt_sigreturn.
        constexpr uint64_t kUserRflagsMask = 0x00254DD5ULL;

        void readUcontextToCpu(const ucontext_t& uctx, CpuContext& ctx) noexcept
        {
            const auto& gregs = uctx.uc_mcontext.gregs;
            ctx.rax = static_cast<uint64_t>(gregs[REG_RAX]);
            ctx.rcx = static_cast<uint64_t>(gregs[REG_RCX]);
            ctx.rdx = static_cast<uint64_t>(gregs[REG_RDX]);
            ctx.rbx = static_cast<uint64_t>(gregs[REG_RBX]);
            ctx.rsp = static_cast<uint64_t>(gregs[REG_RSP]);
            ctx.rbp = static_cast<uint64_t>(gregs[REG_RBP]);
            ctx.rsi = static_cast<uint64_t>(gregs[REG_RSI]);
            ctx.rdi = static_cast<uint64_t>(gregs[REG_RDI]);
            ctx.r8 = static_cast<uint64_t>(gregs[REG_R8]);
            ctx.r9 = static_cast<uint64_t>(gregs[REG_R9]);
            ctx.r10 = static_cast<uint64_t>(gregs[REG_R10]);
            ctx.r11 = static_cast<uint64_t>(gregs[REG_R11]);
            ctx.r12 = static_cast<uint64_t>(gregs[REG_R12]);
            ctx.r13 = static_cast<uint64_t>(gregs[REG_R13]);
            ctx.r14 = static_cast<uint64_t>(gregs[REG_R14]);
            ctx.r15 = static_cast<uint64_t>(gregs[REG_R15]);
            ctx.rip = static_cast<uint64_t>(gregs[REG_RIP]);
            ctx.rflags = static_cast<uint64_t>(gregs[REG_EFL]);

            const uint64_t csgsfs = static_cast<uint64_t>(gregs[REG_CSGSFS]);
            const uint16_t cs = static_cast<uint16_t>(csgsfs & 0xFFFFu);
            ctx.seg_cs = cs ? cs : 0x33u;
            ctx.seg_ds = 0x2Bu;
            ctx.seg_es = 0x2Bu;
            ctx.seg_fs = 0x53u;
            ctx.seg_gs = 0x2Bu;
            ctx.seg_ss = 0x2Bu;

            if (const auto* fp = uctx.uc_mcontext.fpregs)
            {
                ctx.fp_cw = fp->cwd;
                ctx.fp_sw = fp->swd;
                ctx.mxcsr = fp->mxcsr;
                static_assert(sizeof(ctx.xmm) == sizeof(fp->_xmm));
                std::memcpy(ctx.xmm, fp->_xmm, sizeof(ctx.xmm));
                ctx.has_fp_state = true;
            }
            else
            {
                ctx.has_fp_state = false;
            }
        }

        void writeCpuToUcontext(const CpuContext& ctx, ucontext_t& uctx) noexcept
        {
            auto& gregs = uctx.uc_mcontext.gregs;
            gregs[REG_RAX] = static_cast<greg_t>(ctx.rax);
            gregs[REG_RCX] = static_cast<greg_t>(ctx.rcx);
            gregs[REG_RDX] = static_cast<greg_t>(ctx.rdx);
            gregs[REG_RBX] = static_cast<greg_t>(ctx.rbx);
            gregs[REG_RSP] = static_cast<greg_t>(ctx.rsp);
            gregs[REG_RBP] = static_cast<greg_t>(ctx.rbp);
            gregs[REG_RSI] = static_cast<greg_t>(ctx.rsi);
            gregs[REG_RDI] = static_cast<greg_t>(ctx.rdi);
            gregs[REG_R8] = static_cast<greg_t>(ctx.r8);
            gregs[REG_R9] = static_cast<greg_t>(ctx.r9);
            gregs[REG_R10] = static_cast<greg_t>(ctx.r10);
            gregs[REG_R11] = static_cast<greg_t>(ctx.r11);
            gregs[REG_R12] = static_cast<greg_t>(ctx.r12);
            gregs[REG_R13] = static_cast<greg_t>(ctx.r13);
            gregs[REG_R14] = static_cast<greg_t>(ctx.r14);
            gregs[REG_R15] = static_cast<greg_t>(ctx.r15);
            gregs[REG_RIP] = static_cast<greg_t>(ctx.rip);

            const uint64_t orig_efl = static_cast<uint64_t>(gregs[REG_EFL]);
            const uint64_t merged_efl = (orig_efl & ~kUserRflagsMask) | (ctx.rflags & kUserRflagsMask);
            gregs[REG_EFL] = static_cast<greg_t>(merged_efl);

            if (ctx.has_fp_state && uctx.uc_mcontext.fpregs != nullptr)
            {
                auto* fp = uctx.uc_mcontext.fpregs;
                const uint32_t mask = fp->mxcr_mask ? fp->mxcr_mask : 0xFFFFu;
                fp->mxcsr = ctx.mxcsr & mask;
                fp->cwd = ctx.fp_cw;
                std::memcpy(fp->_xmm, ctx.xmm, sizeof(ctx.xmm));
            }
        }

        FaultKind classifySignal(int sig, const siginfo_t* info) noexcept
        {
            const int code = info ? info->si_code : 0;
            switch (sig)
            {
            case SIGSEGV:
                return FaultKind::access_violation;
            case SIGILL:
                return FaultKind::illegal_instruction;
            case SIGFPE:
                if (code == FPE_INTDIV) return FaultKind::divide_by_zero;
                if (code == FPE_INTOVF) return FaultKind::integer_overflow;
                return FaultKind::float_error;
            case SIGTRAP:
                return (code == TRAP_TRACE) ? FaultKind::single_step : FaultKind::breakpoint;
            case SIGBUS:
                return (code == BUS_ADRALN) ? FaultKind::datatype_misalignment : FaultKind::access_violation;
            default:
                return FaultKind::unknown;
            }
        }

        // Per-thread selector read by the kernel on every syscall instruction when SUD is active.
        thread_local volatile uint8_t t_sud_selector = SYSCALL_DISPATCH_FILTER_ALLOW;
        thread_local bool t_sud_armed = false;
        thread_local void* t_saved_gs_base = nullptr;
        thread_local bool t_altstack_installed = false;
        thread_local stack_t t_prev_altstack{};
        // Dedicated per-thread signal stack so rt_sigframe + handler frames never overlap the
        // guest stack when SEH / NtRaiseException builds a KiUserExceptionDispatcher frame below RSP.
        constexpr size_t kAltStackSize = 128 * 1024;
        alignas(16) thread_local uint8_t t_altstack_mem[kAltStackSize];

        // Custom rt_sigreturn restorer inside the SUD-exempt region so returning from
        // SIGSYS/SIGSEGV with selector=BLOCK never traps SYS_rt_sigreturn back into SIGSYS.
        extern "C" void ame_sud_exempt_start() noexcept;
        extern "C" void ame_rt_sigreturn() noexcept;
        extern "C" void ame_sud_exempt_end() noexcept;
        extern "C" void ame_call_ldr_init_thunk_asm(uint64_t ldr_init_va, uint64_t ntdll_base, void* ctx_buf) noexcept;

        // SUD-exempt rt_sigreturn trampoline + LdrInitializeThunk Win64 trampoline.
        // The trailing nop in ame_rt_sigreturn stays inside [ame_sud_exempt_start, ame_sud_exempt_end)
        // because Linux checks the post-syscall RIP against the exempt range.
        //
        // ame_call_ldr_init_thunk_asm(ldr_init_va [rdi], ntdll_base [rsi], ctx_buf [rdx]):
        // Saves SysV callee-saved registers onto the stack and into the Windows CONTEXT64 at rdx,
        // then calls ntdll!LdrInitializeThunk(ctx_buf, ntdll_base) in Win64 ms_abi.
        // LdrInitializeThunk finishes with NtContinue(ctx_buf, TRUE), jumping to .Lame_ldr_init_done.
        __asm__(
            ".text\n"
            ".global ame_sud_exempt_start\n"
            ".global ame_rt_sigreturn\n"
            ".global ame_sud_exempt_end\n"
            "ame_sud_exempt_start:\n"
            "ame_rt_sigreturn:\n"
            "    movq $15, %rax\n" // SYS_rt_sigreturn
            "    syscall\n"
            "    nop\n"
            "ame_sud_exempt_end:\n"

            ".global ame_call_ldr_init_thunk_asm\n"
            "ame_call_ldr_init_thunk_asm:\n"
            "    pushq %rbp\n"
            "    pushq %rbx\n"
            "    pushq %r12\n"
            "    pushq %r13\n"
            "    pushq %r14\n"
            "    pushq %r15\n"
            "    subq  $0x28, %rsp\n" // 32B Win64 shadow space + 8B alignment (RSP % 16 == 0)

            // Populate CONTEXT64 at (%rdx) for NtContinue return
            "    movl  $0x0010000B, 0x30(%rdx)\n" // ContextFlags = CONTEXT_FULL
            "    movl  $0x1F80,     0x34(%rdx)\n" // MxCsr
            "    movw  $0x33,       0x38(%rdx)\n" // SegCs
            "    movw  $0x2B,       0x42(%rdx)\n" // SegSs
            "    movl  $0x202,      0x44(%rdx)\n" // EFlags (IF | reserved)
            "    movq  %rbx,        0x90(%rdx)\n" // Rbx
            "    movq  %rsp,        0x98(%rdx)\n" // Rsp at resume point
            "    movq  %rbp,        0xA0(%rdx)\n" // Rbp
            "    movq  %r12,        0xD8(%rdx)\n" // R12
            "    movq  %r13,        0xE0(%rdx)\n" // R13
            "    movq  %r14,        0xE8(%rdx)\n" // R14
            "    movq  %r15,        0xF0(%rdx)\n" // R15
            "    leaq  .Lame_ldr_init_done(%rip), %rax\n"
            "    movq  %rax,        0xF8(%rdx)\n" // Rip = .Lame_ldr_init_done
            "    movw  $0x037F,    0x100(%rdx)\n" // FltSave.ControlWord
            "    movl  $0x1F80,    0x118(%rdx)\n" // FltSave.MxCsr

            // Win64 ms_abi call: LdrInitializeThunk(rcx = ctx_buf, rdx = ntdll_base)
            "    movq  %rdx, %rcx\n"
            "    movq  %rsi, %rdx\n"
            "    callq *%rdi\n"

            ".Lame_ldr_init_done:\n"
            "    addq  $0x28, %rsp\n"
            "    popq  %r15\n"
            "    popq  %r14\n"
            "    popq  %r13\n"
            "    popq  %r12\n"
            "    popq  %rbx\n"
            "    popq  %rbp\n"
            "    retq\n"
        );

        // Layout contract for the hand-written DPC trampoline below.
        static_assert(offsetof(SyscallFrame, rax) == 0);
        static_assert(offsetof(SyscallFrame, r10) == 80);
        static_assert(offsetof(SyscallFrame, rsp) == 32);
        static_assert(offsetof(SyscallFrame, rip) == 128);
        static_assert(offsetof(SyscallFrame, rflags) == 136);
        static_assert(offsetof(SyscallFrame, mxcsr) == 144);
        static_assert(offsetof(SyscallFrame, fp_cw) == 148);
        static_assert(offsetof(SyscallFrame, has_fp_state) == 150);
        static_assert(offsetof(SyscallFrame, restore_full_context) == 151);
        static_assert(offsetof(SyscallFrame, xmm) == 152);
        static_assert(sizeof(SyscallFrame) == 408);

        // ame_dpc_trampoline is the target of every DPC-patched ntdll Nt*/Zw* stub.
        //   Entry: rax = SSN, r10 = arg0 (stub already did `mov r10, rcx`), rdx = arg1,
        //          r8 = arg2, r9 = arg3, rsp = guest stack (return address at [rsp],
        //          stack args at [rsp+0x28+]), i.e. Windows ms_abi at the stub boundary.
        // It snapshots the register file into a SyscallFrame, calls the host dispatcher
        // bridge (SysV ame_dpc_bridge(frame*)), then returns the NTSTATUS in rax. If the
        // handler requested a full context switch (NtContinue / NtRaiseException), it resumes
        // the target context with iretq instead of returning.
        __asm__(
            ".text\n"
            ".global ame_dpc_trampoline\n"
            "ame_dpc_trampoline:\n"
            "    subq  $408, %rsp\n"             // SyscallFrame (rsp now 16-byte aligned)
            "    movq  %rax,   0(%rsp)\n"        // rax = ssn
            "    movq  %rcx,   8(%rsp)\n"
            "    movq  %rdx,  16(%rsp)\n"
            "    movq  %rbx,  24(%rsp)\n"
            "    leaq  408(%rsp), %rcx\n"
            "    movq  %rcx,  32(%rsp)\n"        // frame.rsp = guest rsp
            "    movq  %rbp,  40(%rsp)\n"
            "    movq  %rsi,  48(%rsp)\n"
            "    movq  %rdi,  56(%rsp)\n"
            "    movq  %r8,   64(%rsp)\n"
            "    movq  %r9,   72(%rsp)\n"
            "    movq  %r10,  80(%rsp)\n"
            "    movq  %r11,  88(%rsp)\n"
            "    movq  %r12,  96(%rsp)\n"
            "    movq  %r13, 104(%rsp)\n"
            "    movq  %r14, 112(%rsp)\n"
            "    movq  %r15, 120(%rsp)\n"
            "    movq  408(%rsp), %rcx\n"
            "    movq  %rcx, 128(%rsp)\n"        // frame.rip = return address
            "    pushfq\n"
            "    popq  %rcx\n"
            "    movq  %rcx, 136(%rsp)\n"        // frame.rflags
            "    stmxcsr 144(%rsp)\n"
            "    fnstcw  148(%rsp)\n"
            "    movb  $1, 150(%rsp)\n"          // has_fp_state
            "    movb  $0, 151(%rsp)\n"          // restore_full_context
            "    movdqu %xmm0,  152(%rsp)\n"
            "    movdqu %xmm1,  168(%rsp)\n"
            "    movdqu %xmm2,  184(%rsp)\n"
            "    movdqu %xmm3,  200(%rsp)\n"
            "    movdqu %xmm4,  216(%rsp)\n"
            "    movdqu %xmm5,  232(%rsp)\n"
            "    movdqu %xmm6,  248(%rsp)\n"
            "    movdqu %xmm7,  264(%rsp)\n"
            "    movdqu %xmm8,  280(%rsp)\n"
            "    movdqu %xmm9,  296(%rsp)\n"
            "    movdqu %xmm10, 312(%rsp)\n"
            "    movdqu %xmm11, 328(%rsp)\n"
            "    movdqu %xmm12, 344(%rsp)\n"
            "    movdqu %xmm13, 360(%rsp)\n"
            "    movdqu %xmm14, 376(%rsp)\n"
            "    movdqu %xmm15, 392(%rsp)\n"
            "    movq  %rsp, %rdi\n"
            "    callq ame_dpc_bridge\n"
            "    testq %rax, %rax\n"
            "    jne   .Lame_dpc_full_restore\n"
            "    movq  24(%rsp), %rbx\n"
            "    movq  40(%rsp), %rbp\n"
            "    movq  48(%rsp), %rsi\n"
            "    movq  56(%rsp), %rdi\n"
            "    movq  96(%rsp), %r12\n"
            "    movq 104(%rsp), %r13\n"
            "    movq 112(%rsp), %r14\n"
            "    movq 120(%rsp), %r15\n"
            "    ldmxcsr 144(%rsp)\n"
            "    fldcw   148(%rsp)\n"
            "    movdqu 248(%rsp), %xmm6\n"
            "    movdqu 264(%rsp), %xmm7\n"
            "    movdqu 280(%rsp), %xmm8\n"
            "    movdqu 296(%rsp), %xmm9\n"
            "    movdqu 312(%rsp), %xmm10\n"
            "    movdqu 328(%rsp), %xmm11\n"
            "    movdqu 344(%rsp), %xmm12\n"
            "    movdqu 360(%rsp), %xmm13\n"
            "    movdqu 376(%rsp), %xmm14\n"
            "    movdqu 392(%rsp), %xmm15\n"
            "    movq  0(%rsp), %rax\n"          // NTSTATUS
            "    addq  $408, %rsp\n"
            "    retq\n"
            ".Lame_dpc_full_restore:\n"
            "    movdqu  152(%rsp), %xmm0\n"
            "    movdqu  168(%rsp), %xmm1\n"
            "    movdqu  184(%rsp), %xmm2\n"
            "    movdqu  200(%rsp), %xmm3\n"
            "    movdqu  216(%rsp), %xmm4\n"
            "    movdqu  232(%rsp), %xmm5\n"
            "    movdqu  248(%rsp), %xmm6\n"
            "    movdqu  264(%rsp), %xmm7\n"
            "    movdqu  280(%rsp), %xmm8\n"
            "    movdqu  296(%rsp), %xmm9\n"
            "    movdqu  312(%rsp), %xmm10\n"
            "    movdqu  328(%rsp), %xmm11\n"
            "    movdqu  344(%rsp), %xmm12\n"
            "    movdqu  360(%rsp), %xmm13\n"
            "    movdqu  376(%rsp), %xmm14\n"
            "    movdqu  392(%rsp), %xmm15\n"
            "    ldmxcsr 144(%rsp)\n"
            "    fldcw   148(%rsp)\n"
            "    movq  32(%rsp), %rcx\n"         // target RSP
            "    movq 128(%rsp), %rdx\n"         // target RIP
            "    movq 136(%rsp), %rsi\n"         // target RFLAGS
            "    pushq $0x2B\n"                  // SS
            "    pushq %rcx\n"                   // RSP
            "    pushq %rsi\n"                   // RFLAGS
            "    pushq $0x33\n"                  // CS
            "    pushq %rdx\n"                   // RIP
            "    leaq  40(%rsp), %rax\n"         // frame base
            "    movq   8(%rax), %rcx\n"
            "    movq  16(%rax), %rdx\n"
            "    movq  24(%rax), %rbx\n"
            "    movq  40(%rax), %rbp\n"
            "    movq  48(%rax), %rsi\n"
            "    movq  56(%rax), %rdi\n"
            "    movq  64(%rax), %r8\n"
            "    movq  72(%rax), %r9\n"
            "    movq  80(%rax), %r10\n"
            "    movq  88(%rax), %r11\n"
            "    movq  96(%rax), %r12\n"
            "    movq 104(%rax), %r13\n"
            "    movq 112(%rax), %r14\n"
            "    movq 120(%rax), %r15\n"
            "    movq   0(%rax), %rax\n"
            "    iretq\n"
        );

        int installSigactionWithRestorer(int sig, void (*handler)(int, siginfo_t*, void*), unsigned long flags,
                                            KernelSigaction* old_act) noexcept
        {
            KernelSigaction ksa{};
            ksa.sa_handler_or_sigaction = handler;
            ksa.sa_flags = flags | SA_SIGINFO | kSaRestorer;
            ksa.sa_restorer = reinterpret_cast<void (*)()>(&ame_rt_sigreturn);
            ksa.sa_mask = 0;
            return static_cast<int>(::syscall(SYS_rt_sigaction, sig, &ksa, old_act, sizeof(uint64_t)));
        }

        void restoreSigaction(int sig, const KernelSigaction& old_act) noexcept
        {
            ::syscall(SYS_rt_sigaction, sig, &old_act, nullptr, sizeof(uint64_t));
        }

        void sigsysHandler(int /*sig*/, siginfo_t* info, void* uctx_void) noexcept
        {
            const uint8_t prev = t_sud_selector;
            t_sud_selector = SYSCALL_DISPATCH_FILTER_ALLOW;

            if (info && info->si_code == SYS_USER_DISPATCH && g_traps.on_syscall)
            {
                auto* uctx = static_cast<ucontext_t*>(uctx_void);
                auto& gregs = uctx->uc_mcontext.gregs;

                SyscallFrame frame{};
                frame.rax = static_cast<uint64_t>(gregs[REG_RAX]);
                frame.rcx = static_cast<uint64_t>(gregs[REG_RCX]);
                frame.rdx = static_cast<uint64_t>(gregs[REG_RDX]);
                frame.rbx = static_cast<uint64_t>(gregs[REG_RBX]);
                frame.rsp = static_cast<uint64_t>(gregs[REG_RSP]);
                frame.rbp = static_cast<uint64_t>(gregs[REG_RBP]);
                frame.rsi = static_cast<uint64_t>(gregs[REG_RSI]);
                frame.rdi = static_cast<uint64_t>(gregs[REG_RDI]);
                frame.r8 = static_cast<uint64_t>(gregs[REG_R8]);
                frame.r9 = static_cast<uint64_t>(gregs[REG_R9]);
                frame.r10 = static_cast<uint64_t>(gregs[REG_R10]);
                frame.r11 = static_cast<uint64_t>(gregs[REG_R11]);
                frame.r12 = static_cast<uint64_t>(gregs[REG_R12]);
                frame.r13 = static_cast<uint64_t>(gregs[REG_R13]);
                frame.r14 = static_cast<uint64_t>(gregs[REG_R14]);
                frame.r15 = static_cast<uint64_t>(gregs[REG_R15]);
                frame.rip = static_cast<uint64_t>(gregs[REG_RIP]);
                frame.rflags = static_cast<uint64_t>(gregs[REG_EFL]);
                if (const auto* fp = uctx->uc_mcontext.fpregs)
                {
                    frame.mxcsr = fp->mxcsr;
                    frame.fp_cw = fp->cwd;
                    std::memcpy(frame.xmm, fp->_xmm, sizeof(frame.xmm));
                    frame.has_fp_state = true;
                }

                const int64_t status = g_traps.on_syscall(frame, g_traps.user_data);

                if (frame.restore_full_context)
                {
                    CpuContext ctx{};
                    ctx.rax = frame.rax;
                    ctx.rcx = frame.rcx;
                    ctx.rdx = frame.rdx;
                    ctx.rbx = frame.rbx;
                    ctx.rsp = frame.rsp;
                    ctx.rbp = frame.rbp;
                    ctx.rsi = frame.rsi;
                    ctx.rdi = frame.rdi;
                    ctx.r8 = frame.r8;
                    ctx.r9 = frame.r9;
                    ctx.r10 = frame.r10;
                    ctx.r11 = frame.r11;
                    ctx.r12 = frame.r12;
                    ctx.r13 = frame.r13;
                    ctx.r14 = frame.r14;
                    ctx.r15 = frame.r15;
                    ctx.rip = frame.rip;
                    ctx.rflags = frame.rflags;
                    ctx.mxcsr = frame.mxcsr;
                    ctx.fp_cw = frame.fp_cw;
                    ctx.has_fp_state = frame.has_fp_state;
                    std::memcpy(ctx.xmm, frame.xmm, sizeof(ctx.xmm));
                    writeCpuToUcontext(ctx, *uctx);
                }
                else
                {
                    gregs[REG_RAX] = static_cast<greg_t>(status);
                    gregs[REG_RIP] = static_cast<greg_t>(frame.rip);
                    gregs[REG_RSP] = static_cast<greg_t>(frame.rsp);
                }
            }

            t_sud_selector = prev;
        }

        struct HostBacktrace
        {
            static constexpr int kMaxFrames = 48;
            uint64_t pcs[kMaxFrames]{};
            bool signal_frame[kMaxFrames]{};
            int count{0};
        };

        _Unwind_Reason_Code collectFrame(_Unwind_Context* uc, void* arg)
        {
            auto* bt = static_cast<HostBacktrace*>(arg);
            int ip_before_insn = 0;
            const uint64_t pc = _Unwind_GetIPInfo(uc, &ip_before_insn);
            if (pc == 0 || bt->count == HostBacktrace::kMaxFrames)
            {
                return _URC_END_OF_STACK;
            }
            bt->pcs[bt->count] = pc;
            bt->signal_frame[bt->count] = ip_before_insn != 0;
            ++bt->count;
            return _URC_NO_REASON;
        }

        // Logs a fault the runtime does not handle in host terms: the thread, the module and offset of RIP (and the
        // ELF symbol when one covers it), then the host stack from the faulting frame. libgcc's unwinder steps
        // through the signal frame because ame_rt_sigreturn is the kernel's "mov $15, %rax; syscall" sequence.
        // dladdr and the unwinder are not async-signal-safe; the process is about to die, and without a core dump
        // this report is all there is.
        void reportUnhandledFault(int sig, uint64_t rip, uint64_t addr, bool in_guest) noexcept
        {
            // The lines still queued come first; the report is then written directly.
            log::flushForCrash();
            char thread[17]{};
            ::prctl(PR_GET_NAME, thread, 0, 0, 0);
            char where[256];
            describeHostAddress(rip, where, sizeof(where));
            AME_LOG_ERROR("platform", "Unhandled fault sig=%d RIP=0x%llX addr=0x%llX in_guest=%d, thread %ld '%s', at %s",
                          sig, static_cast<unsigned long long>(rip), static_cast<unsigned long long>(addr),
                          in_guest ? 1 : 0, static_cast<long>(::syscall(SYS_gettid)), thread, where);
            if (in_guest)
            {
                return;
            }
            HostBacktrace bt{};
            _Unwind_Backtrace(collectFrame, &bt);
            // Frames before the faulting one belong to this handler.
            int first = 0;
            while (first < bt.count && !(bt.signal_frame[first] && bt.pcs[first] == rip))
            {
                ++first;
            }
            if (first == bt.count)
            {
                AME_LOG_ERROR("platform", "  (the unwinder did not reach the faulting frame; handler frames follow)");
                first = 0;
            }
            for (int i = first; i < bt.count; ++i)
            {
                // A return address resolves inside its call instruction one byte back.
                const uint64_t pc = bt.signal_frame[i] ? bt.pcs[i] : bt.pcs[i] - 1;
                describeHostAddress(pc, where, sizeof(where));
                AME_LOG_ERROR("platform", "  #%d %s", i - first, where);
            }
        }

        void sigFaultHandler(int sig, siginfo_t* info, void* uctx_void) noexcept
        {
            const uint8_t prev = t_sud_selector;
            t_sud_selector = SYSCALL_DISPATCH_FILTER_ALLOW;

            if (g_traps.on_fault && uctx_void != nullptr)
            {
                auto* uctx = static_cast<ucontext_t*>(uctx_void);
                const uint64_t err = static_cast<uint64_t>(uctx->uc_mcontext.gregs[REG_ERR]);

                FaultInfo fi{};
                fi.kind = classifySignal(sig, info);
                fi.signal_or_code = static_cast<uint32_t>(sig);
                fi.rip = static_cast<uint64_t>(uctx->uc_mcontext.gregs[REG_RIP]);
                fi.fault_address = info ? reinterpret_cast<uint64_t>(info->si_addr) : 0;
                fi.is_write = (err & 0x02ULL) != 0;
                fi.is_exec = (err & 0x10ULL) != 0;
                fi.in_guest = (prev == SYSCALL_DISPATCH_FILTER_BLOCK);

                CpuContext ctx{};
                readUcontextToCpu(*uctx, ctx);

                if (g_traps.on_fault(fi, ctx, g_traps.user_data))
                {
                    writeCpuToUcontext(ctx, *uctx);
                    t_sud_selector = prev;
                    return;
                }
            }

            const uint64_t fault_rip =
                uctx_void ? static_cast<uint64_t>(static_cast<ucontext_t*>(uctx_void)->uc_mcontext.gregs[REG_RIP]) : 0;
            const uint64_t fault_addr = info ? reinterpret_cast<uint64_t>(info->si_addr) : 0;
            reportUnhandledFault(sig, fault_rip, fault_addr, prev == SYSCALL_DISPATCH_FILTER_BLOCK);
            ::signal(sig, SIG_DFL);
            ::raise(sig);
            ::_exit(128 + sig);
        }

        bool setGsBase(void* base) noexcept
        {
            return ::syscall(SYS_arch_prctl, ARCH_SET_GS, reinterpret_cast<unsigned long>(base)) == 0;
        }

        // Defense-in-depth guard for guest execution. PR_SET_SYSCALL_USER_DISPATCH traps every
        // guest syscall with selector=BLOCK (SUD runs before seccomp), so this filter only catches
        // syscalls that escape SUD (forgotten selector toggle, un-armed thread, etc.) before they can
        // touch the host. Catastrophic syscalls are reported as ENOSYS; everything else is allowed so
        // the host runtime keeps working.
        void installSyscallGuard() noexcept
        {
            static bool installed = false;
            if (installed)
            {
                return;
            }

            std::vector<sock_filter> filter;
            filter.reserve(64);
            filter.push_back(BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, arch)));
            filter.push_back(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0));
            filter.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (ENOSYS & SECCOMP_RET_DATA)));
            filter.push_back(BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)));

            constexpr long kDenied[] = {
#ifdef SYS_execve
                SYS_execve,
#endif
#ifdef SYS_execveat
                SYS_execveat,
#endif
#ifdef SYS_ptrace
                SYS_ptrace,
#endif
#ifdef SYS_process_vm_readv
                SYS_process_vm_readv,
#endif
#ifdef SYS_process_vm_writev
                SYS_process_vm_writev,
#endif
#ifdef SYS_mount
                SYS_mount,
#endif
#ifdef SYS_umount2
                SYS_umount2,
#endif
#ifdef SYS_pivot_root
                SYS_pivot_root,
#endif
#ifdef SYS_chroot
                SYS_chroot,
#endif
#ifdef SYS_reboot
                SYS_reboot,
#endif
#ifdef SYS_kexec_load
                SYS_kexec_load,
#endif
#ifdef SYS_kexec_file_load
                SYS_kexec_file_load,
#endif
#ifdef SYS_init_module
                SYS_init_module,
#endif
#ifdef SYS_finit_module
                SYS_finit_module,
#endif
#ifdef SYS_delete_module
                SYS_delete_module,
#endif
#ifdef SYS_swapon
                SYS_swapon,
#endif
#ifdef SYS_swapoff
                SYS_swapoff,
#endif
#ifdef SYS_bpf
                SYS_bpf,
#endif
#ifdef SYS_perf_event_open
                SYS_perf_event_open,
#endif
#ifdef SYS_keyctl
                SYS_keyctl,
#endif
#ifdef SYS_add_key
                SYS_add_key,
#endif
#ifdef SYS_request_key
                SYS_request_key,
#endif
#ifdef SYS_setns
                SYS_setns,
#endif
#ifdef SYS_unshare
                SYS_unshare,
#endif
#ifdef SYS_open_by_handle_at
                SYS_open_by_handle_at,
#endif
#ifdef SYS_acct
                SYS_acct,
#endif
#ifdef SYS_quotactl
                SYS_quotactl,
#endif
#ifdef SYS_vhangup
                SYS_vhangup,
#endif
#ifdef SYS_syslog
                SYS_syslog,
#endif
#ifdef SYS_fsopen
                SYS_fsopen,
#endif
#ifdef SYS_fsconfig
                SYS_fsconfig,
#endif
#ifdef SYS_fsmount
                SYS_fsmount,
#endif
#ifdef SYS_fspick
                SYS_fspick,
#endif
#ifdef SYS_move_mount
                SYS_move_mount,
#endif
#ifdef SYS_open_tree
                SYS_open_tree,
#endif
#ifdef SYS_mount_setattr
                SYS_mount_setattr,
#endif
#ifdef SYS_lookup_dcookie
                SYS_lookup_dcookie,
#endif
#ifdef SYS_iopl
                SYS_iopl,
#endif
#ifdef SYS_ioperm
                SYS_ioperm,
#endif
#ifdef SYS_sethostname
                SYS_sethostname,
#endif
#ifdef SYS_setdomainname
                SYS_setdomainname,
#endif
#ifdef SYS_settimeofday
                SYS_settimeofday,
#endif
#ifdef SYS_clock_settime
                SYS_clock_settime,
#endif
#ifdef SYS_clock_adjtime
                SYS_clock_adjtime,
#endif
#ifdef SYS_adjtimex
                SYS_adjtimex,
#endif
            };

            for (long nr : kDenied)
            {
                filter.push_back(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<uint32_t>(nr), 0, 1));
                filter.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (ENOSYS & SECCOMP_RET_DATA)));
            }
            filter.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));

            sock_fprog program{};
            program.len = static_cast<unsigned short>(filter.size());
            program.filter = filter.data();

            if (::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 ||
                ::prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program) != 0)
            {
                AME_LOG_WARN("platform", "seccomp syscall guard not installed (errno=%d)", errno);
                return;
            }
            installed = true;
            AME_LOG_INFO("platform", "Installed seccomp syscall guard (%zu denied syscalls)", std::size(kDenied));
        }
    } // namespace

    bool dpcAvailable() noexcept
    {
        return true;
    }

    void* dpcTrampoline() noexcept
    {
        return reinterpret_cast<void*>(&ame_dpc_trampoline);
    }

    SudAllowScope::SudAllowScope() noexcept : prev_state_(t_sud_selector)
    {
        t_sud_selector = SYSCALL_DISPATCH_FILTER_ALLOW;
    }

    SudAllowScope::~SudAllowScope() noexcept
    {
        t_sud_selector = prev_state_;
    }

    void* readGuestGsBase() noexcept
    {
        unsigned long base = 0;
        if (::syscall(SYS_arch_prctl, ARCH_GET_GS, &base) == 0)
        {
            return reinterpret_cast<void*>(base);
        }
        return nullptr;
    }

    bool nativeExecAvailable() noexcept
    {
        return true;
    }

    bool getCurrentThreadStackBounds(uint64_t& stack_base, uint64_t& stack_limit) noexcept
    {
        pthread_attr_t attr{};
        if (::pthread_getattr_np(::pthread_self(), &attr) != 0)
        {
            return false;
        }
        void* addr = nullptr;
        size_t size = 0;
        const int rc = ::pthread_attr_getstack(&attr, &addr, &size);
        ::pthread_attr_destroy(&attr);
        if (rc != 0 || addr == nullptr || size == 0)
        {
            return false;
        }
        stack_limit = reinterpret_cast<uint64_t>(addr);
        stack_base = stack_limit + static_cast<uint64_t>(size);
        return true;
    }

    bool installNativeTraps(SyscallCallback on_syscall, FaultCallback on_fault, void* user_data) noexcept
    {
        g_traps.on_syscall = on_syscall;
        g_traps.on_fault = on_fault;
        g_traps.user_data = user_data;

        if (installSigactionWithRestorer(SIGSYS, sigsysHandler, SA_NODEFER | SA_ONSTACK, &g_traps.prev_sigsys) != 0)
        {
            AME_LOG_ERROR("platform", "rt_sigaction(SIGSYS) failed");
            return false;
        }

        constexpr unsigned long kFaultFlags = SA_NODEFER | SA_ONSTACK;
        if (installSigactionWithRestorer(SIGSEGV, sigFaultHandler, kFaultFlags, &g_traps.prev_sigsegv) != 0 ||
            installSigactionWithRestorer(SIGILL, sigFaultHandler, kFaultFlags, &g_traps.prev_sigill) != 0 ||
            installSigactionWithRestorer(SIGFPE, sigFaultHandler, kFaultFlags, &g_traps.prev_sigfpe) != 0 ||
            installSigactionWithRestorer(SIGTRAP, sigFaultHandler, kFaultFlags, &g_traps.prev_sigtrap) != 0 ||
            installSigactionWithRestorer(SIGBUS, sigFaultHandler, kFaultFlags, &g_traps.prev_sigbus) != 0)
        {
            AME_LOG_ERROR("platform", "rt_sigaction(fault signals) failed");
            return false;
        }

        installSyscallGuard();

        g_traps.installed = true;
        return true;
    }

    void uninstallNativeTraps() noexcept
    {
        if (!g_traps.installed)
        {
            return;
        }
        restoreSigaction(SIGSYS, g_traps.prev_sigsys);
        restoreSigaction(SIGSEGV, g_traps.prev_sigsegv);
        restoreSigaction(SIGILL, g_traps.prev_sigill);
        restoreSigaction(SIGFPE, g_traps.prev_sigfpe);
        restoreSigaction(SIGTRAP, g_traps.prev_sigtrap);
        restoreSigaction(SIGBUS, g_traps.prev_sigbus);
        g_traps.on_syscall = nullptr;
        g_traps.on_fault = nullptr;
        g_traps.user_data = nullptr;
        g_traps.installed = false;
    }

    bool attachGuestThread(void* teb_address) noexcept
    {
        if (!t_altstack_installed)
        {
            stack_t ss{};
            ss.ss_sp = t_altstack_mem;
            ss.ss_size = kAltStackSize;
            ss.ss_flags = 0;
            if (::sigaltstack(&ss, &t_prev_altstack) != 0)
            {
                AME_LOG_ERROR("platform", "sigaltstack failed (errno=%d)", errno);
                return false;
            }
            t_altstack_installed = true;
        }

        t_saved_gs_base = readGuestGsBase();
        if (teb_address != nullptr && !setGsBase(teb_address))
        {
            AME_LOG_ERROR("platform", "ARCH_SET_GS failed for TEB %p", teb_address);
            return false;
        }

        t_sud_selector = SYSCALL_DISPATCH_FILTER_ALLOW;
        const auto start = reinterpret_cast<unsigned long>(&ame_sud_exempt_start);
        const auto len = reinterpret_cast<unsigned long>(&ame_sud_exempt_end) - start;
        if (::prctl(PR_SET_SYSCALL_USER_DISPATCH, PR_SYS_DISPATCH_ON, start, len,
                    const_cast<uint8_t*>(&t_sud_selector)) != 0)
        {
            AME_LOG_ERROR("platform", "PR_SET_SYSCALL_USER_DISPATCH failed");
            return false;
        }
        t_sud_armed = true;
        return true;
    }

    void detachGuestThread() noexcept
    {
        if (t_sud_armed)
        {
            t_sud_selector = SYSCALL_DISPATCH_FILTER_ALLOW;
            ::prctl(PR_SET_SYSCALL_USER_DISPATCH, PR_SYS_DISPATCH_OFF, 0, 0, 0);
            t_sud_armed = false;
        }
        setGsBase(t_saved_gs_base);
        t_saved_gs_base = nullptr;
        if (t_altstack_installed)
        {
            ::sigaltstack(&t_prev_altstack, nullptr);
            t_altstack_installed = false;
        }
    }

    GuestExecScope::GuestExecScope() noexcept
        : prev_state_(t_sud_selector)
    {
        t_sud_selector = SYSCALL_DISPATCH_FILTER_BLOCK;
    }

    GuestExecScope::~GuestExecScope() noexcept
    {
        t_sud_selector = prev_state_;
    }

    uint64_t callGuestEntry(uint64_t entry_va, uint64_t arg0, uint64_t arg1, uint64_t arg2, uint64_t arg3) noexcept
    {
        using FnT = uint64_t(AME_WINABI*)(uint64_t, uint64_t, uint64_t, uint64_t);
        auto fn = reinterpret_cast<FnT>(entry_va);
        GuestExecScope scope{};
        return fn(arg0, arg1, arg2, arg3);
    }

    bool callLdrInitializeThunk(uint64_t ldr_init_va, uint64_t ntdll_base) noexcept
    {
        if (ldr_init_va == 0 || ntdll_base == 0)
        {
            return false;
        }
        alignas(16) uint8_t ctx_buf[0x4D0]{};
        GuestExecScope scope{};
        ame_call_ldr_init_thunk_asm(ldr_init_va, ntdll_base, ctx_buf);
        return true;
    }
} // namespace ame::platform
