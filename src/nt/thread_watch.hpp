#pragma once

#include "platform/native_exec.hpp"

#include <cstdint>
#include <string>

namespace ame::nt
{
    class WindowsRuntime;

    // Diagnostic: with AME_THREAD_DUMP=<seconds> a host thread periodically logs every guest thread's
    // current syscall (with its wait objects), the module addresses on its guest stack, and the syscalls
    // it issued since the last dump. Meant for finding what a title that idles is blocked on.
    namespace thread_watch
    {
        // " module+offset ..." for the frames unwound from `rip` with the x64 .pdata data. `regs` uses the Win64
        // numbering (rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8-r15). The walk stops outside a module or at
        // `stack_base` (0: no bound).
        std::string unwindGuestStack(WindowsRuntime& rt, uint64_t rip, const uint64_t (&regs)[16],
                                       uint64_t stack_base);

        bool enabled() noexcept;
        void enter(const char* syscall, const platform::SyscallFrame& frame) noexcept;
        void leave() noexcept;
        void start(WindowsRuntime& rt);
    } // namespace thread_watch
} // namespace ame::nt
