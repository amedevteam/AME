#pragma once

#include "common/pe_image.hpp"
#include "nt/nt_types.hpp"
#include "platform/native_exec.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>

namespace ame::nt
{
    class WindowsRuntime;

    using SyscallHandlerFn = Ntstatus (*)(WindowsRuntime& rt, platform::SyscallFrame& frame);

    class SyscallDispatcher
    {
      public:
        SyscallDispatcher();

        // Scans real ntdll.dll Nt*/Zw* stubs (mov r10, rcx; mov eax, <ssn>) to populate SSN -> handler dynamically.
        size_t registerFromNtdll(const pe::Image& ntdll_img);

        // Manually bind a syscall number (used by tests or synthetic stubs).
        void bindSsn(uint32_t ssn, std::string name, SyscallHandlerFn handler);

        Ntstatus dispatch(WindowsRuntime& rt, platform::SyscallFrame& frame) const;

      private:
        struct Entry
        {
            std::string name{};
            SyscallHandlerFn handler{nullptr};
        };

        void registerBuiltinHandlers();

        std::unordered_map<std::string, SyscallHandlerFn> handlers_by_name_{};
        std::unordered_map<uint32_t, Entry> handlers_by_ssn_{};
    };
} // namespace ame::nt
