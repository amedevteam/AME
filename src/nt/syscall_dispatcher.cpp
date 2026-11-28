#include "nt/syscall_dispatcher.hpp"
#include "nt/syscalls/syscalls_internal.hpp"
#include "common/log.hpp"
#include "common/pe_image.hpp"
#include "common/types.hpp"
#include "nt/runtime.hpp"
#include "nt/thread_watch.hpp"

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>

namespace ame::nt
{
    using namespace syscalls;

    namespace
    {
        // Extracts Windows x86_64 ntdll stub SSN: 4C 8B D1 B8 <imm32>
        std::optional<uint32_t> extractStubSsn(const pe::Image& img, uint32_t rva) noexcept
        {
            auto off = img.rvaToFileOffset(rva);
            if (!off || *off + 8 > img.raw_bytes.size())
            {
                return std::nullopt;
            }
            const uint8_t* p = img.raw_bytes.data() + *off;
            if (p[0] == 0x4C && p[1] == 0x8B && p[2] == 0xD1 && p[3] == 0xB8)
            {
                uint32_t ssn = 0;
                std::memcpy(&ssn, p + 4, sizeof(ssn));
                return ssn;
            }
            return std::nullopt;
        }
    } // anonymous namespace

    SyscallDispatcher::SyscallDispatcher()
    {
        registerBuiltinHandlers();
    }

    void SyscallDispatcher::registerBuiltinHandlers()
    {
        // Virtual Memory
        handlers_by_name_["NtAllocateVirtualMemory"] = &sysNtAllocateVirtualMemory;
        handlers_by_name_["NtAllocateVirtualMemoryEx"] = &sysNtAllocateVirtualMemoryEx;
        handlers_by_name_["NtFreeVirtualMemory"] = &sysNtFreeVirtualMemory;
        handlers_by_name_["NtProtectVirtualMemory"] = &sysNtProtectVirtualMemory;
        handlers_by_name_["NtQueryVirtualMemory"] = &sysNtQueryVirtualMemory;

        // Time / Sleep
        handlers_by_name_["NtQueryPerformanceCounter"] = &sysNtQueryPerformanceCounter;
        handlers_by_name_["NtDelayExecution"] = &sysNtDelayExecution;

        // Handle Management & Object Directories
        handlers_by_name_["NtClose"] = &sysNtClose;
        handlers_by_name_["NtDuplicateObject"] = &sysNtDuplicateObject;
        handlers_by_name_["NtOpenDirectoryObject"] = &sysNtOpenDirectoryObject;
        handlers_by_name_["NtOpenSymbolicLinkObject"] = &sysNtOpenSymbolicLinkObject;
        handlers_by_name_["NtQuerySymbolicLinkObject"] = &sysNtQuerySymbolicLinkObject;
        handlers_by_name_["NtConnectPort"] = &sysNtConnectPort;
        handlers_by_name_["NtSecureConnectPort"] = &sysNtSecureConnectPort;
        handlers_by_name_["NtRequestWaitReplyPort"] = &sysNtRequestWaitReplyPort;

        // File I/O
        handlers_by_name_["NtCreateFile"] = &sysNtCreateFile;
        handlers_by_name_["NtOpenFile"] = &sysNtOpenFile;
        handlers_by_name_["NtReadFile"] = &sysNtReadFile;
        handlers_by_name_["NtWriteFile"] = &sysNtWriteFile;
        handlers_by_name_["NtQueryInformationFile"] = &sysNtQueryInformationFile;
        handlers_by_name_["NtSetInformationFile"] = &sysNtSetInformationFile;
        handlers_by_name_["NtQueryAttributesFile"] = &sysNtQueryAttributesFile;
        handlers_by_name_["NtQueryVolumeInformationFile"] = &sysNtQueryVolumeInformationFile;

        // Synchronization Objects
        handlers_by_name_["NtCreateEvent"] = &sysNtCreateEvent;
        handlers_by_name_["NtOpenEvent"] = &sysNtOpenEvent;
        handlers_by_name_["NtSetEvent"] = &sysNtSetEvent;
        handlers_by_name_["NtSetEventEx"] = &sysNtSetEventEx;
        handlers_by_name_["NtResetEvent"] = &sysNtResetEvent;
        handlers_by_name_["NtClearEvent"] = &sysNtClearEvent;
        handlers_by_name_["NtPulseEvent"] = &sysNtPulseEvent;
        handlers_by_name_["NtCreateMutant"] = &sysNtCreateMutant;
        handlers_by_name_["NtOpenMutant"] = &sysNtOpenMutant;
        handlers_by_name_["NtReleaseMutant"] = &sysNtReleaseMutant;
        handlers_by_name_["NtCreateSemaphore"] = &sysNtCreateSemaphore;
        handlers_by_name_["NtOpenSemaphore"] = &sysNtOpenSemaphore;
        handlers_by_name_["NtReleaseSemaphore"] = &sysNtReleaseSemaphore;
        handlers_by_name_["NtWaitForSingleObject"] = &sysNtWaitForSingleObject;
        handlers_by_name_["NtWaitForMultipleObjects"] = &sysNtWaitForMultipleObjects;

        // Sections
        handlers_by_name_["NtCreateSection"] = &sysNtCreateSection;
        handlers_by_name_["NtOpenSection"] = &sysNtOpenSection;
        handlers_by_name_["NtMapViewOfSection"] = &sysNtMapViewOfSection;
        handlers_by_name_["NtUnmapViewOfSection"] = &sysNtUnmapViewOfSection;
        handlers_by_name_["NtCreateSectionEx"] = &sysNtCreateSectionEx;
        handlers_by_name_["NtMapViewOfSectionEx"] = &sysNtMapViewOfSectionEx;
        handlers_by_name_["NtUnmapViewOfSectionEx"] = &sysNtUnmapViewOfSectionEx;
        handlers_by_name_["NtExtendSection"] = &sysNtExtendSection;
        handlers_by_name_["NtQuerySection"] = &sysNtQuerySection;
        handlers_by_name_["NtAreMappedFilesTheSame"] = &sysNtAreMappedFilesTheSame;
        handlers_by_name_["NtOpenThreadToken"] = &sysNtOpenThreadToken;
        handlers_by_name_["NtOpenThreadTokenEx"] = &sysNtOpenThreadToken;
        handlers_by_name_["NtOpenProcessToken"] = &sysNtOpenProcessToken;
        handlers_by_name_["NtOpenProcessTokenEx"] = &sysNtOpenProcessTokenEx;
        handlers_by_name_["NtQueryInformationToken"] = &sysNtQueryInformationToken;
        handlers_by_name_["NtAccessCheck"] = &sysNtAccessCheck;

        // System / Process
        handlers_by_name_["NtQuerySystemInformation"] = &sysNtQuerySystemInformation;
        handlers_by_name_["NtQuerySystemInformationEx"] = &sysNtQuerySystemInformationEx;
        handlers_by_name_["NtQueryInformationProcess"] = &sysNtQueryInformationProcess;
        handlers_by_name_["NtSetInformationProcess"] = &sysNtSetInformationProcess;
        handlers_by_name_["NtTerminateProcess"] = &sysNtTerminateProcess;
        handlers_by_name_["NtRaiseHardError"] = &sysNtRaiseHardError;
        handlers_by_name_["NtTraceEvent"] = &sysNtTraceEvent;
        handlers_by_name_["NtSetSystemInformation"] = &sysNtSetSystemInformation;
        handlers_by_name_["NtQueryWnfStateNameInformation"] = &sysNtQueryWnfStateNameInformation;
        handlers_by_name_["NtQueryWnfStateData"] = &sysNtQueryWnfStateData;
        handlers_by_name_["NtUpdateWnfStateData"] = &sysNtUpdateWnfStateData;
        handlers_by_name_["NtCreateWaitCompletionPacket"] = &sysNtCreateWaitCompletionPacket;
        handlers_by_name_["NtApphelpCacheControl"] = &sysNtNotSupported;
        handlers_by_name_["NtManageHotPatch"] = &sysNtNotSupported;

        // Thread Management / Alerting / Queries / Locale
        handlers_by_name_["NtCreateThreadEx"] = &sysNtCreateThreadEx;
        handlers_by_name_["NtResumeThread"] = &sysNtResumeThread;
        handlers_by_name_["NtSuspendThread"] = &sysNtSuspendThread;
        handlers_by_name_["NtTerminateThread"] = &sysNtTerminateThread;
        handlers_by_name_["NtWaitForAlertByThreadId"] = &sysNtWaitForAlertByThreadId;
        handlers_by_name_["NtAlertThreadByThreadId"] = &sysNtAlertThreadByThreadId;
        handlers_by_name_["NtAlertThreadByThreadIdEx"] = &sysNtAlertThreadByThreadIdEx;
        handlers_by_name_["NtQueryInformationThread"] = &sysNtQueryInformationThread;
        handlers_by_name_["NtOpenThread"] = &sysNtOpenThread;
        handlers_by_name_["NtSetInformationThread"] = &sysNtSetInformationThread;
        handlers_by_name_["NtTestAlert"] = &sysNtTestAlert;
        handlers_by_name_["NtYieldExecution"] = &sysNtYieldExecution;
        handlers_by_name_["NtQueryDefaultLocale"] = &sysNtQueryDefaultLocale;
        handlers_by_name_["NtInitializeNlsFiles"] = &sysNtInitializeNlsFiles;
        handlers_by_name_["NtGetNlsSectionPtr"] = &sysNtGetNlsSectionPtr;

        // Registry
        handlers_by_name_["NtCreateKey"] = &sysNtCreateKey;
        handlers_by_name_["NtOpenKey"] = &sysNtOpenKey;
        handlers_by_name_["NtOpenKeyEx"] = &sysNtOpenKey;
        handlers_by_name_["NtDeleteKey"] = &sysNtDeleteKey;
        handlers_by_name_["NtQueryKey"] = &sysNtQueryKey;
        handlers_by_name_["NtEnumerateKey"] = &sysNtEnumerateKey;
        handlers_by_name_["NtQueryValueKey"] = &sysNtQueryValueKey;
        handlers_by_name_["NtEnumerateValueKey"] = &sysNtEnumerateValueKey;
        handlers_by_name_["NtSetValueKey"] = &sysNtSetValueKey;
        handlers_by_name_["NtDeleteValueKey"] = &sysNtDeleteValueKey;
        handlers_by_name_["NtQueryMultipleValueKey"] = &sysNtQueryMultipleValueKey;
        handlers_by_name_["NtNotifyChangeKey"] = &sysNtNotifyChangeKey;
        handlers_by_name_["NtNotifyChangeMultipleKeys"] = &sysNtNotifyChangeMultipleKeys;
        handlers_by_name_["NtFlushKey"] = &sysNtRegistryNoop;
        handlers_by_name_["NtSetInformationKey"] = &sysNtRegistryNoop;

        // Exceptions
        handlers_by_name_["NtContinue"] = &sysNtContinue;
        handlers_by_name_["NtContinueEx"] = &sysNtContinue;
        handlers_by_name_["NtRaiseException"] = &sysNtRaiseException;
    }

    size_t SyscallDispatcher::registerFromNtdll(const pe::Image& ntdll_img)
    {
        size_t count = 0;
        for (const auto& exp : ntdll_img.exports)
        {
            if (exp.rva == 0 || exp.name.size() < 3)
            {
                continue;
            }
            const bool is_nt = exp.name.starts_with("Nt");
            const bool is_zw = exp.name.starts_with("Zw");
            if (!is_nt && !is_zw)
            {
                continue;
            }

            auto ssn = extractStubSsn(ntdll_img, exp.rva);
            if (!ssn)
            {
                continue;
            }

            std::string canonical = exp.name;
            if (is_zw)
            {
                canonical[0] = 'N';
                canonical[1] = 't';
            }

            SyscallHandlerFn fn = nullptr;
            if (auto it = handlers_by_name_.find(canonical); it != handlers_by_name_.end())
            {
                fn = it->second;
            }

            auto& slot = handlers_by_ssn_[*ssn];
            if (slot.name.empty() || is_nt)
            {
                slot.name = std::move(canonical);
                slot.handler = fn;
                ++count;
            }
        }
        AME_LOG_INFO("nt", "Indexed %zu syscall stubs from ntdll.dll", count);
        return count;
    }

    void SyscallDispatcher::bindSsn(uint32_t ssn, std::string name, SyscallHandlerFn handler)
    {
        handlers_by_ssn_[ssn] = Entry{std::move(name), handler};
    }

    Ntstatus SyscallDispatcher::dispatch(WindowsRuntime& rt, platform::SyscallFrame& frame) const
    {
        const uint32_t ssn = static_cast<uint32_t>(frame.rax);
        auto it = handlers_by_ssn_.find(ssn);
        if (it == handlers_by_ssn_.end())
        {
            AME_LOG_WARN("nt", "Unknown syscall SSN 0x%X at RIP=0x%llX", ssn,
                          static_cast<unsigned long long>(frame.rip));
            return kStatusNotImplemented;
        }
        if (!it->second.handler)
        {
            AME_LOG_WARN("nt", "Unimplemented syscall %s (SSN 0x%X) at RIP=0x%llX", it->second.name.c_str(), ssn,
                          static_cast<unsigned long long>(frame.rip));
            return kStatusNotImplemented;
        }
        const bool watched = thread_watch::enabled();
        if (watched)
        {
            thread_watch::enter(it->second.name.c_str(), frame);
        }
        const Ntstatus st = it->second.handler(rt, frame);
        if (watched)
        {
            thread_watch::leave();
        }
        if (st == kStatusInvalidParameter)
        {
            AME_LOG_WARN("nt", "Syscall %s returned STATUS_INVALID_PARAMETER (arg0=0x%llX arg1=0x%llX arg2=0x%llX arg3=0x%llX arg4=0x%llX)",
                         it->second.name.c_str(), static_cast<unsigned long long>(frame.arg(0)),
                         static_cast<unsigned long long>(frame.arg(1)), static_cast<unsigned long long>(frame.arg(2)),
                         static_cast<unsigned long long>(frame.arg(3)), static_cast<unsigned long long>(frame.arg(4)));
        }
        return st;
    }
} // namespace ame::nt
