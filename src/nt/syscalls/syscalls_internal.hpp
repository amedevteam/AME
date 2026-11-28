#pragma once

#include "common/pe_image.hpp"
#include "nt/nt_structs.hpp"
#include "nt/nt_types.hpp"
#include "nt/runtime.hpp"
#include "nt/vfs.hpp"
#include "platform/native_exec.hpp"

#include <optional>
#include <string>

namespace ame::nt::syscalls
{
    inline bool isCurrentProcess(uint64_t process_handle) noexcept
    {
        return process_handle == kCurrentProcessHandle || process_handle == 0;
    }

    inline std::optional<std::string> readOptionalObjectName(const ObjectAttributes* oa)
    {
        if (!oa || !oa->object_name)
        {
            return std::nullopt;
        }
        return Vfs::readUnicodeString(reinterpret_cast<const UnicodeString*>(oa->object_name));
    }

    inline const Teb64* currentGuestTeb(WindowsRuntime& rt) noexcept
    {
        if (void* gs = platform::readGuestGsBase())
        {
            return static_cast<const Teb64*>(gs);
        }
        return &rt.mainTeb();
    }

    inline uint64_t currentGuestTid(WindowsRuntime& rt) noexcept
    {
        const Teb64* teb = currentGuestTeb(rt);
        if (teb && teb->unique_thread != 0)
        {
            return teb->unique_thread;
        }
        return WaitableObject::currentThreadId();
    }

    // Virtual memory & sections (vm.cpp)
    Ntstatus sysNtAllocateVirtualMemory(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtAllocateVirtualMemoryEx(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtFreeVirtualMemory(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtProtectVirtualMemory(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQueryVirtualMemory(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtCreateSection(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtOpenSection(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtMapViewOfSection(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtUnmapViewOfSection(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtCreateSectionEx(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtMapViewOfSectionEx(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtUnmapViewOfSectionEx(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtExtendSection(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQuerySection(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtAreMappedFilesTheSame(WindowsRuntime& rt, platform::SyscallFrame& f);

    // SECTION_IMAGE_INFORMATION (shared by NtQuerySection and ProcessImageInformation).
    SectionImageInformation64 makeSectionImageInformation(const pe::Image& img) noexcept;

    // File I/O (file.cpp)
    Ntstatus sysNtCreateFile(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtOpenFile(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtReadFile(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtWriteFile(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQueryInformationFile(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtSetInformationFile(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQueryAttributesFile(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQueryVolumeInformationFile(WindowsRuntime& rt, platform::SyscallFrame& f);

    // Synchronization, alerting & sleep (sync.cpp)
    Ntstatus sysNtCreateEvent(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtOpenEvent(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtSetEvent(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtSetEventEx(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtResetEvent(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtClearEvent(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtPulseEvent(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtCreateMutant(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtOpenMutant(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtReleaseMutant(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtCreateSemaphore(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtOpenSemaphore(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtReleaseSemaphore(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtWaitForSingleObject(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtWaitForMultipleObjects(WindowsRuntime& rt, platform::SyscallFrame& f);
    // Drops the NtWaitForAlertByThreadId state of an exited thread.
    void releaseThreadAlertState(const WindowsRuntime& rt, uint64_t tid) noexcept;
    Ntstatus sysNtWaitForAlertByThreadId(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtAlertThreadByThreadId(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtAlertThreadByThreadIdEx(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtTestAlert(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtDelayExecution(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtYieldExecution(WindowsRuntime& rt, platform::SyscallFrame& f);

    // Processes, threads & exceptions (process_thread.cpp)
    Ntstatus sysNtCreateThreadEx(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtResumeThread(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtSuspendThread(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtTerminateThread(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQueryInformationThread(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtOpenThread(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtSetInformationThread(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtOpenThreadToken(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQueryInformationProcess(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtSetInformationProcess(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtTerminateProcess(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtContinue(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtRaiseException(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtRaiseHardError(WindowsRuntime& rt, platform::SyscallFrame& f);

    // System queries, handles, directories, ports & locale (systemObject.cpp)
    Ntstatus sysNtClose(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtDuplicateObject(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtOpenDirectoryObject(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtOpenSymbolicLinkObject(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQuerySymbolicLinkObject(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtConnectPort(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtSecureConnectPort(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtRequestWaitReplyPort(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQueryPerformanceCounter(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQuerySystemInformation(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQuerySystemInformationEx(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQueryDefaultLocale(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtInitializeNlsFiles(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtGetNlsSectionPtr(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtTraceEvent(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtSetSystemInformation(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQueryWnfStateNameInformation(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQueryWnfStateData(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtUpdateWnfStateData(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtCreateWaitCompletionPacket(WindowsRuntime& rt, platform::SyscallFrame& f);
    // Silent STATUS_NOT_SUPPORTED for services that have no meaning here (apphelp cache, hot patching).
    Ntstatus sysNtNotSupported(WindowsRuntime& rt, platform::SyscallFrame& f);

    // Tokens (token.cpp)
    Ntstatus sysNtOpenProcessToken(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtOpenProcessTokenEx(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQueryInformationToken(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtAccessCheck(WindowsRuntime& rt, platform::SyscallFrame& f);

    // Registry (registry.cpp)
    Ntstatus sysNtOpenKey(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtCreateKey(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtDeleteKey(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQueryKey(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtEnumerateKey(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQueryValueKey(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtEnumerateValueKey(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtSetValueKey(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtDeleteValueKey(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtQueryMultipleValueKey(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtNotifyChangeKey(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtNotifyChangeMultipleKeys(WindowsRuntime& rt, platform::SyscallFrame& f);
    Ntstatus sysNtRegistryNoop(WindowsRuntime& rt, platform::SyscallFrame& f);
} // namespace ame::nt::syscalls
