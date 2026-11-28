#include "platform/native_exec.hpp"
#include "common/types.hpp"

#define WIN32_LEAN_AND_MEAN
#include <intrin.h>
#include <windows.h>

namespace ame::platform
{
    bool installNativeTraps(SyscallCallback, FaultCallback, void*) noexcept
    {
        return true;
    }

    void uninstallNativeTraps() noexcept
    {
    }

    bool attachGuestThread(void*) noexcept
    {
        return true;
    }

    void detachGuestThread() noexcept
    {
    }

    GuestExecScope::GuestExecScope() noexcept = default;
    GuestExecScope::~GuestExecScope() noexcept = default;

    SudAllowScope::SudAllowScope() noexcept = default;
    SudAllowScope::~SudAllowScope() noexcept = default;

    bool dpcAvailable() noexcept
    {
        return false;
    }

    void* dpcTrampoline() noexcept
    {
        return nullptr;
    }

    uint64_t callGuestEntry(uint64_t entry_va, uint64_t arg0, uint64_t arg1, uint64_t arg2, uint64_t arg3) noexcept
    {
        using FnT = uint64_t(AME_WINABI*)(uint64_t, uint64_t, uint64_t, uint64_t);
        auto fn = reinterpret_cast<FnT>(entry_va);
        return fn(arg0, arg1, arg2, arg3);
    }

    bool callLdrInitializeThunk(uint64_t, uint64_t) noexcept
    {
        return false;
    }

    void* readGuestGsBase() noexcept
    {
        return reinterpret_cast<void*>(__readgsqword(0x30));
    }

    bool nativeExecAvailable() noexcept
    {
        return false;
    }

    bool getCurrentThreadStackBounds(uint64_t& stack_base, uint64_t& stack_limit) noexcept
    {
        ULONG_PTR low = 0;
        ULONG_PTR high = 0;
        GetCurrentThreadStackLimits(&low, &high);
        if (low == 0 || high <= low)
        {
            return false;
        }
        stack_limit = static_cast<uint64_t>(low);
        stack_base = static_cast<uint64_t>(high);
        return true;
    }
} // namespace ame::platform
