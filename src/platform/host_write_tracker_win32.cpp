#include "platform/host_write_tracker.hpp"

#include "common/config.hpp"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <array>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace ame::platform::write_tracker_os
{
    namespace
    {
        constexpr uint64_t kPage = 4096;

        // Section views cannot carry MEM_WRITE_WATCH, so their pages are made read-only and the first write to each
        // is caught by a vectored handler, which records it and gives the page its protection back.
        struct GuardPage
        {
            DWORD protect{0};
            uint32_t refs{0};
            bool written{false};
        };

        struct Win32State
        {
            SRWLOCK lock = SRWLOCK_INIT;
            std::unordered_map<uint64_t, GuardPage> pages{};
            PVOID handler{nullptr};
        };

        Win32State& state()
        {
            static Win32State st{};
            return st;
        }

        DWORD readOnly(DWORD protect)
        {
            const DWORD modifiers = protect & ~0xFFu;
            switch (protect & 0xFF)
            {
            case PAGE_READWRITE:
            case PAGE_WRITECOPY:
                return PAGE_READONLY | modifiers;
            case PAGE_EXECUTE_READWRITE:
            case PAGE_EXECUTE_WRITECOPY:
                return PAGE_EXECUTE_READ | modifiers;
            default:
                return protect;
            }
        }

        bool writable(DWORD protect)
        {
            return readOnly(protect) != protect;
        }

        LONG CALLBACK onException(EXCEPTION_POINTERS* info)
        {
            const EXCEPTION_RECORD* rec = info->ExceptionRecord;
            // ExceptionInformation[0] is 1 for a write, [1] the address (EXCEPTION_RECORD docs).
            if (rec->ExceptionCode != EXCEPTION_ACCESS_VIOLATION || rec->NumberParameters < 2 ||
                rec->ExceptionInformation[0] != 1)
            {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            const uint64_t page = rec->ExceptionInformation[1] & ~(kPage - 1);
            Win32State& st = state();
            AcquireSRWLockExclusive(&st.lock);
            auto it = st.pages.find(page);
            if (it == st.pages.end())
            {
                ReleaseSRWLockExclusive(&st.lock);
                return EXCEPTION_CONTINUE_SEARCH;
            }
            if (!it->second.written)
            {
                DWORD old = 0;
                VirtualProtect(reinterpret_cast<void*>(page), kPage, it->second.protect, &old);
                it->second.written = true;
            }
            ReleaseSRWLockExclusive(&st.lock);
            return EXCEPTION_CONTINUE_EXECUTION;
        }

        bool writeWatched(uint64_t addr, uint64_t size)
        {
            std::array<PVOID, 1> one{};
            ULONG_PTR count = one.size();
            ULONG granularity = 0;
            return GetWriteWatch(0, reinterpret_cast<void*>(addr), size, one.data(), &count, &granularity) == 0;
        }

        void unguardLocked(Win32State& st, uint64_t addr, uint64_t end)
        {
            for (uint64_t page = addr; page < end; page += kPage)
            {
                auto it = st.pages.find(page);
                if (it == st.pages.end() || --it->second.refs != 0)
                {
                    continue;
                }
                if (!it->second.written)
                {
                    DWORD old = 0;
                    VirtualProtect(reinterpret_cast<void*>(page), kPage, it->second.protect, &old);
                }
                st.pages.erase(it);
            }
        }

        bool guard(uint64_t addr, uint64_t size)
        {
            Win32State& st = state();
            AcquireSRWLockExclusive(&st.lock);
            const uint64_t end = addr + size;
            uint64_t page = addr;
            for (; page < end; page += kPage)
            {
                GuardPage& g = st.pages[page];
                if (g.refs++ != 0)
                {
                    continue;
                }
                MEMORY_BASIC_INFORMATION mbi{};
                DWORD old = 0;
                if (VirtualQuery(reinterpret_cast<void*>(page), &mbi, sizeof(mbi)) == 0 || mbi.State != MEM_COMMIT ||
                    !writable(mbi.Protect) ||
                    !VirtualProtect(reinterpret_cast<void*>(page), kPage, readOnly(mbi.Protect), &old))
                {
                    g.written = true; // nothing to restore
                    unguardLocked(st, addr, page + kPage);
                    ReleaseSRWLockExclusive(&st.lock);
                    return false;
                }
                g.protect = mbi.Protect;
            }
            ReleaseSRWLockExclusive(&st.lock);
            return true;
        }
    } // namespace

    WriteTracking init() noexcept
    {
        // uffd and soft-dirty are Linux mechanisms; write watches are the only one here.
        if (ame::config().platform.write_tracker == WriteTrackerMode::off)
        {
            return WriteTracking::none;
        }
        state().handler = AddVectoredExceptionHandler(1, onException);
        return WriteTracking::write_watch;
    }

    bool registerRegion(uint64_t, uint64_t) noexcept
    {
        return false;
    }

    void unprotect(uint64_t, uint64_t) noexcept {}

    bool checkWpAsync(uint64_t, uint64_t) noexcept
    {
        return false;
    }

    WriteTracking arm(uint64_t addr, uint64_t size) noexcept
    {
        if (writeWatched(addr, size))
        {
            ResetWriteWatch(reinterpret_cast<void*>(addr), size);
            return WriteTracking::write_watch;
        }
        return state().handler && guard(addr, size) ? WriteTracking::guard_pages : WriteTracking::none;
    }

    void disarm(uint64_t addr, uint64_t size, WriteTracking mode) noexcept
    {
        if (mode != WriteTracking::guard_pages)
        {
            return;
        }
        Win32State& st = state();
        AcquireSRWLockExclusive(&st.lock);
        unguardLocked(st, addr, addr + size);
        ReleaseSRWLockExclusive(&st.lock);
    }

    bool collect(uint64_t addr, uint64_t size, WriteTracking mode, bool reset, std::vector<WriteRange>& runs,
                 bool /*rearm_on_fail*/, bool* rearmed) noexcept
    {
        if (rearmed)
        {
            *rearmed = true;
        }
        auto add = [&runs](uint64_t page) {
            if (!runs.empty() && runs.back().addr + runs.back().size == page)
            {
                runs.back().size += kPage;
            }
            else
            {
                runs.push_back({page, kPage});
            }
        };
        if (mode == WriteTracking::write_watch)
        {
            std::array<PVOID, 256> pages{};
            for (;;)
            {
                ULONG_PTR count = pages.size();
                ULONG granularity = 0;
                if (GetWriteWatch(reset ? WRITE_WATCH_FLAG_RESET : 0, reinterpret_cast<void*>(addr), size, pages.data(),
                                  &count, &granularity) != 0)
                {
                    return false;
                }
                for (ULONG_PTR i = 0; i < count; ++i)
                {
                    add(reinterpret_cast<uint64_t>(pages[i]));
                }
                // A full array may have left pages out; with the reset, the next call returns the rest.
                if (count < pages.size() || !reset)
                {
                    return true;
                }
            }
        }
        Win32State& st = state();
        AcquireSRWLockExclusive(&st.lock);
        for (uint64_t page = addr; page < addr + size; page += kPage)
        {
            auto it = st.pages.find(page);
            if (it == st.pages.end() || !it->second.written)
            {
                continue;
            }
            add(page);
            if (reset)
            {
                DWORD old = 0;
                VirtualProtect(reinterpret_cast<void*>(page), kPage, readOnly(it->second.protect), &old);
                it->second.written = false;
            }
        }
        ReleaseSRWLockExclusive(&st.lock);
        return true;
    }

    bool collectAndProtect(uint64_t, uint64_t, std::vector<WriteRange>&) noexcept
    {
        return false;
    }

    bool faultCount(uint64_t&) noexcept
    {
        return false;
    }

    void clearEpoch() noexcept {}

    uint64_t pageSize() noexcept
    {
        return kPage;
    }
} // namespace ame::platform::write_tracker_os
