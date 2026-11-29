// Live ntdll tests on the vendored GameOS DLL: apiset resolution, kernelbase, registry, sections, named
// objects, SEH and C++ EH.

#include "common/types.hpp"
#include "nt/ldr.hpp"
#include "nt/nt_types.hpp"
#include "nt/registry.hpp"
#include "nt/runtime.hpp"
#include "platform/host_sync.hpp"
#include "platform/native_exec.hpp"

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>

namespace
{
    int g_failures = 0;

#define CHECK(expr)                                                                                                    \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(expr))                                                                                                   \
        {                                                                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: check failed: %s\n", __FILE__, __LINE__, #expr);                       \
            ++g_failures;                                                                                              \
            return false;                                                                                              \
        }                                                                                                              \
    } while (false)

    template <typename Ret, typename... Args>
    Ret callWin64(uint64_t fn_va, Args... args) noexcept
    {
        using FnT = Ret(AME_WINABI*)(Args...);
        auto fn = reinterpret_cast<FnT>(fn_va);
        ame::platform::GuestExecScope scope{};
        return fn(args...);
    }

    struct RuntimeFunction
    {
        uint32_t begin_address{};
        uint32_t end_address{};
        uint32_t unwind_data{};
    };
    static_assert(sizeof(RuntimeFunction) == 12);

    bool testQpc(ame::nt::WindowsRuntime& rt, const ame::nt::MappedModule& ntdll)
    {
        const uint64_t fn_qpc = rt.loader().resolveExport(ntdll, "NtQueryPerformanceCounter");
        CHECK(fn_qpc != 0);

        int64_t counter1 = 0;
        int64_t freq = 0;
        const auto st1 = callWin64<ame::nt::Ntstatus>(fn_qpc, &counter1, &freq);
        CHECK(st1 == ame::nt::kStatusSuccess);
        CHECK(counter1 > 0);
        CHECK(freq == 10'000'000);

        int64_t counter2 = 0;
        const auto st2 = callWin64<ame::nt::Ntstatus>(fn_qpc, &counter2, nullptr);
        CHECK(st2 == ame::nt::kStatusSuccess);
        CHECK(counter2 >= counter1);

        std::printf("[PASS] ntdll!NtQueryPerformanceCounter (qpc=%" PRId64 ", freq=%" PRId64 ")\n", counter2, freq);
        return true;
    }

    bool testVirtualMemory(ame::nt::WindowsRuntime& rt, const ame::nt::MappedModule& ntdll)
    {
        const uint64_t fn_alloc = rt.loader().resolveExport(ntdll, "NtAllocateVirtualMemory");
        const uint64_t fn_query = rt.loader().resolveExport(ntdll, "NtQueryVirtualMemory");
        const uint64_t fn_free = rt.loader().resolveExport(ntdll, "NtFreeVirtualMemory");
        CHECK(fn_alloc != 0);
        CHECK(fn_query != 0);
        CHECK(fn_free != 0);

        uint64_t base = 0;
        uint64_t size = 0x2000;
        const auto st_alloc = callWin64<ame::nt::Ntstatus>(
            fn_alloc, ame::nt::kCurrentProcessHandle, &base, uint64_t{0}, &size,
            uint32_t{ame::nt::kMemReserve | ame::nt::kMemCommit}, uint32_t{ame::nt::kPageReadWrite});
        CHECK(st_alloc == ame::nt::kStatusSuccess);
        CHECK(base != 0);
        CHECK(size >= 0x2000);

        // Guest write & readback.
        constexpr uint64_t kPattern = 0xDEADBEEF1337C0DEULL;
        auto* slot = reinterpret_cast<volatile uint64_t*>(base);
        *slot = kPattern;
        CHECK(*slot == kPattern);

        ame::nt::MemoryBasicInformation mbi{};
        uint64_t ret_len = 0;
        const auto st_query = callWin64<ame::nt::Ntstatus>(fn_query, ame::nt::kCurrentProcessHandle, base, uint32_t{0},
                                                            &mbi, uint64_t{sizeof(mbi)}, &ret_len);
        CHECK(st_query == ame::nt::kStatusSuccess);
        CHECK(ret_len == sizeof(mbi));
        CHECK(mbi.allocation_base == base);
        CHECK(mbi.state == ame::nt::kMemCommit);
        CHECK(mbi.protect == ame::nt::kPageReadWrite);

        uint64_t free_base = base;
        uint64_t free_size = 0;
        const auto st_free = callWin64<ame::nt::Ntstatus>(fn_free, ame::nt::kCurrentProcessHandle, &free_base,
                                                           &free_size, uint32_t{ame::nt::kMemRelease});
        CHECK(st_free == ame::nt::kStatusSuccess);

        std::printf("[PASS] ntdll!NtAllocate/Query/FreeVirtualMemory (base=0x%016" PRIX64 ", size=0x%" PRIX64 ")\n",
                    base, size);
        return true;
    }

    bool testEvents(ame::nt::WindowsRuntime& rt, const ame::nt::MappedModule& ntdll)
    {
        const uint64_t fn_create = rt.loader().resolveExport(ntdll, "NtCreateEvent");
        const uint64_t fn_set = rt.loader().resolveExport(ntdll, "NtSetEvent");
        const uint64_t fn_wait = rt.loader().resolveExport(ntdll, "NtWaitForSingleObject");
        const uint64_t fn_close = rt.loader().resolveExport(ntdll, "NtClose");
        CHECK(fn_create != 0);
        CHECK(fn_set != 0);
        CHECK(fn_wait != 0);
        CHECK(fn_close != 0);

        uint64_t ev_handle = 0;
        const auto st_create = callWin64<ame::nt::Ntstatus>(
            fn_create, &ev_handle, uint32_t{0x001F0003u}, uint64_t{0}, uint32_t{0}, uint8_t{0});
        CHECK(st_create == ame::nt::kStatusSuccess);
        CHECK(ev_handle != 0);

        int64_t poll_timeout = 0;
        const auto st_poll =
            callWin64<ame::nt::Ntstatus>(fn_wait, ev_handle, uint8_t{0}, &poll_timeout);
        CHECK(st_poll == ame::nt::kStatusTimeout);

        int32_t prev_state = -1;
        const auto st_set = callWin64<ame::nt::Ntstatus>(fn_set, ev_handle, &prev_state);
        CHECK(st_set == ame::nt::kStatusSuccess);
        CHECK(prev_state == 0);

        const auto st_wait =
            callWin64<ame::nt::Ntstatus>(fn_wait, ev_handle, uint8_t{0}, &poll_timeout);
        CHECK(st_wait == ame::nt::kStatusWait0);

        const auto st_close = callWin64<ame::nt::Ntstatus>(fn_close, ev_handle);
        CHECK(st_close == ame::nt::kStatusSuccess);

        std::printf("[PASS] ntdll!NtCreateEvent/SetEvent/WaitForSingleObject/Close (handle=0x%" PRIX64 ")\n",
                    ev_handle);
        return true;
    }

    bool testSrwLock(ame::nt::WindowsRuntime& rt, const ame::nt::MappedModule& ntdll)
    {
        const uint64_t fn_init = rt.loader().resolveExport(ntdll, "RtlInitializeSRWLock");
        const uint64_t fn_acq = rt.loader().resolveExport(ntdll, "RtlAcquireSRWLockExclusive");
        const uint64_t fn_rel = rt.loader().resolveExport(ntdll, "RtlReleaseSRWLockExclusive");
        const uint64_t fn_try = rt.loader().resolveExport(ntdll, "RtlTryAcquireSRWLockExclusive");
        CHECK(fn_init != 0);
        CHECK(fn_acq != 0);
        CHECK(fn_rel != 0);

        uint64_t lock = 0xCAFEBABE12345678ULL;
        callWin64<void>(fn_init, &lock);
        CHECK(lock == 0);

        callWin64<void>(fn_acq, &lock);
        CHECK((lock & 1ULL) == 1ULL);

        if (fn_try != 0)
        {
            const uint8_t acquired_again = callWin64<uint8_t>(fn_try, &lock);
            CHECK(acquired_again == 0);
        }

        callWin64<void>(fn_rel, &lock);
        CHECK(lock == 0);

        std::printf("[PASS] ntdll!RtlInitialize/Acquire/ReleaseSRWLockExclusive\n");
        return true;
    }

    bool testUnwinderAndLdr(ame::nt::WindowsRuntime& rt, const ame::nt::MappedModule& ntdll)
    {
        const uint64_t fn_pc_to_hdr = rt.loader().resolveExport(ntdll, "RtlPcToFileHeader");
        const uint64_t fn_lookup_fe = rt.loader().resolveExport(ntdll, "RtlLookupFunctionEntry");
        const uint64_t fn_img_dir = rt.loader().resolveExport(ntdll, "RtlImageDirectoryEntryToData");
        CHECK(fn_pc_to_hdr != 0);
        CHECK(fn_lookup_fe != 0);

        // Use RtlPcToFileHeader itself as a real non-leaf address inside ntdll.dll.
        const uint64_t target_pc = fn_pc_to_hdr;
        const uint32_t target_rva = static_cast<uint32_t>(target_pc - ntdll.base_va);

        uint64_t found_base = 0;
        const uint64_t ret_base = callWin64<uint64_t>(fn_pc_to_hdr, target_pc, &found_base);
        if (ret_base != 0)
        {
            CHECK(ret_base == ntdll.base_va);
            CHECK(found_base == ntdll.base_va);
        }

        // Verify unmapped PC returns null.
        uint64_t invalid_base = 0xDEADBEEFULL;
        const uint64_t ret_invalid = callWin64<uint64_t>(fn_pc_to_hdr, uint64_t{0x1000}, &invalid_base);
        CHECK(ret_invalid == 0);
        CHECK(invalid_base == 0);

        // Verify PEB.Ldr module registration tracks ntdll.dll cleanly.
        const auto* ldr_entry = rt.ldr().findByAddress(target_pc);
        CHECK(ldr_entry != nullptr);
        CHECK(ldr_entry->dll_base == ntdll.base_va);

        // Probe RtlLookupFunctionEntry directly. MemoryImageInformation (NtQueryVirtualMemory class 6)
        // and KiUserInvertedFunctionTable must allow native ntdll unwinding to locate the .pdata entry.
        uint64_t unwind_base = 0;
        const auto* rf =
            callWin64<const RuntimeFunction*>(fn_lookup_fe, target_pc, &unwind_base, uint64_t{0});
        CHECK(rf != nullptr);
        CHECK(unwind_base == ntdll.base_va);
        CHECK(rf->begin_address <= target_rva && target_rva < rf->end_address);

        CHECK(fn_img_dir != 0);
        uint32_t pdata_size = 0;
        const auto* pdata = callWin64<const RuntimeFunction*>(
            fn_img_dir, ntdll.base_va, uint8_t{1}, uint32_t{3} /*IMAGE_DIRECTORY_ENTRY_EXCEPTION*/, &pdata_size);
        CHECK(pdata != nullptr);
        CHECK(pdata_size >= sizeof(RuntimeFunction));

        std::printf("[PASS] ntdll!RtlPcToFileHeader + RtlLookupFunctionEntry "
                    "(base=0x%016" PRIX64 ", fn=[0x%X..0x%X))\n",
                    found_base, rf->begin_address, rf->end_address);
        return true;
    }

    bool testApisetLive(ame::nt::WindowsRuntime& rt, const ame::nt::MappedModule& ntdll)
    {
        const uint64_t fn_query = rt.loader().resolveExport(ntdll, "ApiSetQueryApiSetPresence");
        CHECK(fn_query != 0);

        auto query_presence = [&](std::u16string_view name, uint8_t& out_present) -> ame::nt::Ntstatus {
            ame::nt::UnicodeString us{};
            us.length = static_cast<uint16_t>(name.size() * sizeof(char16_t));
            us.maximum_length = us.length;
            us.buffer = reinterpret_cast<uint64_t>(name.data());
            out_present = 0xAA;
            return callWin64<ame::nt::Ntstatus>(fn_query, &us, &out_present);
        };

        uint8_t present = 0;
        CHECK(query_presence(u"api-ms-win-core-memory-l1-1-0", present) == ame::nt::kStatusSuccess);
        CHECK(present == 1);

        CHECK(query_presence(u"api-ms-win-core-apiquery-l1-1-0", present) == ame::nt::kStatusSuccess);
        CHECK(present == 1);

        CHECK(query_presence(u"api-ms-win-core-apiquery-l1-1-2", present) == ame::nt::kStatusSuccess);
        CHECK(present == 1);

        CHECK(query_presence(u"api-ms-win-nonexistent-l1-1-0", present) == ame::nt::kStatusSuccess);
        CHECK(present == 0);

        std::printf("[PASS] ntdll!ApiSetQueryApiSetPresence (PEB.ApiSetMap v6 entries=%u)\n",
                    rt.apiset().entryCount());
        return true;
    }

    struct ThreadTestCtx
    {
        uint64_t fn_get_tid{};
        uint64_t fn_tls_set{};
        uint64_t fn_tls_get{};
        uint64_t fn_cs_enter{};
        uint64_t fn_cs_leave{};
        ame::nt::RtlCriticalSection64* cs{};
        uint32_t tls_index{};
        uint32_t worker_id{};
        uint32_t* shared_counter{};
        uint32_t observed_tid{};
        uint64_t observed_tls{};
    };

    uint32_t AME_WINABI guestThreadWorker(void* raw_param) noexcept
    {
        auto* ctx = static_cast<ThreadTestCtx*>(raw_param);
        using GetTidFn = uint32_t(AME_WINABI*)();
        using TlsSetFn = uint32_t(AME_WINABI*)(uint32_t, uint64_t);
        using TlsGetFn = uint64_t(AME_WINABI*)(uint32_t);
        using CsFn = ame::nt::Ntstatus(AME_WINABI*)(ame::nt::RtlCriticalSection64*);

        ctx->observed_tid = reinterpret_cast<GetTidFn>(ctx->fn_get_tid)();

        const uint64_t expected_tls = 0x100000000ULL | ctx->worker_id;
        reinterpret_cast<TlsSetFn>(ctx->fn_tls_set)(ctx->tls_index, expected_tls);

        auto enter = reinterpret_cast<CsFn>(ctx->fn_cs_enter);
        auto leave = reinterpret_cast<CsFn>(ctx->fn_cs_leave);
        for (int i = 0; i < 2000; ++i)
        {
            enter(ctx->cs);
            (*ctx->shared_counter) += 1;
            leave(ctx->cs);
        }

        ctx->observed_tls = reinterpret_cast<TlsGetFn>(ctx->fn_tls_get)(ctx->tls_index);
        return 0x7000u + ctx->worker_id;
    }

    bool testKernelbaseLive(ame::nt::WindowsRuntime& rt, const std::filesystem::path& kb_path)
    {
        std::string err;
        auto* kb = rt.loader().loadModule(kb_path, {}, &err);
        if (!kb)
        {
            std::fprintf(stderr, "[FAIL] load_module(kernelbase.dll) failed: %s\n", err.c_str());
            ++g_failures;
            return false;
        }
        std::printf("[PASS] Loaded real GameOS kernelbase.dll at 0x%016" PRIX64 " (size=0x%" PRIX64 ")\n",
                    kb->base_va, kb->size);
        std::fflush(stdout);

        // 1. VirtualAlloc / VirtualFree through real kernelbase.dll -> ntdll.dll -> SUD syscall
        const uint64_t fn_valloc = rt.loader().resolveExport(*kb, "VirtualAlloc");
        const uint64_t fn_vfree = rt.loader().resolveExport(*kb, "VirtualFree");
        CHECK(fn_valloc != 0 && fn_vfree != 0);

        const uint64_t mem = callWin64<uint64_t>(
            fn_valloc, uint64_t{0}, uint64_t{0x4000},
            uint32_t{ame::nt::kMemReserve | ame::nt::kMemCommit}, uint32_t{ame::nt::kPageReadWrite});
        CHECK(mem != 0);
        *reinterpret_cast<volatile uint64_t*>(mem) = 0x1122334455667788ULL;
        CHECK(*reinterpret_cast<volatile uint64_t*>(mem) == 0x1122334455667788ULL);
        const uint32_t freed = callWin64<uint32_t>(fn_vfree, mem, uint64_t{0}, uint32_t{ame::nt::kMemRelease});
        CHECK(freed != 0);

        // 2. QueryPerformanceCounter / QueryPerformanceFrequency / GetTickCount64
        const uint64_t fn_qpc = rt.loader().resolveExport(*kb, "QueryPerformanceCounter");
        const uint64_t fn_qpf = rt.loader().resolveExport(*kb, "QueryPerformanceFrequency");
        const uint64_t fn_gtc64 = rt.loader().resolveExport(*kb, "GetTickCount64");
        CHECK(fn_qpc != 0 && fn_qpf != 0 && fn_gtc64 != 0);

        int64_t qpc = 0;
        int64_t qpf = 0;
        CHECK(callWin64<uint32_t>(fn_qpc, &qpc) != 0);
        CHECK(callWin64<uint32_t>(fn_qpf, &qpf) != 0);
        CHECK(qpc > 0 && qpf == 10'000'000);
        const uint64_t ticks = callWin64<uint64_t>(fn_gtc64);
        CHECK(ticks > 0);

        // 3. SetLastError / GetLastError (reads/writes TEB+0x68 directly via GS)
        const uint64_t fn_set_err = rt.loader().resolveExport(*kb, "SetLastError");
        const uint64_t fn_get_err = rt.loader().resolveExport(*kb, "GetLastError");
        CHECK(fn_set_err != 0 && fn_get_err != 0);
        callWin64<void>(fn_set_err, uint32_t{0x1234});
        CHECK(callWin64<uint32_t>(fn_get_err) == 0x1234u);
        CHECK(rt.mainTeb().last_error_value == 0x1234u);

        // 4. CreateEventW / SetEvent / WaitForSingleObject / CloseHandle
        const uint64_t fn_create_ev = rt.loader().resolveExport(*kb, "CreateEventW");
        const uint64_t fn_set_ev = rt.loader().resolveExport(*kb, "SetEvent");
        const uint64_t fn_wait = rt.loader().resolveExport(*kb, "WaitForSingleObject");
        const uint64_t fn_close = rt.loader().resolveExport(*kb, "CloseHandle");
        CHECK(fn_create_ev != 0 && fn_set_ev != 0 && fn_wait != 0 && fn_close != 0);

        const uint64_t ev = callWin64<uint64_t>(fn_create_ev, uint64_t{0}, uint32_t{1}, uint32_t{0}, uint64_t{0});
        CHECK(ev != 0);
        CHECK(callWin64<uint32_t>(fn_wait, ev, uint32_t{0}) == 0x102u /*WAIT_TIMEOUT*/);
        CHECK(callWin64<uint32_t>(fn_set_ev, ev) != 0);
        CHECK(callWin64<uint32_t>(fn_wait, ev, uint32_t{0}) == 0u /*WAIT_OBJECT_0*/);
        CHECK(callWin64<uint32_t>(fn_close, ev) != 0);

        // 5. TlsAlloc / TlsSetValue / TlsGetValue / TlsFree (uses PEB.TlsBitmap + TEB.TlsSlots)
        const uint64_t fn_tls_alloc = rt.loader().resolveExport(*kb, "TlsAlloc");
        const uint64_t fn_tls_set = rt.loader().resolveExport(*kb, "TlsSetValue");
        const uint64_t fn_tls_get = rt.loader().resolveExport(*kb, "TlsGetValue");
        const uint64_t fn_tls_free = rt.loader().resolveExport(*kb, "TlsFree");
        if (fn_tls_alloc && fn_tls_set && fn_tls_get && fn_tls_free)
        {
            const uint32_t idx = callWin64<uint32_t>(fn_tls_alloc);
            if (idx != 0xFFFFFFFFu)
            {
                CHECK(callWin64<uint32_t>(fn_tls_set, idx, uint64_t{0xABCDEF0123456789ULL}) != 0);
                CHECK(callWin64<uint64_t>(fn_tls_get, idx) == 0xABCDEF0123456789ULL);
                CHECK(callWin64<uint32_t>(fn_tls_free, idx) != 0);
            }
        }

        std::printf("[PASS] kernelbase.dll live Win32 APIs (VirtualAlloc, QPC, GetTickCount64, LastError, Event, TLS)\n");

        // 6. Comprehensive NT sync primitives via kernelbase.dll + ntdll.dll (backed by /dev/ntsync when available)
        const uint64_t fn_reset_ev = rt.loader().resolveExport(*kb, "ResetEvent");
        const uint64_t fn_create_mtx = rt.loader().resolveExport(*kb, "CreateMutexW");
        const uint64_t fn_rel_mtx = rt.loader().resolveExport(*kb, "ReleaseMutex");
        const uint64_t fn_create_sem = rt.loader().resolveExport(*kb, "CreateSemaphoreW");
        const uint64_t fn_rel_sem = rt.loader().resolveExport(*kb, "ReleaseSemaphore");
        const uint64_t fn_wait_multi = rt.loader().resolveExport(*kb, "WaitForMultipleObjects");
        CHECK(fn_reset_ev && fn_create_mtx && fn_rel_mtx && fn_create_sem && fn_rel_sem && fn_wait_multi);

        // 6a. Auto-reset vs manual-reset Event
        const uint64_t auto_ev = callWin64<uint64_t>(fn_create_ev, uint64_t{0}, uint32_t{0}, uint32_t{0}, uint64_t{0});
        const uint64_t man_ev = callWin64<uint64_t>(fn_create_ev, uint64_t{0}, uint32_t{1}, uint32_t{0}, uint64_t{0});
        CHECK(auto_ev != 0 && man_ev != 0);
        CHECK(callWin64<uint32_t>(fn_set_ev, auto_ev) != 0);
        CHECK(callWin64<uint32_t>(fn_wait, auto_ev, uint32_t{0}) == 0u);
        CHECK(callWin64<uint32_t>(fn_wait, auto_ev, uint32_t{0}) == 0x102u);

        CHECK(callWin64<uint32_t>(fn_set_ev, man_ev) != 0);
        CHECK(callWin64<uint32_t>(fn_wait, man_ev, uint32_t{0}) == 0u);
        CHECK(callWin64<uint32_t>(fn_wait, man_ev, uint32_t{0}) == 0u);
        CHECK(callWin64<uint32_t>(fn_reset_ev, man_ev) != 0);
        CHECK(callWin64<uint32_t>(fn_wait, man_ev, uint32_t{0}) == 0x102u);

        // 6b. Recursive Mutex (CreateMutexW / WaitForSingleObject / ReleaseMutex)
        const uint64_t mtx = callWin64<uint64_t>(fn_create_mtx, uint64_t{0}, uint32_t{1}, uint64_t{0});
        CHECK(mtx != 0);
        CHECK(callWin64<uint32_t>(fn_wait, mtx, uint32_t{0}) == 0u); // recursive acquire (count -> 2)
        CHECK(callWin64<uint32_t>(fn_rel_mtx, mtx) != 0);            // count -> 1
        CHECK(callWin64<uint32_t>(fn_rel_mtx, mtx) != 0);            // count -> 0 (released)
        CHECK(callWin64<uint32_t>(fn_rel_mtx, mtx) == 0);            // not owned -> failure
        CHECK(callWin64<uint32_t>(fn_get_err) == 288u /*ERROR_NOT_OWNER*/);

        // 6c. Semaphore (CreateSemaphoreW / WaitForSingleObject / ReleaseSemaphore)
        const uint64_t sem = callWin64<uint64_t>(fn_create_sem, uint64_t{0}, int32_t{2}, int32_t{3}, uint64_t{0});
        CHECK(sem != 0);
        CHECK(callWin64<uint32_t>(fn_wait, sem, uint32_t{0}) == 0u);
        CHECK(callWin64<uint32_t>(fn_wait, sem, uint32_t{0}) == 0u);
        CHECK(callWin64<uint32_t>(fn_wait, sem, uint32_t{0}) == 0x102u);
        int32_t prev_sem = -1;
        CHECK(callWin64<uint32_t>(fn_rel_sem, sem, int32_t{2}, &prev_sem) != 0);
        CHECK(prev_sem == 0);
        CHECK(callWin64<uint32_t>(fn_rel_sem, sem, int32_t{2}, &prev_sem) == 0); // exceeds max (3)
        CHECK(callWin64<uint32_t>(fn_get_err) == 298u /*ERROR_TOO_MANY_POSTS*/);

        // 6d. WaitForMultipleObjects (WaitAny and atomic WaitAll)
        // Currently: auto_ev=unsignaled, man_ev=unsignaled, sem=count 2, mtx=unowned.
        uint64_t wait_handles[3] = {auto_ev, man_ev, sem};
        CHECK(callWin64<uint32_t>(fn_wait_multi, uint32_t{3}, wait_handles, uint32_t{0} /*WaitAny*/, uint32_t{0}) ==
              2u /*WAIT_OBJECT_0 + 2*/); // consumes 1 from sem (count -> 1)

        // WaitAll with only auto_ev + sem signaled (man_ev unsignaled) must time out without consuming either.
        CHECK(callWin64<uint32_t>(fn_set_ev, auto_ev) != 0);
        CHECK(callWin64<uint32_t>(fn_wait_multi, uint32_t{3}, wait_handles, uint32_t{1} /*WaitAll*/, uint32_t{0}) ==
              0x102u);

        // Signal man_ev -> WaitAll atomically acquires auto_ev, man_ev, and sem!
        CHECK(callWin64<uint32_t>(fn_set_ev, man_ev) != 0);
        CHECK(callWin64<uint32_t>(fn_wait_multi, uint32_t{3}, wait_handles, uint32_t{1} /*WaitAll*/, uint32_t{0}) ==
              0u);
        CHECK(callWin64<uint32_t>(fn_wait, auto_ev, uint32_t{0}) == 0x102u); // auto-reset consumed
        CHECK(callWin64<uint32_t>(fn_wait, sem, uint32_t{0}) == 0x102u);     // sem drained to 0

        // 6e. Blocking cross-thread wait via kernelbase!WaitForSingleObject
        auto ev_obj = rt.handles().lookupAs<ame::nt::NtEvent>(auto_ev);
        CHECK(ev_obj != nullptr);
        std::thread waker([ev_obj]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            ev_obj->set();
        });
        CHECK(callWin64<uint32_t>(fn_wait, auto_ev, uint32_t{5000}) == 0u);
        waker.join();

        CHECK(callWin64<uint32_t>(fn_close, auto_ev) != 0);
        CHECK(callWin64<uint32_t>(fn_close, man_ev) != 0);
        CHECK(callWin64<uint32_t>(fn_close, mtx) != 0);
        CHECK(callWin64<uint32_t>(fn_close, sem) != 0);

        // 6f. ntdll!RtlInitializeCriticalSection / Enter / TryEnter / Leave / Delete
        auto* ntdll_mod = rt.loader().findModule("ntdll.dll");
        CHECK(ntdll_mod != nullptr);
        const uint64_t fn_cs_init = rt.loader().resolveExport(*ntdll_mod, "RtlInitializeCriticalSection");
        const uint64_t fn_cs_enter = rt.loader().resolveExport(*ntdll_mod, "RtlEnterCriticalSection");
        const uint64_t fn_cs_try = rt.loader().resolveExport(*ntdll_mod, "RtlTryEnterCriticalSection");
        const uint64_t fn_cs_leave = rt.loader().resolveExport(*ntdll_mod, "RtlLeaveCriticalSection");
        const uint64_t fn_cs_del = rt.loader().resolveExport(*ntdll_mod, "RtlDeleteCriticalSection");
        CHECK(fn_cs_init && fn_cs_enter && fn_cs_try && fn_cs_leave && fn_cs_del);

        ame::nt::RtlCriticalSection64 cs{};
        CHECK(callWin64<ame::nt::Ntstatus>(fn_cs_init, &cs) == ame::nt::kStatusSuccess);
        CHECK(callWin64<ame::nt::Ntstatus>(fn_cs_enter, &cs) == ame::nt::kStatusSuccess);
        CHECK(callWin64<uint8_t>(fn_cs_try, &cs) != 0); // recursive re-entry
        CHECK(cs.recursion_count == 2);
        CHECK(callWin64<ame::nt::Ntstatus>(fn_cs_leave, &cs) == ame::nt::kStatusSuccess);
        CHECK(callWin64<ame::nt::Ntstatus>(fn_cs_leave, &cs) == ame::nt::kStatusSuccess);
        CHECK(cs.recursion_count == 0);
        CHECK(callWin64<ame::nt::Ntstatus>(fn_cs_del, &cs) == ame::nt::kStatusSuccess);

        std::printf("[PASS] NT sync primitives live (backend=%s: Event, Mutex, Semaphore, WaitForMultipleObjects, "
                    "cross-thread wait, CriticalSection)\n",
                    ame::platform::syncBackendName(ame::platform::hostSync().kind()));

        // 7. ProcessHeap (GetProcessHeap / HeapAlloc / HeapSize / HeapFree via real ntdll!RtlCreateHeap)
        const uint64_t fn_get_heap = rt.loader().resolveExport(*kb, "GetProcessHeap");
        const uint64_t fn_heap_alloc = rt.loader().resolveExport(*kb, "HeapAlloc");
        const uint64_t fn_heap_size = rt.loader().resolveExport(*kb, "HeapSize");
        const uint64_t fn_heap_free = rt.loader().resolveExport(*kb, "HeapFree");
        CHECK(fn_get_heap && fn_heap_alloc && fn_heap_size && fn_heap_free);

        const uint64_t heap = callWin64<uint64_t>(fn_get_heap);
        CHECK(heap != 0 && heap == rt.peb().process_heap);
        const uint64_t blk = callWin64<uint64_t>(fn_heap_alloc, heap, uint32_t{0x8} /*HEAP_ZERO_MEMORY*/, uint64_t{256});
        CHECK(blk != 0);
        CHECK(*reinterpret_cast<const uint64_t*>(blk) == 0);
        *reinterpret_cast<uint64_t*>(blk) = 0xCAFEBABE55AA1234ULL;
        CHECK(callWin64<uint64_t>(fn_heap_size, heap, uint32_t{0}, blk) >= 256u);
        CHECK(callWin64<uint32_t>(fn_heap_free, heap, uint32_t{0}, blk) != 0);
        std::printf("[PASS] kernelbase.dll ProcessHeap (GetProcessHeap=0x%" PRIX64 ", HeapAlloc/Size/Free)\n", heap);

        // 8. Multi-threading (CreateThread, CREATE_SUSPENDED + ResumeThread, WaitForMultipleObjects,
        //    GetExitCodeThread, per-thread TLS isolation, cross-thread CriticalSection contention)
        const uint64_t fn_create_thread = rt.loader().resolveExport(*kb, "CreateThread");
        const uint64_t fn_resume_thread = rt.loader().resolveExport(*kb, "ResumeThread");
        const uint64_t fn_get_exit_code = rt.loader().resolveExport(*kb, "GetExitCodeThread");
        const uint64_t fn_get_tid = rt.loader().resolveExport(*kb, "GetCurrentThreadId");
        CHECK(fn_create_thread && fn_resume_thread && fn_get_exit_code && fn_get_tid);

        const uint32_t shared_tls_slot = callWin64<uint32_t>(fn_tls_alloc);
        CHECK(shared_tls_slot != 0xFFFFFFFFu);
        CHECK(callWin64<uint32_t>(fn_tls_set, shared_tls_slot, uint64_t{0x99999999ULL}) != 0);

        ame::nt::RtlCriticalSection64 mt_cs{};
        CHECK(callWin64<ame::nt::Ntstatus>(fn_cs_init, &mt_cs) == ame::nt::kStatusSuccess);

        constexpr size_t kNumWorkers = 4;
        uint32_t shared_counter = 0;
        ThreadTestCtx contexts[kNumWorkers]{};
        uint64_t thread_handles[kNumWorkers]{};
        uint32_t created_tids[kNumWorkers]{};

        for (size_t i = 0; i < kNumWorkers; ++i)
        {
            contexts[i].fn_get_tid = fn_get_tid;
            contexts[i].fn_tls_set = fn_tls_set;
            contexts[i].fn_tls_get = fn_tls_get;
            contexts[i].fn_cs_enter = fn_cs_enter;
            contexts[i].fn_cs_leave = fn_cs_leave;
            contexts[i].cs = &mt_cs;
            contexts[i].tls_index = shared_tls_slot;
            contexts[i].worker_id = static_cast<uint32_t>(i + 1);
            contexts[i].shared_counter = &shared_counter;

            // Create worker 0 suspended to exercise CREATE_SUSPENDED + ResumeThread.
            const uint32_t flags = (i == 0) ? 0x00000004u /*CREATE_SUSPENDED*/ : 0u;
            thread_handles[i] = callWin64<uint64_t>(
                fn_create_thread, uint64_t{0}, uint64_t{0}, reinterpret_cast<uint64_t>(&guestThreadWorker),
                reinterpret_cast<uint64_t>(&contexts[i]), flags, reinterpret_cast<uint64_t>(&created_tids[i]));
            CHECK(thread_handles[i] != 0);
            CHECK(created_tids[i] != 0);
        }

        // Suspended worker 0 must still be active (STILL_ACTIVE = 259) before ResumeThread.
        uint32_t code0 = 0;
        CHECK(callWin64<uint32_t>(fn_get_exit_code, thread_handles[0], &code0) != 0);
        CHECK(code0 == 259u /*STILL_ACTIVE*/);
        CHECK(callWin64<uint32_t>(fn_resume_thread, thread_handles[0]) == 1u);

        const uint32_t mt_wait = callWin64<uint32_t>(fn_wait_multi, static_cast<uint32_t>(kNumWorkers),
                                                      thread_handles, uint32_t{1} /*WaitAll*/, uint32_t{5000});
        if (mt_wait != 0u)
        {
            std::fprintf(stderr, "[INFO] WaitForMultipleObjects(threads) returned 0x%X, counter=%u\n", mt_wait,
                         shared_counter);
            for (size_t i = 0; i < kNumWorkers; ++i)
            {
                uint32_t code = 0;
                (void)callWin64<uint32_t>(fn_get_exit_code, thread_handles[i], &code);
                std::fprintf(stderr, "[INFO]   worker %zu exit code 0x%X tls=0x%" PRIX64 "\n", i, code,
                             contexts[i].observed_tls);
            }
        }
        CHECK(mt_wait == 0u);

        CHECK(shared_counter == kNumWorkers * 2000u);
        CHECK(callWin64<uint64_t>(fn_tls_get, shared_tls_slot) == 0x99999999ULL);

        for (size_t i = 0; i < kNumWorkers; ++i)
        {
            uint32_t exit_code = 0;
            CHECK(callWin64<uint32_t>(fn_get_exit_code, thread_handles[i], &exit_code) != 0);
            CHECK(exit_code == 0x7000u + static_cast<uint32_t>(i + 1));
            CHECK(contexts[i].observed_tid == created_tids[i]);
            CHECK(contexts[i].observed_tls == (0x100000000ULL | static_cast<uint64_t>(i + 1)));
            CHECK(callWin64<uint32_t>(fn_close, thread_handles[i]) != 0);
        }

        CHECK(callWin64<ame::nt::Ntstatus>(fn_cs_del, &mt_cs) == ame::nt::kStatusSuccess);
        CHECK(callWin64<uint32_t>(fn_tls_free, shared_tls_slot) != 0);

        std::printf("[PASS] kernelbase.dll multi-threading (4 threads, CREATE_SUSPENDED+ResumeThread, "
                    "WaitForMultipleObjects, GetExitCodeThread, TLS isolation, CS counter=%u)\n",
                    shared_counter);
        return true;
    }

    // Predefined registry handles as kernelbase sees them: (HKEY)(ULONG_PTR)(LONG)0x8000000x.
    constexpr uint64_t kHkeyCurrentUser = 0xFFFFFFFF80000001ULL;
    constexpr uint64_t kHkeyLocalMachine = 0xFFFFFFFF80000002ULL;
    constexpr uint32_t kKeyRead = 0x20019;
    constexpr uint32_t kKeyAllAccess = 0xF003F;
    constexpr uint32_t kErrorFileNotFound = 2;
    constexpr uint32_t kErrorMoreData = 234;
    constexpr uint32_t kErrorNoMoreItems = 259;

    bool testRegistryLive(ame::nt::WindowsRuntime& rt, const std::filesystem::path& kb_path)
    {
        auto* kb = rt.loader().loadModule(kb_path, {});
        CHECK(kb != nullptr);
        const uint64_t fn_open = rt.loader().resolveExport(*kb, "RegOpenKeyExW");
        const uint64_t fn_query = rt.loader().resolveExport(*kb, "RegQueryValueExW");
        const uint64_t fn_enum = rt.loader().resolveExport(*kb, "RegEnumKeyExW");
        const uint64_t fn_info = rt.loader().resolveExport(*kb, "RegQueryInfoKeyW");
        const uint64_t fn_create = rt.loader().resolveExport(*kb, "RegCreateKeyExW");
        const uint64_t fn_set = rt.loader().resolveExport(*kb, "RegSetValueExW");
        const uint64_t fn_close = rt.loader().resolveExport(*kb, "RegCloseKey");
        CHECK(fn_open && fn_query && fn_enum && fn_info && fn_create && fn_set && fn_close);

        // HKLM\...\Windows NT\CurrentVersion: REG_SZ and REG_DWORD values, plus the ERROR_MORE_DATA size probe.
        uint64_t cv = 0;
        CHECK(callWin64<uint32_t>(fn_open, kHkeyLocalMachine, u"SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion",
                                   uint32_t{0}, kKeyRead, &cv) == 0u);
        uint32_t type = 0;
        char16_t build[16]{};
        uint32_t size = sizeof(build);
        CHECK(callWin64<uint32_t>(fn_query, cv, u"CurrentBuildNumber", nullptr, &type, build, &size) == 0u);
        CHECK(type == ame::nt::kRegSz && size == sizeof(u"26100") && std::u16string_view(build) == u"26100");
        uint32_t small_size = 2;
        CHECK(callWin64<uint32_t>(fn_query, cv, u"CurrentBuildNumber", nullptr, &type, build, &small_size) ==
              kErrorMoreData);
        CHECK(small_size == sizeof(u"26100"));
        uint32_t major = 0;
        size = sizeof(major);
        CHECK(callWin64<uint32_t>(fn_query, cv, u"CurrentMajorVersionNumber", nullptr, &type, &major, &size) == 0u);
        CHECK(type == ame::nt::kRegDword && major == 10u);
        CHECK(callWin64<uint32_t>(fn_query, cv, u"NoSuchValue", nullptr, &type, nullptr, &size) == kErrorFileNotFound);

        uint32_t sub_keys = 0;
        uint32_t values = 0;
        CHECK(callWin64<uint32_t>(fn_info, cv, nullptr, nullptr, nullptr, &sub_keys, nullptr, nullptr, &values,
                                   nullptr, nullptr, nullptr, nullptr) == 0u);
        CHECK(sub_keys == 2u && values == 11u);

        // Image File Execution Options exists, per-image subkeys do not (ntdll probes them at every launch).
        uint64_t ifeo = 0;
        CHECK(callWin64<uint32_t>(fn_open, cv, u"Image File Execution Options\\game.exe", uint32_t{0}, kKeyRead,
                                   &ifeo) == kErrorFileNotFound);
        // GDK's inline XSystemGetDeviceType reads OEM\ConsoleMode (0x60 = Series S default).
        uint64_t oem = 0;
        CHECK(callWin64<uint32_t>(fn_open, cv, u"OEM", uint32_t{0}, kKeyRead, &oem) == 0u);
        uint32_t console_mode = 0;
        size = sizeof(console_mode);
        CHECK(callWin64<uint32_t>(fn_query, oem, u"ConsoleMode", nullptr, &type, &console_mode, &size) == 0u);
        CHECK(type == ame::nt::kRegDword && console_mode == 0x60u);
        CHECK(callWin64<uint32_t>(fn_close, oem) == 0u);
        CHECK(callWin64<uint32_t>(fn_close, cv) == 0u);

        // Subkeys enumerate in case-insensitive order.
        uint64_t nls = 0;
        CHECK(callWin64<uint32_t>(fn_open, kHkeyLocalMachine, u"SYSTEM\\CurrentControlSet\\Control\\Nls",
                                   uint32_t{0}, kKeyRead, &nls) == 0u);
        const char16_t* expected[] = {u"CodePage", u"Language", u"Locale"};
        for (uint32_t i = 0; i < 3; ++i)
        {
            char16_t name[64]{};
            uint32_t chars = 64;
            CHECK(callWin64<uint32_t>(fn_enum, nls, i, name, &chars, nullptr, nullptr, nullptr, nullptr) == 0u);
            CHECK(std::u16string_view(name) == expected[i] && chars == std::u16string_view(expected[i]).size());
        }
        char16_t name[64]{};
        uint32_t chars = 64;
        CHECK(callWin64<uint32_t>(fn_enum, nls, uint32_t{3}, name, &chars, nullptr, nullptr, nullptr, nullptr) ==
              kErrorNoMoreItems);
        CHECK(callWin64<uint32_t>(fn_close, nls) == 0u);

        // HKCU resolves through the process token (NtOpenProcessToken + TokenUser) to \Registry\User\<SID>.
        uint64_t app = 0;
        uint32_t disposition = 0;
        CHECK(callWin64<uint32_t>(fn_create, kHkeyCurrentUser, u"Software\\ame-test", uint32_t{0}, nullptr,
                                   uint32_t{0}, kKeyAllAccess, nullptr, &app, &disposition) == 0u);
        CHECK(disposition == ame::nt::kRegCreatedNewKey);
        const uint32_t answer = 0x2A;
        CHECK(callWin64<uint32_t>(fn_set, app, u"Answer", uint32_t{0}, ame::nt::kRegDword, &answer,
                                   static_cast<uint32_t>(sizeof(answer))) == 0u);
        uint32_t readback = 0;
        size = sizeof(readback);
        CHECK(callWin64<uint32_t>(fn_query, app, u"Answer", nullptr, &type, &readback, &size) == 0u);
        CHECK(readback == answer);
        CHECK(callWin64<uint32_t>(fn_close, app) == 0u);
        const std::u16string user_key = u"\\REGISTRY\\USER\\" + std::u16string(ame::nt::kRegistryUserSid) +
                                        u"\\Software\\ame-test";
        auto node = rt.registry().openKey(nullptr, user_key);
        CHECK(node != nullptr && rt.registry().queryValue(*node, u"answer").has_value());

        std::printf("[PASS] Registry via kernelbase (RegOpenKeyExW, RegQueryValueExW SZ/DWORD/MORE_DATA, "
                    "RegQueryInfoKeyW, IFEO not-found, RegEnumKeyExW order, HKCU RegCreateKeyExW/RegSetValueExW)\n");
        return true;
    }

    bool testSectionsLive(ame::nt::WindowsRuntime& rt, const std::filesystem::path& kb_path,
                            const std::filesystem::path& scratch_dir)
    {
        constexpr uint64_t kInvalidHandleValue = ~0ULL;
        constexpr uint32_t kFileMapAllAccess = 0xF001F;
        constexpr uint32_t kGenericReadWrite = ame::nt::kGenericRead | ame::nt::kGenericWrite;
        constexpr uint32_t kOpenExisting = 3;
        constexpr uint32_t kFileAttributeNormal = 0x80;

        auto* kb = rt.loader().loadModule(kb_path, {});
        CHECK(kb != nullptr);
        const uint64_t fn_create_mapping = rt.loader().resolveExport(*kb, "CreateFileMappingW");
        const uint64_t fn_map = rt.loader().resolveExport(*kb, "MapViewOfFile");
        const uint64_t fn_unmap = rt.loader().resolveExport(*kb, "UnmapViewOfFile");
        const uint64_t fn_vquery = rt.loader().resolveExport(*kb, "VirtualQuery");
        const uint64_t fn_create_file = rt.loader().resolveExport(*kb, "CreateFileW");
        const uint64_t fn_close = rt.loader().resolveExport(*kb, "CloseHandle");
        CHECK(fn_create_mapping && fn_map && fn_unmap && fn_vquery && fn_create_file && fn_close);

        // Pagefile-backed section: two views of one handle alias each other.
        const uint64_t mapping = callWin64<uint64_t>(fn_create_mapping, kInvalidHandleValue, nullptr,
                                                      ame::nt::kPageReadWrite, uint32_t{0}, uint32_t{0x10000}, nullptr);
        CHECK(mapping != 0);
        auto* view_a = callWin64<uint8_t*>(fn_map, mapping, kFileMapAllAccess, uint32_t{0}, uint32_t{0}, uint64_t{0});
        auto* view_b = callWin64<uint8_t*>(fn_map, mapping, kFileMapAllAccess, uint32_t{0}, uint32_t{0}, uint64_t{0});
        CHECK(view_a != nullptr && view_b != nullptr && view_a != view_b);
        CHECK(reinterpret_cast<uint64_t>(view_a) % ame::kAllocGranularity == 0);
        *reinterpret_cast<volatile uint64_t*>(view_a + 0x8000) = 0x5EC710115EC71011ULL;
        CHECK(*reinterpret_cast<volatile uint64_t*>(view_b + 0x8000) == 0x5EC710115EC71011ULL);

        // Named section through ntdll (kernelbase's named-object directory needs CSR's BaseStaticServerData):
        // NtCreateSection + NtOpenSection by name, then an offset view of the reopened handle aliases too.
        const auto* ntdll_mod = rt.loader().findModule("ntdll.dll");
        CHECK(ntdll_mod != nullptr);
        const uint64_t fn_nt_create_section = rt.loader().resolveExport(*ntdll_mod, "NtCreateSection");
        const uint64_t fn_nt_open_section = rt.loader().resolveExport(*ntdll_mod, "NtOpenSection");
        CHECK(fn_nt_create_section && fn_nt_open_section);
        constexpr std::u16string_view kSectionName = u"\\BaseNamedObjects\\ame-test-section";
        ame::nt::UnicodeString us{};
        us.length = static_cast<uint16_t>(kSectionName.size() * sizeof(char16_t));
        us.maximum_length = us.length;
        us.buffer = reinterpret_cast<uint64_t>(kSectionName.data());
        ame::nt::ObjectAttributes oa{};
        oa.length = sizeof(oa);
        oa.object_name = reinterpret_cast<uint64_t>(&us);
        int64_t named_size = 0x4000;
        uint64_t named = 0;
        CHECK(callWin64<ame::nt::Ntstatus>(fn_nt_create_section, &named, uint32_t{0xF001F}, &oa, &named_size,
                                            ame::nt::kPageReadWrite, ame::nt::kSecCommit, uint64_t{0}) ==
              ame::nt::kStatusSuccess);
        auto* named_view = callWin64<uint8_t*>(fn_map, named, kFileMapAllAccess, uint32_t{0}, uint32_t{0}, uint64_t{0});
        CHECK(named_view != nullptr);
        *reinterpret_cast<volatile uint64_t*>(named_view + 0x3000) = 0x5EC710115EC71011ULL;
        uint64_t reopened = 0;
        CHECK(callWin64<ame::nt::Ntstatus>(fn_nt_open_section, &reopened, uint32_t{0xF001F}, &oa) ==
              ame::nt::kStatusSuccess);
        CHECK(reopened != 0 && reopened != named);
        auto* view_c = callWin64<uint8_t*>(fn_map, reopened, kFileMapAllAccess, uint32_t{0}, uint32_t{0x3000},
                                            uint64_t{0x1000});
        CHECK(view_c != nullptr && *reinterpret_cast<volatile uint64_t*>(view_c) == 0x5EC710115EC71011ULL);
        CHECK(callWin64<uint32_t>(fn_unmap, named_view) != 0u);
        CHECK(callWin64<uint32_t>(fn_close, named) != 0u);

        ame::nt::MemoryBasicInformation mbi{};
        CHECK(callWin64<uint64_t>(fn_vquery, view_b, &mbi, uint64_t{sizeof(mbi)}) == sizeof(mbi));
        CHECK(mbi.type == ame::nt::kMemMapped && mbi.allocation_base == reinterpret_cast<uint64_t>(view_b));

        for (auto* v : {view_a, view_b, view_c})
        {
            CHECK(callWin64<uint32_t>(fn_unmap, v) != 0u);
        }
        CHECK(callWin64<uint32_t>(fn_close, reopened) != 0u);
        CHECK(callWin64<uint32_t>(fn_close, mapping) != 0u);

        // File-backed section through the VFS: the view shows the file and shared writes reach the host file.
        std::error_code ec;
        std::filesystem::create_directories(scratch_dir, ec);
        const auto host_file = scratch_dir / "mapped.bin";
        {
            std::ofstream out(host_file, std::ios::binary | std::ios::trunc);
            for (uint32_t i = 0; i < 0x1800; ++i)
            {
                out.put(static_cast<char>(i * 7u));
            }
        }
        rt.filesystem().mountPath("C:\\AmeSectionTest", scratch_dir);
        const uint64_t file = callWin64<uint64_t>(fn_create_file, u"C:\\AmeSectionTest\\mapped.bin",
                                                   kGenericReadWrite, uint32_t{0}, nullptr, kOpenExisting,
                                                   kFileAttributeNormal, uint64_t{0});
        CHECK(file != kInvalidHandleValue);
        const uint64_t file_mapping = callWin64<uint64_t>(fn_create_mapping, file, nullptr, ame::nt::kPageReadWrite,
                                                           uint32_t{0}, uint32_t{0}, nullptr);
        CHECK(file_mapping != 0);
        auto* file_view = callWin64<uint8_t*>(fn_map, file_mapping, kFileMapAllAccess, uint32_t{0}, uint32_t{0},
                                               uint64_t{0});
        CHECK(file_view != nullptr);
        CHECK(file_view[0x10] == static_cast<uint8_t>(0x10 * 7u) && file_view[0x17FF] == static_cast<uint8_t>(0x17FF * 7u));
        file_view[0x1234] = 0xA5;
        CHECK(callWin64<uint32_t>(fn_unmap, file_view) != 0u);
        CHECK(callWin64<uint32_t>(fn_close, file_mapping) != 0u);
        CHECK(callWin64<uint32_t>(fn_close, file) != 0u);
        {
            std::ifstream in(host_file, std::ios::binary);
            in.seekg(0x1234);
            CHECK(static_cast<uint8_t>(in.get()) == 0xA5);
        }
        CHECK(std::filesystem::file_size(host_file, ec) == 0x1800u);
        std::filesystem::remove_all(scratch_dir, ec);

        std::printf("[PASS] Sections (CreateFileMappingW/MapViewOfFile aliasing views, NtCreateSection+NtOpenSection by name, "
                    "MEM_MAPPED VirtualQuery, file-backed view write-through via VFS)\n");
        return true;
    }

    // Named kernelbase objects resolve their directory through BaseStaticServerData (CSR's \Windows\SharedSection),
    // which only the kernelbase that ntdll loaded and initialized has, so exports come from PEB->Ldr.
    bool testNamedObjectsLive(ame::nt::WindowsRuntime& rt)
    {
        constexpr uint64_t kInvalidHandleValue = ~0ULL;
        constexpr uint32_t kEventAllAccess = 0x1F0003;
        constexpr uint32_t kFileMapAllAccess = 0xF001F;
        constexpr uint32_t kErrorAlreadyExists = 183;

        const uint64_t fn_create_event = rt.findGuestExport("kernelbase.dll", "CreateEventW");
        const uint64_t fn_open_event = rt.findGuestExport("kernelbase.dll", "OpenEventW");
        const uint64_t fn_set_event = rt.findGuestExport("kernelbase.dll", "SetEvent");
        const uint64_t fn_wait = rt.findGuestExport("kernelbase.dll", "WaitForSingleObject");
        const uint64_t fn_create_mapping = rt.findGuestExport("kernelbase.dll", "CreateFileMappingW");
        const uint64_t fn_open_mapping = rt.findGuestExport("kernelbase.dll", "OpenFileMappingW");
        const uint64_t fn_map = rt.findGuestExport("kernelbase.dll", "MapViewOfFile");
        const uint64_t fn_unmap = rt.findGuestExport("kernelbase.dll", "UnmapViewOfFile");
        const uint64_t fn_get_err = rt.findGuestExport("kernelbase.dll", "GetLastError");
        const uint64_t fn_sysdir = rt.findGuestExport("kernelbase.dll", "GetSystemDirectoryW");
        const uint64_t fn_close = rt.findGuestExport("kernelbase.dll", "CloseHandle");
        CHECK(fn_create_event && fn_open_event && fn_set_event && fn_wait && fn_create_mapping && fn_open_mapping &&
              fn_map && fn_unmap && fn_get_err && fn_sysdir && fn_close);

        char16_t sysdir[64]{};
        const uint32_t sysdir_len = callWin64<uint32_t>(fn_sysdir, sysdir, uint32_t{64});
        CHECK(std::u16string_view(sysdir, sysdir_len) == u"C:\\Windows\\System32");

        // Manual-reset, initially non-signaled. A second CreateEventW of the name opens the same event.
        const uint64_t ev = callWin64<uint64_t>(fn_create_event, nullptr, uint32_t{1}, uint32_t{0}, u"ame-test-event");
        CHECK(ev != 0);
        const uint64_t ev_again =
            callWin64<uint64_t>(fn_create_event, nullptr, uint32_t{1}, uint32_t{0}, u"ame-test-event");
        CHECK(ev_again != 0 && callWin64<uint32_t>(fn_get_err) == kErrorAlreadyExists);
        const uint64_t ev_open = callWin64<uint64_t>(fn_open_event, kEventAllAccess, uint32_t{0}, u"ame-test-event");
        CHECK(ev_open != 0 && ev_open != ev);
        CHECK(callWin64<uint32_t>(fn_wait, ev, uint32_t{0}) == 0x102u /*WAIT_TIMEOUT*/);
        CHECK(callWin64<uint32_t>(fn_set_event, ev_open) != 0u);
        CHECK(callWin64<uint32_t>(fn_wait, ev, uint32_t{0}) == 0u);
        CHECK(callWin64<uint64_t>(fn_open_event, kEventAllAccess, uint32_t{0}, u"ame-no-such-event") == 0);
        for (const uint64_t h : {ev, ev_again, ev_open})
        {
            CHECK(callWin64<uint32_t>(fn_close, h) != 0u);
        }

        // Named pagefile mapping reopened by name: views of both handles alias.
        const uint64_t mapping = callWin64<uint64_t>(fn_create_mapping, kInvalidHandleValue, nullptr,
                                                      ame::nt::kPageReadWrite, uint32_t{0}, uint32_t{0x2000},
                                                      u"ame-test-mapping");
        CHECK(mapping != 0);
        const uint64_t reopened = callWin64<uint64_t>(fn_open_mapping, kFileMapAllAccess, uint32_t{0},
                                                       u"ame-test-mapping");
        CHECK(reopened != 0);
        auto* view_a = callWin64<uint8_t*>(fn_map, mapping, kFileMapAllAccess, uint32_t{0}, uint32_t{0}, uint64_t{0});
        auto* view_b = callWin64<uint8_t*>(fn_map, reopened, kFileMapAllAccess, uint32_t{0}, uint32_t{0}, uint64_t{0});
        CHECK(view_a != nullptr && view_b != nullptr && view_a != view_b);
        *reinterpret_cast<volatile uint32_t*>(view_a + 0x1F00) = 0xBA5E0B1Eu;
        CHECK(*reinterpret_cast<volatile uint32_t*>(view_b + 0x1F00) == 0xBA5E0B1Eu);
        CHECK(callWin64<uint32_t>(fn_unmap, view_a) != 0u && callWin64<uint32_t>(fn_unmap, view_b) != 0u);
        CHECK(callWin64<uint32_t>(fn_close, reopened) != 0u && callWin64<uint32_t>(fn_close, mapping) != 0u);

        std::printf("[PASS] Named objects via BaseStaticServerData (GetSystemDirectoryW, CreateEventW/OpenEventW by name, "
                    "ERROR_ALREADY_EXISTS, named CreateFileMappingW/OpenFileMappingW aliasing)\n");
        return true;
    }

#ifdef AME_SEH_WIN64_EXE
    bool testSehLive(ame::nt::WindowsRuntime& rt, const ame::nt::MappedModule& ntdll)
    {
        const std::filesystem::path seh_path(AME_SEH_WIN64_EXE);
        std::string err;
        auto* seh_mod = rt.loader().loadModule(seh_path, {}, &err);
        if (!seh_mod)
        {
            std::fprintf(stderr, "[FAIL] load_module(%s) failed: %s\n", seh_path.string().c_str(), err.c_str());
            ++g_failures;
            return false;
        }
        CHECK(seh_mod->entry_point_va != 0);

        // Verify ntdll!RtlLookupFunctionEntry finds the freshly loaded PE's entry point.
        const uint64_t fn_lookup_fe = rt.loader().resolveExport(ntdll, "RtlLookupFunctionEntry");
        CHECK(fn_lookup_fe != 0);
        uint64_t unwind_base = 0;
        const auto* rf = callWin64<const RuntimeFunction*>(fn_lookup_fe, seh_mod->entry_point_va, &unwind_base,
                                                             uint64_t{0});
        CHECK(rf != nullptr);
        CHECK(unwind_base == seh_mod->base_va);

        // Execute seh_win64.exe: hardware AV, hardware div-by-zero, software RtlRaiseException + __finally,
        // and Win64 callee-saved GPR/XMM preservation across hardware SEH unwind.
        const uint64_t result = rt.executeEntry(seh_mod->entry_point_va);
        CHECK(result == 0x5E40000FULL);

        std::printf("[PASS] Live Win64 SEH (AV, div-by-zero, RtlRaiseException+__finally, callee-saved XMM/GPR -> 0x%" PRIX64 ")\n",
                    result);
        return true;
    }
#endif

#if defined(AME_CXX_EH_FH3_DLL) && defined(AME_CXX_EH_FH4_DLL)
    struct AnsiString
    {
        uint16_t length{};
        uint16_t maximum_length{};
        uint32_t padding{};
        uint64_t buffer{};
    };
    static_assert(sizeof(AnsiString) == 0x10);

    // Loads a C++ EH fixture through LdrLoadDll. vcruntime140{,_1}.dll and ucrtbase.dll resolve through the API
    // set map, run their DllMain and register in ntdll's inverted function table like a title's imports.
    bool testCxxEhLive(ame::nt::WindowsRuntime& rt, const ame::nt::MappedModule& ntdll, const char* label,
                          const std::filesystem::path& dll_path)
    {
        std::error_code ec;
        if (!std::filesystem::is_regular_file(dll_path, ec))
        {
            std::printf("[SKIP] C++ EH %s fixture not built (%s)\n", label, dll_path.string().c_str());
            return true;
        }
        rt.filesystem().mountDrive('T', dll_path.parent_path());

        const uint64_t fn_load = rt.loader().resolveExport(ntdll, "LdrLoadDll");
        const uint64_t fn_proc = rt.loader().resolveExport(ntdll, "LdrGetProcedureAddress");
        CHECK(fn_load != 0 && fn_proc != 0);

        const std::string win_path = "T:\\" + dll_path.filename().string();
        std::u16string wide(win_path.begin(), win_path.end());
        ame::nt::UnicodeString name{};
        name.length = static_cast<uint16_t>(wide.size() * sizeof(char16_t));
        name.maximum_length = static_cast<uint16_t>(name.length + sizeof(char16_t));
        name.buffer = reinterpret_cast<uint64_t>(wide.c_str());

        uint64_t base = 0;
        const auto load_status =
            callWin64<ame::nt::Ntstatus>(fn_load, uint64_t{0}, uint64_t{0}, &name, &base);
        if (load_status != ame::nt::kStatusSuccess || base == 0)
        {
            std::fprintf(stderr, "[FAIL] LdrLoadDll(%s) -> 0x%08X\n", win_path.c_str(),
                         static_cast<uint32_t>(load_status));
            ++g_failures;
            return false;
        }

        static constexpr char kRunExport[] = "cxx_eh_run";
        AnsiString proc{};
        proc.length = sizeof(kRunExport) - 1;
        proc.maximum_length = sizeof(kRunExport);
        proc.buffer = reinterpret_cast<uint64_t>(kRunExport);
        uint64_t run_va = 0;
        const auto proc_status = callWin64<ame::nt::Ntstatus>(fn_proc, base, &proc, uint32_t{0}, &run_va);
        CHECK(proc_status == ame::nt::kStatusSuccess && run_va != 0);

        // Bits: int, frame unwind order, Derived->Base&, catch(...), rethrow, nested/throw-in-catch, repeat.
        const auto result = callWin64<uint64_t>(run_va);
        if (result != 0xCE00007FULL)
        {
            std::fprintf(stderr, "[FAIL] C++ EH %s: cxx_eh_run -> 0x%" PRIX64 " (expected 0xCE00007F)\n", label,
                         result);
            ++g_failures;
            return false;
        }
        std::printf("[PASS] Live C++ EH %s (%s at 0x%016" PRIX64 ": int, dtor unwind, base-ref, catch(...), "
                    "rethrow, nested -> 0x%" PRIX64 ")\n",
                    label, dll_path.filename().string().c_str(), base, result);
        return true;
    }
#endif
} // namespace

int main(int argc, char** argv)
{
    if (!ame::platform::nativeExecAvailable())
    {
        (void)argc;
        (void)argv;
        std::printf("[SKIP] test_ntdll_live requires native syscall dispatch (Linux PR_SET_SYSCALL_USER_DISPATCH)\n");
        return 0;
    }

    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* arg_path = (argc > 1 && argv[1] && argv[1][0] != '\0') ? argv[1] : nullptr;
    const char* env_path = std::getenv("AME_GAMEOS_NTDLL");
    const char* chosen = arg_path ? arg_path : ((env_path && env_path[0] != '\0') ? env_path : nullptr);
    if (!chosen)
    {
        std::printf("[SKIP] Set AME_GAMEOS_NTDLL or pass <path/to/ntdll.dll> to run live GameOS ntdll.dll tests\n");
        return 0;
    }
    const std::filesystem::path ntdll_path(chosen);

    std::error_code ec;
    const bool accessible = std::filesystem::is_regular_file(ntdll_path, ec) &&
                            std::ifstream(ntdll_path, std::ios::binary).good();
    if (!accessible)
    {
        std::printf("[SKIP] GameOS ntdll.dll not accessible at %s\n", ntdll_path.string().c_str());
        return 0;
    }

    // Derive the Windows volume root (sysroot laid out as <root>/Windows/System32/...).
    std::filesystem::path volume_root = ntdll_path.parent_path();
    if (volume_root.filename() == "System32" || volume_root.filename() == "system32")
    {
        volume_root = volume_root.parent_path();
        if (volume_root.filename() == "Windows" || volume_root.filename() == "windows")
        {
            volume_root = volume_root.parent_path();
        }
    }

    ame::nt::WindowsRuntime rt;
    if (!rt.initialize())
    {
        std::fprintf(stderr, "[FAIL] windows_runtime::initialize failed\n");
        return 1;
    }

    rt.filesystem().mountDrive('C', volume_root);
    rt.loader().setSysroot(volume_root);
    rt.filesystem().mountPath("C:\\Windows\\System32", ntdll_path.parent_path());

    // Load the Win64 PE used as the process image (drives kernelbase subsystem init in LdrpInitializeProcess).
    std::filesystem::path image_path;
#ifdef AME_SEH_WIN64_EXE
    image_path = std::filesystem::path(AME_SEH_WIN64_EXE);
    if (!std::filesystem::is_regular_file(image_path, ec))
    {
        image_path.clear();
    }
#endif

    ame::nt::LdrTable::ProcessLaunchParams params{};
    params.image_path = "C:\\" + (image_path.empty() ? ntdll_path.filename().string() : image_path.filename().string());
    params.command_line = params.image_path;
    params.current_directory = "C:\\";
    params.dll_path = "C:\\;C:\\Windows\\System32";
    rt.ldr().configureProcessParameters(params);

    std::string err;
    auto* ntdll = rt.loadNtdll(ntdll_path, &err);
    if (!ntdll)
    {
        std::fprintf(stderr, "[FAIL] load_ntdll(%s) failed: %s\n", ntdll_path.string().c_str(), err.c_str());
        return 1;
    }

    const size_t ssn_count = rt.ntdllSyscallCount();
    if (ssn_count < 350)
    {
        std::fprintf(stderr, "[FAIL] expected >= 350 syscall stubs from GameOS ntdll.dll, got %zu\n", ssn_count);
        return 1;
    }
    std::printf("[PASS] Loaded real GameOS ntdll.dll at 0x%016" PRIX64 " (size=0x%" PRIX64 ", syscalls=%zu)\n",
                ntdll->base_va, ntdll->size, ssn_count);

    const auto kb_path = ntdll_path.parent_path() / "kernelbase.dll";

    // Bootstrap ntdll exactly like a real process start: real ntdll!LdrInitializeThunk performs all of
    // ntdll's internal initialization and loads/initializes kernelbase.dll's DllMain.
    bool bootstrapped = false;
    if (!image_path.empty())
    {
        auto* image = rt.loader().loadModule(image_path, {}, &err);
        if (!image)
        {
            std::fprintf(stderr, "[FAIL] load_module(%s) failed: %s\n", image_path.string().c_str(), err.c_str());
            return 1;
        }
        rt.peb().image_base_address = image->base_va;
        if (!rt.bootstrapNtdll(image->base_va))
        {
            std::fprintf(stderr, "[FAIL] ntdll!LdrInitializeThunk bootstrap failed\n");
            ++g_failures;
        }
        else
        {
            bootstrapped = true;
            std::printf("[PASS] ntdll!LdrInitializeThunk (PEB->Ldr=0x%016" PRIX64 ", ProcessHeap=0x%016" PRIX64 ")\n",
                        rt.peb().ldr, rt.peb().process_heap);
        }
    }

    (void)testQpc(rt, *ntdll);
    (void)testVirtualMemory(rt, *ntdll);
    (void)testEvents(rt, *ntdll);
    (void)testSrwLock(rt, *ntdll);
    (void)testUnwinderAndLdr(rt, *ntdll);
    (void)testApisetLive(rt, *ntdll);

    if (bootstrapped && std::filesystem::is_regular_file(kb_path, ec))
    {
        (void)testKernelbaseLive(rt, kb_path);
        (void)testRegistryLive(rt, kb_path);
        // Scratch files go next to the test binary (the build tree), never into the vendored sysroot.
        const auto binary_dir = std::filesystem::absolute(std::filesystem::path(argv[0]), ec).parent_path();
        (void)testSectionsLive(rt, kb_path, binary_dir / "ntdll_live_sections");
        (void)testNamedObjectsLive(rt);
    }

#ifdef AME_SEH_WIN64_EXE
    if (bootstrapped)
    {
        (void)testSehLive(rt, *ntdll);
    }
#endif

#if defined(AME_CXX_EH_FH3_DLL) && defined(AME_CXX_EH_FH4_DLL)
    if (bootstrapped)
    {
        (void)testCxxEhLive(rt, *ntdll, "FH3 (__CxxFrameHandler3)", std::filesystem::path(AME_CXX_EH_FH3_DLL));
        (void)testCxxEhLive(rt, *ntdll, "FH4 (__CxxFrameHandler4)", std::filesystem::path(AME_CXX_EH_FH4_DLL));
    }
#endif

    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] test_ntdll_live failed with %d failure(s)\n", g_failures);
        return 1;
    }

    std::printf("[PASS] All live Microsoft GameOS ntdll.dll tests passed!\n");
    return 0;
}
