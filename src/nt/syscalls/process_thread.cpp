#include "nt/syscalls/syscalls_internal.hpp"
#include "nt/thread_watch.hpp"
#include "nt/title_quirks.hpp"
#include "nt/sync_objects.hpp"
#include "common/log.hpp"
#include "common/types.hpp"
#include "nt/guest_info.hpp"
#include "platform/host_vm.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

namespace ame::nt::syscalls
{
    namespace
    {
        constexpr uint32_t kThreadBasicInformation = 0;
        constexpr uint32_t kThreadZeroTlsCell = 10;
        constexpr uint32_t kThreadGroupInformation = 30;

        struct ThreadBasicInformation
        {
            Ntstatus exit_status{};
            uint32_t padding0{};
            uint64_t teb_base_address{};
            uint64_t unique_process{};
            uint64_t unique_thread{};
            uint64_t affinity_mask{};
            int32_t priority{};
            int32_t base_priority{};
        };
        static_assert(sizeof(ThreadBasicInformation) == 48);

        // MSVC C++ exceptions (RaiseException 0xE06D7363): parameters are magic, the thrown object, its _ThrowInfo
        // and the throwing image's base; the _ThrowInfo tables hold image-relative offsets (MSVC ehdata.h, x64).
        constexpr uint32_t kMsvcCxxExceptionCode = 0xE06D7363;

        struct MsvcThrowInfo
        {
            uint32_t attributes;
            int32_t unwind;
            int32_t forward_compat;
            int32_t catchable_type_array;
        };
        static_assert(sizeof(MsvcThrowInfo) == 16);

        struct MsvcCatchableType
        {
            uint32_t properties;
            int32_t type_descriptor; // TypeDescriptor: vftable, spare, then the decorated name
            int32_t this_displacement[3];
            int32_t size_or_offset;
            int32_t copy_function;
        };
        static_assert(sizeof(MsvcCatchableType) == 28);

        // Logs the thrown types and, for std::exception subclasses (vftable, then the what() string), the message.
        void logCxxException(WindowsRuntime& rt, uint64_t object, uint64_t throw_info, uint64_t image_base)
        {
            const auto readable = [&](uint64_t va, uint64_t size) {
                MemoryBasicInformation mbi{};
                return va != 0 && rt.memory().query(va, mbi) == kStatusSuccess && mbi.state == kMemCommit &&
                       va + size <= mbi.base_address + mbi.region_size;
            };
            std::string types;
            if (readable(throw_info, sizeof(MsvcThrowInfo)))
            {
                MsvcThrowInfo ti{};
                std::memcpy(&ti, reinterpret_cast<const void*>(throw_info), sizeof(ti));
                const uint64_t array = image_base + static_cast<uint32_t>(ti.catchable_type_array);
                int32_t count = 0;
                if (ti.catchable_type_array != 0 && readable(array, 4))
                {
                    std::memcpy(&count, reinterpret_cast<const void*>(array), 4);
                }
                for (int32_t i = 0; i < std::min(count, 8); ++i)
                {
                    int32_t entry = 0;
                    MsvcCatchableType ct{};
                    const uint64_t entry_va = array + 4 + 4ull * static_cast<uint32_t>(i);
                    if (!readable(entry_va, 4))
                    {
                        break;
                    }
                    std::memcpy(&entry, reinterpret_cast<const void*>(entry_va), 4);
                    const uint64_t ct_va = image_base + static_cast<uint32_t>(entry);
                    if (!readable(ct_va, sizeof(ct)))
                    {
                        break;
                    }
                    std::memcpy(&ct, reinterpret_cast<const void*>(ct_va), sizeof(ct));
                    const uint64_t name = image_base + static_cast<uint32_t>(ct.type_descriptor) + 16;
                    if (readable(name, 1))
                    {
                        types += ' ';
                        types.append(reinterpret_cast<const char*>(name), strnlen(reinterpret_cast<const char*>(name), 128));
                    }
                }
            }
            std::string what;
            if (readable(object, 16))
            {
                uint64_t text = 0;
                std::memcpy(&text, reinterpret_cast<const void*>(object + 8), 8);
                if (readable(text, 1))
                {
                    what.assign(reinterpret_cast<const char*>(text), strnlen(reinterpret_cast<const char*>(text), 256));
                }
            }
            AME_LOG_ERROR("nt", "  C++ exception from %s, types:%s; what(): \"%s\"",
                          rt.describeGuestAddress(image_base).c_str(), types.empty() ? " ?" : types.c_str(),
                          what.c_str());
        }
    } // namespace

Ntstatus sysNtQueryInformationProcess(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    const uint64_t process_handle = f.arg(0);
    const uint32_t info_class = static_cast<uint32_t>(f.arg(1));
    void* buffer = reinterpret_cast<void*>(f.arg(2));
    const uint32_t length = static_cast<uint32_t>(f.arg(3));
    auto* return_length = reinterpret_cast<uint32_t*>(f.arg(4));

    if (!isCurrentProcess(process_handle))
    {
        return kStatusInvalidHandle;
    }

    switch (info_class)
    {
    case kProcessBasicInformation: {
        if (return_length)
        {
            *return_length = sizeof(ProcessBasicInformation);
        }
        if (!buffer || length < sizeof(ProcessBasicInformation))
        {
            return kStatusInfoLengthMismatch;
        }
        const uint32_t cpu_count = rt.sharedData().data()
                                       ? rt.sharedData().data()->active_processor_count
                                       : std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        ProcessBasicInformation info{};
        info.exit_status = rt.isTerminated() ? rt.exitStatus() : kStatusPending;
        info.peb_base_address = reinterpret_cast<uint64_t>(&rt.peb());
        info.affinity_mask = (cpu_count >= 64u) ? ~0ULL : ((1ULL << cpu_count) - 1ULL);
        info.base_priority = 8;
        info.unique_process_id = rt.mainTeb().unique_process;
        info.inherited_from_unique_process_id = 4;
        std::memcpy(buffer, &info, sizeof(info));
        return kStatusSuccess;
    }
    case kProcessDebugPort: {
        if (return_length)
        {
            *return_length = sizeof(uint64_t);
        }
        if (!buffer || length < sizeof(uint64_t))
        {
            return kStatusInfoLengthMismatch;
        }
        const uint64_t debug_port = 0;
        std::memcpy(buffer, &debug_port, sizeof(debug_port));
        return kStatusSuccess;
    }
    case kProcessCookie: {
        if (return_length)
        {
            *return_length = sizeof(uint32_t);
        }
        if (!buffer || length < sizeof(uint32_t))
        {
            return kStatusInfoLengthMismatch;
        }
        constexpr uint32_t kStaticProcessCookie = 0x5A3C9E17u;
        std::memcpy(buffer, &kStaticProcessCookie, sizeof(kStaticProcessCookie));
        return kStatusSuccess;
    }
    case kProcessImageInformation: {
        const auto& modules = rt.loader().loadedModules();
        const auto main = std::find_if(modules.begin(), modules.end(), [&](const auto& m) {
            return m->base_va == rt.peb().image_base_address;
        });
        pe::Image fallback{};
        if (main == modules.end())
        {
            // No process image mapped (bare ntdll tests): a 1 MiB / 64 KiB stack CUI AMD64 image.
            fallback.size_of_stack_reserve = 0x100000ULL;
            fallback.size_of_stack_commit = 0x10000ULL;
            fallback.subsystem = 3;
            fallback.machine = 0x8664;
        }
        const auto info = makeSectionImageInformation(main != modules.end() ? (*main)->parsed : fallback);
        return writeGuestStruct(buffer, length, info, kStatusInfoLengthMismatch, return_length);
    }
    default:
        AME_LOG_WARN("nt", "NtQueryInformationProcess: unsupported info_class=%u", info_class);
        return kStatusNotSupported;
    }
}

Ntstatus sysNtSetInformationProcess(WindowsRuntime&, platform::SyscallFrame&)
{
    return kStatusSuccess;
}

    Ntstatus sysNtOpenThreadToken(WindowsRuntime&, platform::SyscallFrame&)
    {
        return kStatusNoToken;
    }

Ntstatus sysNtRaiseHardError(WindowsRuntime&, platform::SyscallFrame& f)
{
    const uint32_t error_status = static_cast<uint32_t>(f.arg(0));
    const uint32_t param_count = static_cast<uint32_t>(f.arg(1));
    const uint32_t string_mask = static_cast<uint32_t>(f.arg(2));
    const auto* params = reinterpret_cast<const uint64_t*>(f.arg(3));
    std::string details;
    if (params)
    {
        for (uint32_t i = 0; i < std::min<uint32_t>(param_count, 4u); ++i)
        {
            if ((string_mask & (1u << i)) != 0 && params[i] != 0)
            {
                auto s = Vfs::readUnicodeString(reinterpret_cast<const UnicodeString*>(params[i]));
                if (s)
                {
                    if (!details.empty()) details += ", ";
                    details += "\"" + *s + "\"";
                }
            }
        }
    }
    AME_LOG_ERROR("nt", "NtRaiseHardError status=0x%08X params=[%s]", error_status, details.c_str());
    return kStatusSuccess;
}

Ntstatus sysNtTerminateProcess(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    const uint64_t process_handle = f.arg(0);
    const Ntstatus exit_status = static_cast<Ntstatus>(f.arg(1));
    if (process_handle != 0 && !isCurrentProcess(process_handle))
    {
        return kStatusInvalidHandle;
    }
    AME_LOG_INFO("nt", "NtTerminateProcess called with status 0x%08X", static_cast<uint32_t>(exit_status));
    rt.markTerminated(exit_status);
    return kStatusSuccess;
}


struct PsAttribute
{
    uint64_t attribute{};
    uint64_t size{};
    uint64_t value_or_ptr{};
    uint64_t return_length{};
};
static_assert(sizeof(PsAttribute) == 0x20);

struct PsAttributeListHeader
{
    uint64_t total_length{};
};

struct ClientId64
{
    uint64_t unique_process{};
    uint64_t unique_thread{};
};
static_assert(sizeof(ClientId64) == 0x10);

constexpr uint64_t kPsAttributeClientId = 3;
constexpr uint64_t kPsAttributeTebAddress = 4;
constexpr uint32_t kThreadCreateFlagSuspended = 0x00000001u;

Ntstatus sysNtCreateThreadEx(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    auto* thread_handle_out = reinterpret_cast<uint64_t*>(f.arg(0));
    const uint64_t process_handle = f.arg(3);
    const uint64_t start_routine = f.arg(4);
    const uint64_t start_argument = f.arg(5);
    const uint32_t create_flags = static_cast<uint32_t>(f.arg(6));
    const auto* attr_list = reinterpret_cast<const PsAttributeListHeader*>(f.arg(10));

    if (!thread_handle_out || start_routine == 0)
    {
        return kStatusInvalidParameter;
    }
    if (!isCurrentProcess(process_handle))
    {
        return kStatusInvalidHandle;
    }

    const bool suspended = (create_flags & kThreadCreateFlagSuspended) != 0;
    auto thread_obj = rt.createGuestThread(start_routine, start_argument, suspended);
    if (!thread_obj)
    {
        return kStatusNoMemory;
    }
    watchdog_hold::onThreadCreated(start_routine, start_argument, thread_obj->uniqueThread());

    if (attr_list && attr_list->total_length >= sizeof(PsAttributeListHeader) + sizeof(PsAttribute))
    {
        const size_t count =
            (attr_list->total_length - sizeof(PsAttributeListHeader)) / sizeof(PsAttribute);
        const auto* attrs = reinterpret_cast<const PsAttribute*>(
            reinterpret_cast<const uint8_t*>(attr_list) + sizeof(PsAttributeListHeader));
        for (size_t i = 0; i < count; ++i)
        {
            const uint64_t num = attrs[i].attribute & 0xFFFFULL;
            if (num == kPsAttributeClientId && attrs[i].value_or_ptr != 0 &&
                attrs[i].size >= sizeof(ClientId64))
            {
                ClientId64 cid{thread_obj->uniqueProcess(), thread_obj->uniqueThread()};
                std::memcpy(reinterpret_cast<void*>(attrs[i].value_or_ptr), &cid, sizeof(cid));
                if (attrs[i].return_length != 0)
                {
                    *reinterpret_cast<uint64_t*>(attrs[i].return_length) = sizeof(cid);
                }
            }
            else if (num == kPsAttributeTebAddress && attrs[i].value_or_ptr != 0 &&
                     attrs[i].size >= sizeof(uint64_t))
            {
                const uint64_t teb_va = thread_obj->tebVa();
                std::memcpy(reinterpret_cast<void*>(attrs[i].value_or_ptr), &teb_va, sizeof(teb_va));
                if (attrs[i].return_length != 0)
                {
                    *reinterpret_cast<uint64_t*>(attrs[i].return_length) = sizeof(teb_va);
                }
            }
        }
    }

    *thread_handle_out = rt.handles().insert(std::move(thread_obj));
    return kStatusSuccess;
}

Ntstatus sysNtResumeThread(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    const uint64_t thread_handle = f.arg(0);
    auto* prev_suspend_count = reinterpret_cast<uint32_t*>(f.arg(1));
    if (thread_handle == kCurrentThreadHandle || thread_handle == 0)
    {
        if (prev_suspend_count)
        {
            *prev_suspend_count = 0;
        }
        return kStatusSuccess;
    }
    auto th = rt.handles().lookupAs<NtThread>(thread_handle);
    if (!th)
    {
        return kStatusInvalidHandle;
    }
    const uint32_t prev = th->resume();
    if (prev_suspend_count)
    {
        *prev_suspend_count = prev;
    }
    return kStatusSuccess;
}

Ntstatus sysNtSuspendThread(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    const uint64_t thread_handle = f.arg(0);
    auto* prev_suspend_count = reinterpret_cast<uint32_t*>(f.arg(1));
    auto th = rt.handles().lookupAs<NtThread>(thread_handle);
    if (!th)
    {
        return kStatusInvalidHandle;
    }
    const uint32_t prev = th->suspend();
    if (prev_suspend_count)
    {
        *prev_suspend_count = prev;
    }
    return kStatusSuccess;
}

Ntstatus sysNtTerminateThread(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    const uint64_t thread_handle = f.arg(0);
    const Ntstatus exit_status = static_cast<Ntstatus>(f.arg(1));
    if (thread_handle == kCurrentThreadHandle || thread_handle == 0)
    {
        return kStatusSuccess;
    }
    auto th = rt.handles().lookupAs<NtThread>(thread_handle);
    if (!th)
    {
        return kStatusInvalidHandle;
    }
    th->abortBeforeStart();
    th->markExited(exit_status);
    return kStatusSuccess;
}

Ntstatus sysNtQueryInformationThread(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    const uint64_t thread_handle = f.arg(0);
    const uint32_t info_class = static_cast<uint32_t>(f.arg(1));
    void* buffer = reinterpret_cast<void*>(f.arg(2));
    const uint32_t length = static_cast<uint32_t>(f.arg(3));
    auto* return_length = reinterpret_cast<uint32_t*>(f.arg(4));

    std::shared_ptr<NtThread> target_thread;
    if (thread_handle != kCurrentThreadHandle && thread_handle != 0)
    {
        target_thread = rt.handles().lookupAs<NtThread>(thread_handle);
        if (!target_thread)
        {
            return kStatusInvalidHandle;
        }
    }

    switch (info_class)
    {
    case kThreadBasicInformation: {
        if (return_length)
        {
            *return_length = sizeof(ThreadBasicInformation);
        }
        if (!buffer || length < sizeof(ThreadBasicInformation))
        {
            return kStatusInfoLengthMismatch;
        }
        const Teb64* teb = target_thread ? &target_thread->teb() : currentGuestTeb(rt);
        const uint32_t cpu_count = rt.sharedData().data()
                                       ? rt.sharedData().data()->active_processor_count
                                       : std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        ThreadBasicInformation info{};
        info.exit_status = target_thread ? target_thread->exitStatus() : kStatusPending;
        info.teb_base_address = reinterpret_cast<uint64_t>(teb);
        info.unique_process = teb ? teb->unique_process : rt.mainTeb().unique_process;
        info.unique_thread = teb ? teb->unique_thread : rt.mainTeb().unique_thread;
        info.affinity_mask = (cpu_count >= 64u) ? ~0ULL : ((1ULL << cpu_count) - 1ULL);
        info.priority = 8;
        info.base_priority = 8;
        std::memcpy(buffer, &info, sizeof(info));
        return kStatusSuccess;
    }
    case kThreadGroupInformation: {
        // Single processor group: every thread may run on all of KUSD's processors.
        const uint32_t cpu_count = rt.sharedData().data()
                                       ? rt.sharedData().data()->active_processor_count
                                       : std::max<uint32_t>(1u, std::thread::hardware_concurrency());
        const GroupAffinity64 info{.mask = (cpu_count >= 64u) ? ~0ULL : ((1ULL << cpu_count) - 1ULL),
                                    .group = 0,
                                    .reserved = {}};
        return writeGuestStruct(buffer, length, info, kStatusInfoLengthMismatch, return_length);
    }
    default:
        AME_LOG_WARN("nt", "NtQueryInformationThread: unsupported info_class=%u", info_class);
        return kStatusNotSupported;
    }
}

Ntstatus sysNtOpenThread(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    auto* handle_out = reinterpret_cast<uint64_t*>(f.arg(0));
    const auto* cid = reinterpret_cast<const ClientId64*>(f.arg(3));
    if (!handle_out || !cid)
    {
        return kStatusInvalidParameter;
    }
    if (cid->unique_process != 0 && cid->unique_process != rt.mainTeb().unique_process)
    {
        return kStatusInvalidCid;
    }
    if (auto th = rt.findThread(cid->unique_thread))
    {
        *handle_out = rt.handles().insert(std::move(th));
        return kStatusSuccess;
    }
    // Threads that were not started through NtCreateThreadEx (the initial thread) have no NtThread object;
    // like NtDuplicateObject on NtCurrentThread(), hand back the pseudo-handle when it is the caller.
    if (cid->unique_thread == currentGuestTid(rt))
    {
        *handle_out = kCurrentThreadHandle;
        return kStatusSuccess;
    }
    return kStatusInvalidCid;
}

Ntstatus sysNtSetInformationThread(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    const uint64_t thread_handle = f.arg(0);
    const uint32_t info_class = static_cast<uint32_t>(f.arg(1));
    const void* buffer = reinterpret_cast<const void*>(f.arg(2));
    const uint32_t length = static_cast<uint32_t>(f.arg(3));

    // Another thread's handle (SetThreadPriority/affinity/description on a worker) takes the no-op path below;
    // only the TLS cell clear acts on a TEB, and ntdll issues it for the current thread.
    if (thread_handle != kCurrentThreadHandle && thread_handle != 0 && !rt.handles().lookupAs<NtThread>(thread_handle))
    {
        return kStatusInvalidHandle;
    }

    if (info_class == kThreadZeroTlsCell && buffer && length >= sizeof(uint32_t))
    {
        // RtlTlsFree clears the current thread's slot for the freed TLS index in the
        // inline TEB->TlsSlots array (index < 64) or the expansion area (index >= 64).
        auto* teb = const_cast<Teb64*>(currentGuestTeb(rt));
        if (teb != nullptr)
        {
            uint32_t index = 0;
            std::memcpy(&index, buffer, sizeof(index));
            if (index < 64)
            {
                teb->tls_slots[index] = 0;
            }
            else if (index < 64 + 1024 && teb->tls_expansion_slots != 0)
            {
                // TlsExpansionSlots is a pointer to the per-thread array RtlTlsAlloc allocates on demand.
                reinterpret_cast<uint64_t*>(teb->tls_expansion_slots)[index - 64] = 0;
            }
        }
        return kStatusSuccess;
    }

    // Other ThreadInformationClass values (hide-from-debugger, priority boost, TLS array
    // pointer, etc.) are accepted as no-ops: they do not affect execution fidelity here.
    return kStatusSuccess;
}


void applyCpuContextToSyscallFrame(const platform::CpuContext& ctx, platform::SyscallFrame& f) noexcept
{
    f.rax = ctx.rax;
    f.rcx = ctx.rcx;
    f.rdx = ctx.rdx;
    f.rbx = ctx.rbx;
    f.rsp = ctx.rsp;
    f.rbp = ctx.rbp;
    f.rsi = ctx.rsi;
    f.rdi = ctx.rdi;
    f.r8 = ctx.r8;
    f.r9 = ctx.r9;
    f.r10 = ctx.r10;
    f.r11 = ctx.r11;
    f.r12 = ctx.r12;
    f.r13 = ctx.r13;
    f.r14 = ctx.r14;
    f.r15 = ctx.r15;
    f.rip = ctx.rip;
    f.rflags = ctx.rflags;
    f.mxcsr = ctx.mxcsr;
    f.fp_cw = ctx.fp_cw;
    f.has_fp_state = ctx.has_fp_state;
    std::memcpy(f.xmm, ctx.xmm, sizeof(f.xmm));
    f.restore_full_context = true;
}

platform::CpuContext syscallFrameToCpuContext(const platform::SyscallFrame& f) noexcept
{
    platform::CpuContext ctx{};
    ctx.rax = f.rax;
    ctx.rcx = f.rcx;
    ctx.rdx = f.rdx;
    ctx.rbx = f.rbx;
    ctx.rsp = f.rsp;
    ctx.rbp = f.rbp;
    ctx.rsi = f.rsi;
    ctx.rdi = f.rdi;
    ctx.r8 = f.r8;
    ctx.r9 = f.r9;
    ctx.r10 = f.r10;
    ctx.r11 = f.r11;
    ctx.r12 = f.r12;
    ctx.r13 = f.r13;
    ctx.r14 = f.r14;
    ctx.r15 = f.r15;
    ctx.rip = f.rip;
    ctx.rflags = f.rflags;
    ctx.mxcsr = f.mxcsr;
    ctx.fp_cw = f.fp_cw;
    ctx.has_fp_state = f.has_fp_state;
    std::memcpy(ctx.xmm, f.xmm, sizeof(ctx.xmm));
    return ctx;
}

Ntstatus sysNtContinue(WindowsRuntime&, platform::SyscallFrame& f)
{
    const auto* win_ctx = reinterpret_cast<const Context64*>(f.arg(0));
    if (!win_ctx)
    {
        return kStatusInvalidParameter;
    }
    platform::CpuContext ctx = syscallFrameToCpuContext(f);
    WindowsRuntime::win64ToCpuContext(*win_ctx, ctx);
    applyCpuContextToSyscallFrame(ctx, f);
    return kStatusSuccess;
}

Ntstatus sysNtRaiseException(WindowsRuntime& rt, platform::SyscallFrame& f)
{
    const auto* exc_rec = reinterpret_cast<const ExceptionRecord64*>(f.arg(0));
    const auto* win_ctx = reinterpret_cast<const Context64*>(f.arg(1));
    const uint32_t first_chance = static_cast<uint32_t>(f.arg(2) & 0xFFu);

    if (first_chance != 0 && exc_rec != nullptr && win_ctx != nullptr)
    {
        platform::CpuContext ctx = syscallFrameToCpuContext(f);
        WindowsRuntime::win64ToCpuContext(*win_ctx, ctx);
        if (rt.dispatchUserException(*exc_rec, ctx))
        {
            applyCpuContextToSyscallFrame(ctx, f);
            return kStatusSuccess;
        }
    }

    static std::mutex crash_log_mutex;
    static std::atomic<uint32_t> fatal_crash_threads{0};

    const uint32_t code = exc_rec ? exc_rec->exception_code : 0;
    const uint64_t addr = exc_rec ? exc_rec->exception_address : 0;
    const Teb64* teb = currentGuestTeb(rt);
    const uint64_t tid = teb ? teb->unique_thread : 0;

    {
        std::lock_guard lock(crash_log_mutex);
        AME_LOG_ERROR("nt", "Unhandled NtRaiseException tid=%llu code=0x%08X address=0x%llX first_chance=%u",
                      static_cast<unsigned long long>(tid), code, static_cast<unsigned long long>(addr),
                      first_chance);

        if (exc_rec && static_cast<Ntstatus>(exc_rec->exception_code) == kStatusAccessViolation &&
            exc_rec->number_parameters >= 2)
        {
            const uint64_t access = exc_rec->exception_information[0];
            const uint64_t target = exc_rec->exception_information[1];
            const std::string map_desc = platform::vmDescribeMapping(target);
            AME_LOG_ERROR("nt", "  access=%llu target=0x%llX (%s)", static_cast<unsigned long long>(access),
                          static_cast<unsigned long long>(target), map_desc.c_str());
        }

        if (win_ctx)
        {
            AME_LOG_ERROR("nt", "  rip=%s rsp=0x%llX", rt.describeGuestAddress(win_ctx->rip).c_str(),
                          static_cast<unsigned long long>(win_ctx->rsp));
            AME_LOG_ERROR("nt", "  rax=0x%llX rcx=0x%llX rdx=0x%llX rbx=0x%llX",
                          static_cast<unsigned long long>(win_ctx->rax), static_cast<unsigned long long>(win_ctx->rcx),
                          static_cast<unsigned long long>(win_ctx->rdx), static_cast<unsigned long long>(win_ctx->rbx));
            AME_LOG_ERROR("nt", "  rbp=0x%llX rsi=0x%llX rdi=0x%llX r8 =0x%llX",
                          static_cast<unsigned long long>(win_ctx->rbp), static_cast<unsigned long long>(win_ctx->rsi),
                          static_cast<unsigned long long>(win_ctx->rdi), static_cast<unsigned long long>(win_ctx->r8));
            AME_LOG_ERROR("nt", "  r9 =0x%llX r10=0x%llX r11=0x%llX r12=0x%llX",
                          static_cast<unsigned long long>(win_ctx->r9), static_cast<unsigned long long>(win_ctx->r10),
                          static_cast<unsigned long long>(win_ctx->r11), static_cast<unsigned long long>(win_ctx->r12));
            AME_LOG_ERROR("nt", "  r13=0x%llX r14=0x%llX r15=0x%llX",
                          static_cast<unsigned long long>(win_ctx->r13), static_cast<unsigned long long>(win_ctx->r14),
                          static_cast<unsigned long long>(win_ctx->r15));

            auto dump_reg_mem = [](const char* name, uint64_t ptr) {
                if (ptr < 0x10000 || (ptr >> 48) != 0)
                {
                    return;
                }
                uint64_t q[8]{};
                if (!platform::vmRead(ptr, q, sizeof(q)))
                {
                    return;
                }
                AME_LOG_ERROR("nt", "  [%s=0x%llX] %016llX %016llX %016llX %016llX | %016llX %016llX %016llX %016llX",
                              name, static_cast<unsigned long long>(ptr), static_cast<unsigned long long>(q[0]),
                              static_cast<unsigned long long>(q[1]), static_cast<unsigned long long>(q[2]),
                              static_cast<unsigned long long>(q[3]), static_cast<unsigned long long>(q[4]),
                              static_cast<unsigned long long>(q[5]), static_cast<unsigned long long>(q[6]),
                              static_cast<unsigned long long>(q[7]));
            };
            dump_reg_mem("rax", win_ctx->rax);
            dump_reg_mem("rcx", win_ctx->rcx);
            dump_reg_mem("rdx", win_ctx->rdx);
            dump_reg_mem("rbx", win_ctx->rbx);
            dump_reg_mem("rsi", win_ctx->rsi);
            dump_reg_mem("rdi", win_ctx->rdi);
            dump_reg_mem("r14", win_ctx->r14);
            dump_reg_mem("r15", win_ctx->r15);

            uint64_t regs[16];
            static_assert(offsetof(Context64, r15) - offsetof(Context64, rax) == 15 * sizeof(uint64_t));
            std::memcpy(regs, &win_ctx->rax, sizeof(regs));
            AME_LOG_ERROR("nt", "  unwound:%s",
                          thread_watch::unwindGuestStack(rt, win_ctx->rip, regs, teb ? teb->stack_base : 0).c_str());

            // Also list stack slots that point into loaded modules, in case the unwind stopped early.
            MemoryBasicInformation mbi{};
            uint64_t stack_end = 0;
            if (rt.memory().query(win_ctx->rsp, mbi) == kStatusSuccess && mbi.state == kMemCommit)
            {
                stack_end = mbi.base_address + mbi.region_size;
            }
            else if (teb && win_ctx->rsp >= teb->stack_limit && win_ctx->rsp < teb->stack_base)
            {
                // Host-allocated thread stacks are not in the VAD; the TEB still bounds them.
                stack_end = teb->stack_base;
            }
            if (stack_end != 0)
            {
                const uint64_t end = std::min(stack_end, win_ctx->rsp + 0x400);
                for (uint64_t slot = win_ctx->rsp & ~7ull; slot + 8 <= end; slot += 8)
                {
                    uint64_t value = 0;
                    if (!platform::vmRead(slot, &value, sizeof(value)))
                    {
                        break;
                    }
                    const std::string where = rt.describeGuestAddress(value);
                    if (where.find('+') != std::string::npos)
                    {
                        AME_LOG_ERROR("nt", "  [rsp+0x%03llX] %s",
                                      static_cast<unsigned long long>(slot - win_ctx->rsp), where.c_str());
                    }
                }
            }
        }

        if (exc_rec && exc_rec->exception_code == kMsvcCxxExceptionCode && exc_rec->number_parameters >= 4)
        {
            logCxxException(rt, exc_rec->exception_information[1], exc_rec->exception_information[2],
                            exc_rec->exception_information[3]);
        }
    }

    if (first_chance == 0)
    {
        if (fatal_crash_threads.fetch_add(1) == 0)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            std::lock_guard lock(crash_log_mutex);
            rt.markTerminated(static_cast<Ntstatus>(code));
            log::flushForCrash();
            std::_Exit(1);
        }
        std::this_thread::sleep_for(std::chrono::seconds(5));
        log::flushForCrash();
        std::_Exit(1);
    }
    return kStatusNotImplemented;
}

} // namespace ame::nt::syscalls
