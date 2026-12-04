#include "nt/runtime.hpp"
#include "common/log.hpp"
#include "common/pe_image.hpp"
#include "common/types.hpp"
#include "nt/direct_syscall.hpp"
#include "nt/syscalls/syscalls_internal.hpp"
#include "platform/native_exec.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>

namespace ame::nt
{
    namespace
    {
        // The single runtime that owns the process-wide DPC trampoline/bridge. Guest threads enter
        // the trampoline from patched ntdll stubs; the bridge needs to reach this instance.
        std::atomic<WindowsRuntime*> g_active_runtime{nullptr};
    } // namespace

    WindowsRuntime::WindowsRuntime()
        : loader_(memory_)
    {
        loader_.setLdr(&ldr_);
        loader_.setApiset(&apiset_);
        loader_.setTlsArray(tls_array_, 64);
        loader_.setOnModuleLoaded([this](const MappedModule& mod) { registerModuleExceptionTable(mod); });
    }

    WindowsRuntime::~WindowsRuntime()
    {
        shutdown();
    }

    bool WindowsRuntime::initialize()
    {
        if (initialized_)
        {
            return true;
        }

        terminated_.store(false, std::memory_order_release);
        exit_status_.store(kStatusSuccess, std::memory_order_release);
        ntdll_syscall_count_ = 0;
        ntdll_base_va_ = 0;
        ki_user_exception_dispatcher_va_ = 0;
        ki_user_inverted_function_table_va_ = 0;
        ntdll_bootstrapped_ = false;
        dpc_enabled_ = false;
        std::memset(tls_array_, 0, sizeof(tls_array_));

        if (!kusd_.initialize())
        {
            return false;
        }

        if (apiset_.rawVa() == 0)
        {
            apiset_.buildDefault();
        }

        peb_storage_ = std::make_unique<PebPage>();
        teb_storage_ = std::make_unique<TebPages>();

        Peb64& p = peb_storage_->header;
        Teb64& t = teb_storage_->header;

        p.ldr = ldr_.pebLdrVa();
        p.process_parameters = ldr_.processParamsVa();
        p.api_set_map = apiset_.rawVa();

        // Initialize PEB->FastPebLock and PEB->TlsBitmap / TlsExpansionBitmap for ntdll/kernelbase.
        peb_storage_->fast_peb_lock.debug_info = ~0ULL;
        peb_storage_->fast_peb_lock.lock_count = -1;
        p.fast_peb_lock = reinterpret_cast<uint64_t>(&peb_storage_->fast_peb_lock);

        // TLS bitmaps live in PebPage; their bits are the PEB's inline TlsBitmapBits / TlsExpansionBitmapBits.
        peb_storage_->tls_bitmap.size_of_bitmap = 64;
        peb_storage_->tls_bitmap.buffer = reinterpret_cast<uint64_t>(p.tls_bitmap_bits);
        p.tls_bitmap = reinterpret_cast<uint64_t>(&peb_storage_->tls_bitmap);
        peb_storage_->tls_expansion_bitmap.size_of_bitmap = 1024;
        peb_storage_->tls_expansion_bitmap.buffer = reinterpret_cast<uint64_t>(p.tls_expansion_bitmap_bits);
        p.tls_expansion_bitmap = reinterpret_cast<uint64_t>(&peb_storage_->tls_expansion_bitmap);

        // Fields the kernel fills in at process creation (MmCreatePeb) that ntdll reads during init.
        p.unicode_case_table_data = reinterpret_cast<uint64_t>(peb_storage_->unicode_case_table);
        p.number_of_processors = kusd_.data() ? kusd_.data()->active_processor_count : 1u;
        p.critical_section_timeout = -25920000000000LL; // 30 days, relative
        p.heap_segment_reserve = 0x00100000ULL;
        p.heap_segment_commit = 0x00002000ULL;
        p.heap_decommit_total_free_threshold = 0x00010000ULL;
        p.heap_decommit_free_block_threshold = 0x00001000ULL;
        p.number_of_heaps = 0;
        p.maximum_number_of_heaps = 16;
        p.process_heaps = reinterpret_cast<uint64_t>(peb_storage_->process_heaps);
        p.os_major_version = 10;
        p.os_minor_version = 0;
        p.os_build_number = 26100;
        p.os_platform_id = 2; // VER_PLATFORM_WIN32_NT
        p.image_subsystem_major_version = 6;

        uint64_t stack_base = 0;
        uint64_t stack_limit = 0;
        if (!platform::getCurrentThreadStackBounds(stack_base, stack_limit))
        {
            volatile uint8_t stack_anchor = 0;
            const uint64_t sp_approx = reinterpret_cast<uint64_t>(&stack_anchor);
            stack_base = alignUp(sp_approx + 0x10000ULL, kPageSize);
            stack_limit = (sp_approx > 0x200000ULL) ? alignDown(sp_approx - 0x200000ULL, kPageSize) : 0;
        }
        t.stack_base = stack_base;
        t.stack_limit = stack_limit;
        t.self = reinterpret_cast<uint64_t>(&t);
        t.peb = reinterpret_cast<uint64_t>(&p);
        t.thread_local_storage = reinterpret_cast<uint64_t>(tls_array_);
        t.unique_process = 0x1000;
        t.unique_thread = 0x1004;

        // As RtlpInitializeThread does: ActivationContextStackPointer -> the TEB's own empty ActivationStack.
        ActivationContextStack64& actctx = t.activation_stack;
        actctx.frame_list_cache.flink = reinterpret_cast<uint64_t>(&actctx.frame_list_cache);
        actctx.frame_list_cache.blink = reinterpret_cast<uint64_t>(&actctx.frame_list_cache);
        actctx.next_cookie_sequence_number = 1;
        t.activation_context_stack_pointer = reinterpret_cast<uint64_t>(&actctx);

        loader_.setLdr(&ldr_);
        loader_.setApiset(&apiset_);
        loader_.setTlsArray(tls_array_, 64);

        if (!platform::installNativeTraps(&onNativeSyscall, &onNativeFault, this))
        {
            kusd_.shutdown();
            return false;
        }

        if (!platform::attachGuestThread(&t))
        {
            platform::uninstallNativeTraps();
            kusd_.shutdown();
            return false;
        }

        initialized_ = true;
        g_active_runtime.store(this, std::memory_order_release);
        return true;
    }

    void WindowsRuntime::shutdown()
    {
        if (!initialized_)
        {
            return;
        }

        // Wake and join all spawned guest threads before tearing down PEB/memory/traps.
        std::vector<std::shared_ptr<NtThread>> threads_to_join;
        {
            std::lock_guard lock(threads_mutex_);
            threads_to_join.swap(threads_);
        }
        for (const auto& th : threads_to_join)
        {
            th->abortBeforeStart();
            th->join();
        }
        threads_to_join.clear();

        platform::detachGuestThread();
        platform::uninstallNativeTraps();
        g_active_runtime.store(nullptr, std::memory_order_release);
        dpc_enabled_ = false;

        {
            std::lock_guard lock(views_mutex_);
            section_views_.clear();
        }
        handles_.clear();
        ldr_.clear();
        std::memset(tls_array_, 0, sizeof(tls_array_));
        kusd_.shutdown();
        initialized_ = false;
    }

    MappedModule* WindowsRuntime::loadNtdll(const std::filesystem::path& ntdll_path, std::string* error)
    {
        auto* mod = loader_.loadModule(ntdll_path, {}, error);
        if (!mod)
        {
            return nullptr;
        }
        ntdll_base_va_ = mod->base_va;
        ntdll_syscall_count_ = syscalls_.registerFromNtdll(mod->parsed);
        ki_user_exception_dispatcher_va_ = loader_.resolveExport(*mod, "KiUserExceptionDispatcher");
        ki_user_inverted_function_table_va_ = loader_.resolveExport(*mod, "KiUserInvertedFunctionTable");
        if (ki_user_exception_dispatcher_va_ != 0)
        {
            AME_LOG_INFO("nt", "Resolved KiUserExceptionDispatcher=0x%llX KiUserInvertedFunctionTable=0x%llX",
                         static_cast<unsigned long long>(ki_user_exception_dispatcher_va_),
                         static_cast<unsigned long long>(ki_user_inverted_function_table_va_));
        }

        // Rewrite ntdll syscall stubs to call our dispatcher directly (DPC), before any guest code
        // runs. SUD stays armed as a watchdog: a guest `syscall` that still reaches the kernel means
        // an unpatched stub and is treated as a fatal error.
        if (platform::dpcAvailable())
        {
            const auto result = patchModuleSyscallStubs(
                memory_, mod->base_va, mod->parsed,
                reinterpret_cast<uint64_t>(platform::dpcTrampoline()));
            dpc_enabled_ = result.patched != 0;
        }
        registerModuleExceptionTable(*mod);
        return mod;
    }

    bool WindowsRuntime::bootstrapNtdll(uint64_t image_base_va) noexcept
    {
        if (!initialized_ || ntdll_base_va_ == 0 || !peb_storage_ || !platform::nativeExecAvailable())
        {
            return false;
        }
        auto* ntdll = loader_.findModule("ntdll.dll");
        if (!ntdll)
        {
            return false;
        }
        const uint64_t ldr_init_va = loader_.resolveExport(*ntdll, "LdrInitializeThunk");
        if (ldr_init_va == 0)
        {
            return false;
        }

        // LdrpInitializeProcess initializes PEB->Ldr, PEB->ProcessHeap, PEB->ProcessHeaps,
        // LdrpHashTable, RtlpFlsContext, KiUserInvertedFunctionTable, and LdrInitState itself.
        Peb64& p = peb_storage_->header;
        p.image_base_address = image_base_va;
        p.ldr = 0;
        p.process_heap = 0;
        p.number_of_heaps = 0;
        p.process_heaps = 0; // allocated by RtlCreateHeap

        AME_LOG_INFO("nt", "Invoking ntdll!LdrInitializeThunk=0x%llX (ntdll=0x%llX, image=0x%llX)",
                     static_cast<unsigned long long>(ldr_init_va),
                     static_cast<unsigned long long>(ntdll_base_va_),
                     static_cast<unsigned long long>(image_base_va));
        const bool ok = platform::callLdrInitializeThunk(ldr_init_va, ntdll_base_va_);
        AME_LOG_INFO("nt", "LdrInitializeThunk returned (PEB->Ldr=0x%llX, PEB->ProcessHeap=0x%llX)",
                     static_cast<unsigned long long>(p.ldr),
                     static_cast<unsigned long long>(p.process_heap));
        const bool success = ok && p.ldr != 0 && p.process_heap != 0;
        if (success)
        {
            ntdll_bootstrapped_ = true;
        }
        return success;
    }

    std::shared_ptr<NtThread> WindowsRuntime::createGuestThread(uint64_t start_routine, uint64_t start_argument,
                                                                    bool suspended)
    {
        if (!initialized_ || start_routine == 0 || !peb_storage_ || !teb_storage_)
        {
            return nullptr;
        }

        const uint64_t tid = next_tid_.fetch_add(4, std::memory_order_relaxed);
        const uint64_t pid = teb_storage_->header.unique_process;
        const uint64_t peb_va = reinterpret_cast<uint64_t>(&peb_storage_->header);

        auto thread_obj = std::make_shared<NtThread>(pid, tid, peb_va, suspended);

        std::thread os_thread([this, thread_obj, start_routine, start_argument]() {
            uint64_t stack_base = 0;
            uint64_t stack_limit = 0;
            if (!platform::getCurrentThreadStackBounds(stack_base, stack_limit))
            {
                volatile uint8_t stack_anchor = 0;
                const uint64_t sp_approx = reinterpret_cast<uint64_t>(&stack_anchor);
                stack_base = alignUp(sp_approx + 0x10000ULL, kPageSize);
                stack_limit = (sp_approx > 0x200000ULL) ? alignDown(sp_approx - 0x200000ULL, kPageSize) : 0;
            }
            thread_obj->teb().stack_base = stack_base;
            thread_obj->teb().stack_limit = stack_limit;

            std::vector<PeLoader::AlignedBlock> static_tls_blocks;
            loader_.initializeThreadStaticTls(thread_obj->tlsArray(), 64, static_tls_blocks);

            if (!platform::attachGuestThread(&thread_obj->teb()))
            {
                thread_obj->markExited(kStatusNoMemory);
                thread_obj->markOsThreadDone();
                return;
            }

            thread_obj->waitWhileSuspended();

            Ntstatus status = kStatusSuccess;
            if (!isTerminated() && !thread_obj->hasExited())
            {
                const uint64_t ret = platform::callGuestEntry(start_routine, start_argument, 0, 0, 0);
                status = static_cast<Ntstatus>(ret);
            }

            thread_obj->exitCurrentThread(status);
            syscalls::releaseThreadAlertState(*this, thread_obj->uniqueThread());
            platform::detachGuestThread();
            thread_obj->markOsThreadDone();
        });

        thread_obj->attachOsThread(std::move(os_thread));

        {
            std::lock_guard lock(threads_mutex_);
            // Periodically reap already-finished threads to prevent unbounded accumulation. Only threads whose
            // host thread has returned: a terminated thread can still be running, and joining it here would block
            // every thread creation behind threads_mutex_ until it returns.
            if (threads_.size() >= 64)
            {
                std::vector<std::shared_ptr<NtThread>> still_alive;
                still_alive.reserve(threads_.size());
                for (auto& th : threads_)
                {
                    if (th->osThreadDone())
                    {
                        th->join();
                    }
                    else
                    {
                        still_alive.push_back(std::move(th));
                    }
                }
                threads_.swap(still_alive);
            }
            threads_.push_back(thread_obj);
        }

        return thread_obj;
    }

    void WindowsRuntime::registerModuleExceptionTable(const MappedModule& mod) noexcept
    {
        // After ntdll!LdrInitializeThunk has run, ntdll owns LdrpInvertedFunctionTable (inside its read-only
        // .mrdata) and registers modules itself. Writing there from host context would fault; RtlLookupFunctionEntry
        // falls back to NtQueryVirtualMemory(MemoryImageInformation), which covers our own PeLoader-mapped modules.
        if (ki_user_inverted_function_table_va_ == 0 || ntdll_bootstrapped_)
        {
            return;
        }
        if (mod.parsed.directories.size() <= 3)
        {
            return;
        }
        const auto& exc_dir = mod.parsed.directories[3];
        if (exc_dir.rva == 0 || exc_dir.size == 0)
        {
            return;
        }

        std::lock_guard lock(exception_table_mutex_);
        auto* hdr = reinterpret_cast<InvertedFunctionTableHeader*>(ki_user_inverted_function_table_va_);
        auto* entries = reinterpret_cast<InvertedFunctionTableEntry*>(
            ki_user_inverted_function_table_va_ + sizeof(InvertedFunctionTableHeader));

        constexpr uint32_t kDefaultMaxEntries = 512;
        if (hdr->maximum_size == 0)
        {
            hdr->maximum_size = kDefaultMaxEntries;
        }
        const uint32_t max_entries = hdr->maximum_size;

        InvertedFunctionTableEntry entry{};
        entry.function_table = mod.base_va + exc_dir.rva;
        entry.image_base = mod.base_va;
        entry.size_of_image = static_cast<uint32_t>(mod.size);
        entry.size_of_table = exc_dir.size;

        // Entry 0 is reserved by ntdll for ntdll.dll itself (fast-path in RtlLookupFunctionEntry).
        if (mod.base_va == ntdll_base_va_)
        {
            entries[0] = entry;
            if (hdr->current_size == 0)
            {
                hdr->current_size = 1;
            }
            ++hdr->epoch;
            return;
        }

        // Ensure entry 0 exists so binary search over [1 .. current_size - 1] stays valid.
        if (hdr->current_size == 0)
        {
            hdr->current_size = 1;
        }

        // Skip if already present.
        for (uint32_t i = 1; i < hdr->current_size; ++i)
        {
            if (entries[i].image_base == entry.image_base)
            {
                entries[i] = entry;
                ++hdr->epoch;
                return;
            }
        }

        if (hdr->current_size >= max_entries)
        {
            hdr->overflow = 1;
            return;
        }

        // Insert into [1 .. current_size) sorted by image_base.
        uint32_t pos = 1;
        while (pos < hdr->current_size && entries[pos].image_base < entry.image_base)
        {
            ++pos;
        }
        for (uint32_t i = hdr->current_size; i > pos; --i)
        {
            entries[i] = entries[i - 1];
        }
        entries[pos] = entry;
        ++hdr->current_size;
        ++hdr->epoch;
    }

    void WindowsRuntime::cpuContextToWin64(const platform::CpuContext& src, Context64& dst) noexcept
    {
        std::memset(&dst, 0, sizeof(dst));
        dst.context_flags = kContextFull | kContextSegments;
        dst.mx_csr = src.mxcsr;
        dst.seg_cs = src.seg_cs;
        dst.seg_ds = src.seg_ds;
        dst.seg_es = src.seg_es;
        dst.seg_fs = src.seg_fs;
        dst.seg_gs = src.seg_gs;
        dst.seg_ss = src.seg_ss;
        dst.eflags = static_cast<uint32_t>(src.rflags);

        dst.rax = src.rax;
        dst.rcx = src.rcx;
        dst.rdx = src.rdx;
        dst.rbx = src.rbx;
        dst.rsp = src.rsp;
        dst.rbp = src.rbp;
        dst.rsi = src.rsi;
        dst.rdi = src.rdi;
        dst.r8 = src.r8;
        dst.r9 = src.r9;
        dst.r10 = src.r10;
        dst.r11 = src.r11;
        dst.r12 = src.r12;
        dst.r13 = src.r13;
        dst.r14 = src.r14;
        dst.r15 = src.r15;
        dst.rip = src.rip;

        dst.flt_save.control_word = src.fp_cw;
        dst.flt_save.status_word = src.fp_sw;
        dst.flt_save.mx_csr = src.mxcsr;
        dst.flt_save.mx_csr_mask = 0xFFFFu;
        if (src.has_fp_state)
        {
            static_assert(sizeof(dst.flt_save.xmm_registers) == sizeof(src.xmm));
            std::memcpy(dst.flt_save.xmm_registers, src.xmm, sizeof(src.xmm));
        }
    }

    void WindowsRuntime::win64ToCpuContext(const Context64& src, platform::CpuContext& dst) noexcept
    {
        const uint32_t flags = src.context_flags ? src.context_flags : kContextFull;
        if ((flags & (kContextControl & 0xFFFFu)) != 0)
        {
            dst.rip = src.rip;
            dst.rsp = src.rsp;
            dst.rflags = src.eflags;
        }
        if ((flags & (kContextInteger & 0xFFFFu)) != 0)
        {
            dst.rax = src.rax;
            dst.rcx = src.rcx;
            dst.rdx = src.rdx;
            dst.rbx = src.rbx;
            dst.rbp = src.rbp;
            dst.rsi = src.rsi;
            dst.rdi = src.rdi;
            dst.r8 = src.r8;
            dst.r9 = src.r9;
            dst.r10 = src.r10;
            dst.r11 = src.r11;
            dst.r12 = src.r12;
            dst.r13 = src.r13;
            dst.r14 = src.r14;
            dst.r15 = src.r15;
        }
        if ((flags & (kContextFloatingPoint & 0xFFFFu)) != 0)
        {
            dst.mxcsr = src.mx_csr ? src.mx_csr : src.flt_save.mx_csr;
            dst.fp_cw = src.flt_save.control_word ? src.flt_save.control_word : 0x037Fu;
            static_assert(sizeof(dst.xmm) == sizeof(src.flt_save.xmm_registers));
            std::memcpy(dst.xmm, src.flt_save.xmm_registers, sizeof(dst.xmm));
            dst.has_fp_state = true;
        }
    }

    bool WindowsRuntime::dispatchUserException(const ExceptionRecord64& rec, platform::CpuContext& ctx) noexcept
    {
        if (ki_user_exception_dispatcher_va_ == 0 || ctx.rsp < 0x1000)
        {
            return false;
        }
        if (static_cast<int>(log::minLevel()) <= static_cast<int>(log::Level::debug))
        {
            AME_LOG_DEBUG("nt", "First-chance exception 0x%08X at %s (info0=0x%llX info1=0x%llX)", rec.exception_code,
                          describeGuestAddress(ctx.rip).c_str(),
                          static_cast<unsigned long long>(rec.exception_information[0]),
                          static_cast<unsigned long long>(rec.exception_information[1]));
        }

        // Allocate a 16-byte aligned frame on the guest stack:
        //   [RSP + 0x000] = CONTEXT64 (0x4D0 bytes)
        //   [RSP + 0x4F0] = EXCEPTION_RECORD64 (0x98 bytes)
        //   [RSP + 0x590] = MACHINE_FRAME64 (0x28 bytes, unwound by KiUserExceptionDispatcher's UWOP_PUSH_MACHFRAME)
        // Extra headroom below original RSP also clears any SysV red zone near host boundaries.
        constexpr uint64_t kFrameSize = 0x640;
        const uint64_t frame_rsp = alignDown(ctx.rsp - kFrameSize, 16ULL);
        if (frame_rsp < 0x1000)
        {
            return false;
        }

        auto* dst_ctx = reinterpret_cast<Context64*>(frame_rsp);
        auto* dst_rec = reinterpret_cast<ExceptionRecord64*>(frame_rsp + kKiUserExceptionRecordOffset);
        auto* dst_mf = reinterpret_cast<MachineFrame64*>(frame_rsp + kKiUserMachineFrameOffset);

        cpuContextToWin64(ctx, *dst_ctx);
        *dst_rec = rec;
        dst_mf->rip = ctx.rip;
        dst_mf->seg_cs = ctx.seg_cs;
        dst_mf->eflags = ctx.rflags;
        dst_mf->rsp = ctx.rsp;
        dst_mf->seg_ss = ctx.seg_ss;

        ctx.rsp = frame_rsp;
        ctx.rip = ki_user_exception_dispatcher_va_;
        // Clear Direction Flag (bit 10) and Trap Flag (bit 8) before entering KiUserExceptionDispatcher.
        ctx.rflags &= ~(0x0500ULL);
        return true;
    }

    void WindowsRuntime::registerSectionView(uint64_t base, uint64_t size, std::shared_ptr<NtSection> section)
    {
        std::lock_guard lock(views_mutex_);
        section_views_[base] = SectionView{base, size, std::move(section)};
    }

    bool WindowsRuntime::unregisterSectionView(uint64_t address, uint64_t& out_base, uint64_t& out_size)
    {
        std::lock_guard lock(views_mutex_);
        auto it = section_views_.upper_bound(address);
        if (it == section_views_.begin())
        {
            return false;
        }
        --it;
        if (address < it->second.base || address >= it->second.base + it->second.size)
        {
            return false;
        }
        out_base = it->second.base;
        out_size = it->second.size;
        section_views_.erase(it);
        return true;
    }

    std::shared_ptr<NtSection> WindowsRuntime::findSectionView(uint64_t address, uint64_t& out_base,
                                                                   uint64_t& out_size) const
    {
        std::lock_guard lock(views_mutex_);
        auto it = section_views_.upper_bound(address);
        if (it == section_views_.begin())
        {
            return nullptr;
        }
        --it;
        if (address < it->second.base || address >= it->second.base + it->second.size)
        {
            return nullptr;
        }
        out_base = it->second.base;
        out_size = it->second.size;
        return it->second.section;
    }

    std::shared_ptr<NtThread> WindowsRuntime::findThread(uint64_t unique_thread) const
    {
        std::lock_guard lock(threads_mutex_);
        for (const auto& th : threads_)
        {
            if (th->uniqueThread() == unique_thread && !th->hasExited())
            {
                return th;
            }
        }
        return nullptr;
    }

    namespace
    {
        // First module in ntdll's load-order list for which `match(entry)` holds.
        template <typename Fn>
        const LdrDataTableEntry64* findGuestModule(const Peb64& peb, Fn&& match)
        {
            const auto* ldr = reinterpret_cast<const PebLdrData64*>(peb.ldr);
            if (!ldr)
            {
                return nullptr;
            }
            const uint64_t head = reinterpret_cast<uint64_t>(&ldr->in_load_order_module_list);
            for (uint64_t link = ldr->in_load_order_module_list.flink; link != 0 && link != head;
                 link = reinterpret_cast<const ListEntry64*>(link)->flink)
            {
                // in_load_order_links is the first member, so the link is the entry.
                const auto* entry = reinterpret_cast<const LdrDataTableEntry64*>(link);
                if (match(*entry))
                {
                    return entry;
                }
            }
            return nullptr;
        }
    } // namespace

    uint64_t WindowsRuntime::findGuestExport(std::string_view module_name, std::string_view symbol) noexcept
    {
        auto iequals = [](std::string_view a, std::string_view b) {
            return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
                       return std::tolower(static_cast<unsigned char>(x)) == std::tolower(static_cast<unsigned char>(y));
                   });
        };
        const auto* mod = findGuestModule(peb(), [&](const LdrDataTableEntry64& e) {
            const auto name = Vfs::readUnicodeString(&e.base_dll_name);
            return name && iequals(*name, module_name);
        });
        return mod ? pe::findMappedExport(mod->dll_base, symbol) : 0;
    }

    uint64_t WindowsRuntime::guestModuleBase(uint64_t address) noexcept
    {
        const auto* mod = findGuestModule(peb(), [&](const LdrDataTableEntry64& e) {
            return address >= e.dll_base && address < e.dll_base + e.size_of_image;
        });
        return mod ? mod->dll_base : 0;
    }

    std::string WindowsRuntime::describeGuestAddress(uint64_t address) noexcept
    {
        const auto* mod = findGuestModule(peb(), [&](const LdrDataTableEntry64& e) {
            return address >= e.dll_base && address < e.dll_base + e.size_of_image;
        });
        const auto name = mod ? Vfs::readUnicodeString(&mod->base_dll_name) : std::nullopt;
        char text[160];
        if (name)
        {
            std::snprintf(text, sizeof(text), "%s+0x%llX", name->c_str(),
                          static_cast<unsigned long long>(address - mod->dll_base));
        }
        else
        {
            std::snprintf(text, sizeof(text), "0x%llX", static_cast<unsigned long long>(address));
        }
        return text;
    }

    void WindowsRuntime::markTerminated(Ntstatus exit_status) noexcept
    {
        exit_status_.store(exit_status, std::memory_order_release);
        terminated_.store(true, std::memory_order_release);
    }

    uint64_t WindowsRuntime::executeEntry(uint64_t entry_va, uint64_t arg0, uint64_t arg1, uint64_t arg2,
                                            uint64_t arg3) noexcept
    {
        return platform::callGuestEntry(entry_va, arg0, arg1, arg2, arg3);
    }

    int64_t WindowsRuntime::onNativeSyscall(platform::SyscallFrame& frame, void* user_data)
    {
        auto* self = static_cast<WindowsRuntime*>(user_data);
        if (self->dpc_enabled_)
        {
            // Every legitimate ntdll Nt*/Zw* stub has been rewritten to call dispatchDirectSyscall
            // directly, so a syscall reaching the kernel means a stub we did not patch (or inline
            // guest syscall code). Executing it would corrupt host state, so fail loudly.
            AME_LOG_ERROR("nt", "Uncaught native syscall SSN=0x%X at RIP=0x%llX: ntdll stub was not DPC-patched",
                          static_cast<unsigned>(frame.rax), static_cast<unsigned long long>(frame.rip));
            log::flushForCrash();
            std::_Exit(70);
        }
        self->kusd_.refresh();
        return static_cast<int64_t>(self->syscalls_.dispatch(*self, frame));
    }

    Ntstatus WindowsRuntime::dispatchDirectSyscall(platform::SyscallFrame& frame) noexcept
    {
        kusd_.refresh();
        return syscalls_.dispatch(*this, frame);
    }

    bool WindowsRuntime::onNativeFault(const platform::FaultInfo& info, platform::CpuContext& ctx, void* user_data)
    {
        auto* self = static_cast<WindowsRuntime*>(user_data);
        if (!self || !info.in_guest || self->ki_user_exception_dispatcher_va_ == 0)
        {
            AME_LOG_ERROR("nt", "Guest fault sig=%u RIP=0x%llX addr=0x%llX write=%d in_guest=%d", info.signal_or_code,
                          static_cast<unsigned long long>(info.rip),
                          static_cast<unsigned long long>(info.fault_address), info.is_write ? 1 : 0,
                          info.in_guest ? 1 : 0);
            return false;
        }

        // __fastfail (int 0x29) is a #GP on Linux. Windows raises STATUS_STACK_BUFFER_OVERRUN with the code in
        // RCX straight to second chance, so no guest handler runs and the process dies.
        if (info.kind == platform::FaultKind::access_violation && info.fault_address == 0)
        {
            uint8_t insn[2]{};
            MemoryBasicInformation mbi{};
            if (self->memory_.query(info.rip, mbi) == kStatusSuccess && mbi.state == kMemCommit &&
                info.rip + sizeof(insn) <= mbi.base_address + mbi.region_size)
            {
                std::memcpy(insn, reinterpret_cast<const void*>(info.rip), sizeof(insn));
            }
            if (insn[0] == 0xCD && insn[1] == 0x29)
            {
                AME_LOG_ERROR("nt", "__fastfail(%llu) at %s: terminating with STATUS_STACK_BUFFER_OVERRUN",
                              static_cast<unsigned long long>(ctx.rcx), self->describeGuestAddress(info.rip).c_str());
                self->markTerminated(kStatusStackBufferOverrun);
                log::flushForCrash();
                std::_Exit(1);
            }
        }

        ExceptionRecord64 rec{};
        rec.exception_address = info.rip;

        switch (info.kind)
        {
        case platform::FaultKind::access_violation:
            rec.exception_code = static_cast<uint32_t>(kStatusAccessViolation);
            rec.number_parameters = 2;
            rec.exception_information[0] = info.is_exec ? 8ULL : (info.is_write ? 1ULL : 0ULL);
            rec.exception_information[1] = info.fault_address;
            break;
        case platform::FaultKind::illegal_instruction:
            rec.exception_code = static_cast<uint32_t>(kStatusIllegalInstruction);
            break;
        case platform::FaultKind::divide_by_zero:
            rec.exception_code = static_cast<uint32_t>(kStatusIntegerDivideByZero);
            break;
        case platform::FaultKind::integer_overflow:
            rec.exception_code = static_cast<uint32_t>(kStatusIntegerOverflow);
            break;
        case platform::FaultKind::float_error:
            rec.exception_code = static_cast<uint32_t>(kStatusFloatInvalidOperation);
            break;
        case platform::FaultKind::breakpoint:
            rec.exception_code = static_cast<uint32_t>(kStatusBreakpoint);
            // Linux SIGTRAP delivers RIP after the 1-byte INT3 (0xCC); Windows reports the INT3 address.
            if (ctx.rip > 0)
            {
                --ctx.rip;
                rec.exception_address = ctx.rip;
            }
            break;
        case platform::FaultKind::single_step:
            rec.exception_code = static_cast<uint32_t>(kStatusSingleStep);
            break;
        case platform::FaultKind::datatype_misalignment:
            rec.exception_code = static_cast<uint32_t>(kStatusDatatypeMisalignment);
            break;
        default:
            return false;
        }

        if (info.rip >= self->ntdll_base_va_ && info.rip < self->ntdll_base_va_ + 0x300000ULL)
        {
            AME_LOG_WARN("nt", "First-chance fault in ntdll RIP=0x%llX addr=0x%llX write=%d",
                         static_cast<unsigned long long>(info.rip),
                         static_cast<unsigned long long>(info.fault_address), info.is_write ? 1 : 0);
        }
        return self->dispatchUserException(rec, ctx);
    }

    // SysV entry point called from the hand-written DPC trampoline (platform/native_exec_linux.cpp).
    // C linkage: the stub patch jumps to `ame_dpc_trampoline`, which calls this symbol directly.
    // Returns 0 for a normal syscall return (NTSTATUS already stored in frame->rax) or 1 if a handler
    // requested a full context switch (NtContinue / NtRaiseException), in which case the trampoline
    // resumes the target context via iretq.
    extern "C" int64_t ame_dpc_bridge(platform::SyscallFrame* frame) noexcept
    {
        platform::SudAllowScope allow{};
        auto* rt = g_active_runtime.load(std::memory_order_acquire);
        if (rt == nullptr || frame == nullptr)
        {
            log::flushForCrash();
            std::_Exit(71);
        }
        const Ntstatus status = rt->dispatchDirectSyscall(*frame);
        if (frame->restore_full_context)
        {
            return 1;
        }
        frame->rax = static_cast<uint64_t>(status);
        return 0;
    }
} // namespace ame::nt
