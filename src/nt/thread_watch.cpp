#include "nt/thread_watch.hpp"
#include "common/log.hpp"
#include "common/pe_structs.hpp"
#include "nt/handle_table.hpp"
#include "nt/nt_types.hpp"
#include "nt/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ame::nt::thread_watch
{
    namespace
    {
        struct Record
        {
            std::mutex mutex{};
            uint64_t tid{};
            uint64_t stack_base{};
            const char* syscall{nullptr};
            const platform::SyscallFrame* frame{nullptr};
            std::chrono::steady_clock::time_point since{};
            std::unordered_map<const char*, uint64_t> counts{};
        };

        unsigned periodSeconds() noexcept
        {
            static const unsigned period = [] {
                const char* v = std::getenv("AME_THREAD_DUMP");
                return v ? static_cast<unsigned>(std::strtoul(v, nullptr, 10)) : 0u;
            }();
            return period;
        }

        std::mutex& registryMutex()
        {
            static std::mutex m;
            return m;
        }

        std::vector<std::shared_ptr<Record>>& registry()
        {
            static std::vector<std::shared_ptr<Record>> r;
            return r;
        }

        Record& self()
        {
            thread_local std::shared_ptr<Record> rec = [] {
                auto r = std::make_shared<Record>();
                std::lock_guard lock(registryMutex());
                registry().push_back(r);
                return r;
            }();
            return *rec;
        }

        const char* typeName(ObjectType t) noexcept
        {
            switch (t)
            {
                case ObjectType::file: return "file";
                case ObjectType::event: return "event";
                case ObjectType::mutant: return "mutant";
                case ObjectType::semaphore: return "semaphore";
                case ObjectType::section: return "section";
                case ObjectType::thread: return "thread";
                case ObjectType::key: return "key";
                case ObjectType::directory: return "directory";
                case ObjectType::symlink: return "symlink";
                case ObjectType::token: return "token";
                case ObjectType::wait_completion_packet: return "wait_completion_packet";
            }
            return "?";
        }

        std::string describeHandle(WindowsRuntime& rt, uint64_t handle)
        {
            char text[160];
            auto obj = rt.handles().lookup(handle);
            if (!obj)
            {
                std::snprintf(text, sizeof(text), "0x%llX(?)", static_cast<unsigned long long>(handle));
                return text;
            }
            std::snprintf(text, sizeof(text), "0x%llX(%s%s%s)", static_cast<unsigned long long>(handle),
                          typeName(obj->type()), obj->name().empty() ? "" : " ", obj->name().c_str());
            return text;
        }

        std::string describeWait(WindowsRuntime& rt, const char* syscall, const platform::SyscallFrame& f)
        {
            const std::string_view name = syscall;
            if (name == "NtWaitForSingleObject")
            {
                return describeHandle(rt, f.arg(0));
            }
            if (name == "NtWaitForMultipleObjects")
            {
                const uint32_t count = static_cast<uint32_t>(f.arg(0));
                const auto* handles = reinterpret_cast<const uint64_t*>(f.arg(1));
                std::string out = f.arg(2) == 0 ? "all:" : "any:";
                for (uint32_t i = 0; handles && i < std::min(count, 8u); ++i)
                {
                    out += ' ';
                    out += describeHandle(rt, handles[i]);
                }
                return out;
            }
            char text[96];
            std::snprintf(text, sizeof(text), "args 0x%llX 0x%llX 0x%llX", static_cast<unsigned long long>(f.arg(0)),
                          static_cast<unsigned long long>(f.arg(1)), static_cast<unsigned long long>(f.arg(2)));
            return text;
        }

        template <typename T>
        T readGuest(uint64_t va) noexcept
        {
            T value{};
            std::memcpy(&value, reinterpret_cast<const void*>(va), sizeof(value));
            return value;
        }

        const pe::ImageRuntimeFunctionEntry* findFunctionEntry(uint64_t base, uint64_t rip) noexcept
        {
            const auto dos = readGuest<pe::ImageDosHeader>(base);
            const auto* nt = reinterpret_cast<const pe::ImageNtHeaders64*>(base + dos.e_lfanew);
            if (nt->optional_header.number_of_rva_and_sizes <= pe::kImageDirectoryEntryException)
            {
                return nullptr;
            }
            const auto dir = nt->optional_header.data_directory[pe::kImageDirectoryEntryException];
            const auto* first = reinterpret_cast<const pe::ImageRuntimeFunctionEntry*>(base + dir.virtual_address);
            const auto* last = first + dir.size / sizeof(pe::ImageRuntimeFunctionEntry);
            const uint32_t rva = static_cast<uint32_t>(rip - base);
            const auto* it = std::upper_bound(first, last, rva, [](uint32_t v, const pe::ImageRuntimeFunctionEntry& e) {
                return v < e.begin_address;
            });
            if (it == first || rva >= (it - 1)->end_address)
            {
                return nullptr;
            }
            return it - 1;
        }

        // One step of the x64 table-based unwind (the documented UNWIND_INFO / UNWIND_CODE semantics). `regs` uses
        // the Win64 register numbering (0 rax ... 4 rsp, 5 rbp ... 15 r15). Functions without .pdata are leaves.
        // Stack reads outside [stack_lo, stack_hi) end the walk instead of faulting on a corrupt frame.
        bool unwindStep(WindowsRuntime& rt, uint64_t& rip, uint64_t (&regs)[16], uint64_t stack_lo,
                         uint64_t stack_hi) noexcept
        {
            uint64_t& rsp = regs[4];
            bool in_range = true;
            auto read_stack = [&](uint64_t va) -> uint64_t {
                if (va < stack_lo || va + 8 > stack_hi)
                {
                    in_range = false;
                    return 0;
                }
                return readGuest<uint64_t>(va);
            };
            const uint64_t base = rt.guestModuleBase(rip);
            if (base == 0)
            {
                return false;
            }
            const auto* entry = findFunctionEntry(base, rip);
            const uint64_t offset_in_func = entry ? rip - (base + entry->begin_address) : 0;
            // Only the primary entry's prolog can be partially executed; chained entries' prologs ran in full.
            bool primary = true;
            while (entry)
            {
                const uint64_t info_va = base + entry->unwind_info_address;
                const auto info = readGuest<pe::UnwindInfoHeader>(info_va);
                const auto* codes = reinterpret_cast<const uint16_t*>(info_va + sizeof(info));
                const uint8_t frame_reg = info.frame_register_and_offset & 0xF;
                const uint64_t frame_off = static_cast<uint64_t>(info.frame_register_and_offset >> 4) * 16;
                const uint64_t frame_base = frame_reg != 0 ? regs[frame_reg] - frame_off : rsp;
                for (uint32_t i = 0; i < info.count_of_codes;)
                {
                    const uint8_t code_offset = static_cast<uint8_t>(codes[i] & 0xFF);
                    const uint8_t op = static_cast<uint8_t>((codes[i] >> 8) & 0xF);
                    const uint8_t op_info = static_cast<uint8_t>(codes[i] >> 12);
                    uint32_t slots = 1;
                    switch (op)
                    {
                        case 1: slots = op_info == 0 ? 2 : 3; break;
                        case 4: case 6: case 8: slots = 2; break;
                        case 5: case 7: case 9: slots = 3; break;
                        default: break;
                    }
                    if (!primary || code_offset <= offset_in_func)
                    {
                        switch (op)
                        {
                            case 0: // UWOP_PUSH_NONVOL
                                regs[op_info] = read_stack(rsp);
                                rsp += 8;
                                break;
                            case 1: // UWOP_ALLOC_LARGE
                                rsp += op_info == 0 ? codes[i + 1] * 8ull
                                                    : codes[i + 1] | (static_cast<uint64_t>(codes[i + 2]) << 16);
                                break;
                            case 2: // UWOP_ALLOC_SMALL
                                rsp += op_info * 8ull + 8;
                                break;
                            case 3: // UWOP_SET_FPREG
                                rsp = regs[frame_reg] - frame_off;
                                break;
                            case 4: // UWOP_SAVE_NONVOL
                                regs[op_info] = read_stack(frame_base + codes[i + 1] * 8ull);
                                break;
                            case 5: // UWOP_SAVE_NONVOL_FAR
                                regs[op_info] = read_stack(
                                    frame_base + (codes[i + 1] | (static_cast<uint64_t>(codes[i + 2]) << 16)));
                                break;
                            case 10: // UWOP_PUSH_MACHFRAME
                                rip = read_stack(rsp + (op_info ? 8 : 0));
                                rsp = read_stack(rsp + (op_info ? 32 : 24));
                                return in_range;
                            default: // XMM saves and epilog markers do not move integer state
                                break;
                        }
                    }
                    i += slots;
                }
                if (((info.version_and_flags >> 3) & pe::kUnwFlagChainInfo) == 0)
                {
                    break;
                }
                primary = false;
                const uint64_t chained = info_va + sizeof(info) + ((info.count_of_codes + 1u) & ~1u) * 2u;
                entry = reinterpret_cast<const pe::ImageRuntimeFunctionEntry*>(chained);
            }
            rip = read_stack(rsp);
            rsp += 8;
            return in_range && rip != 0;
        }

        std::string unwindStack(WindowsRuntime& rt, const platform::SyscallFrame& f, uint64_t stack_base)
        {
            uint64_t regs[16] = {f.rax, f.rcx, f.rdx, f.rbx, f.rsp, f.rbp, f.rsi, f.rdi,
                                 f.r8,  f.r9,  f.r10, f.r11, f.r12, f.r13, f.r14, f.r15};
            // The DPC trampoline is entered by a jmp from the ntdll stub: frame.rip is the return address the
            // guest rsp still points at.
            regs[4] += 8;
            return unwindGuestStack(rt, f.rip, regs, stack_base);
        }

        void dump(WindowsRuntime& rt)
        {
            std::vector<std::shared_ptr<Record>> records;
            {
                std::lock_guard lock(registryMutex());
                records = registry();
            }
            static const auto first = std::chrono::steady_clock::now();
            const auto now = std::chrono::steady_clock::now();
            AME_LOG_INFO("watch", "---- %zu guest threads, %.0f s after the first dump ----", records.size(),
                         std::chrono::duration<double>(now - first).count());
            for (const auto& r : records)
            {
                std::lock_guard lock(r->mutex);
                std::vector<std::pair<const char*, uint64_t>> counts(r->counts.begin(), r->counts.end());
                std::sort(counts.begin(), counts.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
                std::string top;
                for (size_t i = 0; i < std::min<size_t>(counts.size(), 5); ++i)
                {
                    top += ' ';
                    top += counts[i].first;
                    top += '=';
                    top += std::to_string(counts[i].second);
                }
                r->counts.clear();
                if (!r->frame)
                {
                    AME_LOG_INFO("watch", "tid %llu running; syscalls:%s", static_cast<unsigned long long>(r->tid),
                                 top.c_str());
                    continue;
                }
                const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - r->since).count();
                AME_LOG_INFO("watch", "tid %llu in %s for %lld ms [%s]; syscalls:%s",
                             static_cast<unsigned long long>(r->tid), r->syscall, static_cast<long long>(ms),
                             describeWait(rt, r->syscall, *r->frame).c_str(), top.c_str());
                const std::string line = unwindStack(rt, *r->frame, r->stack_base);
                AME_LOG_INFO("watch", "  stack:%s", line.c_str());
            }
        }
    } // namespace

    std::string unwindGuestStack(WindowsRuntime& rt, uint64_t rip, const uint64_t (&start_regs)[16],
                                   uint64_t stack_base)
    {
        uint64_t regs[16];
        std::copy(std::begin(start_regs), std::end(start_regs), regs);
        // Without a known stack base, only the first 64 KiB above rsp are trusted to be mapped.
        const uint64_t stack_lo = regs[4];
        const uint64_t stack_hi = stack_base > stack_lo ? stack_base : stack_lo + 0x10000;
        std::string out;
        for (int depth = 0; depth < 32; ++depth)
        {
            out += ' ';
            out += rt.describeGuestAddress(rip);
            const uint64_t prev_rsp = regs[4];
            if (!unwindStep(rt, rip, regs, stack_lo, stack_hi) || regs[4] <= prev_rsp || regs[4] >= stack_hi)
            {
                break;
            }
        }
        return out;
    }

    bool enabled() noexcept
    {
        return periodSeconds() != 0;
    }

    void enter(const char* syscall, const platform::SyscallFrame& frame) noexcept
    {
        Record& r = self();
        std::lock_guard lock(r.mutex);
        if (r.tid == 0)
        {
            if (const auto* teb = static_cast<const Teb64*>(platform::readGuestGsBase()))
            {
                r.tid = teb->unique_thread;
                r.stack_base = teb->stack_base;
            }
        }
        r.syscall = syscall;
        r.frame = &frame;
        r.since = std::chrono::steady_clock::now();
        ++r.counts[syscall];
    }

    void leave() noexcept
    {
        Record& r = self();
        std::lock_guard lock(r.mutex);
        r.frame = nullptr;
    }

    void start(WindowsRuntime& rt)
    {
        const unsigned period = periodSeconds();
        if (period == 0)
        {
            return;
        }
        std::thread([&rt, period] {
            for (;;)
            {
                std::this_thread::sleep_for(std::chrono::seconds(period));
                dump(rt);
            }
        }).detach();
    }
} // namespace ame::nt::thread_watch
