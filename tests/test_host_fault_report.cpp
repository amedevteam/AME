// A host-code fault under the runtime's fault handler is reported with the faulting module and offset, the thread,
// and a host backtrace that reaches the caller of the faulting function. Log lines still queued when the fault
// happens come out before the report.

#include "common/log.hpp"
#include "platform/native_exec.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <dlfcn.h>
#include <string>
#include <string_view>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

namespace
{
    // Enough lines to fill the pipe, which is not read until the probe has faulted: most are still queued then.
    constexpr unsigned kQueuedLines = 50000;

    const volatile uint8_t* volatile g_null = nullptr;
    volatile uint32_t g_sink = 0;

    extern "C" __attribute__((noinline)) uint32_t ameTestFaultAt43()
    {
        // A field at +0x43 of a null pointer, as the crash this report was made for.
        return g_null[0x43];
    }

    extern "C" __attribute__((noinline)) void ameTestFaultCaller()
    {
        g_sink = ameTestFaultAt43() + 1u;
        g_sink = g_sink + 1u;
    }

    bool refuseFault(const ame::platform::FaultInfo&, ame::platform::CpuContext&, void*)
    {
        return false;
    }

    struct ModuleOffset
    {
        std::string module;
        uint64_t offset{0};
    };

    ModuleOffset locate(const void* fn)
    {
        Dl_info info{};
        if (dladdr(fn, &info) == 0 || info.dli_fname == nullptr)
        {
            return {};
        }
        const char* slash = std::strrchr(info.dli_fname, '/');
        std::string name = slash != nullptr ? slash + 1 : info.dli_fname;
        if (name.empty())
        {
            name = "(main)";
        }
        return {name, reinterpret_cast<uint64_t>(fn) - reinterpret_cast<uint64_t>(info.dli_fbase)};
    }

    // Offsets "<module>+0x<hex>" that follow `after` in `text`.
    bool findOffsetIn(std::string_view text, std::string_view module, uint64_t lo, uint64_t hi)
    {
        const std::string needle = std::string(module) + "+0x";
        for (size_t at = text.find(needle); at != std::string_view::npos; at = text.find(needle, at + 1))
        {
            const uint64_t off = std::strtoull(std::string(text.substr(at + needle.size(), 16)).c_str(), nullptr, 16);
            if (off >= lo && off < hi)
            {
                return true;
            }
        }
        return false;
    }

    int fail(const char* what, const std::string& log)
    {
        std::fprintf(stderr, "[FAIL] %s\n--- child log ---\n%s\n", what, log.c_str());
        return 1;
    }
} // namespace

int main()
{
    int fds[2];
    if (pipe(fds) != 0)
    {
        std::perror("pipe");
        return 1;
    }
    const pid_t pid = fork();
    if (pid < 0)
    {
        std::perror("fork");
        return 1;
    }
    if (pid == 0)
    {
        close(fds[0]);
        dup2(fds[1], STDERR_FILENO);
        prctl(PR_SET_NAME, "fault-probe", 0, 0, 0);
        if (!ame::platform::installNativeTraps(nullptr, refuseFault, nullptr))
        {
            _exit(3);
        }
        for (unsigned i = 0; i < kQueuedLines; ++i)
        {
            AME_LOG_INFO("probe", "queued %u", i);
        }
        ameTestFaultCaller();
        _exit(4);
    }
    close(fds[1]);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    std::string log;
    char buf[4096];
    for (ssize_t n; (n = read(fds[0], buf, sizeof(buf))) > 0;)
    {
        log.append(buf, static_cast<size_t>(n));
    }
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFSIGNALED(status) || WTERMSIG(status) != SIGSEGV)
    {
        return fail("the probe did not die of SIGSEGV", log);
    }

    const ModuleOffset fault_fn = locate(reinterpret_cast<const void*>(&ameTestFaultAt43));
    const ModuleOffset caller_fn = locate(reinterpret_cast<const void*>(&ameTestFaultCaller));
    if (fault_fn.module.empty())
    {
        return fail("dladdr does not know the test binary", log);
    }
    const size_t line = log.find("Unhandled fault sig=11");
    if (line == std::string::npos || log.find("addr=0x43", line) == std::string::npos ||
        log.find("'fault-probe'", line) == std::string::npos)
    {
        return fail("no fault line with the address and the thread name", log);
    }
    unsigned queued = 0;
    for (size_t at = log.find("[INF][probe] queued "); at != std::string::npos && at < line;
         at = log.find("[INF][probe] queued ", at + 1))
    {
        if (std::strtoul(log.c_str() + at + 20, nullptr, 10) != queued)
        {
            break;
        }
        ++queued;
    }
    if (queued != kQueuedLines)
    {
        return fail("the lines logged before the fault are not all written, in order, before the report", log);
    }
    const std::string_view first_line =
        std::string_view(log).substr(line, log.find('\n', line) == std::string::npos ? std::string::npos
                                                                                       : log.find('\n', line) - line);
    // The faulting load sits within the first few dozen bytes of the function.
    if (!findOffsetIn(first_line, fault_fn.module, fault_fn.offset, fault_fn.offset + 0x40))
    {
        return fail("the fault line does not name the faulting function's module and offset", log);
    }
    const std::string_view frames = std::string_view(log).substr(line);
    if (frames.find("  #0 ") == std::string_view::npos ||
        !findOffsetIn(frames, caller_fn.module, caller_fn.offset, caller_fn.offset + 0x80))
    {
        return fail("the backtrace does not reach the caller of the faulting function", log);
    }
    std::printf("[PASS] host fault report names %s+0x%llX and its caller\n", fault_fn.module.c_str(),
                static_cast<unsigned long long>(fault_fn.offset));
    return 0;
}
