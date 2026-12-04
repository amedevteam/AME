// common/log: the queued logger keeps the process's order and the line format, accounts for lines dropped when its
// queue is full, writes everything on a normal exit and on _Exit after flush(), and on abort() and std::terminate
// writes what was still queued before the process dies. AME_LOG_SYNC=1 writes lines directly. Each case runs in a
// forked child whose stderr is a pipe; this process never logs, so every child starts with a fresh logger.

#include "check.hpp"
#include "common/config.hpp"
#include "common/log.hpp"

#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace
{
    struct ChildRun
    {
        int status{0};
        std::string out;     // the child's stderr
        std::string control; // what the child wrote to its control pipe
    };

    // Runs `body(control_fd)` in a child with stderr on a pipe. The child's stderr is read only after `read_delay`
    // (so the writer thread fills the pipe and lines stay queued) or, with `wait_control`, after the child's first
    // control byte.
    ChildRun runChild(const std::function<void(int)>& body, std::chrono::milliseconds read_delay, bool wait_control)
    {
        int err[2];
        int ctl[2];
        ChildRun run;
        if (pipe(err) != 0 || pipe(ctl) != 0)
        {
            std::perror("pipe");
            run.status = -1;
            return run;
        }
        std::fflush(nullptr);
        const pid_t pid = fork();
        if (pid == 0)
        {
            close(err[0]);
            close(ctl[0]);
            dup2(err[1], STDERR_FILENO);
            close(err[1]);
            body(ctl[1]);
            std::exit(0);
        }
        close(err[1]);
        close(ctl[1]);
        if (wait_control)
        {
            char c = 0;
            if (read(ctl[0], &c, 1) == 1)
            {
                run.control.push_back(c);
            }
        }
        std::this_thread::sleep_for(read_delay);
        char buf[65536];
        pollfd fds[2] = {{err[0], POLLIN, 0}, {ctl[0], POLLIN, 0}};
        for (int open = 2; open > 0;)
        {
            if (poll(fds, 2, -1) < 0)
            {
                break;
            }
            for (int i = 0; i < 2; ++i)
            {
                if (fds[i].fd < 0 || fds[i].revents == 0)
                {
                    continue;
                }
                const ssize_t n = read(fds[i].fd, buf, sizeof(buf));
                if (n <= 0)
                {
                    close(fds[i].fd);
                    fds[i].fd = -1;
                    --open;
                    continue;
                }
                (i == 0 ? run.out : run.control).append(buf, static_cast<size_t>(n));
            }
        }
        waitpid(pid, &run.status, 0);
        return run;
    }

    void sendControl(int fd, const std::string& text)
    {
        [[maybe_unused]] const ssize_t n = write(fd, text.data(), text.size());
    }

    std::vector<std::string_view> splitLines(std::string_view text)
    {
        std::vector<std::string_view> lines;
        for (size_t at = 0; at < text.size();)
        {
            const size_t end = text.find('\n', at);
            if (end == std::string_view::npos)
            {
                lines.push_back(text.substr(at));
                break;
            }
            lines.push_back(text.substr(at, end - at));
            at = end + 1;
        }
        return lines;
    }

    // "[INF][order] seq <n>" lines, in output order.
    std::vector<uint64_t> sequence(std::string_view out, std::string_view prefix)
    {
        std::vector<uint64_t> seq;
        for (std::string_view line : splitLines(out))
        {
            if (line.starts_with(prefix))
            {
                seq.push_back(std::strtoull(std::string(line.substr(prefix.size())).c_str(), nullptr, 10));
            }
        }
        return seq;
    }

    bool isRange(const std::vector<uint64_t>& seq, uint64_t n)
    {
        if (seq.size() != n)
        {
            return false;
        }
        for (uint64_t i = 0; i < n; ++i)
        {
            if (seq[i] != i)
            {
                return false;
            }
        }
        return true;
    }

    // Lines logged by 8 threads under one mutex come out in the order they were logged, whole and byte-identical to
    // the old fprintf format; a normal exit writes them all.
    void testOrderAndExit()
    {
        constexpr uint64_t kLines = 200000;
        const ChildRun run = runChild(
            [](int) {
                std::mutex order;
                uint64_t next = 0;
                std::vector<std::thread> threads;
                for (int t = 0; t < 8; ++t)
                {
                    threads.emplace_back([&] {
                        for (;;)
                        {
                            std::lock_guard lock(order);
                            if (next == kLines)
                            {
                                return;
                            }
                            AME_LOG_INFO("order", "seq %llu", static_cast<unsigned long long>(next++));
                        }
                    });
                }
                for (auto& t : threads)
                {
                    t.join();
                }
                AME_LOG_WARN("fmt", "%s %d %5.2f|%-4s|", "text", -42, 3.14159, "ab");
                AME_LOG_ERROR("long", "%s", std::string(3000, 'x').c_str());
                AME_LOG_DEBUG("hidden", "below the level");
                std::exit(ame::log::detail::queueCounters().queued_lines >= kLines ? 0 : 5);
            },
            std::chrono::milliseconds(0), false);
        CHECK(WIFEXITED(run.status) && WEXITSTATUS(run.status) == 0);
        CHECK(isRange(sequence(run.out, "[INF][order] seq "), kLines));
        CHECK(run.out.find("\n[WRN][fmt] text -42  3.14|ab  |\n") != std::string::npos);
        CHECK(run.out.find("\n[ERR][long] " + std::string(3000, 'x') + "\n") != std::string::npos);
        CHECK(run.out.find("hidden") == std::string::npos);
        CHECK(run.out.find("[WRN][log] dropped") == std::string::npos);
        CHECK(!run.out.empty() && run.out.back() == '\n');
    }

    // With the queue limited to 1 MiB and nobody reading the pipe, a burst drops lines and counts them; the count
    // comes out as one line where the lines went missing. An ERROR line waits for room instead of being dropped.
    void testDrops()
    {
        constexpr uint64_t kLines = 200000;
        const ChildRun run = runChild(
            [](int ctl) {
                AME_LOG_INFO("drop", "start");
                ame::log::detail::setQueueLimit(size_t{1} << 20);
                for (uint64_t i = 0; i < kLines; ++i)
                {
                    AME_LOG_INFO("drop", "seq %llu padding-padding-padding-padding", static_cast<unsigned long long>(i));
                }
                const auto counters = ame::log::detail::queueCounters();
                sendControl(ctl, "+" + std::to_string(counters.dropped_lines) + "\n");
                AME_LOG_ERROR("drop", "kept");
            },
            std::chrono::milliseconds(100), true);
        CHECK(WIFEXITED(run.status) && WEXITSTATUS(run.status) == 0);
        const uint64_t dropped = std::strtoull(run.control.c_str() + 1, nullptr, 10);
        CHECK(dropped > 0 && dropped < kLines);
        const std::vector<uint64_t> seq = sequence(run.out, "[INF][drop] seq ");
        CHECK(seq.size() + dropped == kLines);
        for (size_t i = 1; i < seq.size(); ++i)
        {
            CHECK(seq[i] > seq[i - 1]);
        }
        // Each gap is counted by a line right before the next line that was kept.
        uint64_t noted = 0;
        uint64_t expect = 0;
        bool gap_unnoted = false;
        for (std::string_view line : splitLines(run.out))
        {
            constexpr std::string_view kNote = "[WRN][log] dropped ";
            constexpr std::string_view kSeq = "[INF][drop] seq ";
            if (line.starts_with(kNote))
            {
                CHECK(line.ends_with(" lines: the log queue was full (1 MiB)"));
                const uint64_t n = std::strtoull(std::string(line.substr(kNote.size())).c_str(), nullptr, 10);
                noted += n;
                expect += n;
                gap_unnoted = false;
            }
            else if (line.starts_with(kSeq))
            {
                const uint64_t at = std::strtoull(std::string(line.substr(kSeq.size())).c_str(), nullptr, 10);
                if (at != expect)
                {
                    gap_unnoted = true;
                }
                expect = at + 1;
            }
        }
        CHECK(!gap_unnoted);
        CHECK(noted == dropped);
        CHECK(run.out.find("[ERR][drop] kept\n") != std::string::npos);
    }

    // flush() writes what is queued, so an _Exit after it loses nothing.
    void testFlushBeforeQuickExit()
    {
        constexpr uint64_t kLines = 50000;
        const ChildRun run = runChild(
            [](int) {
                for (uint64_t i = 0; i < kLines; ++i)
                {
                    AME_LOG_INFO("quick", "seq %llu", static_cast<unsigned long long>(i));
                }
                ame::log::flush();
                std::_Exit(0);
            },
            std::chrono::milliseconds(100), false);
        CHECK(WIFEXITED(run.status) && WEXITSTATUS(run.status) == 0);
        CHECK(isRange(sequence(run.out, "[INF][quick] seq "), kLines));
    }

    // A child that dies with lines still queued (the pipe is not read for a while, so the writer is stuck in it):
    // every line comes out before the death, and lines logged after flushForCrash follow them.
    void testCrash(const char* what, const std::function<void()>& die, int signal)
    {
        constexpr uint64_t kLines = 100000;
        const ChildRun run = runChild(
            [&](int ctl) {
                std::vector<std::thread> threads;
                std::mutex order;
                uint64_t next = 0;
                for (int t = 0; t < 4; ++t)
                {
                    threads.emplace_back([&] {
                        for (;;)
                        {
                            std::lock_guard lock(order);
                            if (next == kLines)
                            {
                                return;
                            }
                            AME_LOG_INFO("crash", "seq %llu", static_cast<unsigned long long>(next++));
                        }
                    });
                }
                for (auto& t : threads)
                {
                    t.join();
                }
                const auto counters = ame::log::detail::queueCounters();
                // Whether lines were still queued when the child died (the case is meaningless otherwise).
                sendControl(ctl, counters.written_bytes < kLines * 20 ? "q" : "w");
                die();
            },
            std::chrono::milliseconds(300), false);
        if (!WIFSIGNALED(run.status) || WTERMSIG(run.status) != signal)
        {
            std::fprintf(stderr, "[FAIL] %s: the child did not die of signal %d (status 0x%x)\n", what, signal,
                         run.status);
            ++g_failures;
            return;
        }
        CHECK(run.control == "q");
        CHECK(isRange(sequence(run.out, "[INF][crash] seq "), kLines));
        const size_t report = run.out.find("[ERR][crash] report\n");
        CHECK(report != std::string::npos && report > run.out.rfind("[INF][crash] seq "));
    }

    void dieOfAbort()
    {
        ame::log::flushForCrash();
        AME_LOG_ERROR("crash", "report");
        std::abort();
    }

    // abort() without a flushForCrash first: the logger's SIGABRT handler writes the queue.
    void dieOfBareAbort()
    {
        std::thread([] { std::abort(); }).join();
    }

    // An exception that leaves a thread's function.
    void dieOfTerminate()
    {
        std::thread([] { throw std::runtime_error("unhandled"); }).join();
    }

    void testCrashes()
    {
        testCrash("flushForCrash + abort", dieOfAbort, SIGABRT);
        // Without an explicit flush there is no "report" line; check the queued lines alone.
        constexpr uint64_t kLines = 100000;
        for (const auto& [name, die] : {std::pair<const char*, void (*)()>{"abort", dieOfBareAbort},
                                         std::pair<const char*, void (*)()>{"std::terminate", dieOfTerminate}})
        {
            const ChildRun run = runChild(
                [&](int) {
                    for (uint64_t i = 0; i < kLines; ++i)
                    {
                        AME_LOG_INFO("crash", "seq %llu", static_cast<unsigned long long>(i));
                    }
                    die();
                },
                std::chrono::milliseconds(300), false);
            if (!WIFSIGNALED(run.status) || WTERMSIG(run.status) != SIGABRT)
            {
                std::fprintf(stderr, "[FAIL] %s: the child did not die of SIGABRT (status 0x%x)\n", name, run.status);
                ++g_failures;
                continue;
            }
            if (!isRange(sequence(run.out, "[INF][crash] seq "), kLines))
            {
                std::fprintf(stderr, "[FAIL] %s: queued lines missing after the crash\n", name);
                ++g_failures;
            }
        }
    }

    // AME_LOG_SYNC=1: nothing is queued.
    void testSync()
    {
        const ChildRun run = runChild(
            [](int ctl) {
                ame::ConfigOverride config;
                config->debug.log_sync = true;
                for (int i = 0; i < 1000; ++i)
                {
                    AME_LOG_INFO("sync", "seq %d", i);
                }
                sendControl(ctl, std::to_string(ame::log::detail::queueCounters().queued_lines));
                std::_Exit(0);
            },
            std::chrono::milliseconds(0), false);
        CHECK(WIFEXITED(run.status) && WEXITSTATUS(run.status) == 0);
        CHECK(run.control == "0");
        CHECK(isRange(sequence(run.out, "[INF][sync] seq "), 1000));
    }
} // namespace

int main()
{
    testOrderAndExit();
    testDrops();
    testFlushBeforeQuickExit();
    testCrashes();
    testSync();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] %d log checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] log order, format, drops, flush, exit, crash flush and sync mode\n");
    return 0;
}
