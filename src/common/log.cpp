#include "common/log.hpp"

#include "common/config.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <io.h>
#else
#include <cerrno>
#include <csignal>
#include <pthread.h>
#include <unistd.h>
#endif

namespace ame::log
{
    namespace
    {
        constexpr size_t kDefaultQueueLimit = size_t{64} << 20;
        // The queue is a list of chunks, so it grows without copying under the mutex; written chunks are kept for
        // reuse up to kSpareChunks, the rest of a burst's are freed. The writer writes at most a chunk per write(2),
        // and a crash can take over the queue between two of them.
        constexpr size_t kChunkSize = size_t{1} << 20;
        constexpr size_t kSpareChunks = 8;
        constexpr size_t kLineBuffer = 512;
        constexpr size_t kCrashLine = 4096;
        // How long a crashing thread waits for the writer's write(2) and for the queue mutex before it goes on.
        constexpr auto kCrashWait = std::chrono::seconds(1);
        constexpr const char* kNames[] = {"TRC", "DBG", "INF", "WRN", "ERR"};

        enum Mode : int
        {
            kUnknown,
            kSync,
            kAsync,
        };

        // 0: running; 1: a fatal path is writing the queue; 2: it has, and every line is now written directly.
        std::atomic<int> g_crash{0};
        std::atomic<int> g_mode{kUnknown};
        // The writer is inside a write(2) of its batch; flushForCrash waits for it to come out before taking over.
        std::atomic<bool> g_writer_busy{false};
        std::mutex g_init_mutex;

        thread_local bool t_initializing = false;
        thread_local bool t_in_queue = false; // set around the queue mutex (a signal handler on this thread re-enters)
        thread_local bool t_holds_queue = false;
        thread_local bool t_writer = false;

        struct Chunk
        {
            size_t used{0};
            size_t capacity{0};
            char* data() noexcept { return reinterpret_cast<char*>(this + 1); }
        };

        Chunk* newChunk(size_t capacity) noexcept
        {
            void* mem = std::malloc(sizeof(Chunk) + capacity);
            return mem != nullptr ? new (mem) Chunk{0, capacity} : nullptr;
        }

        struct Queue
        {
            std::mutex mutex;
            std::condition_variable wake; // the writer: lines were queued, or stop
            std::condition_variable room; // flush() and waiting ERROR lines: a batch was written
            std::vector<Chunk*> pending;
            size_t pending_bytes{0};
            // The writer's batch, of which the first `written` bytes are written. Changed only under the mutex (the
            // list) or by the writer between g_writer_busy set and cleared (`written`).
            std::vector<Chunk*> writing;
            std::atomic<size_t> written{0};
            size_t in_flight{0}; // bytes of the writer's batch, counted against the limit until it is written
            std::vector<Chunk*> spare;
            size_t limit{kDefaultQueueLimit};
            uint64_t queued_bytes{0};
            uint64_t done_bytes{0}; // of queued_bytes, written by the writer
            uint64_t queued_lines{0};
            uint64_t dropped_lines{0};
            uint64_t dropped_unreported{0}; // since the last "dropped" line
            bool writer_waiting{false};
            bool stop{false};
            bool writer_exited{false};
            std::thread writer;
        };

        // Never destroyed: lines logged by static destructors after the exit flush still find it.
        Queue& queue() noexcept
        {
            static Queue* q = new Queue;
            return *q;
        }

        // write(2) of the whole buffer; async-signal-safe.
        void writeAll(const char* p, size_t n) noexcept
        {
#ifdef _WIN32
            while (n > 0)
            {
                const int w = ::_write(2, p, static_cast<unsigned>(std::min<size_t>(n, size_t{1} << 30)));
                if (w <= 0)
                {
                    return;
                }
                p += w;
                n -= static_cast<size_t>(w);
            }
#else
            const int saved_errno = errno;
            while (n > 0)
            {
                const ssize_t w = ::write(STDERR_FILENO, p, n);
                if (w < 0 && errno == EINTR)
                {
                    continue;
                }
                if (w <= 0)
                {
                    break;
                }
                p += w;
                n -= static_cast<size_t>(w);
            }
            errno = saved_errno;
#endif
        }

        // Writes the chunks' bytes after the first `skip`; async-signal-safe.
        void writeChunks(const std::vector<Chunk*>& chunks, size_t skip) noexcept
        {
            for (Chunk* c : chunks)
            {
                if (skip >= c->used)
                {
                    skip -= c->used;
                    continue;
                }
                writeAll(c->data() + skip, c->used - skip);
                skip = 0;
            }
        }

        // Room for `n` more bytes at the end of the pending chunks (false: no memory).
        bool reserveTail(Queue& q, size_t n) noexcept
        {
            if (!q.pending.empty() && q.pending.back()->capacity - q.pending.back()->used >= n)
            {
                return true;
            }
            Chunk* c = nullptr;
            if (n <= kChunkSize && !q.spare.empty())
            {
                c = q.spare.back();
                q.spare.pop_back();
            }
            else
            {
                c = newChunk(std::max(n, kChunkSize));
            }
            if (c == nullptr)
            {
                return false;
            }
            try
            {
                q.pending.push_back(c);
            }
            catch (...)
            {
                std::free(c);
                return false;
            }
            return true;
        }

        void append(Queue& q, const char* data, size_t n) noexcept
        {
            Chunk* tail = q.pending.back();
            std::memcpy(tail->data() + tail->used, data, n);
            tail->used += n;
            q.pending_bytes += n;
            q.queued_bytes += n;
        }

        // "[LVL][tag] message\n" into `buf`, cut to `cap` bytes; returns the length of the whole line, which is more
        // than `cap` when it did not fit. Consumes `args`.
        size_t formatLine(char* buf, size_t cap, Level lvl, const char* tag, const char* fmt, va_list args) noexcept
        {
            const int head = std::snprintf(buf, cap, "[%s][%s] ", kNames[static_cast<int>(lvl)], tag);
            if (head < 0)
            {
                return 0;
            }
            const size_t h = static_cast<size_t>(head);
            const int body = std::vsnprintf(h < cap ? buf + h : nullptr, h < cap ? cap - h : 0, fmt, args);
            const size_t total = h + (body > 0 ? static_cast<size_t>(body) : 0) + 1;
            if (total <= cap)
            {
                buf[total - 1] = '\n';
            }
            else
            {
                buf[cap - 1] = '\n'; // the cut line, for callers that keep it
            }
            return total;
        }

        // Calls `fn(data, size)` with the formatted line: from a stack buffer, or a heap one for a long line.
        template <typename Fn>
        void withLine(Level lvl, const char* tag, const char* fmt, va_list args, Fn&& fn) noexcept
        {
            char stack[kLineBuffer];
            va_list again;
            va_copy(again, args);
            const size_t total = formatLine(stack, sizeof(stack), lvl, tag, fmt, args);
            if (total <= sizeof(stack))
            {
                if (total > 0)
                {
                    fn(stack, total);
                }
            }
            else
            {
                try
                {
                    std::string line(total + 1, '\0');
                    const size_t n = formatLine(line.data(), line.size(), lvl, tag, fmt, again);
                    fn(line.data(), std::min(n, line.size()));
                }
                catch (...)
                {
                    fn(stack, sizeof(stack)); // the cut line
                }
            }
            va_end(again);
        }

        struct DroppedNote
        {
            char text[128];
            size_t size{0};
        };

        // The line that stands for the lines dropped since the last one; resets the count.
        DroppedNote takeDroppedNote(Queue& q) noexcept
        {
            DroppedNote note;
            const int n = std::snprintf(note.text, sizeof(note.text),
                                        "[WRN][log] dropped %llu lines: the log queue was full (%zu MiB)\n",
                                        static_cast<unsigned long long>(q.dropped_unreported), q.limit >> 20);
            note.size = n > 0 ? std::min(static_cast<size_t>(n), sizeof(note.text) - 1) : 0;
            q.dropped_unreported = 0;
            return note;
        }

        // The writer's batch. False when a fatal path took the queue over.
        bool drainBatch(Queue& q) noexcept
        {
            size_t done = 0;
            for (Chunk* c : q.writing)
            {
                for (size_t at = 0; at < c->used;)
                {
                    // Paired with flushForCrash: either this sees g_crash, or it sees this write in progress.
                    g_writer_busy.store(true, std::memory_order_seq_cst);
                    if (g_crash.load(std::memory_order_seq_cst) != 0)
                    {
                        g_writer_busy.store(false, std::memory_order_seq_cst);
                        return false;
                    }
#ifdef _WIN32
                    const int w = ::_write(2, c->data() + at, static_cast<unsigned>(c->used - at));
                    const bool retry = false;
#else
                    const ssize_t w = ::write(STDERR_FILENO, c->data() + at, c->used - at);
                    const bool retry = w < 0 && errno == EINTR;
#endif
                    // A failed write drops the rest of the chunk, as the unbuffered stream did.
                    const size_t step = w > 0 ? static_cast<size_t>(w) : (retry ? 0 : c->used - at);
                    at += step;
                    done += step;
                    q.written.store(done, std::memory_order_release);
                    g_writer_busy.store(false, std::memory_order_seq_cst);
                }
            }
            return true;
        }

        // Written chunks go back to the spare list or are freed. Under the mutex.
        void recycle(Queue& q, std::vector<Chunk*>& chunks) noexcept
        {
            for (Chunk* c : chunks)
            {
                if (c->capacity == kChunkSize && q.spare.size() < kSpareChunks)
                {
                    c->used = 0;
                    q.spare.push_back(c); // reserved: never allocates
                }
                else
                {
                    std::free(c);
                }
            }
            chunks.clear();
        }

        [[noreturn]] void park() noexcept
        {
            for (;;)
            {
                std::this_thread::sleep_for(std::chrono::hours(1));
            }
        }

        void writerMain() noexcept
        {
            t_writer = true;
            Queue& q = queue();
            std::unique_lock lock(q.mutex);
            for (;;)
            {
                while (q.pending_bytes == 0 && !q.stop)
                {
                    q.writer_waiting = true;
                    q.wake.wait(lock);
                }
                q.writer_waiting = false;
                if (g_crash.load(std::memory_order_acquire) != 0)
                {
                    lock.unlock();
                    park();
                }
                if (q.stop)
                {
                    // What is left is written under the mutex, so lines queued after this (which find the writer
                    // gone and write themselves under the same mutex) come after it.
                    writeChunks(q.pending, 0);
                    recycle(q, q.pending);
                    q.pending_bytes = 0;
                    if (q.dropped_unreported != 0)
                    {
                        const DroppedNote note = takeDroppedNote(q);
                        writeAll(note.text, note.size);
                    }
                    q.done_bytes = q.queued_bytes;
                    q.writer_exited = true;
                    q.room.notify_all();
                    return;
                }
                q.writing.swap(q.pending);
                q.written.store(0, std::memory_order_release);
                q.in_flight = q.pending_bytes;
                q.pending_bytes = 0;
                const uint64_t batch_end = q.queued_bytes;
                lock.unlock();
                if (!drainBatch(q))
                {
                    park();
                }
                lock.lock();
                if (g_crash.load(std::memory_order_acquire) != 0)
                {
                    lock.unlock();
                    park();
                }
                recycle(q, q.writing);
                q.written.store(0, std::memory_order_release);
                q.in_flight = 0;
                q.done_bytes = batch_end;
                q.room.notify_all();
            }
        }

        // Normal exit: the writer writes everything and stops.
        void shutdownAtExit() noexcept
        {
            if (g_crash.load(std::memory_order_acquire) != 0)
            {
                return;
            }
            Queue& q = queue();
            {
                std::lock_guard lock(q.mutex);
                q.stop = true;
            }
            q.wake.notify_one();
            if (q.writer.joinable() && q.writer.get_id() != std::this_thread::get_id())
            {
                q.writer.join();
            }
        }

        std::terminate_handler g_prev_terminate = nullptr;

        [[noreturn]] void onTerminate() noexcept
        {
            flushForCrash();
            if (g_prev_terminate != nullptr)
            {
                g_prev_terminate();
            }
            std::abort();
        }

#ifndef _WIN32
        struct sigaction g_prev_abort
        {
        };

        // abort() and SIGABRT: the queue first. When this returns, abort() raises SIGABRT again with the default
        // action.
        void onAbortSignal(int sig, siginfo_t* info, void* uctx) noexcept
        {
            flushForCrash();
            if ((g_prev_abort.sa_flags & SA_SIGINFO) != 0 && g_prev_abort.sa_sigaction != nullptr)
            {
                g_prev_abort.sa_sigaction(sig, info, uctx);
            }
            else if (g_prev_abort.sa_handler != SIG_DFL && g_prev_abort.sa_handler != SIG_IGN)
            {
                g_prev_abort.sa_handler(sig);
            }
        }

        bool g_fork_locked = false; // by atforkPrepare, on the forking thread

        void atforkPrepare() noexcept
        {
            g_fork_locked = g_mode.load(std::memory_order_acquire) == kAsync;
            if (g_fork_locked)
            {
                queue().mutex.lock();
            }
        }

        void atforkParent() noexcept
        {
            if (g_fork_locked)
            {
                queue().mutex.unlock();
            }
        }

        // The child has no writer thread, and the queued lines are the parent's to write. A forked child mostly
        // _exits soon, so it writes its own lines directly.
        void atforkChild() noexcept
        {
            if (!g_fork_locked)
            {
                return;
            }
            Queue& q = queue();
            q.pending.clear(); // the parent's lines; their chunks are left to the child's exit
            q.writing.clear();
            q.pending_bytes = 0;
            q.in_flight = 0;
            q.writer_exited = true;
            q.writer_waiting = false;
            g_writer_busy.store(false, std::memory_order_relaxed);
            new (&q.writer) std::thread();
            q.mutex.unlock();
            g_mode.store(kSync, std::memory_order_release);
        }
#endif

        bool startWriter() noexcept
        {
            Queue& q = queue();
            try
            {
                // Chunk lists for a full queue and one line as long as the limit, so they never grow.
                const size_t max_chunks = q.limit / kChunkSize + 2;
                q.pending.reserve(max_chunks);
                q.writing.reserve(max_chunks);
                q.spare.reserve(kSpareChunks);
                q.writer = std::thread(writerMain);
            }
            catch (...)
            {
                return false;
            }
            std::atexit(shutdownAtExit);
            g_prev_terminate = std::set_terminate(onTerminate);
#ifndef _WIN32
            struct sigaction sa
            {
            };
            sa.sa_sigaction = onAbortSignal;
            sa.sa_flags = SA_SIGINFO | SA_NODEFER | SA_ONSTACK;
            sigemptyset(&sa.sa_mask);
            ::sigaction(SIGABRT, &sa, &g_prev_abort);
            ::pthread_atfork(atforkPrepare, atforkParent, atforkChild);
#endif
            return true;
        }

        int initialize() noexcept
        {
            // config() logs while it loads; those lines are written directly and the mode is decided after.
            if (t_initializing || ame::detail::loadingEnvironmentConfig())
            {
                return kSync;
            }
            t_initializing = true;
            const bool sync = config().debug.log_sync;
            int mode;
            {
                std::lock_guard lock(g_init_mutex);
                mode = g_mode.load(std::memory_order_acquire);
                if (mode == kUnknown)
                {
                    mode = !sync && startWriter() ? kAsync : kSync;
                    g_mode.store(mode, std::memory_order_release);
                }
            }
            t_initializing = false;
            return mode;
        }

        void waitCrashFlushed() noexcept
        {
            const auto until = std::chrono::steady_clock::now() + 2 * kCrashWait;
            while (g_crash.load(std::memory_order_acquire) == 1 && std::chrono::steady_clock::now() < until)
            {
                std::this_thread::yield();
            }
        }

        // After a fatal path took over: one write(2) per line from a stack buffer (long lines are cut).
        void writeCrashLine(Level lvl, const char* tag, const char* fmt, va_list args) noexcept
        {
            if (g_crash.load(std::memory_order_acquire) == 1)
            {
                waitCrashFlushed();
            }
            char line[kCrashLine];
            const size_t n = formatLine(line, sizeof(line), lvl, tag, fmt, args);
            writeAll(line, std::min(n, sizeof(line)));
        }

        struct QueueScope
        {
            QueueScope() noexcept { t_in_queue = true; }
            ~QueueScope() { t_in_queue = false; }
        };

        void enqueue(Level lvl, const char* line, size_t n) noexcept
        {
            Queue& q = queue();
            std::unique_lock lock(q.mutex);
            t_holds_queue = true;
            if (g_crash.load(std::memory_order_acquire) != 0)
            {
                t_holds_queue = false;
                lock.unlock();
                waitCrashFlushed();
                writeAll(line, n);
                return;
            }
            if (q.writer_exited)
            {
                writeAll(line, n);
                t_holds_queue = false;
                return;
            }
            const auto fits = [&] { return q.pending_bytes + q.in_flight + n <= q.limit; };
            if (!fits())
            {
                if (lvl != Level::error)
                {
                    ++q.dropped_lines;
                    ++q.dropped_unreported;
                    t_holds_queue = false;
                    return;
                }
                t_holds_queue = false;
                q.room.wait(lock, [&] {
                    return fits() || q.writer_exited || g_crash.load(std::memory_order_acquire) != 0;
                });
                t_holds_queue = true;
                if (q.writer_exited || g_crash.load(std::memory_order_acquire) != 0)
                {
                    t_holds_queue = false;
                    lock.unlock();
                    waitCrashFlushed();
                    writeAll(line, n);
                    return;
                }
            }
            if (q.dropped_unreported != 0)
            {
                const DroppedNote note = takeDroppedNote(q);
                if (reserveTail(q, note.size))
                {
                    append(q, note.text, note.size);
                }
            }
            if (!reserveTail(q, n))
            {
                ++q.dropped_lines;
                ++q.dropped_unreported;
                t_holds_queue = false;
                return;
            }
            append(q, line, n);
            ++q.queued_lines;
            const bool wake = q.writer_waiting;
            q.writer_waiting = false;
            t_holds_queue = false;
            lock.unlock();
            if (wake)
            {
                q.wake.notify_one();
            }
        }
    } // namespace

    void vwrite(Level lvl, const char* tag, const char* fmt, va_list args) noexcept
    {
        if (g_crash.load(std::memory_order_acquire) != 0)
        {
            writeCrashLine(lvl, tag, fmt, args);
            return;
        }
        int mode = g_mode.load(std::memory_order_acquire);
        if (mode == kUnknown)
        {
            mode = initialize();
        }
        // A signal handler that interrupted this thread inside the queue writes directly rather than deadlock.
        if (mode != kAsync || t_in_queue || t_writer)
        {
            withLine(lvl, tag, fmt, args, [](const char* data, size_t n) { writeAll(data, n); });
            return;
        }
        withLine(lvl, tag, fmt, args, [lvl](const char* data, size_t n) {
            QueueScope scope;
            enqueue(lvl, data, n);
        });
    }

    void flush() noexcept
    {
        if (g_mode.load(std::memory_order_acquire) != kAsync || g_crash.load(std::memory_order_acquire) != 0 ||
            t_in_queue || t_writer)
        {
            return;
        }
        Queue& q = queue();
        QueueScope scope;
        std::unique_lock lock(q.mutex);
        const uint64_t target = q.queued_bytes;
        if (q.writer_waiting && q.pending_bytes != 0)
        {
            q.writer_waiting = false;
            q.wake.notify_one();
        }
        q.room.wait(lock, [&] {
            return q.done_bytes >= target || q.writer_exited || g_crash.load(std::memory_order_acquire) != 0;
        });
    }

    void flushForCrash() noexcept
    {
        int expected = 0;
        if (!g_crash.compare_exchange_strong(expected, 1, std::memory_order_seq_cst))
        {
            waitCrashFlushed();
            return;
        }
        if (g_mode.load(std::memory_order_acquire) == kAsync)
        {
            Queue& q = queue();
            const auto until = std::chrono::steady_clock::now() + kCrashWait;
            // The writer stops at its next write(2); one in progress is let finish, so no line is cut or doubled.
            while (!t_writer && g_writer_busy.load(std::memory_order_seq_cst) &&
                   std::chrono::steady_clock::now() < until)
            {
                std::this_thread::yield();
            }
            // A thread interrupted inside the queue (this one, or one stopped for good) may hold the mutex: after the
            // wait the queue is read without it.
            bool locked = false;
            if (!t_holds_queue)
            {
                while (!(locked = q.mutex.try_lock()) && std::chrono::steady_clock::now() < until)
                {
                    std::this_thread::yield();
                }
            }
            writeChunks(q.writing, q.written.load(std::memory_order_acquire));
            q.written.store(q.in_flight, std::memory_order_release);
            writeChunks(q.pending, 0);
            for (Chunk* c : q.pending)
            {
                c->used = 0;
            }
            q.pending_bytes = 0;
            if (q.dropped_unreported != 0)
            {
                const DroppedNote note = takeDroppedNote(q);
                writeAll(note.text, note.size);
            }
            if (locked)
            {
                q.mutex.unlock();
            }
            q.room.notify_all();
        }
        g_crash.store(2, std::memory_order_release);
    }

    namespace detail
    {
        void setQueueLimit(size_t bytes) noexcept
        {
            Queue& q = queue();
            std::lock_guard lock(q.mutex);
            q.limit = bytes;
        }

        QueueCounters queueCounters() noexcept
        {
            Queue& q = queue();
            std::lock_guard lock(q.mutex);
            return {q.queued_lines, q.dropped_lines, q.done_bytes};
        }
    } // namespace detail
} // namespace ame::log
