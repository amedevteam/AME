// ImageCacheMutex knows its holder: heldByThisThread() is true only on the thread that took it, and a thread taking
// it again aborts (a std::mutex would hang there, and every queue's translation behind it) instead of hanging.

#include "xbox/d3d12/vk_images.hpp"

#include <atomic>
#include <cstdio>
#include <mutex>
#include <thread>

#ifndef _WIN32
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace ame::xbox::d3d12;

int main()
{
    ImageCacheMutex m;
    bool ok = !m.heldByThisThread();
    {
        std::lock_guard il(m);
        ok = ok && m.heldByThisThread();
        bool other_sees_held = true;
        bool other_took = true;
        std::thread([&] {
            other_sees_held = m.heldByThisThread();
            other_took = m.try_lock();
            if (other_took)
            {
                m.unlock();
            }
        }).join();
        ok = ok && !other_sees_held && !other_took;
    }
    ok = ok && !m.heldByThisThread();
    // Taken and let go on another thread meanwhile: this thread still does not hold it.
    std::thread([&] {
        std::lock_guard il(m);
    }).join();
    ok = ok && !m.heldByThisThread() && m.try_lock() && m.heldByThisThread();
    m.unlock();
    if (!ok)
    {
        std::fprintf(stderr, "[FAIL] heldByThisThread\n");
        return 1;
    }
#ifndef _WIN32
    std::fflush(nullptr);
    const pid_t child = fork();
    if (child == 0)
    {
        m.lock();
        m.lock(); // aborts
        _exit(0);
    }
    int status = 0;
    if (child < 0 || waitpid(child, &status, 0) != child || !WIFSIGNALED(status) || WTERMSIG(status) != SIGABRT)
    {
        std::fprintf(stderr, "[FAIL] taking the lock again did not abort (status 0x%x)\n", status);
        return 1;
    }
#endif
    std::printf("[PASS] image_cache_mutex\n");
    return 0;
}
