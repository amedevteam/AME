#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string_view>

namespace ame::pe
{
    struct Image;
}

namespace ame::nt
{
    class WindowsRuntime;

    // Workarounds for one title build, keyed by its executable's PE header (TimeDateStamp, SizeOfImage, CheckSum).
    struct TitleQuirks
    {
        std::string_view name{};
        uint32_t time_date_stamp{};
        uint32_t size_of_image{};
        uint32_t check_sum{};

        // The title's heartbeat watchdog thread: started at `watchdog_thread_start_rva` (the title's thread
        // trampoline) with a parameter block whose first qword is the address of `watchdog_routine_rva`. 0 = none.
        uint32_t watchdog_thread_start_rva{};
        uint32_t watchdog_routine_rva{};
        // How long one held tick wait may last. It must exceed the watchdog's own "the sleep took too long" limit,
        // which re-arms its countdown (the console suspending the title), and stay short enough that the title's
        // shutdown, which stops and then waits for the watchdog thread, is not delayed much.
        uint32_t watchdog_hold_slice_ms{};
    };

    const TitleQuirks* findTitleQuirks(const pe::Image& img) noexcept;

    // Keeps a title's watchdog from counting ticks while the host does work the title waits on without
    // heartbeating, which a console finishes far faster: PSO creation. The watchdog thread is recognized when it is
    // created, and its tick wait (NtDelayExecution) is extended while the work is in flight. Nothing else waits on
    // that thread, so this only delays it; once the work is done its ticks count again and a real hang still fires.
    namespace watchdog_hold
    {
        using Clock = std::chrono::steady_clock;

        // AME_WATCHDOG: hold (default) = hold the watchdog while work is in flight, off = always hold it,
        // normal = leave it alone.
        enum class Mode
        {
            normal,
            hold,
            off,
        };
        Mode modeFromEnv() noexcept;
        const char* modeName(Mode m) noexcept;

        struct WorkCounts
        {
            uint64_t requested{0};
            uint64_t finished{0};
        };
        using WorkProbe = std::function<WorkCounts()>;

        // Holds while work is in flight and for `grace` after the counters were last seen busy or moving (work that
        // started and finished between two checks counts too). Not thread-safe.
        class Policy
        {
          public:
            explicit Policy(Clock::duration grace) : grace_(grace) {}

            bool shouldHold(const WorkCounts& counts, Clock::time_point now) noexcept;

          private:
            Clock::duration grace_;
            uint64_t finished_{0};
            std::optional<Clock::time_point> busy_{};
        };

        // Whether a thread created with this start routine and argument is the watchdog `q` names. Reads the
        // parameter block only when the start routine matches.
        bool isWatchdogStart(const TitleQuirks& q, uint64_t image_base, uint64_t start_routine,
                               uint64_t start_argument) noexcept;

        // Before the title runs. `probe` is called from the watchdog thread.
        void arm(const TitleQuirks& q, uint64_t image_base, Mode m, WorkProbe probe);
        // NtCreateThreadEx, once the thread exists.
        void onThreadCreated(uint64_t start_routine, uint64_t start_argument, uint64_t tid) noexcept;
        // NtDelayExecution on thread `tid`. Returns false, without waiting, unless `tid` is the armed watchdog;
        // otherwise waits until `deadline`, or up to the quirk's hold slice while the policy holds.
        bool delay(WindowsRuntime& rt, uint64_t tid, Clock::time_point deadline);
    } // namespace watchdog_hold
} // namespace ame::nt
