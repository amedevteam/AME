// d3d12_xs GetFrameStatisticsX: the entries fillFrameStatistics writes for a presented frame, as GTA 6 reads them
// (stride 56, plane index at +8, present-queue / flip time at +24), and the S_FALSE / E_INVALIDARG cases.

#include "xbox/d3d12/d3d12x_internal.hpp"

#include <cstdio>
#include <cstring>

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
        }                                                                                                              \
    } while (0)

    namespace d3d = ame::xbox::d3d12;

    d3d::FrameTimes frame()
    {
        d3d::FrameTimes t{};
        t.token = 7;
        t.origin = 1'000'000;
        t.present_call = 1'100'000;
        t.present_queue = 1'120'000;
        t.vsync = 1'166'670;
        return t;
    }

    uint64_t qwordAt(const d3d::FrameStatistics& e, size_t offset)
    {
        uint64_t v = 0;
        std::memcpy(&v, reinterpret_cast<const uint8_t*>(&e) + offset, sizeof(v));
        return v;
    }

    void testTitleQuery()
    {
        const d3d::FrameTimes t = frame();
        d3d::FrameStatistics out[6];
        std::memset(out, 0xCD, sizeof(out));
        uint32_t count = 6;
        constexpr uint32_t kTypes = d3d::kFrameStatisticsRender | d3d::kFrameStatisticsPresent |
                                    d3d::kFrameStatisticsDisplay;
        CHECK(d3d::fillFrameStatistics(&t, {}, 2'000'000, kTypes, &count, out) == ame::xbox::kHrOk);
        CHECK(count == 3);
        CHECK(out[0].type == d3d::kFrameStatisticsRender);
        CHECK(out[1].type == d3d::kFrameStatisticsPresent);
        CHECK(out[2].type == d3d::kFrameStatisticsDisplay);
        // GTA 6 (0x1424826a0): plane 0 at +8, PresentQueueTime / FlipTime at +24 of each 56-byte entry.
        CHECK(reinterpret_cast<const uint8_t*>(&out[1])[8] == 0);
        CHECK(qwordAt(out[1], 24) == t.present_queue);
        CHECK(qwordAt(out[2], 24) == t.vsync);
        CHECK(out[1].present.present_call_time == t.present_call);
        CHECK(out[1].present.plane_count == 1);
        CHECK(out[2].display.vsync_time == t.vsync && out[2].display.percent_scanned == 0.0f);
        CHECK(out[0].render.gpu_busy_duration == t.present_call - t.origin);
        CHECK(out[0].render.pad0[0] == 0); // entries are fully zeroed, not left with stale bytes
    }

    void testAvailability()
    {
        const d3d::FrameTimes t = frame();
        d3d::FrameStatistics out[6];
        uint32_t count = 6;
        // Before its vsync the frame has no display statistics yet.
        CHECK(d3d::fillFrameStatistics(&t, {}, t.vsync - 1, d3d::kFrameStatisticsDisplay, &count, out) == ame::xbox::kHrFalse);
        CHECK(count == 0);
        // Not presented / out of history.
        count = 6;
        CHECK(d3d::fillFrameStatistics(nullptr, {}, 0, d3d::kFrameStatisticsPresent, &count, out) == ame::xbox::kHrFalse);
        CHECK(count == 0);
        // Interval and origin event.
        count = 6;
        const d3d::FrameIntervalState interval{16667, 2, 0};
        CHECK(d3d::fillFrameStatistics(&t, interval, t.vsync,
                                       d3d::kFrameStatisticsFrameInterval | d3d::kFrameStatisticsFrameEvent, &count,
                                       out) == ame::xbox::kHrOk);
        CHECK(count == 2);
        CHECK(out[0].interval.length_in_microseconds == 16667 && out[0].interval.period_in_intervals == 2);
        CHECK(out[1].event.event_type == d3d::kFrameEventOrigin && out[1].event.signal_time == t.origin);
        // A short list takes the first entries; a null list asks for the count.
        count = 1;
        CHECK(d3d::fillFrameStatistics(&t, {}, t.vsync, d3d::kFrameStatisticsPresent | d3d::kFrameStatisticsDisplay,
                                       &count, out) == ame::xbox::kHrOk);
        CHECK(count == 1 && out[0].type == d3d::kFrameStatisticsPresent);
        count = 0;
        CHECK(d3d::fillFrameStatistics(&t, {}, t.vsync, d3d::kFrameStatisticsPresent | d3d::kFrameStatisticsDisplay,
                                       &count, nullptr) == ame::xbox::kHrOk);
        CHECK(count == 2);
    }

    void testInvalid()
    {
        const d3d::FrameTimes t = frame();
        d3d::FrameStatistics out[2];
        uint32_t count = 2;
        CHECK(d3d::fillFrameStatistics(&t, {}, 0, 0, &count, out) == ame::xbox::kHrInvalidArg);
        CHECK(d3d::fillFrameStatistics(&t, {}, 0, 0x8, &count, out) == ame::xbox::kHrInvalidArg);
        CHECK(d3d::fillFrameStatistics(&t, {}, 0, d3d::kFrameStatisticsPresent, nullptr, out) == ame::xbox::kHrInvalidArg);
        CHECK(d3d::fillFrameStatistics(&t, {}, 0, d3d::kFrameStatisticsPresent, &count, nullptr) == ame::xbox::kHrInvalidArg);
    }
} // namespace

int main()
{
    testTitleQuery();
    testAvailability();
    testInvalid();
    if (g_failures)
    {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] GetFrameStatisticsX entries, availability and argument checks\n");
    return 0;
}
