// d3d12_xs frame pipeline: page mappings, frame pacing and PresentX.

#include "common/nvtx.hpp"
#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/frame_dump.hpp"
#include "xbox/d3d12/gpu_profile.hpp"
#include "xbox/d3d12/overlay.hpp"
#include "xbox/d3d12/renderdoc.hpp"
#include "xbox/d3d12/vk_present.hpp"
#include "xbox/display_hdr.hpp"
#include "xbox/hle_modules.hpp"
#include "nt/guest_clock.hpp"

#include "common/config.hpp"
#include "common/mem_stats.hpp"
#include "platform/host_input.hpp"
#include "platform/host_vm.hpp"
#include "platform/host_window.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <thread>
#include <unordered_map>
#include <utility>

namespace ame::xbox::d3d12
{
    namespace
    {
        using Clock = std::chrono::steady_clock;

        constexpr uint64_t k64KiB = 64 * 1024;
        constexpr uint64_t k2MiB = 2 * 1024 * 1024;
        constexpr uint64_t kSecondNs = 1'000'000'000ull;
        constexpr auto kOverlayTick = std::chrono::milliseconds(100);
        // The window gets a frame at least this often. A swapchain that goes unpresented for long stops showing
        // later frames at all on the NVIDIA driver, and a title stalled behind shader compiles presents nothing
        // for minutes.
        constexpr auto kIdlePresentInterval = std::chrono::milliseconds(500);

        // Draws in the last presented frame, for the compile hold (written on the queue thread, read by the title).
        std::atomic<uint64_t> g_last_frame_draws{0};

        // Holds the title in PresentX while PSO compiles are pending, on loading and menu frames by default
        // (compileHoldMode, holdsAtPresent). The title creates its PSOs ahead of use, in waves as the world streams in
        // (95K on a first run), and draws do not wait for them until a draw needs one. Without a hold, a first-run
        // loading screen ran for over 20 minutes while the load waited on PSO creation, and the game then saw that
        // much time pass at once (scripts skipping ahead, background audio lost). Holding at the frame boundary gives
        // one wait per wave with the last frame and the progress overlay on screen (the overlay thread keeps
        // presenting it), and guest time is paused for the hold (guest_clock.hpp), so the title resumes as if no time
        // had passed. Its other threads keep running (the load and PSO creation go on) but see no time pass. In-game
        // frames are not held: their compiles stay asynchronous, and only a draw that blocks on one pauses guest
        // time. A hold ends when the backlog is gone, or after kHoldStallLimit without a finished compile, so a
        // backlog that only this thread could drain cannot deadlock the title; after such a release it holds again
        // only once a compile finishes. The title's watchdog is held while compiles are pending (title_quirks).
        constexpr auto kHoldStallLimit = std::chrono::seconds(120);
        constexpr auto kHoldLogMin = std::chrono::milliseconds(100);

        struct HoldStats
        {
            std::mutex mutex{};
            uint64_t holds{0};
            Clock::duration held{};
            uint64_t unlogged{0}; // holds shorter than kHoldLogMin since the last one logged
            Clock::duration unlogged_held{};
            std::optional<uint64_t> stalled_at{}; // finished count when a hold was released for lack of progress
        };

        void holdForCompileBacklog(const CommandQueueObj& queue)
        {
            const uint64_t frame_draws = g_last_frame_draws.load(std::memory_order_relaxed);
            if (!holdsAtPresent(compileHoldMode(), frame_draws))
            {
                return;
            }
            CompileCounts counts = psoCompileCounts();
            if (counts.requested <= counts.finished)
            {
                return;
            }
            static HoldStats stats{};
            {
                std::lock_guard lock(stats.mutex);
                if (stats.stalled_at && counts.finished == *stats.stalled_at)
                {
                    return;
                }
                stats.stalled_at.reset();
            }
            const uint64_t pending = counts.requested - counts.finished;
            const CompileCounts variants = variantCompileCounts();
            const uint64_t variants_pending = variants.requested - variants.finished;
            const auto start = Clock::now();
            auto progress_at = start;
            uint64_t finished = counts.finished;
            bool stalled = false;
            {
                const nt::GuestTimePause pause{};
                while (counts.requested > counts.finished && !queue.suspended)
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                    counts = psoCompileCounts();
                    const auto now = Clock::now();
                    if (counts.finished != finished)
                    {
                        finished = counts.finished;
                        progress_at = now;
                    }
                    else if (now - progress_at >= kHoldStallLimit)
                    {
                        stalled = true;
                        break;
                    }
                }
            }
            const Clock::duration held = Clock::now() - start;
            std::lock_guard lock(stats.mutex);
            ++stats.holds;
            stats.held += held;
            if (stalled)
            {
                stats.stalled_at = counts.finished;
                AME_LOG_WARN("d3d12_xs",
                             "released the title: no PSO compile finished in %lld s of holding, %llu still pending; "
                             "not holding again until one finishes",
                             static_cast<long long>(kHoldStallLimit.count()),
                             static_cast<unsigned long long>(counts.requested - counts.finished));
            }
            if (held < kHoldLogMin && !stalled)
            {
                ++stats.unlogged;
                stats.unlogged_held += held;
                return;
            }
            const auto secs = [](auto d) { return std::chrono::duration<double>(d).count(); };
            AME_LOG_INFO("d3d12_xs",
                         "held the title at present for %.2f s with guest time paused (after a frame of %llu draws): "
                         "%llu PSO compiles pending at the start (%llu of them shader variants for bound images), %llu "
                         "created; %llu holds, %.1f s held in all (%llu shorter ones not logged, %.2f s); guest time "
                         "%.1f s behind host",
                         secs(held), static_cast<unsigned long long>(frame_draws),
                         static_cast<unsigned long long>(pending), static_cast<unsigned long long>(variants_pending),
                         static_cast<unsigned long long>(counts.finished), static_cast<unsigned long long>(stats.holds),
                         secs(stats.held), static_cast<unsigned long long>(stats.unlogged), secs(stats.unlogged_held),
                         secs(nt::guestTimeLag()));
            stats.unlogged = 0;
            stats.unlogged_held = {};
        }
        constexpr auto kTitleUpdateInterval = std::chrono::milliseconds(500);
        constexpr std::string_view kFirstRunHint = "First run may take a couple of minutes...\n";

        template <class T>
        void logOnce(std::atomic<bool>& flag, const char* fmt, T arg)
        {
            if (!flag.exchange(true))
            {
                AME_LOG_WARN("d3d12_xs", fmt, arg);
            }
        }

        // The HDR output PresentX sets up: what the title's XDisplayTryEnableHdrMode was told.
        std::optional<HdrLuminance> wantedHdr()
        {
            const std::optional<HdrDecision> d = titleHdr();
            return d && d->enabled ? std::optional<HdrLuminance>(d->luminance) : std::nullopt;
        }

        struct PagePool
        {
            GpuVa address{0};
            uint64_t pages{0};
            uint64_t page_bytes{k64KiB};
        };

        struct PoolRegistry
        {
            std::mutex mutex{};
            std::map<uint64_t, PagePool> pools{}; // by handle
            uint64_t next_handle{0x50000};
        };

        PoolRegistry& pools()
        {
            static PoolRegistry r{};
            return r;
        }

        bool poolRegistered(GpuVa address, uint64_t bytes)
        {
            auto& r = pools();
            std::lock_guard lock(r.mutex);
            return std::any_of(r.pools.begin(), r.pools.end(), [&](const auto& kv) {
                const PagePool& p = kv.second;
                return address >= p.address && address + bytes <= p.address + p.pages * p.page_bytes;
            });
        }

        Hresult registerPool(GpuVa address, uint32_t pages, uint32_t flags, uint64_t* out)
        {
            const uint64_t page_bytes = (flags & kRegisterPagePoolFlag2MbPages) ? k2MiB : k64KiB;
            if (!out || !address || !pages || address % page_bytes != 0)
            {
                return kHrInvalidArg;
            }
            // registerpagepoolx.md: the range must be fully mapped memory.
            if (!xmemPagesMapped(address, pages * (page_bytes / k64KiB)))
            {
                AME_LOG_WARN("d3d12_xs", "RegisterPagePoolX: 0x%llX (%u pages) is not fully mapped physical memory",
                             static_cast<unsigned long long>(address), pages);
                return kHrInvalidArg;
            }
            auto& r = pools();
            std::lock_guard lock(r.mutex);
            const uint64_t handle = r.next_handle;
            r.next_handle += 4;
            r.pools[handle] = PagePool{address, pages, page_bytes};
            *out = handle;
            AME_LOG_INFO("d3d12_xs", "RegisterPagePoolX: pool 0x%llX at 0x%llX, %u x %llu KiB pages",
                         static_cast<unsigned long long>(handle), static_cast<unsigned long long>(address), pages,
                         static_cast<unsigned long long>(page_bytes >> 10));
            return kHrOk;
        }

        // One contiguous run of destination pages and the 64 KiB source page (0 = null) each one shows.
        struct MappingRun
        {
            GpuVa destination{0};
            std::vector<uint64_t> sources{};
        };

        // Expands the ranges of one destination into runs; false when a range is malformed, overflows GPU page tables,
        // overlaps the source pool, or leaves the pool (xgs12_pc_xs.dll CTiledResourcePageManager::CopyPageMappingsBatch).
        bool expandRanges(GpuVa destination, std::span<const PageMappingRange> ranges, GpuVa pool,
                           uint64_t pool_pages, uint64_t page_bytes, uint64_t gpu_va_end, std::vector<MappingRun>& out)
        {
            const uint64_t sub_pages = page_bytes / k64KiB;
            if (destination == 0 || destination % page_bytes != 0)
            {
                return false;
            }
            // Pre-validate total destination span before allocating `sources` (guards against garbage page_count, R9).
            uint64_t cursor = destination;
            for (const PageMappingRange& r : ranges)
            {
                if (r.range_type > kPageMappingRangeSkipRange)
                {
                    return false;
                }
                const uint64_t span = uint64_t{r.page_count} * page_bytes;
                if (r.page_count != 0 && (span / page_bytes != r.page_count || cursor > UINT64_MAX - span))
                {
                    return false;
                }
                cursor += span;
                if (cursor > gpu_va_end)
                {
                    return false;
                }
            }
            if (pool != 0 && pool_pages != 0)
            {
                const uint64_t pool_end = pool + pool_pages * page_bytes;
                if (destination < pool_end && cursor > pool)
                {
                    return false; // destination range cannot overlap source page pool
                }
            }

            MappingRun run{destination, {}};
            auto push_page = [&](std::optional<uint64_t> index) {
                for (uint64_t k = 0; k < sub_pages; ++k)
                {
                    run.sources.push_back(index ? pool + *index * page_bytes + k * k64KiB : 0);
                }
            };
            for (const PageMappingRange& r : ranges)
            {
                switch (r.range_type)
                {
                case kPageMappingRangeIncrementingPageIndices:
                case kPageMappingRangeConstantPageIndex: {
                    const bool constant = r.range_type == kPageMappingRangeConstantPageIndex;
                    const uint64_t last = constant ? r.start_page_index_in_pool
                                                   : uint64_t{r.start_page_index_in_pool} + r.page_count - 1;
                    if (pool == 0 || (r.page_count != 0 && last >= pool_pages))
                    {
                        return false;
                    }
                    for (uint32_t i = 0; i < r.page_count; ++i)
                    {
                        push_page(r.start_page_index_in_pool + (constant ? 0u : i));
                    }
                    break;
                }
                case kPageMappingRangeNullPages:
                    for (uint32_t i = 0; i < r.page_count; ++i)
                    {
                        push_page(std::nullopt);
                    }
                    break;
                case kPageMappingRangeSkipRange: {
                    // The destination pages keep their mappings; the next range continues after them.
                    const GpuVa next = run.destination + run.sources.size() * k64KiB + uint64_t{r.page_count} * page_bytes;
                    if (!run.sources.empty())
                    {
                        out.push_back(std::move(run));
                    }
                    run = MappingRun{next, {}};
                    break;
                }
                default: return false;
                }
            }
            if (!run.sources.empty())
            {
                out.push_back(std::move(run));
            }
            return true;
        }

        Hresult applyPageMappings(CommandQueueObj& queue, std::span<const PageMappingBatch> batches, GpuVa pool,
                                    uint32_t pool_pages, uint32_t flags)
        {
            const uint64_t page_bytes = (flags & kPageMappingFlag2MbPages) ? k2MiB : k64KiB;
            if (batches.empty() || (flags & ~3u) != 0 || pool_pages >= 0x80000000u ||
                (pool != 0 && (pool % page_bytes != 0 || pool_pages == 0)))
            {
                return kHrInvalidArg;
            }
            const uint64_t gpu_va_end = xmemGraphicsAddressEnd();
            std::vector<MappingRun> runs;
            for (const PageMappingBatch& b : batches)
            {
                if ((b.range_count != 0 && !b.ranges) || (b.range_count == 0 && b.ranges))
                {
                    return kHrInvalidArg;
                }
                if (!expandRanges(b.destination_address, std::span(b.ranges, b.range_count), pool, pool_pages,
                                   page_bytes, gpu_va_end, runs))
                {
                    AME_LOG_WARN("d3d12_xs", "CopyPageMappingsX: invalid ranges for destination 0x%llX",
                                 static_cast<unsigned long long>(b.destination_address));
                    return kHrInvalidArg;
                }
            }
            if (pool != 0 && !poolRegistered(pool, uint64_t{pool_pages} * page_bytes))
            {
                static std::atomic<bool> logged{false};
                logOnce(logged, "CopyPageMappingsX: source pool 0x%llX was not registered with RegisterPagePoolX",
                         static_cast<unsigned long long>(pool));
            }

            Hresult sync_hr = kHrOk;
            bool ran_sync = false;
            const size_t batch_count = batches.size();
            submitOnCommandQueue(queue, [q_ptr = &queue, runs = std::move(runs), flags, batch_count, &sync_hr,
                                         &ran_sync, caller_tid = std::this_thread::get_id()] {
                const bool on_caller = (std::this_thread::get_id() == caller_tid);
                VkBackend& vk = *q_ptr->dev->vk;
                VkQueueState& q = *q_ptr->queue;
                // Holding the queue keeps later submissions on it behind the update.
                std::lock_guard lock(q.submit_mutex);
                if (!(flags & kPageMappingFlagNoHazard) && !vk.deviceLost())
                {
                    if (!vk.waitSubmitted(q, 5 * kSecondNs))
                    {
                        AME_LOG_WARN("d3d12_xs", "CopyPageMappingsX: queue did not drain within 5 s; remapping anyway");
                    }
                    if (!q_ptr->waits.empty())
                    {
                        if (vk.waitSemaphores(q_ptr->waits, 5 * kSecondNs))
                        {
                            q_ptr->waits.clear();
                        }
                        else
                        {
                            AME_LOG_WARN("d3d12_xs",
                                         "CopyPageMappingsX: cross-queue waits did not complete within 5 s; remapping anyway");
                        }
                    }
                }
                Hresult local_hr = kHrOk;
                {
                    // xmem's mapping change hook rebinds the GPU views of the destinations, once for all runs.
                    XmemMappingBatch batch;
                    for (const MappingRun& run : runs)
                    {
                        if (!xmemAliasPages(run.destination, run.sources))
                        {
                            local_hr = kHrInvalidArg;
                        }
                    }
                }
                if (on_caller)
                {
                    sync_hr = local_hr;
                    ran_sync = true;
                }
                if (traceCalls())
                {
                    size_t pages = 0;
                    for (const auto& run : runs)
                    {
                        pages += run.sources.size();
                    }
                    AME_LOG_DEBUG("d3d12_xs", "CopyPageMappingsX: %zu batches, %zu runs, %zu pages remapped",
                                  batch_count, runs.size(), pages);
                }
            });
            return ran_sync ? sync_hr : kHrOk;
        }

        // A display clock without a display: origin events fire every frame interval (SetFrameIntervalX, 60 Hz by
        // default) and each origin wait that returns hands out the next frame token. Flip events complete when
        // PresentX shows the frame of a token. It runs in guest time: no frame events pass while it is paused.
        using FrameTime = nt::GuestClock;
        struct FrameClock
        {
            std::mutex mutex{};
            std::condition_variable cv{};
            FrameTime::time_point start{FrameTime::now()};
            std::chrono::microseconds interval{16667};
            uint32_t interval_flags{0};
            uint32_t period{1};          // SetFrameIntervalX PeriodInIntervals (reported by GetFrameStatisticsX)
            uint64_t interval_epoch{0}; // bumped on SetFrameIntervalX to catch concurrent WaitFrameEventX (P5)
            bool origin_scheduled{false};
            bool origin_reschedule_required{false}; // SetFrameIntervalX change clears ORIGIN until rescheduled (Q6)
            uint64_t origins_consumed{0};           // origin index of the last handed-out frame
            FramePipelineToken next_token{1};
            FramePipelineToken presented_token{0};
            // Origin time of recently handed-out tokens: a frame begun early (token returned on a wait time-out)
            // is not presented before its origin (waitframeeventx.md), which is what paces such titles.
            std::deque<std::pair<FramePipelineToken, FrameTime::time_point>> origins{};
            // Presented frames for GetFrameStatisticsX; the console keeps the last 17.
            std::deque<FrameTimes> history{};
        };

        uint64_t qpcOf(FrameTime::time_point t)
        {
            // NtQueryPerformanceCounter: guest time in 100 ns ticks.
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
            return static_cast<uint64_t>(ns / 100);
        }

        FrameClock& frames()
        {
            static FrameClock c{};
            return c;
        }

        // AME_PRESENT_DUMP=<dir>[,every=N][,first=N][,count=N][,min_draws=N][,targets][,passes][,draws]: PNGs of the presented
        // image from frame `first` on, then every N-th frame (at most `count` frames), counting only frames that
        // recorded at least `min_draws` draws (to skip the loading screen); with `targets` also of every shadow image
        // the GPU has written (2D, level 0, layer 0, its state when the frame is presented); with `passes` the next
        // frame is also dumped per submission (PassDump, frame_dump.hpp), with `draws` also after every draw.
        struct FrameDumpConfig
        {
            std::filesystem::path dir{};
            uint64_t every{60};
            uint64_t first{1};
            uint64_t count{~uint64_t{0}};
            uint64_t min_draws{0};
            uint64_t dumped{0};
            uint64_t next{0};       // next frame to dump
            uint64_t draws_seen{0}; // device::draws_total at the previous PresentX
            bool targets{false};
            bool passes{false};
            bool draws{false};
            bool draw_log{false};
            bool raw{false}; // pass targets also as raw texels
            bool snap{false}; // dump only the frame after <dir>/snap appears (the file is removed)
            uint64_t snap_at{0}; // AME_TRACE_DUMP=<dir>,snap: the frame a taken snapshot dumps at, once traced
        };

        FrameDumpConfig parseFrameDump(const char* v)
        {
            FrameDumpConfig c{};
            std::string spec(v);
            size_t pos = 0;
            for (bool head = true; pos <= spec.size(); head = false)
            {
                const size_t comma = std::min(spec.find(',', pos), spec.size());
                const std::string item = spec.substr(pos, comma - pos);
                pos = comma + 1;
                auto number = [&](std::string_view key) -> std::optional<uint64_t> {
                    if (item.size() > key.size() && item.compare(0, key.size(), key) == 0)
                    {
                        return std::strtoull(item.c_str() + key.size(), nullptr, 10);
                    }
                    return std::nullopt;
                };
                if (head)
                {
                    c.dir = item;
                }
                else if (auto n = number("every="))
                {
                    c.every = std::max<uint64_t>(1, *n);
                }
                else if (auto f = number("first="))
                {
                    c.first = *f;
                }
                else if (auto k = number("count="))
                {
                    c.count = *k;
                }
                else if (auto d = number("min_draws="))
                {
                    c.min_draws = *d;
                }
                else if (item == "targets")
                {
                    c.targets = true;
                }
                else if (item == "passes")
                {
                    c.passes = true;
                }
                else if (item == "draws")
                {
                    c.passes = c.draws = true;
                }
                else if (item == "drawlog")
                {
                    c.draw_log = true;
                }
                else if (item == "raw")
                {
                    c.raw = true;
                }
                else if (item == "snap")
                {
                    c.snap = true;
                }
            }
            return c;
        }

        std::optional<Rgba8Image> toneMapToSdr(const Rgba8Image& img, uint32_t color_space)
        {
            const std::optional<ColorEncoding> e = encodingOfDxgiColorSpace(color_space);
            if (!e || !e->hdr())
            {
                return std::nullopt;
            }
            const HdrLuminance l = wantedHdr().value_or(kDefaultHdrLuminance);
            const ColorConversion conv =
                makeColorConversion(*e, encodingOfTarget(PresentTarget::sdr), kHdrReferenceWhiteNits,
                                    l.max_tone_map_luminance);
            Rgba8Image sdr = img;
            for (size_t i = 0; i + 3 < sdr.pixels.size(); i += 4)
            {
                const Rgb v = convertColor(conv, {sdr.pixels[i] / 255.0f, sdr.pixels[i + 1] / 255.0f,
                                                   sdr.pixels[i + 2] / 255.0f});
                for (int k = 0; k < 3; ++k)
                {
                    sdr.pixels[i + k] = static_cast<uint8_t>(std::lround(std::clamp(v[k], 0.0f, 1.0f) * 255.0f));
                }
            }
            return sdr;
        }

        // Bilinearly samples `img` at output texel (x, y) on a (dst_w, dst_h) canvas.
        std::array<float, 4> sampleRgba8(const Rgba8Image& img, uint32_t x, uint32_t y, uint32_t dst_w,
                                         uint32_t dst_h) noexcept
        {
            if (img.width == dst_w && img.height == dst_h)
            {
                const size_t i = (size_t{y} * img.width + x) * 4;
                return {img.pixels[i] / 255.0f, img.pixels[i + 1] / 255.0f, img.pixels[i + 2] / 255.0f,
                        img.pixels[i + 3] / 255.0f};
            }
            const float fx = (x + 0.5f) * (static_cast<float>(img.width) / static_cast<float>(dst_w)) - 0.5f;
            const float fy = (y + 0.5f) * (static_cast<float>(img.height) / static_cast<float>(dst_h)) - 0.5f;
            const int32_t x0 = std::clamp(static_cast<int32_t>(std::floor(fx)), 0, static_cast<int32_t>(img.width) - 1);
            const int32_t y0 =
                std::clamp(static_cast<int32_t>(std::floor(fy)), 0, static_cast<int32_t>(img.height) - 1);
            const int32_t x1 = std::min(x0 + 1, static_cast<int32_t>(img.width) - 1);
            const int32_t y1 = std::min(y0 + 1, static_cast<int32_t>(img.height) - 1);
            const float tx = std::clamp(fx - x0, 0.0f, 1.0f);
            const float ty = std::clamp(fy - y0, 0.0f, 1.0f);
            auto at = [&](int32_t sx, int32_t sy, int c) {
                return img.pixels[(size_t(sy) * img.width + size_t(sx)) * 4 + c] / 255.0f;
            };
            std::array<float, 4> out{};
            for (int c = 0; c < 4; ++c)
            {
                const float top = at(x0, y0, c) * (1.0f - tx) + at(x1, y0, c) * tx;
                const float bot = at(x0, y1, c) * (1.0f - tx) + at(x1, y1, c) * tx;
                out[c] = top * (1.0f - ty) + bot * ty;
            }
            return out;
        }

        // Premultiplied-alpha composite of `fg` (colour space `fg_cs`) over `bg_sdr` (already in SDR sRGB).
        Rgba8Image compositeOverSdr(const Rgba8Image& bg_sdr, const Rgba8Image& fg, uint32_t fg_cs)
        {
            const uint32_t w = std::max(bg_sdr.width, fg.width);
            const uint32_t h = std::max(bg_sdr.height, fg.height);
            const ColorEncoding fg_enc =
                encodingOfDxgiColorSpace(fg_cs).value_or(encodingOfTarget(PresentTarget::sdr));
            const HdrLuminance l = wantedHdr().value_or(kDefaultHdrLuminance);
            const ColorConversion conv =
                makeColorConversion(fg_enc, encodingOfTarget(PresentTarget::sdr), kHdrReferenceWhiteNits,
                                    l.max_tone_map_luminance);
            Rgba8Image out{};
            out.width = w;
            out.height = h;
            out.pixels.resize(size_t{w} * h * 4);
            for (uint32_t y = 0; y < h; ++y)
            {
                for (uint32_t x = 0; x < w; ++x)
                {
                    const auto bg = sampleRgba8(bg_sdr, x, y, w, h);
                    const auto f = sampleRgba8(fg, x, y, w, h);
                    const Rgb c = compositeColor(conv, {f[0], f[1], f[2]}, f[3], {bg[0], bg[1], bg[2]});
                    const size_t i = (size_t{y} * w + x) * 4;
                    for (int k = 0; k < 3; ++k)
                    {
                        out.pixels[i + k] = static_cast<uint8_t>(std::lround(std::clamp(c[k], 0.0f, 1.0f) * 255.0f));
                    }
                    out.pixels[i + 3] = 255;
                }
            }
            return out;
        }

        std::optional<PresentSource> extractPlane(const Device& dev, const PresentPlaneParameters& plane,
                                                  const ResourceObj** out_res)
        {
            const ResourceObj* res = plane.resource_count && plane.resources && plane.resources[0]
                                         ? guestCast<ResourceObj>(plane.resources[0])
                                         : nullptr;
            if (out_res)
            {
                *out_res = res;
            }
            if (!res || !res->va)
            {
                return std::nullopt;
            }
            PresentSource s{};
            s.va = res->va;
            s.size = res->size;
            s.width = static_cast<uint32_t>(res->desc.width);
            s.height = res->desc.height;
            s.row_texels = s.width;
            s.format = presentFormatFromDxgi(res->desc.format);
            s.color_space = plane.color_space;
            // Targets d3d12_xs rendered live in shadow images (vk_images.hpp); the guest memory is only read for
            // targets the GPU never touched (it would be the console's 64KB_R_X tiling, shown as linear).
            if (dev.images)
            {
                std::lock_guard il(dev.images->mutex());
                if (VkGuestImage* img = dev.images->find(s.va, s.width, s.height); img && img->gpu_written)
                {
                    s.image = img->image;
                    s.format = img->desc.format;
                }
            }
            if (plane.src_view_rects)
            {
                const Rect& r = plane.src_view_rects[0];
                s.src = VkRect2D{{r.left, r.top},
                                 {static_cast<uint32_t>(std::max(0, r.right - r.left)),
                                  static_cast<uint32_t>(std::max(0, r.bottom - r.top))}};
            }
            if (s.format == VK_FORMAT_UNDEFINED)
            {
                return std::nullopt;
            }
            return s;
        }

        // Saves one F10 screenshot of the presented image to AME_SCREENSHOT_DIR (default ./ame-screenshots) and posts
        // a toast notification. Requires presentation::mutex.
        void saveScreenshot(Device& dev, VkQueueState& after, uint64_t frame,
                            const std::optional<PresentSource>& source, const std::optional<PresentSource>& overlay,
                            bool notify)
        {
            const PresentSource* primary = (source && source->image != VK_NULL_HANDLE)
                                               ? &*source
                                               : ((overlay && overlay->image != VK_NULL_HANDLE) ? &*overlay : nullptr);
            if (!primary)
            {
                AME_LOG_WARN("d3d12_xs", "screenshot: frame %llu has no GPU-written image",
                             static_cast<unsigned long long>(frame));
                if (notify)
                {
                    overlayNotify("Screenshot failed: no image");
                }
                return;
            }
            if (dev.images)
            {
                dev.images->pin();
            }
            struct UnpinOnExit
            {
                Device& dev;
                ~UnpinOnExit()
                {
                    if (dev.images)
                    {
                        dev.images->unpin();
                    }
                }
            } unpin{dev};
            auto img = readImageRgba8(*dev.vk, primary->image, primary->format, primary->width, primary->height, after);
            if (!img)
            {
                AME_LOG_WARN("d3d12_xs", "screenshot: could not read frame %llu (format %d)",
                             static_cast<unsigned long long>(frame), primary->format);
                if (notify)
                {
                    overlayNotify("Screenshot failed");
                }
                return;
            }
            if (auto sdr = toneMapToSdr(*img, primary->color_space))
            {
                img = std::move(*sdr);
            }
            if (source && source->image != VK_NULL_HANDLE && overlay && overlay->image != VK_NULL_HANDLE)
            {
                if (auto ov = readImageRgba8(*dev.vk, overlay->image, overlay->format, overlay->width, overlay->height,
                                             after))
                {
                    img = compositeOverSdr(*img, *ov, overlay->color_space);
                }
            }
            const std::filesystem::path dir = ame::config().present.screenshot_dir;
            std::error_code ec;
            std::filesystem::create_directories(dir, ec);
            const std::time_t now_t = std::time(nullptr);
            std::tm tm_now{};
#if defined(_WIN32)
            localtime_s(&tm_now, &now_t);
#else
            localtime_r(&now_t, &tm_now);
#endif
            char stamp[32];
            std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &tm_now);
            char name[96];
            std::snprintf(name, sizeof(name), "ame_%s_f%llu.png", stamp, static_cast<unsigned long long>(frame));
            const std::filesystem::path path = dir / name;
            if (writePng(path, *img))
            {
                AME_LOG_INFO("d3d12_xs", "screenshot saved: %s (%ux%u)", path.string().c_str(), img->width,
                             img->height);
                if (notify)
                {
                    overlayNotify(std::string("Screenshot saved: ") + name);
                }
            }
            else
            {
                AME_LOG_WARN("d3d12_xs", "screenshot: failed to write %s", path.string().c_str());
                if (notify)
                {
                    overlayNotify("Screenshot failed: write error");
                }
            }
        }

        // AME_SNAP_PEEK=<va>:<bytes>[,...]: guest memory (title globals) logged with each dumped frame.
        void logSnapPeeks(uint64_t frame)
        {
            for (const PeekList::Peek& peek : ame::config().present.snap_peek.peeks)
            {
                const uint64_t va = peek.va;
                const uint32_t bytes = std::min<uint32_t>(peek.bytes, 256u);
                std::vector<uint8_t> data(bytes);
                std::string hex;
                if (platform::vmRead(va, data.data(), data.size()))
                {
                    char part[4];
                    for (uint8_t x : data)
                    {
                        std::snprintf(part, sizeof(part), "%02x", x);
                        hex += part;
                    }
                }
                else
                {
                    hex = "(unreadable)";
                }
                AME_LOG_INFO("d3d12_xs", "frame dump: frame %llu peek %llx: %s", static_cast<unsigned long long>(frame),
                             static_cast<unsigned long long>(va), hex.c_str());
            }
        }

        // Requires presentation::mutex.
        void dumpFrame(FrameDumpConfig& c, Device& dev, VkQueueState& after, uint64_t frame,
                        const std::optional<PresentSource>& source, const std::optional<PresentSource>& overlay)
        {
            PassDump& passes = passDumps();
            bool traced = false;
            if (passes.armed.load(std::memory_order_acquire))
            {
                std::lock_guard pl(passes.mutex);
                traced = passes.frame == frame;
                passes.armed.store(false, std::memory_order_release);
            }
            const uint64_t draws_total = dev.draws_total.load(std::memory_order_relaxed);
            const uint64_t frame_draws = draws_total - std::exchange(c.draws_seen, draws_total);
            bool due = frame >= std::max(c.first, c.next) && frame_draws >= c.min_draws && c.dumped < c.count;
            // The frame that just ended has been traced.
            uint32_t trace_frames = passes.trace_frames.load(std::memory_order_relaxed);
            if (trace_frames != 0u)
            {
                passes.trace_frames.store(--trace_frames, std::memory_order_relaxed);
            }
            if (c.snap && c.snap_at != 0)
            {
                due = frame >= c.snap_at;
                c.snap_at = due ? 0 : c.snap_at;
            }
            else if (c.snap && due)
            {
                std::error_code snap_ec;
                due = std::filesystem::remove(c.dir / "snap", snap_ec);
                if (platform::HostWindow* win = environment().window; win && win->takeSnapRequest())
                {
                    AME_LOG_INFO("d3d12_xs", "snap armed (F9)");
                    due = true;
                }
                if (const TraceDumpSpec& td = ame::config().debug.trace_dump; due && td.snap)
                {
                    // Frames frame+1 .. frame+frames are traced; the snapshot dumps the last of them.
                    passes.trace_frames.store(td.frames, std::memory_order_relaxed);
                    c.snap_at = frame + td.frames - 1u;
                    AME_LOG_INFO("d3d12_xs", "trace dump: traced dispatches of frames %llu-%llu",
                                 static_cast<unsigned long long>(frame + 1u),
                                 static_cast<unsigned long long>(frame + td.frames));
                    due = frame >= c.snap_at;
                    c.snap_at = due ? 0 : c.snap_at;
                }
            }
            if (c.dir.empty() || (!traced && !due))
            {
                return;
            }
            if (!traced)
            {
                logSnapPeeks(frame);
                ++c.dumped;
                c.next = frame + c.every;
                if (c.passes || c.draw_log)
                {
                    std::lock_guard pl(passes.mutex);
                    passes.pass_targets.store(c.passes, std::memory_order_relaxed);
                    passes.dir = c.dir;
                    passes.frame = frame + 1;
                    passes.submission = 0;
                    passes.draws = c.draws;
                    passes.draw_log = c.draw_log;
                    passes.raw = c.raw;
                    passes.armed.store(true, std::memory_order_release);
                }
            }
            std::error_code ec;
            std::filesystem::create_directories(c.dir, ec);
            if (dev.images)
            {
                dev.images->pin();
            }
            struct UnpinOnExit
            {
                Device& dev;
                ~UnpinOnExit()
                {
                    if (dev.images)
                    {
                        dev.images->unpin();
                    }
                }
            } unpin{dev};
            char name[96];
            const PresentSource* primary = (source && source->image != VK_NULL_HANDLE)
                                               ? &*source
                                               : ((overlay && overlay->image != VK_NULL_HANDLE) ? &*overlay : nullptr);
            if (primary)
            {
                std::snprintf(name, sizeof(name), "frame%06llu.png", static_cast<unsigned long long>(frame));
                auto img = readImageRgba8(*dev.vk, primary->image, primary->format, primary->width, primary->height,
                                          after);
                if (!img)
                {
                    AME_LOG_WARN("d3d12_xs", "frame dump: could not read %s (format %d)", name, primary->format);
                    return;
                }
                std::optional<Rgba8Image> ov_img;
                if (source && source->image != VK_NULL_HANDLE && overlay && overlay->image != VK_NULL_HANDLE)
                {
                    ov_img = readImageRgba8(*dev.vk, overlay->image, overlay->format, overlay->width, overlay->height,
                                            after);
                }
                if (auto sdr = toneMapToSdr(*img, primary->color_space))
                {
                    writeDump(c.dir / name, *img, "presented");
                    if (ov_img)
                    {
                        sdr = compositeOverSdr(*sdr, *ov_img, overlay->color_space);
                    }
                    std::snprintf(name, sizeof(name), "frame%06llu_sdr.png", static_cast<unsigned long long>(frame));
                    writeDump(c.dir / name, *sdr,
                              ov_img ? "presented + overlay, tone-mapped to SDR" : "presented, tone-mapped to SDR");
                }
                else
                {
                    if (ov_img)
                    {
                        img = compositeOverSdr(*img, *ov_img, overlay->color_space);
                    }
                    writeDump(c.dir / name, *img, ov_img ? "presented + overlay" : "presented");
                }
            }
            else
            {
                AME_LOG_INFO("d3d12_xs", "frame dump: frame %llu presents no GPU-written image",
                             static_cast<unsigned long long>(frame));
            }
            if (!c.targets || !dev.images)
            {
                return;
            }
            struct Target
            {
                uint64_t va;
                VkImage image;
                VkFormat format;
                uint32_t width, height;
            };
            std::vector<Target> targets;
            {
                std::lock_guard il(dev.images->mutex());
                dev.images->eachImage([&](VkGuestImage& img) {
                    const VkImageDesc& d = img.desc;
                    if (img.gpu_written && d.type == VK_IMAGE_TYPE_2D && d.samples == VK_SAMPLE_COUNT_1_BIT &&
                        frameDumpSupported(d.format))
                    {
                        targets.push_back({d.va, img.image, d.format, d.width, d.height});
                    }
                });
            }
            for (const Target& t : targets)
            {
                std::snprintf(name, sizeof(name), "frame%06llu_%011llx_%ux%u_f%d.png",
                              static_cast<unsigned long long>(frame), static_cast<unsigned long long>(t.va), t.width,
                              t.height, t.format);
                dumpImage(*dev.vk, after, c.dir / name, t.image, t.format, t.width, t.height, "target");
            }
        }

        struct Presentation
        {
            std::mutex mutex{};
            std::unique_ptr<VkPresenter> presenter{};
            uint64_t frames{0};
            uint32_t presents_in_window{0};
            Clock::time_point window_start{Clock::now()};
            Clock::time_point last_present_time{};
            // Idle presents (overlayMain): what was last shown and when, to show it again with the current overlay.
            Device* idle_dev{nullptr};
            VkQueueState* idle_queue{nullptr};
            std::optional<PresentSource> idle_source{};
            std::optional<PresentSource> idle_overlay{};
            Clock::time_point last_shown{};
            Clock::time_point fps_window_start{Clock::now()};
            uint32_t fps_window_frames{0};
            double last_fps{0.0};
            double last_frame_ms{0.0};
            uint64_t prev_draws_total{0};
            uint64_t last_frame_draws{0};
            uint64_t last_clears_per_frame{0};
            uint64_t last_skipped_per_frame{0};
            bool overlay_on{false};
            bool debug_overlay_headless{false};
            CompileOverlay overlay{};
            ShaderBuildStats prev_shader_stats{};
            StartupLogo startup_logo{};
            std::string overlay_shown{}; // the overlay thread's latest text; PresentX draws this one
            uint64_t input_generation{~uint64_t{0}};
            std::unordered_map<uint32_t, std::string> connected_gamepads{};
            FrameDumpConfig dump{};
            uint64_t logged_plane_sig{0}; // plane count + colour spaces when last logged
        };

        Presentation& presenting()
        {
            // Never destroyed: the detached overlay thread may still use it during exit.
            static Presentation& p = *new Presentation{};
            return p;
        }

        // Tracks connected gamepads in InputHub and pushes connect/disconnect notifications. Requires p.mutex.
        void syncControllers(Presentation& p)
        {
            platform::InputHub* hub = environment().input;
            if (!hub)
            {
                return;
            }
            const uint64_t gen = hub->deviceGeneration();
            if (gen == p.input_generation)
            {
                return;
            }
            p.input_generation = gen;
            std::unordered_map<uint32_t, std::string> current;
            for (const platform::InputDeviceDesc& d : hub->devices())
            {
                if (d.kind != platform::InputDeviceKind::gamepad || !d.connected)
                {
                    continue;
                }
                current.emplace(d.id, d.name);
                if (!p.connected_gamepads.contains(d.id) && p.overlay_on)
                {
                    overlayNotify(d.name.empty() ? "Controller connected" : "Controller connected: " + d.name);
                }
            }
            for (const auto& [id, name] : p.connected_gamepads)
            {
                if (!current.contains(id) && p.overlay_on)
                {
                    overlayNotify(name.empty() ? "Controller disconnected" : "Controller disconnected: " + name);
                }
            }
            p.connected_gamepads = std::move(current);
        }

        // Formats the F12 debug HUD for the current frame. Requires p.mutex.
        std::string buildDebugOverlay(const Presentation& p, const Device& dev,
                                      const std::optional<PresentSource>& source)
        {
            DebugOverlayInfo info{};
            info.version = runtimeVersion();
            info.console = environment().console == ConsoleModel::series_x ? "Series X" : "Series S";
            info.fps = p.last_fps;
            info.frame_ms = p.last_frame_ms;
            info.frame = p.frames;
            info.master_gpu = dev.vk ? std::string_view(dev.vk->deviceName()) : std::string_view{};
            info.src_width = source ? source->width : 0;
            info.src_height = source ? source->height : 0;
            if (p.presenter)
            {
                const VkExtent2D out = p.presenter->extent();
                info.out_width = out.width;
                info.out_height = out.height;
                info.target = presentTargetName(p.presenter->target());
                info.present_mode = p.presenter->presentModeName();
                info.route = p.presenter->route();
            }
            info.psos = psoCompileCounts();
            info.graphics_psos = dev.graphics_psos.load(std::memory_order_relaxed);
            info.draws = p.last_frame_draws;
            info.clears = p.last_clears_per_frame;
            info.draws_skipped = p.last_skipped_per_frame;
            const int64_t host_bytes =
                mem_stats::get(mem_stats::Category::host_private).bytes.load(std::memory_order_relaxed);
            const int64_t xmem_bytes =
                mem_stats::get(mem_stats::Category::xmem_physical).bytes.load(std::memory_order_relaxed);
            info.host_mib = host_bytes > 0 ? static_cast<uint64_t>(host_bytes) >> 20 : 0;
            info.xmem_mib = xmem_bytes > 0 ? static_cast<uint64_t>(xmem_bytes) >> 20 : 0;
            std::vector<uint32_t> ids;
            ids.reserve(p.connected_gamepads.size());
            for (const auto& [id, _] : p.connected_gamepads)
            {
                ids.push_back(id);
            }
            std::sort(ids.begin(), ids.end());
            for (uint32_t id : ids)
            {
                const std::string& name = p.connected_gamepads.at(id);
                info.controllers.push_back(name.empty() ? "Gamepad" : name);
            }
            return formatDebugOverlay(info);
        }

        // The overlay text for `now`, with the counts since startup, matching the window title. Only the overlay thread
        // calls this, so every frame draws the same text. Requires presentation::mutex.
        std::string overlayText(Presentation& p, Clock::time_point now)
        {
            if (!p.overlay_on)
            {
                return {};
            }
            const CompileCounts counts = psoCompileCounts();
            std::string text = p.overlay.update(counts, now);
            if (!text.empty())
            {
                // The title queues its PSOs a few at a time, so the requested count trails the real total; round up
                // to the next known phase milestone until surpassed.
                CompileCounts shown = counts;
                shown.requested = nextPsoMilestone(counts.requested);
                text = formatCompileProgress(shown);
            }
            if (const auto burst = p.overlay.takeFinishedBurst())
            {
                const ShaderBuildStats cur = shaderBuildStats();
                const ShaderBuildStats& prev = p.prev_shader_stats;
                const uint64_t d_stages = cur.unique_translations - prev.unique_translations;
                const uint64_t d_shaders = cur.unique_shaders - prev.unique_shaders;
                const uint64_t d_xlat_hits = cur.xlat_hits - prev.xlat_hits;
                const uint64_t d_xlat_total = d_xlat_hits + (cur.xlat_misses - prev.xlat_misses);
                const uint64_t d_bin_hits = cur.bin_hits - prev.bin_hits;
                const uint64_t d_bin_total = d_bin_hits + (cur.bin_misses - prev.bin_misses);
                p.prev_shader_stats = cur;
                AME_LOG_INFO("d3d12_xs",
                             "created %llu PSOs (%llu failed) in %.1f s (unique: %llu stages, %llu shaders; "
                             "cache xlat %llu/%llu, bin %llu/%llu)",
                             static_cast<unsigned long long>(burst->counts.finished),
                             static_cast<unsigned long long>(burst->counts.failed),
                             std::chrono::duration<double>(burst->duration).count(),
                             static_cast<unsigned long long>(d_stages), static_cast<unsigned long long>(d_shaders),
                             static_cast<unsigned long long>(d_xlat_hits),
                             static_cast<unsigned long long>(d_xlat_total),
                             static_cast<unsigned long long>(d_bin_hits),
                             static_cast<unsigned long long>(d_bin_total));
            }
            return text;
        }

        // The stored plane with its shadow image looked up again: the title may have released the target since.
        const PresentSource* idlePlane(const Device& dev, std::optional<PresentSource>& plane)
        {
            if (!plane)
            {
                return nullptr;
            }
            if (plane->image != VK_NULL_HANDLE)
            {
                if (!dev.images)
                {
                    return nullptr;
                }
                std::lock_guard il(dev.images->mutex());
                VkGuestImage* img = dev.images->find(plane->va, plane->width, plane->height);
                if (!img || !img->gpu_written)
                {
                    plane.reset();
                    return nullptr;
                }
                plane->image = img->image;
            }
            return &*plane;
        }

        // Shows the last frame again, with the current overlay text, when nothing was presented for a while.
        // Called with the presentation mutex held, like PresentX, so the two never race for a swapchain image.
        void idlePresent(Presentation& p, Clock::time_point now)
        {
            if (!p.presenter || !p.idle_dev || !p.idle_queue || now - p.last_shown < kIdlePresentInterval)
            {
                return;
            }
            const PresentSource* source = idlePlane(*p.idle_dev, p.idle_source);
            const PresentSource* overlay = source ? idlePlane(*p.idle_dev, p.idle_overlay) : nullptr;
            const std::string notifications = p.overlay_on ? overlayNotifications().update(now) : std::string{};
            const std::string_view logo = (p.overlay_on && p.frames == 0) ? runtimeVersion() : std::string_view{};
            p.presenter->present(source, *p.idle_queue,
                                 {.bottom_left = p.overlay_shown, .logo_version = logo, .notifications = notifications},
                                 overlay);
            p.last_shown = now;
        }

        // Computes the overlay text once per tick for PresentX to draw, mirrors it into the window title, and
        // presents the last frame again when the title has not presented for kIdlePresentInterval.
        void overlayMain()
        {
            platform::HostWindow* win = environment().window;
            std::string base_title;
            if (win)
            {
                win->runOnUiThread([&] { base_title = win->title(); });
            }
            std::string titled;
            Clock::time_point titled_at{};
            for (;;)
            {
                std::this_thread::sleep_for(kOverlayTick);
                auto& p = presenting();
                const auto now = Clock::now();
                std::string text;
                {
                    std::lock_guard lock(p.mutex);
                    syncControllers(p);
                    text = overlayText(p, now);
                    p.overlay_shown = text.empty() ? std::string{} : std::string(kFirstRunHint) + text;
                    idlePresent(p, now);
                }
                if (win && text != titled && (text.empty() || now - titled_at >= kTitleUpdateInterval))
                {
                    titled = text;
                    titled_at = now;
                    const std::string title = text.empty() ? base_title : base_title + " - " + text;
                    win->runOnUiThread([&] { win->setTitle(title); });
                }
            }
        }

        VkExtent2D windowExtent()
        {
            int w = 0;
            int h = 0;
            if (platform::HostWindow* win = environment().window)
            {
                win->drawableSize(w, h);
            }
            return VkExtent2D{static_cast<uint32_t>(std::max(w, 0)), static_cast<uint32_t>(std::max(h, 0))};
        }
    } // namespace

    void presentAttach(Device& dev)
    {
        auto& p = presenting();
        std::lock_guard lock(p.mutex);
        if (const std::string& v = ame::config().present.dump; !v.empty())
        {
            p.dump = parseFrameDump(v.c_str());
            AME_LOG_INFO("d3d12_xs", "present: dumping every %llu frame(s) from %llu to %s%s",
                         static_cast<unsigned long long>(p.dump.every), static_cast<unsigned long long>(p.dump.first),
                         p.dump.dir.string().c_str(), p.dump.targets ? " with the GPU-written targets" : "");
        }
        p.overlay_on = overlayEnabled();
        if (ame::config().present.debug_overlay)
        {
            p.debug_overlay_headless = true;
        }
        std::thread(overlayMain).detach();
        p.presenter = VkPresenter::create(*dev.vk, windowExtent, wantedHdr());
        if (!p.presenter)
        {
            AME_LOG_INFO("d3d12_xs", "present: headless (no window surface); PresentX only counts frames");
            return;
        }
        const VkExtent2D e = p.presenter->extent();
        AME_LOG_INFO("d3d12_xs", "present: title window HWND 0x%llX is the host window (%ux%u)",
                     static_cast<unsigned long long>(user32MainWindow()), e.width, e.height);
        // Wayland maps the window only once something is presented; show a first frame (with the startup logo) right
        // away so it stays visible through the initial shader compilation period before the first PresentX.
        syncControllers(p);
        const std::string notifications = p.overlay_on ? overlayNotifications().update(Clock::now()) : std::string{};
        const std::string_view logo = p.overlay_on ? runtimeVersion() : std::string_view{};
        p.presenter->present(nullptr, dev.vk->universalQueue(), {.logo_version = logo, .notifications = notifications});
        p.idle_dev = &dev;
        p.idle_queue = &dev.vk->universalQueue();
        p.last_shown = Clock::now();
    }

    Hresult AME_WINABI queuePresentX(CommandQueueObj* self, uint32_t plane_count,
                                       const PresentPlaneParameters* planes, const PresentParameters* params)
    {
        // xgs12_pc_xs.dll CDevice::Present (0x1800b3bc0) validation rules (Q8 / Q13).
        constexpr Hresult kHrDeviceRemoved = 0x88760870u; // D3DERR_DEVICEREMOVED
        if (self && self->suspended)
        {
            return kHrDeviceRemoved;
        }
        if (plane_count > kPresentPlanesMax || (plane_count != 0 && !planes))
        {
            return kHrInvalidArg;
        }
        if (params && ((params->flags & 0x7FFFFFF0u) != 0u || params->view_count > 8u))
        {
            return kHrInvalidArg;
        }
        for (uint32_t i = 0; i < plane_count; ++i)
        {
            const PresentPlaneParameters& pl = planes[i];
            if (pl.resource_count > 2u || (pl.resource_count == 0u && pl.resources != nullptr) ||
                (pl.resource_count != 0u && !pl.resources))
            {
                return kHrInvalidArg;
            }
            if (pl.src_view_rects)
            {
                const Rect& r = pl.src_view_rects[0];
                if (r.right < r.left || r.bottom < r.top)
                {
                    return kHrInvalidArg;
                }
            }
        }
        if (plane_count == 0)
        {
            return kHrOk; // nothing to show (GTA 6 does this when it tears down its display state)
        }

        // Frame pacing runs on the calling title thread before entering the per-queue parked FIFO so a parked waiter
        // thread never sleeps for a frame interval.
        const FramePipelineToken token =
            planes[0].token ? planes[0].token : (plane_count > 1 ? planes[1].token : FramePipelineToken{0});
        {
            auto& c = frames();
            FrameTimes times{};
            times.token = token;
            times.present_call = qpcOf(FrameTime::now());
            times.plane_count = plane_count;
            std::unique_lock fl(c.mutex);
            auto it = std::find_if(c.origins.begin(), c.origins.end(),
                                   [&](const auto& o) { return o.first == token; });
            if (it != c.origins.end())
            {
                times.origin = qpcOf(it->second);
                const auto origin = std::min(it->second, FrameTime::now() + 4 * c.interval);
                fl.unlock();
                std::this_thread::sleep_until(origin);
                fl.lock();
            }
            c.presented_token = std::max(c.presented_token, token);
            if (token != 0)
            {
                const auto queued = FrameTime::now();
                times.present_queue = qpcOf(queued);
                if (times.origin == 0)
                {
                    times.origin = times.present_call;
                }
                // Shown at the next interval boundary of the display clock.
                const auto since = queued - c.start;
                const auto intervals =
                    since <= FrameTime::duration::zero()
                        ? 0
                        : (since + c.interval - FrameTime::duration(1)) / c.interval;
                times.vsync = qpcOf(c.start + intervals * c.interval);
                c.history.push_back(times);
                if (c.history.size() > 17)
                {
                    c.history.pop_front();
                }
            }
            c.cv.notify_all();
        }

        struct CapturedPlane
        {
            ResourceObj* res{nullptr};
            uint32_t color_space{0};
            bool has_rect{false};
            Rect rect{};
        };
        struct CapturedPresent
        {
            uint32_t plane_count{0};
            uint32_t flags{0};
            std::array<CapturedPlane, kPresentPlanesMax> planes{};
            ~CapturedPresent()
            {
                for (uint32_t i = 0; i < plane_count; ++i)
                {
                    if (planes[i].res)
                    {
                        objRelease(planes[i].res);
                    }
                }
            }
        };
        auto cap = std::make_shared<CapturedPresent>();
        cap->plane_count = plane_count;
        cap->flags = params ? params->flags : 0u;
        for (uint32_t i = 0; i < plane_count; ++i)
        {
            CapturedPlane& dst = cap->planes[i];
            dst.color_space = planes[i].color_space;
            if (planes[i].resource_count && planes[i].resources && planes[i].resources[0])
            {
                dst.res = guestCast<ResourceObj>(planes[i].resources[0]);
                objectAddRef(dst.res->refCount());
            }
            if (planes[i].src_view_rects)
            {
                dst.has_rect = true;
                dst.rect = planes[i].src_view_rects[0];
            }
        }

        // PresentX joins the queue's per-D3D-queue parked FIFO so any parked DIRECT work finishes in stream order
        // before presenting (never flushes parked work early and never presents an incomplete frame).
        submitOnCommandQueue(*self, [self, cap = std::move(cap)] {
            {
                VkQueueState& q = *self->queue;
                std::lock_guard ql(q.submit_mutex);
                if (!self->waits.empty())
                {
                    auto pending_waits = std::exchange(self->waits, {});
                    self->dev->vk->submit(q, {}, pending_waits, {}, {});
                }
            }
            auto& p = presenting();
            std::lock_guard lock(p.mutex);
            ++p.frames;

            auto make_plane = [&](uint32_t idx, void*& res_slot, Rect& rect_slot) {
                PresentPlaneParameters pl{};
                const CapturedPlane& cp = cap->planes[idx];
                pl.color_space = cp.color_space;
                if (cp.res)
                {
                    res_slot = cp.res;
                    pl.resource_count = 1;
                    pl.resources = &res_slot;
                }
                if (cp.has_rect)
                {
                    rect_slot = cp.rect;
                    pl.src_view_rects = &rect_slot;
                }
                return pl;
            };
            void* res_slot0 = nullptr;
            void* res_slot1 = nullptr;
            Rect rect_slot0{};
            Rect rect_slot1{};
            const PresentPlaneParameters pl0 = make_plane(0, res_slot0, rect_slot0);
            const PresentPlaneParameters pl1 = cap->plane_count > 1 ? make_plane(1, res_slot1, rect_slot1) : PresentPlaneParameters{};

            // GDK hardware-overlays.md plane order:
            //   - SDR + SDR: plane 0 = background scene, plane 1 = premultiplied-alpha UI overlay.
            //   - HDR on plane 1 (SDR or HDR on plane 0): plane 1 = background HDR scene, plane 0 = UI overlay.
            //   - HDR on plane 0 + SDR on plane 1: plane 1 is the GameDVR SDR mirror, not an overlay.
            const ResourceObj* res0 = nullptr;
            const ResourceObj* res1 = nullptr;
            std::optional<PresentSource> p0 = extractPlane(*self->dev, pl0, &res0);
            std::optional<PresentSource> p1 =
                cap->plane_count > 1 ? extractPlane(*self->dev, pl1, &res1) : std::nullopt;
            const std::optional<ColorEncoding> e0 = encodingOfDxgiColorSpace(pl0.color_space);
            const std::optional<ColorEncoding> e1 =
                cap->plane_count > 1 ? encodingOfDxgiColorSpace(pl1.color_space) : std::nullopt;
            const bool p0_hdr = e0 && e0->hdr();
            const bool p1_hdr = e1 && e1->hdr();

            std::optional<PresentSource> source;
            std::optional<PresentSource> overlay;
            const ResourceObj* bg_res = res0;
            const ResourceObj* ov_res = nullptr;
            if (cap->plane_count > 1)
            {
                if (p1_hdr)
                {
                    source = std::move(p1);
                    overlay = std::move(p0);
                    bg_res = res1;
                    ov_res = res0;
                }
                else if (!p0_hdr)
                {
                    source = std::move(p0);
                    overlay = std::move(p1);
                    bg_res = res0;
                    ov_res = res1;
                }
                else
                {
                    source = std::move(p0);
                    bg_res = res0;
                }
            }
            else
            {
                source = std::move(p0);
            }
            if (!source && overlay)
            {
                source = std::move(overlay);
                overlay.reset();
                bg_res = ov_res;
                ov_res = nullptr;
            }

            const uint64_t plane_sig = (uint64_t{cap->plane_count} << 48) |
                                       (uint64_t{pl0.color_space & 0xFFFFu} << 24) |
                                       (cap->plane_count > 1 ? uint64_t{pl1.color_space & 0xFFFFu} : 0u) | 1ull;
            if (p.logged_plane_sig != plane_sig)
            {
                p.logged_plane_sig = plane_sig;
                std::string plane1_desc;
                if (cap->plane_count > 1)
                {
                    plane1_desc = ", plane 1 colour space " + std::to_string(pl1.color_space) + " (" +
                                  (!e1 ? "unsupported" : e1->hdr() ? "HDR" : "SDR") + "), DXGI format " +
                                  std::to_string(res1 ? res1->desc.format : 0);
                }
                AME_LOG_INFO("d3d12_xs", "PresentX: plane 0 colour space %u (%s), DXGI format %u%s; swapchain %s",
                             pl0.color_space, !e0 ? "unsupported" : e0->hdr() ? "HDR" : "SDR",
                             res0 ? res0->desc.format : 0, plane1_desc.c_str(),
                             p.presenter ? presentTargetName(p.presenter->target()) : "none (headless)");
            }
            const auto now = Clock::now();
            const uint64_t draws_now = self->dev->draws_total.load(std::memory_order_relaxed);
            p.last_frame_draws = draws_now - std::exchange(p.prev_draws_total, draws_now);
            g_last_frame_draws.store(p.last_frame_draws, std::memory_order_relaxed);
            if (p.frames == 1)
            {
                p.window_start = now;
                p.fps_window_start = now;
                p.last_present_time = now;
                p.fps_window_frames = 0;
            }
            else
            {
                const double dt_ms = std::chrono::duration<double, std::milli>(now - p.last_present_time).count();
                p.last_present_time = now;
                ++p.fps_window_frames;
                const double fps_secs = std::chrono::duration<double>(now - p.fps_window_start).count();
                if (fps_secs >= 0.5)
                {
                    p.last_fps = p.fps_window_frames / fps_secs;
                    p.last_frame_ms = (fps_secs * 1000.0) / p.fps_window_frames;
                    p.fps_window_frames = 0;
                    p.fps_window_start = now;
                }
                else if (p.last_fps == 0.0 && dt_ms > 0.0)
                {
                    p.last_frame_ms = dt_ms;
                    p.last_fps = 1000.0 / dt_ms;
                }
            }
            syncControllers(p);
            if (p.presenter)
            {
                std::string_view logo;
                if (p.overlay_on && !p.startup_logo.finished())
                {
                    const CompileCounts counts = psoCompileCounts();
                    const bool compiling = counts.requested > counts.finished || !p.overlay_shown.empty();
                    if (p.startup_logo.update(compiling, now))
                    {
                        logo = runtimeVersion();
                    }
                }
                const std::string notifications = p.overlay_on ? overlayNotifications().update(now) : std::string{};
                const platform::HostWindow* win = environment().window;
                const bool show_debug = win ? win->debugOverlay() : p.debug_overlay_headless;
                const std::string debug_text = show_debug ? buildDebugOverlay(p, *self->dev, source) : std::string{};
                p.presenter->setHdr(wantedHdr());
                AME_NVTX_RANGE("present");
                const auto present_start = Clock::now();
                p.presenter->present(source ? &*source : nullptr, *self->queue,
                                     {.bottom_left = p.overlay_shown,
                                      .logo_version = logo,
                                      .debug_info = debug_text,
                                      .notifications = notifications},
                                     overlay ? &*overlay : nullptr);
                if (gpuProfileEnabled())
                {
                    gpuProfilePresent(Clock::now() - present_start);
                }
                p.idle_dev = self->dev;
                p.idle_queue = self->queue;
                p.idle_source = source;
                p.idle_overlay = overlay;
                p.last_shown = Clock::now();
            }
            else if (gpuProfileEnabled())
            {
                // Headless runs have no presenter; the profile windows still count frames.
                gpuProfilePresent({});
            }

            if (self->dev->images)
            {
                self->dev->images->nextFrame();
            }
            dumpFrame(p.dump, *self->dev, *self->queue, p.frames, source, overlay);
            if (platform::HostWindow* win = environment().window; win && win->takeScreenshotRequest())
            {
                saveScreenshot(*self->dev, *self->queue, p.frames, source, overlay, p.overlay_on);
            }
            renderdocFrameBoundary(self->dev->vk->instance(), p.frames);
            if (p.frames == 1)
            {
                // The rate windows start here: before the first present the title is still loading and compiling PSOs.
                std::string ov_desc;
                if (overlay && ov_res)
                {
                    ov_desc = " + overlay " + std::to_string(static_cast<uint32_t>(ov_res->desc.width)) + "x" +
                              std::to_string(ov_res->desc.height) + " fmt " + std::to_string(ov_res->desc.format);
                }
                AME_LOG_INFO("d3d12_xs", "PresentX: first frame %ux%u fmt %u%s -> %s, %llu PSOs (%llu untranslated)",
                             bg_res ? static_cast<uint32_t>(bg_res->desc.width) : 0, bg_res ? bg_res->desc.height : 0,
                             bg_res ? bg_res->desc.format : 0, ov_desc.c_str(),
                             p.presenter ? p.presenter->route().c_str() : "headless",
                             static_cast<unsigned long long>(self->dev->graphics_psos.load()),
                             static_cast<unsigned long long>(self->dev->graphics_psos_untranslated.load()));
                return;
            }
            ++p.presents_in_window;
            const double secs = std::chrono::duration<double>(now - p.window_start).count();
            if (secs >= 1.0)
            {
                const uint64_t draws_window = self->dev->draws.exchange(0);
                const uint64_t skipped_window = self->dev->draws_skipped.exchange(0);
                const uint64_t clears_window = self->dev->clears.exchange(0);
                p.last_clears_per_frame = p.presents_in_window ? (clears_window / p.presents_in_window) : 0;
                p.last_skipped_per_frame = p.presents_in_window ? (skipped_window / p.presents_in_window) : 0;
                const VkImageCache::WriteStats ws =
                    self->dev->images ? self->dev->images->takeWriteStats() : VkImageCache::WriteStats{};
                const auto level = p.presenter ? log::Level::debug : log::Level::info;
                log::write(level, "d3d12_xs",
                           "PresentX: %.1f fps, %ux%u fmt %u, flags %X, %llu draws, %llu skipped, %llu clears, %llu "
                           "re-uploads (%llu watch checks, %.1f MiB hashed), %llu overwritten images retired",
                           p.presents_in_window / secs, bg_res ? static_cast<uint32_t>(bg_res->desc.width) : 0,
                           bg_res ? bg_res->desc.height : 0, bg_res ? bg_res->desc.format : 0, cap->flags,
                           static_cast<unsigned long long>(draws_window), static_cast<unsigned long long>(skipped_window),
                           static_cast<unsigned long long>(clears_window),
                           static_cast<unsigned long long>(ws.reuploads), static_cast<unsigned long long>(ws.watch_checks),
                           ws.hashed_bytes / 1048576.0, static_cast<unsigned long long>(ws.retired_overwritten));
                p.presents_in_window = 0;
                p.window_start = now;
            }
        });
        holdForCompileBacklog(*self);
        return kHrOk;
    }

    Hresult AME_WINABI queueCopyPageMappingsX(CommandQueueObj* self, GpuVa destination, uint32_t range_count,
                                                  const PageMappingRange* ranges, GpuVa pool, uint32_t pool_pages,
                                                  uint32_t flags)
    {
        const PageMappingBatch batch{destination, range_count, 0, ranges};
        return applyPageMappings(*self, std::span(&batch, 1), pool, pool_pages, flags);
    }

    Hresult AME_WINABI queueClearPageMappingsX(CommandQueueObj* self, GpuVa destination, uint32_t page_count,
                                                   uint32_t flags)
    {
        if (page_count == 0 || destination % k64KiB != 0)
        {
            return kHrInvalidArg;
        }
        // clearpagemappingsx.md: one NULL_PAGES range.
        const PageMappingRange range{kPageMappingRangeNullPages, 0, page_count};
        const PageMappingBatch batch{destination, 1, 0, &range};
        return applyPageMappings(*self, std::span(&batch, 1), 0, 0, flags);
    }

    Hresult AME_WINABI queueCopyPageMappingsBatchX(CommandQueueObj* self, uint32_t batch_count,
                                                        const PageMappingBatch* batches, GpuVa pool,
                                                        uint32_t pool_pages, uint32_t flags)
    {
        if (batch_count != 0 && !batches)
        {
            return kHrInvalidArg;
        }
        return applyPageMappings(*self, std::span(batches, batch_count), pool, pool_pages, flags);
    }

    Hresult AME_WINABI devRegisterPagePoolX(Device* /*self*/, GpuVa address, uint32_t pages, uint64_t* out)
    {
        return registerPool(address, pages, 0, out);
    }

    Hresult AME_WINABI devRegisterPagePool2X(Device* /*self*/, GpuVa address, uint32_t pages, uint32_t flags,
                                                 uint64_t* out)
    {
        return registerPool(address, pages, flags, out);
    }

    Hresult AME_WINABI devUnregisterPagePoolX(Device* /*self*/, uint64_t pool)
    {
        auto& r = pools();
        std::lock_guard lock(r.mutex);
        return r.pools.erase(pool) ? kHrOk : kHrInvalidArg;
    }

    Hresult AME_WINABI devSetFrameIntervalX(Device* /*self*/, void* /*output*/, uint32_t length_us, uint32_t period,
                                                uint32_t flags)
    {
        if (length_us == 0 || period > 4)
        {
            return kHrInvalidArg;
        }
        auto& c = frames();
        std::lock_guard lock(c.mutex);
        // xgs12_pc_xs.dll SetFrameInterval (0x1800b7640): changing interval length or flags clears the ORIGIN
        // scheduled bit; WaitFrameEventX(ORIGIN) then fails E_INVALIDARG until ScheduleFrameEventX is called (Q6).
        const auto next_interval = std::chrono::microseconds(length_us);
        if (next_interval != c.interval || flags != c.interval_flags)
        {
            c.origin_scheduled = false;
            c.origin_reschedule_required = true;
        }
        // The period is the pipeline depth (intervals from origin to display), not part of the frame rate. Frames in
        // flight are bounded by the swapchain instead (FIFO presents block).
        c.interval = next_interval;
        c.interval_flags = flags;
        c.period = std::max<uint32_t>(period, 1);
        c.start = FrameTime::now(); // origin indices count from the new interval's start
        c.origins_consumed = 0;
        ++c.interval_epoch;
        AME_LOG_INFO("d3d12_xs", "SetFrameIntervalX: %u us interval, period %u", length_us, period);
        return kHrOk;
    }

    Hresult AME_WINABI devScheduleFrameEventX(Device* /*self*/, uint32_t type, uint32_t offset_us,
                                                  void* /*signals*/, uint32_t /*flags*/)
    {
        if (type > kFrameEventDisplayFlip)
        {
            return kHrInvalidArg;
        }
        auto& c = frames();
        std::lock_guard lock(c.mutex);
        if (type == kFrameEventOrigin)
        {
            if (offset_us >= static_cast<uint32_t>(c.interval.count()))
            {
                return kHrInvalidArg;
            }
            c.origin_scheduled = true;
            c.origin_reschedule_required = false;
        }
        return kHrOk;
    }

    static Hresult waitFrameEvent(uint32_t type, uint32_t timeout_ms, const WaitFrameObjectList* waits,
                                  uint32_t flags, FramePipelineToken* token)
    {
        if (!token || type > kFrameEventDisplayFlip)
        {
            return kHrInvalidArg;
        }
        if (waits && waits->count != 0)
        {
            static std::atomic<bool> logged{false};
            logOnce(logged, "WaitFrameEventX: %u ancillary wait objects ignored", waits->count);
        }
        auto& c = frames();
        std::unique_lock lock(c.mutex);
        if (type == kFrameEventOrigin && c.origin_reschedule_required && !c.origin_scheduled)
        {
            return kHrInvalidArg;
        }
        const auto deadline = timeout_ms == kWaitFrameEventInfinite
                                  ? FrameTime::time_point::max()
                                  : FrameTime::now() + std::chrono::milliseconds(timeout_ms);
        bool signaled = false;
        if (type == kFrameEventDisplayFlip)
        {
            // The flip is PresentX of that token. Waits are capped at two frame intervals so a title that waits
            // for a frame it has not presented yet keeps running.
            const auto cap = std::min(deadline, FrameTime::now() + 2 * c.interval);
            signaled = c.cv.wait_until(lock, cap, [&] { return c.presented_token >= *token; });
            if (!signaled && cap < deadline)
            {
                static std::atomic<bool> logged{false};
                logOnce(logged, "WaitFrameEventX: flip of token %llu never presented; continuing",
                         static_cast<unsigned long long>(*token));
                signaled = true;
            }
        }
        else
        {
            // Origin (and vblank): the next interval boundary after the last one handed out.
            const uint64_t epoch = c.interval_epoch;
            const uint64_t elapsed = static_cast<uint64_t>((FrameTime::now() - c.start) / c.interval);
            const uint64_t next = std::max(c.origins_consumed + 1, elapsed);
            const auto at = c.start + next * c.interval;
            if (at <= deadline)
            {
                lock.unlock();
                std::this_thread::sleep_until(at);
                lock.lock();
                signaled = true;
            }
            else if (deadline != FrameTime::time_point::max())
            {
                lock.unlock();
                std::this_thread::sleep_until(deadline);
                lock.lock();
            }
            if (type == kFrameEventOrigin && c.interval_epoch != epoch)
            {
                // SetFrameIntervalX changed the schedule while we slept (P5): do not write stale `next`.
                if (c.origin_reschedule_required && !c.origin_scheduled)
                {
                    return kHrInvalidArg;
                }
                if (signaled || (flags & kWaitFrameEventFlagProcessTokenOnTimeout))
                {
                    *token = c.next_token++;
                    c.origins.emplace_back(*token, FrameTime::now());
                    if (c.origins.size() > 8)
                    {
                        c.origins.pop_front();
                    }
                }
            }
            else if (type == kFrameEventOrigin && (signaled || (flags & kWaitFrameEventFlagProcessTokenOnTimeout)))
            {
                c.origins_consumed = std::max(c.origins_consumed, next);
                *token = c.next_token++;
                c.origins.emplace_back(*token, at);
                if (c.origins.size() > 8)
                {
                    c.origins.pop_front();
                }
            }
        }
        if (waits && waits->signaled_object_index)
        {
            *waits->signaled_object_index = signaled ? kSignaledObjectIndexPrimary : kSignaledObjectIndexNone;
        }
        return signaled ? kHrOk : kHrFalse;
    }

    Hresult fillFrameStatistics(const FrameTimes* times, const FrameIntervalState& interval, uint64_t now,
                                uint32_t type_set, uint32_t* count, FrameStatistics* statistics)
    {
        constexpr uint32_t kKnown = kFrameStatisticsFrameInterval | kFrameStatisticsFrameEvent |
                                    kFrameStatisticsPowerScaling | kFrameStatisticsRender | kFrameStatisticsPresent |
                                    kFrameStatisticsDisplay | kFrameStatisticsInput;
        if (!count || type_set == 0 || (type_set & ~kKnown) != 0 || (*count != 0 && !statistics))
        {
            return kHrInvalidArg;
        }
        std::array<FrameStatistics, 5> entries;
        std::memset(entries.data(), 0, sizeof(entries)); // the union: zero every member, not only the first
        uint32_t available = 0;
        auto add = [&](uint32_t type) -> FrameStatistics& {
            FrameStatistics& e = entries[available++];
            e.type = type;
            return e;
        };
        if (times)
        {
            const uint64_t interval_qpc = uint64_t(interval.length_us) * 10u;
            if (type_set & kFrameStatisticsFrameInterval)
            {
                FrameStatistics& e = add(kFrameStatisticsFrameInterval);
                e.interval = {interval.length_us, interval.period, interval.flags};
            }
            if (type_set & kFrameStatisticsFrameEvent)
            {
                FrameStatistics& e = add(kFrameStatisticsFrameEvent);
                e.event.event_type = kFrameEventOrigin;
                e.event.wait_call_time = times->origin;
                e.event.signal_time = times->origin;
                e.event.wait_return_time = times->origin;
            }
            if (type_set & kFrameStatisticsRender)
            {
                FrameStatistics& e = add(kFrameStatisticsRender);
                e.render.gpu_write_complete_time = times->present_call;
                const uint64_t busy = times->present_call - std::min(times->origin, times->present_call);
                e.render.gpu_busy_duration = std::min(busy, interval_qpc);
            }
            if (type_set & kFrameStatisticsPresent)
            {
                FrameStatistics& e = add(kFrameStatisticsPresent);
                e.present.plane_count = static_cast<uint8_t>(times->plane_count);
                e.present.view_count = 1;
                e.present.present_call_time = times->present_call;
                e.present.present_queue_time = times->present_queue;
                e.present.present_return_time = times->present_queue;
                e.present.gpu_process_time = times->present_queue;
                e.present.plane_swap_mask = 1;
            }
            if ((type_set & kFrameStatisticsDisplay) && times->vsync <= now)
            {
                FrameStatistics& e = add(kFrameStatisticsDisplay);
                e.display.vsync_time = times->vsync;
                e.display.flip_time = times->vsync;
            }
        }
        if (!statistics)
        {
            *count = available;
            return available ? kHrOk : kHrFalse;
        }
        const uint32_t written = std::min(*count, available);
        std::copy_n(entries.begin(), written, statistics);
        *count = written;
        return written ? kHrOk : kHrFalse;
    }

    Hresult AME_WINABI devGetFrameStatisticsX(Device* /*self*/, FramePipelineToken token, uint32_t type_set,
                                              uint32_t* count, FrameStatistics* statistics)
    {
        auto& c = frames();
        std::lock_guard lock(c.mutex);
        if (token == 0 || token >= c.next_token)
        {
            if (count)
            {
                *count = 0;
            }
            return kHrInvalidArg;
        }
        const auto it = std::find_if(c.history.begin(), c.history.end(),
                                     [&](const FrameTimes& f) { return f.token == token; });
        const FrameIntervalState interval{static_cast<uint32_t>(c.interval.count()), c.period, c.interval_flags};
        return fillFrameStatistics(it != c.history.end() ? &*it : nullptr, interval, qpcOf(FrameTime::now()),
                                   type_set, count, statistics);
    }

    Hresult AME_WINABI devWaitFrameEventX(Device* /*self*/, uint32_t type, uint32_t timeout_ms,
                                          const WaitFrameObjectList* waits, uint32_t flags, FramePipelineToken* token)
    {
        AME_NVTX_RANGE("WaitFrameEventX");
        if (!gpuProfileEnabled())
        {
            return waitFrameEvent(type, timeout_ms, waits, flags, token);
        }
        const auto start = Clock::now();
        const Hresult hr = waitFrameEvent(type, timeout_ms, waits, flags, token);
        gpuProfileAddFrameWait(Clock::now() - start);
        return hr;
    }
} // namespace ame::xbox::d3d12
