// d3d12_xs frame pipeline: page mappings, frame pacing and PresentX.

#include "xbox/d3d12/d3d12x_internal.hpp"
#include "xbox/d3d12/frame_dump.hpp"
#include "xbox/d3d12/overlay.hpp"
#include "xbox/d3d12/renderdoc.hpp"
#include "xbox/d3d12/vk_present.hpp"
#include "xbox/display_hdr.hpp"
#include "xbox/hle_modules.hpp"

#include "common/mem_stats.hpp"
#include "platform/host_input.hpp"
#include "platform/host_window.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <cstdio>
#include <cstdlib>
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

        // Expands the ranges of one destination into runs; false when a range is malformed or leaves the pool.
        bool expandRanges(GpuVa destination, std::span<const PageMappingRange> ranges, GpuVa pool,
                           uint64_t pool_pages, uint64_t page_bytes, std::vector<MappingRun>& out)
        {
            const uint64_t sub_pages = page_bytes / k64KiB;
            if (destination == 0 || destination % page_bytes != 0)
            {
                return false;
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
            if ((pool != 0 && (pool % k64KiB != 0 || pool_pages == 0)) || (flags & ~3u) != 0)
            {
                return kHrInvalidArg;
            }
            std::vector<MappingRun> runs;
            for (const PageMappingBatch& b : batches)
            {
                if (b.range_count != 0 && !b.ranges)
                {
                    return kHrInvalidArg;
                }
                if (!expandRanges(b.destination_address, std::span(b.ranges, b.range_count), pool, pool_pages,
                                   page_bytes, runs))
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

            VkBackend& vk = *queue.dev->vk;
            VkQueueState& q = *queue.queue;
            // Holding the queue keeps later submissions on it behind the update.
            std::lock_guard lock(q.submit_mutex);
            if (!(flags & kPageMappingFlagNoHazard) && !vk.waitSubmitted(q, 5 * kSecondNs))
            {
                AME_LOG_WARN("d3d12_xs", "CopyPageMappingsX: queue did not drain within 5 s; remapping anyway");
            }
            Hresult hr = kHrOk;
            for (const MappingRun& run : runs)
            {
                // xmem's mapping change hook drops the GPU imports of the destination.
                if (!xmemAliasPages(run.destination, run.sources))
                {
                    hr = kHrInvalidArg;
                }
            }
            if (traceCalls())
            {
                size_t pages = 0;
                for (const auto& run : runs)
                {
                    pages += run.sources.size();
                }
                AME_LOG_DEBUG("d3d12_xs", "CopyPageMappingsX: %zu batches, %zu runs, %zu pages remapped", batches.size(),
                              runs.size(), pages);
            }
            return hr;
        }

        // A display clock without a display: origin events fire every frame interval (SetFrameIntervalX, 60 Hz by
        // default) and each origin wait that returns hands out the next frame token. Flip events complete when
        // PresentX shows the frame of a token.
        struct FrameClock
        {
            std::mutex mutex{};
            std::condition_variable cv{};
            Clock::time_point start{Clock::now()};
            std::chrono::microseconds interval{16667};
            uint64_t origins_consumed{0}; // origin index of the last handed-out frame
            FramePipelineToken next_token{1};
            FramePipelineToken presented_token{0};
            // Origin time of recently handed-out tokens: a frame begun early (token returned on a wait time-out)
            // is not presented before its origin (waitframeeventx.md), which is what paces such titles.
            std::deque<std::pair<FramePipelineToken, Clock::time_point>> origins{};
        };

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

        // Saves one F10 screenshot of the presented image to AME_SCREENSHOT_DIR (default ./ame-screenshots) and posts
        // a toast notification. Requires presentation::mutex.
        void saveScreenshot(Device& dev, VkQueueState& after, uint64_t frame,
                            const std::optional<PresentSource>& source, bool notify)
        {
            if (!source || source->image == VK_NULL_HANDLE)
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
            auto img = readImageRgba8(*dev.vk, source->image, source->format, source->width, source->height, after);
            if (!img)
            {
                AME_LOG_WARN("d3d12_xs", "screenshot: could not read frame %llu (format %d)",
                             static_cast<unsigned long long>(frame), source->format);
                if (notify)
                {
                    overlayNotify("Screenshot failed");
                }
                return;
            }
            if (auto sdr = toneMapToSdr(*img, source->color_space))
            {
                img = std::move(*sdr);
            }
            const char* env_dir = std::getenv("AME_SCREENSHOT_DIR");
            const std::filesystem::path dir = (env_dir && *env_dir) ? std::filesystem::path(env_dir)
                                                                     : std::filesystem::path("ame-screenshots");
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

        // Requires presentation::mutex.
        void dumpFrame(FrameDumpConfig& c, Device& dev, VkQueueState& after, uint64_t frame,
                        const std::optional<PresentSource>& source)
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
            const bool due = frame >= std::max(c.first, c.next) && frame_draws >= c.min_draws && c.dumped < c.count;
            if (c.dir.empty() || (!traced && !due))
            {
                return;
            }
            if (!traced)
            {
                ++c.dumped;
                c.next = frame + c.every;
                if (c.passes)
                {
                    std::lock_guard pl(passes.mutex);
                    passes.dir = c.dir;
                    passes.frame = frame + 1;
                    passes.submission = 0;
                    passes.draws = c.draws;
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
            if (source && source->image != VK_NULL_HANDLE)
            {
                std::snprintf(name, sizeof(name), "frame%06llu.png", static_cast<unsigned long long>(frame));
                const auto img = readImageRgba8(*dev.vk, source->image, source->format, source->width,
                                                  source->height, after);
                if (!img)
                {
                    AME_LOG_WARN("d3d12_xs", "frame dump: could not read %s (format %d)", name, source->format);
                    return;
                }
                writeDump(c.dir / name, *img, "presented");
                // An HDR frame's raw PNG shows signal values (washed out for PQ); also write it as SDR shows it.
                if (const auto sdr = toneMapToSdr(*img, source->color_space))
                {
                    std::snprintf(name, sizeof(name), "frame%06llu_sdr.png", static_cast<unsigned long long>(frame));
                    writeDump(c.dir / name, *sdr, "presented, tone-mapped to SDR");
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
            StartupLogo startup_logo{};
            std::string overlay_shown{}; // the overlay thread's latest text; PresentX draws this one
            uint64_t input_generation{~uint64_t{0}};
            std::unordered_map<uint32_t, std::string> connected_gamepads{};
            FrameDumpConfig dump{};
            uint32_t logged_color_space{0}; // plane 0's colour space + 1 when it was last logged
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
            info.gpu = dev.vk ? std::string_view(dev.vk->deviceName()) : std::string_view{};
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
                AME_LOG_INFO("d3d12_xs", "created %llu PSOs (%llu failed) in %.1f s",
                             static_cast<unsigned long long>(burst->counts.finished),
                             static_cast<unsigned long long>(burst->counts.failed),
                             std::chrono::duration<double>(burst->duration).count());
            }
            return text;
        }

        // Computes the overlay text once per tick for PresentX to draw, and mirrors it into the window title, which
        // is the only progress shown before the title's first PresentX (it creates its first PSOs before presenting).
        // This thread never presents: a second presenting thread would compete with the title for swapchain images.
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
        if (const char* v = std::getenv("AME_PRESENT_DUMP"); v && *v)
        {
            p.dump = parseFrameDump(v);
            AME_LOG_INFO("d3d12_xs", "present: dumping every %llu frame(s) from %llu to %s%s",
                         static_cast<unsigned long long>(p.dump.every), static_cast<unsigned long long>(p.dump.first),
                         p.dump.dir.string().c_str(), p.dump.targets ? " with the GPU-written targets" : "");
        }
        p.overlay_on = overlayEnabled();
        if (const char* v = std::getenv("AME_DEBUG_OVERLAY"); v && std::string_view(v) == "1")
        {
            p.debug_overlay_headless = true;
        }
        if (p.overlay_on)
        {
            std::thread(overlayMain).detach();
        }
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
    }

    Hresult AME_WINABI queuePresentX(CommandQueueObj* self, uint32_t plane_count,
                                       const PresentPlaneParameters* planes, const PresentParameters* params)
    {
        if (plane_count > kPresentPlanesMax || (plane_count != 0 && !planes))
        {
            return kHrInvalidArg;
        }
        if (plane_count == 0)
        {
            return kHrOk; // nothing to show (GTA 6 does this when it tears down its display state)
        }
        auto& p = presenting();
        std::lock_guard lock(p.mutex);
        ++p.frames;

        // Plane 0 is the title's image; a second plane (HUD overlay) would need alpha blending, which a blit
        // cannot do.
        const PresentPlaneParameters& plane = planes[0];
        std::optional<PresentSource> source;
        const ResourceObj* res = plane.resource_count && plane.resources && plane.resources[0]
                                      ? guestCast<ResourceObj>(plane.resources[0])
                                      : nullptr;
        if (res && res->va)
        {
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
            if (self->dev->images)
            {
                std::lock_guard il(self->dev->images->mutex());
                if (VkGuestImage* img = self->dev->images->find(s.va, s.width, s.height); img && img->gpu_written)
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
            if (s.format != VK_FORMAT_UNDEFINED)
            {
                source = s;
            }
        }
        {
            auto& c = frames();
            std::unique_lock fl(c.mutex);
            auto it = std::find_if(c.origins.begin(), c.origins.end(),
                                   [&](const auto& o) { return o.first == plane.token; });
            if (it != c.origins.end())
            {
                const auto origin = std::min(it->second, Clock::now() + 4 * c.interval);
                fl.unlock();
                std::this_thread::sleep_until(origin);
                fl.lock();
            }
            c.presented_token = std::max(c.presented_token, plane.token);
            c.cv.notify_all();
        }

        if (p.logged_color_space != plane.color_space + 1)
        {
            p.logged_color_space = plane.color_space + 1;
            const std::optional<ColorEncoding> e = encodingOfDxgiColorSpace(plane.color_space);
            AME_LOG_INFO("d3d12_xs", "PresentX: plane 0 colour space %u (%s), DXGI format %u%s%s; swapchain %s",
                         plane.color_space, !e ? "unsupported" : e->hdr() ? "HDR" : "SDR", res ? res->desc.format : 0,
                         plane_count > 1 ? ", plane 1 colour space " : "",
                         plane_count > 1 ? std::to_string(planes[1].color_space).c_str() : "",
                         p.presenter ? presentTargetName(p.presenter->target()) : "none (headless)");
        }
        const auto now = Clock::now();
        const uint64_t draws_now = self->dev->draws_total.load(std::memory_order_relaxed);
        p.last_frame_draws = draws_now - std::exchange(p.prev_draws_total, draws_now);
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
            p.presenter->present(source ? &*source : nullptr, *self->queue,
                                 {.bottom_left = p.overlay_shown,
                                  .logo_version = logo,
                                  .debug_info = debug_text,
                                  .notifications = notifications});
        }

        if (self->dev->images)
        {
            self->dev->images->nextFrame();
        }
        dumpFrame(p.dump, *self->dev, *self->queue, p.frames, source);
        if (platform::HostWindow* win = environment().window; win && win->takeScreenshotRequest())
        {
            saveScreenshot(*self->dev, *self->queue, p.frames, source, p.overlay_on);
        }
        renderdocFrameBoundary(self->dev->vk->instance(), p.frames);
        if (p.frames == 1)
        {
            // The rate windows start here: before the first present the title is still loading and compiling PSOs.
            AME_LOG_INFO("d3d12_xs", "PresentX: first frame %ux%u fmt %u -> %s, %llu PSOs (%llu untranslated)",
                         res ? static_cast<uint32_t>(res->desc.width) : 0, res ? res->desc.height : 0,
                         res ? res->desc.format : 0, p.presenter ? p.presenter->route().c_str() : "headless",
                         static_cast<unsigned long long>(self->dev->graphics_psos.load()),
                         static_cast<unsigned long long>(self->dev->graphics_psos_untranslated.load()));
            return kHrOk;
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
                       "re-uploads (%llu watch checks, %.1f MiB hashed)",
                       p.presents_in_window / secs, res ? static_cast<uint32_t>(res->desc.width) : 0,
                       res ? res->desc.height : 0, res ? res->desc.format : 0, params ? params->flags : 0,
                       static_cast<unsigned long long>(draws_window), static_cast<unsigned long long>(skipped_window),
                       static_cast<unsigned long long>(clears_window),
                       static_cast<unsigned long long>(ws.reuploads), static_cast<unsigned long long>(ws.watch_checks),
                       ws.hashed_bytes / 1048576.0);
            p.presents_in_window = 0;
            p.window_start = now;
        }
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
                                                uint32_t /*flags*/)
    {
        if (length_us == 0 || period > 4)
        {
            return kHrInvalidArg;
        }
        auto& c = frames();
        std::lock_guard lock(c.mutex);
        // The period is the pipeline depth (intervals from origin to display), not part of the frame rate. Frames in
        // flight are bounded by the swapchain instead (FIFO presents block).
        c.interval = std::chrono::microseconds(length_us);
        c.start = Clock::now(); // origin indices count from the new interval's start
        c.origins_consumed = 0;
        AME_LOG_INFO("d3d12_xs", "SetFrameIntervalX: %u us interval, period %u", length_us, period);
        return kHrOk;
    }

    Hresult AME_WINABI devScheduleFrameEventX(Device* /*self*/, uint32_t type, uint32_t /*offset_us*/,
                                                  void* /*signals*/, uint32_t /*flags*/)
    {
        return type <= kFrameEventDisplayFlip ? kHrOk : kHrInvalidArg;
    }

    Hresult AME_WINABI devWaitFrameEventX(Device* /*self*/, uint32_t type, uint32_t timeout_ms,
                                              const WaitFrameObjectList* waits, uint32_t flags,
                                              FramePipelineToken* token)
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
        const auto deadline = timeout_ms == kWaitFrameEventInfinite ? Clock::time_point::max()
                                                                    : Clock::now() + std::chrono::milliseconds(timeout_ms);
        bool signaled = false;
        if (type == kFrameEventDisplayFlip)
        {
            // The flip is PresentX of that token. Waits are capped at two frame intervals so a title that waits
            // for a frame it has not presented yet keeps running.
            const auto cap = std::min(deadline, Clock::now() + 2 * c.interval);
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
            const uint64_t elapsed = static_cast<uint64_t>((Clock::now() - c.start) / c.interval);
            const uint64_t next = std::max(c.origins_consumed + 1, elapsed);
            const auto at = c.start + next * c.interval;
            if (at <= deadline)
            {
                lock.unlock();
                std::this_thread::sleep_until(at);
                lock.lock();
                signaled = true;
            }
            else if (deadline != Clock::time_point::max())
            {
                lock.unlock();
                std::this_thread::sleep_until(deadline);
                lock.lock();
            }
            if (type == kFrameEventOrigin && (signaled || (flags & kWaitFrameEventFlagProcessTokenOnTimeout)))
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
} // namespace ame::xbox::d3d12
