#include "xbox/d3d12/overlay.hpp"

#include "common/config.hpp"
#include "common/log.hpp"
#include "xbox/display_hdr.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <utility>

#ifndef AME_VERSION
#define AME_VERSION "DEV"
#endif

namespace ame::xbox::d3d12
{
    namespace
    {
        // Layout: tools/fonts/pcf_to_bitmap.py.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
        constexpr uint8_t kFont[] = {
#embed "overlay_font.bin"
        };
        // Paletted logo: "AMEP", u16 width, u16 height, u16 palette_count, RGBA palette (index 0 transparent), indices.
        constexpr uint8_t kLogo[] = {
#embed "overlay_logo.bin"
        };
#pragma clang diagnostic pop
        static_assert(kFont[0] == 'A' && kFont[1] == 'M' && kFont[2] == 'E' && kFont[3] == 'F');
        constexpr uint32_t kCellWidth = kFont[4];
        constexpr uint32_t kCellHeight = kFont[5];
        constexpr uint8_t kFirstChar = kFont[6];
        constexpr uint32_t kCharCount = kFont[7];
        static_assert(kCellWidth <= 8 && '?' >= kFirstChar && '?' < kFirstChar + kCharCount);
        static_assert(sizeof(kFont) == 8 + kCharCount * kCellHeight);

        static_assert(kLogo[0] == 'A' && kLogo[1] == 'M' && kLogo[2] == 'E' && kLogo[3] == 'P');
        constexpr uint32_t kLogoWidth = uint32_t{kLogo[4]} | (uint32_t{kLogo[5]} << 8);
        constexpr uint32_t kLogoHeight = uint32_t{kLogo[6]} | (uint32_t{kLogo[7]} << 8);
        constexpr uint32_t kLogoPalCount = uint32_t{kLogo[8]} | (uint32_t{kLogo[9]} << 8);
        constexpr size_t kLogoPalOffset = 10;
        constexpr size_t kLogoPixelsOffset = kLogoPalOffset + size_t{kLogoPalCount} * 4;
        static_assert(kLogoWidth > 0 && kLogoHeight > 0 && kLogoPalCount > 1 && kLogoPalCount <= 256);
        static_assert(sizeof(kLogo) == kLogoPixelsOffset + size_t{kLogoWidth} * kLogoHeight);

        constexpr uint32_t kPadding = 2;
        constexpr uint32_t kLineGap = 2;
        constexpr uint32_t kBoxHeight = kCellHeight + 2 * kPadding;
        // Each vkCmdUpdateBuffer takes at most 64 KiB; multi-line HUD boxes upload in 64 KiB chunks up to 256 KiB.
        constexpr uint32_t kMaxUpdateBytes = 65536;
        constexpr uint32_t kMaxBufferBytes = 4 * kMaxUpdateBytes;
        constexpr uint32_t kMaxBoxWidth = kMaxUpdateBytes / (kBoxHeight * 4);

        constexpr uint32_t kLogoPadding = 4;
        constexpr uint32_t kLogoTextGap = 4;
        constexpr uint32_t kLogoBoxHeight = kLogoPadding + kLogoHeight + kLogoTextGap + kCellHeight + kLogoPadding;
        constexpr uint32_t kMaxLogoBoxWidth = kMaxUpdateBytes / (kLogoBoxHeight * 4);
        static_assert(kLogoWidth + 2 * kLogoPadding <= kMaxLogoBoxWidth);

        constexpr uint32_t kOverlayImageWidth = std::max(kMaxBoxWidth, kMaxLogoBoxWidth);
        constexpr uint32_t kOverlayImageHeight = std::max<uint32_t>(256, std::max(kBoxHeight, kLogoBoxHeight));
        constexpr uint32_t kMaxTextLines = (kOverlayImageHeight - 2 * kPadding + kLineGap) / (kCellHeight + kLineGap);

        std::array<uint8_t, 4> encodeSdrBytes(PresentTarget target, const std::array<uint8_t, 4>& srgb) noexcept
        {
            if (target == PresentTarget::sdr)
            {
                return srgb;
            }
            const Rgb c =
                encodeSdrColor(target, {srgb[0] / 255.0f, srgb[1] / 255.0f, srgb[2] / 255.0f}, kHdrReferenceWhiteNits);
            std::array<uint8_t, 4> out{};
            for (int i = 0; i < 3; ++i)
            {
                out[i] = static_cast<uint8_t>(std::lround(std::clamp(c[i], 0.0f, 1.0f) * 255.0f));
            }
            out[3] = srgb[3];
            return out;
        }

        void drawGlyphs(TextBitmap& bmp, std::string_view text, uint32_t x0, uint32_t y0,
                        const std::array<uint8_t, 4>& color)
        {
            for (size_t c = 0; c < text.size(); ++c)
            {
                auto ch = static_cast<uint8_t>(text[c]);
                if (ch < kFirstChar || ch >= kFirstChar + kCharCount)
                {
                    ch = '?';
                }
                const uint8_t* glyph = kFont + 8 + size_t{uint8_t(ch - kFirstChar)} * kCellHeight;
                for (uint32_t y = 0; y < kCellHeight; ++y)
                {
                    for (uint32_t x = 0; x < kCellWidth; ++x)
                    {
                        if (glyph[y] & (0x80u >> x))
                        {
                            const size_t px = size_t{y0 + y} * bmp.width + x0 + c * kCellWidth + x;
                            std::memcpy(&bmp.rgba[px * 4], color.data(), 4);
                        }
                    }
                }
            }
        }

        std::atomic<uint64_t> g_requested{0};
        std::atomic<uint64_t> g_finished{0};
        std::atomic<uint64_t> g_failed{0};
        std::atomic<uint64_t> g_variants_requested{0};
        std::atomic<uint64_t> g_variants_finished{0};
        std::atomic<uint64_t> g_unique_translations{0};
        std::atomic<uint64_t> g_unique_shaders{0};
        std::atomic<uint64_t> g_xlat_hits{0};
        std::atomic<uint64_t> g_xlat_misses{0};
        std::atomic<uint64_t> g_bin_hits{0};
        std::atomic<uint64_t> g_bin_misses{0};

        // AME_DEBUG_COMPILE_DELAY_MS=<ms> stalls the AME_DEBUG_COMPILE_DELAY_AT-th creation (counting from 1; unset:
        // every creation), to reproduce on a warm shader cache what slow driver compiles do to the title (its
        // watchdog, notes 41 and 42).
        void debugCompileDelay(uint64_t index) noexcept
        {
            const uint64_t delay_ms = ame::config().compile.delay_ms;
            const uint64_t at = ame::config().compile.delay_at;
            if (delay_ms != 0 && (at == 0 || index == at))
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
            }
        }

        void barrier(VkCommandBuffer cb, const VkMemoryBarrier2* memory, const VkImageMemoryBarrier2* image)
        {
            VkDependencyInfo di{};
            di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            di.memoryBarrierCount = memory ? 1 : 0;
            di.pMemoryBarriers = memory;
            di.imageMemoryBarrierCount = image ? 1 : 0;
            di.pImageMemoryBarriers = image;
            vkCmdPipelineBarrier2(cb, &di);
        }

        VkImageMemoryBarrier2 imageBarrier(VkImage image, VkImageLayout from, VkImageLayout to,
                                            VkAccessFlags2 dst_access)
        {
            VkImageMemoryBarrier2 b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
            b.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            b.dstAccessMask = dst_access;
            b.oldLayout = from;
            b.newLayout = to;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            return b;
        }

        VkDeviceMemory allocate(VkBackend& vk, const VkMemoryRequirements& req)
        {
            VkMemoryAllocRequest alloc_req{};
            alloc_req.requirements = req;
            alloc_req.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            alloc_req.priority = memory_priority::kCritical;
            alloc_req.allow_host_overflow = true;
            return vk.allocateMemory(alloc_req).memory;
        }
    } // namespace

    CompileHoldMode compileHoldMode() noexcept
    {
        return ame::config().compile.hold;
    }

    bool holdsAtPresent(CompileHoldMode mode, uint64_t last_frame_draws) noexcept
    {
        switch (mode)
        {
        case CompileHoldMode::off:
            return false;
        case CompileHoldMode::loading:
            return last_frame_draws < kWorldFrameDraws;
        case CompileHoldMode::scene:
            return last_frame_draws >= kWorldFrameDraws;
        case CompileHoldMode::always:
            return true;
        }
        return false;
    }

    void psoCompileBegin() noexcept
    {
        debugCompileDelay(g_requested.fetch_add(1, std::memory_order_relaxed) + 1);
    }

    void psoCompileEnd(bool failed) noexcept
    {
        if (failed)
        {
            g_failed.fetch_add(1, std::memory_order_relaxed);
        }
        g_finished.fetch_add(1, std::memory_order_release);
    }

    void variantCompileBegin() noexcept
    {
        g_variants_requested.fetch_add(1, std::memory_order_relaxed);
        psoCompileBegin();
    }

    void variantCompileEnd(bool failed) noexcept
    {
        // AME_DEBUG_VARIANT_DELAY_MS: the build is ready only after this, to see what slow variants do to the title.
        if (const uint64_t delay_ms = ame::config().compile.variant_delay_ms; delay_ms != 0)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        }
        g_variants_finished.fetch_add(1, std::memory_order_release);
        psoCompileEnd(failed);
    }

    CompileCounts variantCompileCounts() noexcept
    {
        CompileCounts c{};
        c.finished = g_variants_finished.load(std::memory_order_acquire);
        c.requested = std::max(g_variants_requested.load(std::memory_order_relaxed), c.finished);
        return c;
    }

    void logSlowCompile(uint64_t code_hash, size_t spirv_words, std::chrono::steady_clock::time_point started) noexcept
    {
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        if (seconds >= 5.0)
        {
            AME_LOG_INFO("d3d12_xs", "slow shader compile: program %016llx, %zu SPIR-V words, %.1f s",
                         static_cast<unsigned long long>(code_hash), spirv_words, seconds);
        }
    }

    CompileCounts psoCompileCounts() noexcept
    {
        // Finished first: a creation counted as finished is then always counted as requested.
        CompileCounts c{};
        c.finished = g_finished.load(std::memory_order_acquire);
        c.failed = g_failed.load(std::memory_order_relaxed);
        c.requested = std::max(g_requested.load(std::memory_order_relaxed), c.finished);
        c.failed = std::min(c.failed, c.finished);
        return c;
    }

    void noteUniqueTranslation() noexcept
    {
        g_unique_translations.fetch_add(1, std::memory_order_relaxed);
    }

    void noteUniqueShaderObject() noexcept
    {
        g_unique_shaders.fetch_add(1, std::memory_order_relaxed);
    }

    void noteTranslationCacheResult(bool hit) noexcept
    {
        if (hit)
        {
            g_xlat_hits.fetch_add(1, std::memory_order_relaxed);
        }
        else
        {
            g_xlat_misses.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void noteShaderBinaryCacheResult(bool hit) noexcept
    {
        if (hit)
        {
            g_bin_hits.fetch_add(1, std::memory_order_relaxed);
        }
        else
        {
            g_bin_misses.fetch_add(1, std::memory_order_relaxed);
        }
    }

    ShaderBuildStats shaderBuildStats() noexcept
    {
        ShaderBuildStats s{};
        s.unique_translations = g_unique_translations.load(std::memory_order_relaxed);
        s.unique_shaders = g_unique_shaders.load(std::memory_order_relaxed);
        s.xlat_hits = g_xlat_hits.load(std::memory_order_relaxed);
        s.xlat_misses = g_xlat_misses.load(std::memory_order_relaxed);
        s.bin_hits = g_bin_hits.load(std::memory_order_relaxed);
        s.bin_misses = g_bin_misses.load(std::memory_order_relaxed);
        return s;
    }

    bool overlayEnabled()
    {
        return ame::config().present.overlay;
    }

    std::string_view runtimeVersion() noexcept
    {
        return AME_VERSION;
    }

    bool StartupLogo::update(bool compiling, Clock::time_point now)
    {
        if (done_)
        {
            return false;
        }
        if (!presented_)
        {
            presented_ = true;
            first_present_ = now;
        }
        if (!compiling && now - first_present_ >= hold_)
        {
            done_ = true;
            return false;
        }
        return true;
    }

    std::string formatCompileProgress(const CompileCounts& burst)
    {
        char buf[96];
        int n = std::snprintf(buf, sizeof(buf), "Compiling shaders... %llu/%llu",
                              static_cast<unsigned long long>(burst.finished),
                              static_cast<unsigned long long>(burst.requested));
        if (burst.failed != 0 && n > 0 && static_cast<size_t>(n) < sizeof(buf))
        {
            std::snprintf(buf + n, sizeof(buf) - n, " (%llu failed)", static_cast<unsigned long long>(burst.failed));
        }
        return buf;
    }

    uint64_t nextPsoMilestone(uint64_t requested) noexcept
    {
        constexpr uint64_t kMilestones[] = {60753, 84238};
        for (uint64_t m : kMilestones)
        {
            if (requested <= m)
            {
                return m;
            }
        }
        return requested;
    }

    std::string CompileOverlay::update(const CompileCounts& counts, Clock::time_point now)
    {
        if (counts.requested != last_.requested || counts.finished != last_.finished)
        {
            moved_ = now;
            if (!active_)
            {
                active_ = true;
                started_ = now;
            }
        }
        last_ = counts;
        if (!active_)
        {
            return {};
        }
        const CompileCounts burst{counts.requested - base_.requested, counts.finished - base_.finished,
                                   counts.failed - base_.failed};
        if (counts.requested > counts.finished || now - moved_ < linger_)
        {
            return formatCompileProgress(burst);
        }
        finished_ = CompileBurst{burst, moved_ - started_};
        active_ = false;
        base_ = counts;
        return {};
    }

    std::optional<CompileBurst> CompileOverlay::takeFinishedBurst()
    {
        return std::exchange(finished_, std::nullopt);
    }

    void OverlayNotifications::push(std::string message)
    {
        if (message.empty())
        {
            return;
        }
        std::lock_guard lock(mutex_);
        while (entries_.size() >= max_entries_)
        {
            entries_.pop_front();
        }
        entries_.push_back(Entry{std::move(message), std::nullopt});
    }

    std::string OverlayNotifications::update(Clock::time_point now)
    {
        std::lock_guard lock(mutex_);
        std::string out;
        for (auto it = entries_.begin(); it != entries_.end();)
        {
            if (!it->shown_at)
            {
                it->shown_at = now;
            }
            if (now - *it->shown_at >= duration_)
            {
                it = entries_.erase(it);
                continue;
            }
            if (!out.empty())
            {
                out.push_back('\n');
            }
            out += it->message;
            ++it;
        }
        return out;
    }

    void OverlayNotifications::clear()
    {
        std::lock_guard lock(mutex_);
        entries_.clear();
    }

    OverlayNotifications& overlayNotifications()
    {
        static OverlayNotifications& n = *new OverlayNotifications{};
        return n;
    }

    void overlayNotify(std::string message)
    {
        overlayNotifications().push(std::move(message));
    }

    std::string formatDebugOverlay(const DebugOverlayInfo& info)
    {
        std::string out;
        char buf[256];

        std::snprintf(buf, sizeof(buf), "AME (ver. %.*s, %.*s)\n", static_cast<int>(info.version.size()), info.version.data(),
                      static_cast<int>(info.console.size()), info.console.data());
        out += buf;

        std::snprintf(buf, sizeof(buf), "FPS: %.1f (%.1f ms)\n", info.fps, info.frame_ms);
        out += buf;

        if (!info.master_gpu.empty())
        {
            std::snprintf(buf, sizeof(buf), "Master GPU: %.*s\n", static_cast<int>(info.master_gpu.size()), info.master_gpu.data());
            out += buf;
        }

        if (info.out_width != 0 && info.out_height != 0)
        {
            if (info.src_width != 0 && info.src_height != 0)
            {
                std::snprintf(buf, sizeof(buf), "Display: %ux%u -> %ux%u %.*s (%.*s, %.*s)\n", info.src_width,
                              info.src_height, info.out_width, info.out_height, static_cast<int>(info.target.size()),
                              info.target.data(), static_cast<int>(info.route.size()), info.route.data(),
                              static_cast<int>(info.present_mode.size()), info.present_mode.data());
            }
            else
            {
                std::snprintf(buf, sizeof(buf), "Display: %ux%u %.*s (%.*s, %.*s)\n", info.out_width, info.out_height,
                              static_cast<int>(info.target.size()), info.target.data(),
                              static_cast<int>(info.route.size()), info.route.data(),
                              static_cast<int>(info.present_mode.size()), info.present_mode.data());
            }
            out += buf;
        }

        if (info.psos.failed != 0)
        {
            std::snprintf(buf, sizeof(buf), "PSOs: %llu/%llu (%llu gfx, %llu failed)\n",
                          static_cast<unsigned long long>(info.psos.finished),
                          static_cast<unsigned long long>(info.psos.requested),
                          static_cast<unsigned long long>(info.graphics_psos),
                          static_cast<unsigned long long>(info.psos.failed));
        }
        else
        {
            std::snprintf(buf, sizeof(buf), "PSOs: %llu/%llu (%llu gfx)\n",
                          static_cast<unsigned long long>(info.psos.finished),
                          static_cast<unsigned long long>(info.psos.requested),
                          static_cast<unsigned long long>(info.graphics_psos));
        }
        out += buf;

        if (info.draws_skipped != 0)
        {
            std::snprintf(buf, sizeof(buf), "Draws: %llu  Clears: %llu  Skipped: %llu\n",
                          static_cast<unsigned long long>(info.draws), static_cast<unsigned long long>(info.clears),
                          static_cast<unsigned long long>(info.draws_skipped));
        }
        else
        {
            std::snprintf(buf, sizeof(buf), "Draws: %llu  Clears: %llu\n", static_cast<unsigned long long>(info.draws),
                          static_cast<unsigned long long>(info.clears));
        }
        out += buf;

        if (info.host_mib != 0 || info.xmem_mib != 0)
        {
            std::snprintf(buf, sizeof(buf), "Memory: %llu MiB host, %llu MiB XMem\n",
                          static_cast<unsigned long long>(info.host_mib),
                          static_cast<unsigned long long>(info.xmem_mib));
            out += buf;
        }

        if (info.controllers.empty())
        {
            out += "Controllers: none";
        }
        else if (info.controllers.size() == 1)
        {
            out += "Controllers (1): ";
            out += info.controllers[0];
        }
        else
        {
            std::snprintf(buf, sizeof(buf), "Controllers (%zu):", info.controllers.size());
            out += buf;
            for (size_t i = 0; i < info.controllers.size(); ++i)
            {
                std::snprintf(buf, sizeof(buf), "\n  %zu. ", i + 1);
                out += buf;
                out += info.controllers[i];
            }
        }
        return out;
    }

    TextBitmap rasterizeText(std::string_view text, const TextPalette& palette)
    {
        std::vector<std::string_view> lines;
        size_t pos = 0;
        while (lines.size() < kMaxTextLines)
        {
            const size_t nl = text.find('\n', pos);
            lines.push_back(nl == std::string_view::npos ? text.substr(pos) : text.substr(pos, nl - pos));
            if (nl == std::string_view::npos)
            {
                break;
            }
            pos = nl + 1;
        }
        const auto line_count = static_cast<uint32_t>(lines.size());
        TextBitmap bmp{};
        bmp.height = 2 * kPadding + line_count * kCellHeight + (line_count - 1) * kLineGap;
        const uint32_t max_width = std::min(kOverlayImageWidth, kMaxBufferBytes / (bmp.height * 4));
        const size_t max_chars = (max_width - 2 * kPadding) / kCellWidth;
        size_t widest = 0;
        for (std::string_view& line : lines)
        {
            line = line.substr(0, std::min(line.size(), max_chars));
            widest = std::max(widest, line.size());
        }
        bmp.width = static_cast<uint32_t>(widest) * kCellWidth + 2 * kPadding;
        bmp.rgba.resize(size_t{bmp.width} * bmp.height * 4);
        for (size_t i = 0; i < bmp.rgba.size(); i += 4)
        {
            std::memcpy(&bmp.rgba[i], palette.box.data(), 4);
        }
        for (uint32_t row = 0; row < line_count; ++row)
        {
            drawGlyphs(bmp, lines[row], kPadding, kPadding + row * (kCellHeight + kLineGap), palette.text);
        }
        return bmp;
    }

    TextBitmap rasterizeStartupLogo(std::string_view version, PresentTarget target, const TextPalette& sdr_palette)
    {
        TextBitmap bmp{};
        const size_t max_chars = (kMaxLogoBoxWidth - 2 * kLogoPadding) / kCellWidth;
        version = version.substr(0, std::min(version.size(), max_chars));
        const uint32_t text_width = static_cast<uint32_t>(version.size()) * kCellWidth;
        bmp.width = std::max(kLogoWidth, text_width) + 2 * kLogoPadding;
        bmp.height = version.empty() ? (kLogoHeight + 2 * kLogoPadding) : kLogoBoxHeight;
        bmp.rgba.resize(size_t{bmp.width} * bmp.height * 4);

        const auto box = encodeSdrBytes(target, sdr_palette.box);
        const auto text = encodeSdrBytes(target, sdr_palette.text);
        std::array<std::array<uint8_t, 4>, kLogoPalCount> pal{};
        pal[0] = box; // transparent logo pixels take the box colour
        for (uint32_t i = 1; i < kLogoPalCount; ++i)
        {
            const uint8_t* p = kLogo + kLogoPalOffset + size_t{i} * 4;
            pal[i] = encodeSdrBytes(target, {p[0], p[1], p[2], p[3]});
        }
        for (size_t i = 0; i < bmp.rgba.size(); i += 4)
        {
            std::memcpy(&bmp.rgba[i], box.data(), 4);
        }
        const uint32_t logo_x = (bmp.width - kLogoWidth) / 2;
        const uint8_t* pixels = kLogo + kLogoPixelsOffset;
        for (uint32_t y = 0; y < kLogoHeight; ++y)
        {
            for (uint32_t x = 0; x < kLogoWidth; ++x)
            {
                const uint8_t idx = pixels[size_t{y} * kLogoWidth + x];
                if (idx != 0 && idx < kLogoPalCount)
                {
                    const size_t dst = size_t{kLogoPadding + y} * bmp.width + logo_x + x;
                    std::memcpy(&bmp.rgba[dst * 4], pal[idx].data(), 4);
                }
            }
        }
        if (!version.empty())
        {
            drawGlyphs(bmp, version, (bmp.width - text_width) / 2, kLogoPadding + kLogoHeight + kLogoTextGap, text);
        }
        return bmp;
    }

    VkTextOverlay::~VkTextOverlay()
    {
        const VkDevice dev = vk_.device();
        vkDestroyImage(dev, image_, nullptr);
        vk_.freeMemory(image_memory_);
        vkDestroyBuffer(dev, buffer_, nullptr);
        vk_.freeMemory(buffer_memory_);
    }

    uint32_t VkTextOverlay::scaleFor(VkExtent2D extent) noexcept
    {
        return std::max(1u, (extent.height + 240) / 480);
    }

    uint32_t VkTextOverlay::logoScaleFor(VkExtent2D extent) noexcept
    {
        return std::max(1u, (extent.height + 360) / 720);
    }

    bool VkTextOverlay::create()
    {
        const VkDevice dev = vk_.device();
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = VK_FORMAT_R8G8B8A8_UNORM;
        ci.extent = {kOverlayImageWidth, kOverlayImageHeight, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(dev, &ci, nullptr, &image_) != VK_SUCCESS)
        {
            image_ = VK_NULL_HANDLE;
            return false;
        }
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, image_, &req);
        image_memory_ = allocate(vk_, req);
        if (image_memory_ == VK_NULL_HANDLE || vkBindImageMemory(dev, image_, image_memory_, 0) != VK_SUCCESS)
        {
            return false;
        }
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = kMaxBufferBytes;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if (vkCreateBuffer(dev, &bi, nullptr, &buffer_) != VK_SUCCESS)
        {
            buffer_ = VK_NULL_HANDLE;
            return false;
        }
        vkGetBufferMemoryRequirements(dev, buffer_, &req);
        buffer_memory_ = allocate(vk_, req);
        return buffer_memory_ != VK_NULL_HANDLE && vkBindBufferMemory(dev, buffer_, buffer_memory_, 0) == VK_SUCCESS;
    }

    bool VkTextOverlay::blit(VkCommandBuffer cb, VkImage target, const TextBitmap& bmp, int32_t x, int32_t y,
                             uint32_t scale)
    {
        if (image_ == VK_NULL_HANDLE && !failed_ && !create())
        {
            failed_ = true;
            AME_LOG_WARN("d3d12_xs", "present: cannot create the overlay resources");
        }
        if (failed_ || bmp.rgba.empty() || bmp.rgba.size() > kMaxBufferBytes || bmp.width > kOverlayImageWidth ||
            bmp.height > kOverlayImageHeight)
        {
            return false;
        }
        // Any prior blit/copy in this or an earlier submission read the buffer and image (same queue).
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barrier(cb, &mb, nullptr);
        for (size_t off = 0; off < bmp.rgba.size(); off += kMaxUpdateBytes)
        {
            const size_t chunk = std::min<size_t>(kMaxUpdateBytes, bmp.rgba.size() - off);
            vkCmdUpdateBuffer(cb, buffer_, off, chunk, bmp.rgba.data() + off);
        }
        mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        VkImageMemoryBarrier2 to_dst =
            imageBarrier(image_, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT);
        to_dst.srcAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        barrier(cb, &mb, &to_dst);
        VkBufferImageCopy copy{};
        copy.bufferRowLength = bmp.width;
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {bmp.width, bmp.height, 1};
        vkCmdCopyBufferToImage(cb, buffer_, image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        const VkImageMemoryBarrier2 to_src =
            imageBarrier(image_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_ACCESS_2_TRANSFER_READ_BIT);
        // The frame (or an earlier overlay) was just written into `target` with transfers too.
        const VkImageMemoryBarrier2 target_waw =
            imageBarrier(target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_ACCESS_2_TRANSFER_WRITE_BIT);
        const VkImageMemoryBarrier2 images[] = {to_src, target_waw};
        VkDependencyInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        di.imageMemoryBarrierCount = 2;
        di.pImageMemoryBarriers = images;
        vkCmdPipelineBarrier2(cb, &di);

        VkImageBlit region{};
        region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        region.srcOffsets[1] = {static_cast<int32_t>(bmp.width), static_cast<int32_t>(bmp.height), 1};
        region.dstSubresource = region.srcSubresource;
        region.dstOffsets[0] = {x, y, 0};
        region.dstOffsets[1] = {x + static_cast<int32_t>(bmp.width * scale),
                                y + static_cast<int32_t>(bmp.height * scale), 1};
        vkCmdBlitImage(cb, image_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                       &region, VK_FILTER_NEAREST);
        return true;
    }

    bool VkTextOverlay::record(VkCommandBuffer cb, VkImage target, VkExtent2D extent, std::string_view text,
                               OverlayAnchor anchor, int32_t offset_y, uint32_t* drawn_height)
    {
        if (text.empty())
        {
            return false;
        }
        const TextBitmap bmp = rasterizeText(text, palette_);
        const uint32_t margin = 4 * scaleFor(extent);
        const uint32_t off_y = offset_y > 0 ? static_cast<uint32_t>(offset_y) : 0u;
        uint32_t scale = scaleFor(extent);
        while (scale > 1 &&
               (bmp.width * scale + 2 * margin > extent.width || bmp.height * scale + margin + off_y > extent.height))
        {
            --scale;
        }
        const uint32_t w = bmp.width * scale;
        const uint32_t h = bmp.height * scale;
        if (w + margin > extent.width || h + margin + off_y > extent.height)
        {
            return false;
        }
        const bool right = anchor == OverlayAnchor::top_right || anchor == OverlayAnchor::bottom_right;
        const bool bottom = anchor == OverlayAnchor::bottom_left || anchor == OverlayAnchor::bottom_right;
        const auto x0 = static_cast<int32_t>(right ? (extent.width - margin - w) : margin);
        const auto y0 = static_cast<int32_t>(bottom ? (extent.height - margin - h - off_y) : (margin + off_y));
        if (!blit(cb, target, bmp, x0, y0, scale))
        {
            return false;
        }
        if (drawn_height)
        {
            *drawn_height = h;
        }
        return true;
    }

    bool VkTextOverlay::recordLogo(VkCommandBuffer cb, VkImage target, VkExtent2D extent, std::string_view version,
                                   PresentTarget color_target, uint32_t* drawn_height)
    {
        const TextBitmap bmp = rasterizeStartupLogo(version, color_target);
        const uint32_t margin = 4 * scaleFor(extent);
        uint32_t scale = logoScaleFor(extent);
        while (scale > 1 && (bmp.width * scale + margin > extent.width || bmp.height * scale + margin > extent.height))
        {
            --scale;
        }
        if (bmp.width + margin > extent.width || bmp.height + margin > extent.height)
        {
            return false;
        }
        const auto pos = static_cast<int32_t>(margin);
        if (!blit(cb, target, bmp, pos, pos, scale))
        {
            return false;
        }
        if (drawn_height)
        {
            *drawn_height = bmp.height * scale;
        }
        return true;
    }
} // namespace ame::xbox::d3d12
