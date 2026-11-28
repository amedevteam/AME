// d3d12_xs present overlay: PSO compile counters under concurrent creation, overlay text timing, font raster,
// and VkTextOverlay output against the CPU raster. Skips the GPU part without Vulkan.

#include "xbox/d3d12/overlay.hpp"

#include "common/log.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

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
    using Clock = std::chrono::steady_clock;
    using std::chrono::milliseconds;

    constexpr uint64_t kSecondNs = 1'000'000'000ull;

    void testCounters()
    {
        constexpr int kThreads = 8;
        constexpr int kPerThread = 1000;
        const d3d::CompileCounts before = d3d::psoCompileCounts();
        std::atomic<bool> consistent{true};
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t)
        {
            threads.emplace_back([t, &consistent] {
                for (int i = 0; i < kPerThread; ++i)
                {
                    d3d::psoCompileBegin();
                    d3d::psoCompileEnd(t == 0 && i % 10 == 0);
                    const d3d::CompileCounts c = d3d::psoCompileCounts();
                    if (c.finished > c.requested || c.failed > c.finished)
                    {
                        consistent = false;
                    }
                }
            });
        }
        for (auto& t : threads)
        {
            t.join();
        }
        CHECK(consistent);
        const d3d::CompileCounts after = d3d::psoCompileCounts();
        CHECK(after.requested - before.requested == kThreads * kPerThread);
        CHECK(after.finished - before.finished == kThreads * kPerThread);
        CHECK(after.failed - before.failed == kPerThread / 10);
    }

    void testOverlayTiming()
    {
        CHECK(d3d::formatCompileProgress({456, 123, 0}) == "Compiling shaders... 123/456");
        CHECK(d3d::formatCompileProgress({456, 123, 7}) == "Compiling shaders... 123/456 (7 failed)");
        CHECK(d3d::nextPsoMilestone(0) == 60753);
        CHECK(d3d::nextPsoMilestone(60753) == 60753);
        CHECK(d3d::nextPsoMilestone(60754) == 84238);
        CHECK(d3d::nextPsoMilestone(84238) == 84238);
        CHECK(d3d::nextPsoMilestone(84239) == 84239);

        d3d::CompileOverlay o(milliseconds(1000));
        const Clock::time_point t0{};
        CHECK(o.update({0, 0, 0}, t0).empty());
        CHECK(o.update({10, 0, 0}, t0 + milliseconds(100)) == "Compiling shaders... 0/10");
        // In flight: stays up however long nothing moves.
        CHECK(o.update({10, 4, 1}, t0 + milliseconds(200)) == "Compiling shaders... 4/10 (1 failed)");
        CHECK(!o.update({10, 4, 1}, t0 + milliseconds(5000)).empty());
        CHECK(o.update({12, 12, 1}, t0 + milliseconds(6000)) == "Compiling shaders... 12/12 (1 failed)");
        CHECK(!o.takeFinishedBurst());
        // Lingers for a second after the last change, then hides and reports the burst once.
        CHECK(!o.update({12, 12, 1}, t0 + milliseconds(6900)).empty());
        CHECK(o.update({12, 12, 1}, t0 + milliseconds(7000)).empty());
        const auto burst = o.takeFinishedBurst();
        CHECK(burst && burst->counts.requested == 12 && burst->counts.finished == 12 && burst->counts.failed == 1);
        CHECK(burst && burst->duration == milliseconds(5900));
        CHECK(!o.takeFinishedBurst());
        CHECK(o.update({12, 12, 1}, t0 + milliseconds(9000)).empty());
        // The next loading phase counts from zero.
        CHECK(o.update({15, 13, 1}, t0 + milliseconds(10000)) == "Compiling shaders... 1/3");

        // Startup logo: stays up for the hold duration and through initial compilation, then stays off.
        CHECK(!d3d::runtimeVersion().empty());
        d3d::StartupLogo logo(milliseconds(5000));
        CHECK(logo.update(false, t0));
        CHECK(logo.update(false, t0 + milliseconds(4999)));
        CHECK(logo.update(true, t0 + milliseconds(5000)));  // still compiling past 5 s
        CHECK(logo.update(true, t0 + milliseconds(12000))); // initial compile still running
        CHECK(!logo.update(false, t0 + milliseconds(12001)));
        CHECK(logo.finished());
        CHECK(!logo.update(true, t0 + milliseconds(20000))); // later loading phase does not re-show it

        d3d::StartupLogo quick(milliseconds(5000));
        CHECK(quick.update(true, t0));
        CHECK(quick.update(false, t0 + milliseconds(1000)));
        CHECK(quick.update(false, t0 + milliseconds(4999)));
        CHECK(!quick.update(false, t0 + milliseconds(5000)));

        // Notifications: expiry starts on first update() call, caps active count, clears cleanly.
        d3d::OverlayNotifications notifs(milliseconds(4000), 3);
        CHECK(notifs.update(t0).empty());
        notifs.push(""); // ignored
        CHECK(notifs.update(t0).empty());
        notifs.push("Controller connected: Pad A");
        // First shown at t0 + 10 s (e.g. after shader compilation); lasts 4 s from then.
        CHECK(notifs.update(t0 + milliseconds(10000)) == "Controller connected: Pad A");
        notifs.push("Controller disconnected: Pad A");
        CHECK(notifs.update(t0 + milliseconds(12000)) ==
              "Controller connected: Pad A\nController disconnected: Pad A");
        // First entry expires at 14 s; second stays until 16 s.
        CHECK(notifs.update(t0 + milliseconds(14000)) == "Controller disconnected: Pad A");
        CHECK(notifs.update(t0 + milliseconds(15999)) == "Controller disconnected: Pad A");
        CHECK(notifs.update(t0 + milliseconds(16000)).empty());
        // Capacity cap drops oldest.
        notifs.push("n1");
        notifs.push("n2");
        notifs.push("n3");
        notifs.push("n4");
        CHECK(notifs.update(t0 + milliseconds(20000)) == "n2\nn3\nn4");
        notifs.clear();
        CHECK(notifs.update(t0 + milliseconds(20001)).empty());

        // Debug HUD formatting.
        d3d::DebugOverlayInfo dbg{};
        dbg.version = "DEV";
        dbg.console = "Series S";
        dbg.fps = 60.0;
        dbg.frame_ms = 16.7;
        dbg.frame = 42;
        dbg.gpu = "Test GPU";
        dbg.src_width = 3840;
        dbg.src_height = 2160;
        dbg.out_width = 1920;
        dbg.out_height = 1080;
        dbg.target = "SDR";
        dbg.present_mode = "fifo";
        dbg.route = "direct";
        dbg.psos = {60753, 60750, 2};
        dbg.graphics_psos = 12345;
        dbg.draws = 500;
        dbg.clears = 12;
        dbg.draws_skipped = 3;
        dbg.host_mib = 2048;
        dbg.xmem_mib = 1024;
        const std::string dbg_none = d3d::formatDebugOverlay(dbg);
        CHECK(dbg_none.find("ame DEV (Series S)") != std::string::npos);
        CHECK(dbg_none.find("FPS: 60.0 (16.7 ms)  Frame: 42") != std::string::npos);
        CHECK(dbg_none.find("GPU: Test GPU") != std::string::npos);
        CHECK(dbg_none.find("Display: 3840x2160 -> 1920x1080 SDR (direct, fifo)") != std::string::npos);
        CHECK(dbg_none.find("PSOs: 60750/60753 (12345 gfx, 2 failed)") != std::string::npos);
        CHECK(dbg_none.find("Draws: 500  Clears: 12  Skipped: 3") != std::string::npos);
        CHECK(dbg_none.find("Memory: 2048 MiB host, 1024 MiB XMem") != std::string::npos);
        CHECK(dbg_none.find("Controllers: none") != std::string::npos);

        dbg.controllers = {"Nintendo Switch Pro Controller"};
        CHECK(d3d::formatDebugOverlay(dbg).find("Controllers (1): Nintendo Switch Pro Controller") !=
              std::string::npos);
        dbg.controllers.push_back("Xbox Wireless Controller");
        const std::string dbg_two = d3d::formatDebugOverlay(dbg);
        CHECK(dbg_two.find("Controllers (2):") != std::string::npos);
        CHECK(dbg_two.find("  1. Nintendo Switch Pro Controller") != std::string::npos);
        CHECK(dbg_two.find("  2. Xbox Wireless Controller") != std::string::npos);
    }

    void testRaster()
    {
        const d3d::TextBitmap empty = d3d::rasterizeText("");
        CHECK(empty.width == 4 && empty.height == 16 && empty.rgba.size() == 4 * 16 * 4);
        const d3d::TextBitmap bmp = d3d::rasterizeText("|\x01");
        CHECK(bmp.width == 2 * 6 + 4 && bmp.height == 16);
        auto texel = [&](const d3d::TextBitmap& b, uint32_t x, uint32_t y) { return b.rgba[(y * b.width + x) * 4]; };
        // Terminus '|' is a vertical bar in column 2, rows 2-9 of the 6x12 cell.
        CHECK(texel(bmp, 2 + 2, 2 + 2) == 235 && texel(bmp, 2 + 2, 2 + 9) == 235);
        CHECK(texel(bmp, 2 + 1, 2 + 5) == 24 && texel(bmp, 2 + 2, 2 + 11) == 24);
        CHECK(bmp.rgba[3] == 255);
        // Non-printable characters render as '?'.
        const d3d::TextBitmap q = d3d::rasterizeText("|?");
        CHECK(q.rgba == bmp.rgba);
        CHECK(d3d::rasterizeText(std::string(1000, 'x')).width * 16 * 4 <= 65536);

        // Multi-line text: two 12px lines + 2px gap + 2px top/bottom padding = 30px tall.
        const d3d::TextBitmap multi =
            d3d::rasterizeText("First run may take a couple of minutes...\nCompiling shaders... 123/60753");
        CHECK(multi.width == 41 * 6 + 4 && multi.height == 30 && multi.rgba.size() <= 65536);
        uint64_t line0_lit = 0;
        uint64_t line1_lit = 0;
        for (uint32_t x = 0; x < multi.width; ++x)
        {
            for (uint32_t y = 2; y < 14; ++y)
            {
                line0_lit += texel(multi, x, y) == 235;
            }
            for (uint32_t y = 16; y < 28; ++y)
            {
                line1_lit += texel(multi, x, y) == 235;
            }
        }
        CHECK(line0_lit > 50 && line1_lit > 50);

        // Startup logo: 153x50 + 4px padding + 4px gap + 12px version line = 161x74.
        const d3d::TextBitmap logo = d3d::rasterizeStartupLogo("DEV");
        CHECK(logo.width == 161 && logo.height == 74 && logo.rgba.size() == 161 * 74 * 4);
        // Corner pixel (padding) and transparent top-left pixel of the logo take the opaque box colour.
        CHECK(logo.rgba[0] == 24 && logo.rgba[1] == 24 && logo.rgba[2] == 24 && logo.rgba[3] == 255);
        CHECK(texel(logo, 4, 4) == 24);
        // Logo has non-box coloured pixels and version text has lit pixels.
        uint64_t colored = 0;
        uint64_t version_lit = 0;
        for (uint32_t y = 4; y < 54; ++y)
        {
            for (uint32_t x = 4; x < 157; ++x)
            {
                const uint8_t* p = &logo.rgba[(size_t{y} * logo.width + x) * 4];
                colored += (p[0] != 24 || p[1] != 24 || p[2] != 24);
                CHECK(p[3] == 255);
            }
        }
        for (uint32_t y = 58; y < 70; ++y)
        {
            for (uint32_t x = 0; x < logo.width; ++x)
            {
                version_lit += texel(logo, x, y) == 235;
            }
        }
        CHECK(colored > 4000);
        CHECK(version_lit > 20);
        // Long version strings are clamped to vkCmdUpdateBuffer's 64 KiB limit.
        CHECK(d3d::rasterizeStartupLogo(std::string(200, 'x')).rgba.size() <= 65536);
        // HDR10 encoding transforms the palette away from sRGB values.
        const d3d::TextBitmap hdr_logo = d3d::rasterizeStartupLogo("DEV", d3d::PresentTarget::hdr10);
        CHECK(hdr_logo.width == logo.width && hdr_logo.height == logo.height && hdr_logo.rgba != logo.rgba);
    }

    struct GpuImage
    {
        VkImage image{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
    };

    // Returns false to skip (no Vulkan device).
    bool testGpu()
    {
        ame::log::minLevel() = ame::log::Level::warn;
        std::string err;
        d3d::VkConfig cfg{};
        if (const char* v = std::getenv("AME_VK_DEVICE"))
        {
            cfg.preferred_device = v;
        }
        auto vk = d3d::VkBackend::create(cfg, &err);
        if (!vk)
        {
            std::printf("[SKIP] overlay drawing: no Vulkan device (%s)\n", err.c_str());
            return false;
        }
        const VkDevice dev = vk->device();
        const VkExtent2D extent{1920, 1080};
        constexpr VkFormat kFormat = VK_FORMAT_B8G8R8A8_UNORM;
        const std::string text = "First run may take a couple of minutes...\nCompiling shaders... 123/456 (7 failed)";
        const std::string debug_text =
            "ame DEV (Series S)\n"
            "FPS: 60.0 (16.7 ms)  Frame: 1234\n"
            "GPU: Test Graphics Device\n"
            "Display: 3840x2160 -> 1920x1080 SDR (direct, fifo)\n"
            "PSOs: 60753/60753 (12345 gfx)\n"
            "Draws: 842  Clears: 14\n"
            "Memory: 4120 MiB host, 3584 MiB XMem\n"
            "Controllers (1): Nintendo Switch Pro Controller";
        const std::string notif_text = "Controller connected: Nintendo Switch Pro Controller";

        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = kFormat;
        ci.extent = {extent.width, extent.height, 1};
        ci.mipLevels = 1;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        GpuImage target{};
        CHECK(vkCreateImage(dev, &ci, nullptr, &target.image) == VK_SUCCESS);
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev, target.image, &req);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = vk->findMemoryType(req.memoryTypeBits, 0).value_or(0);
        CHECK(vkAllocateMemory(dev, &mai, nullptr, &target.memory) == VK_SUCCESS);
        CHECK(vkBindImageMemory(dev, target.image, target.memory, 0) == VK_SUCCESS);

        const VkDeviceSize bytes = VkDeviceSize{extent.width} * extent.height * 4;
        VkBufferCreateInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bi.size = bytes;
        bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer readback = VK_NULL_HANDLE;
        CHECK(vkCreateBuffer(dev, &bi, nullptr, &readback) == VK_SUCCESS);
        vkGetBufferMemoryRequirements(dev, readback, &req);
        mai.allocationSize = req.size;
        mai.memoryTypeIndex =
            vk->findMemoryType(req.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                .value_or(0);
        VkDeviceMemory readback_memory = VK_NULL_HANDLE;
        CHECK(vkAllocateMemory(dev, &mai, nullptr, &readback_memory) == VK_SUCCESS);
        CHECK(vkBindBufferMemory(dev, readback, readback_memory, 0) == VK_SUCCESS);

        // Twice, as the presenter does every frame: the second recording reuses the overlay's buffer and image.
        d3d::VkTextOverlay overlay(*vk);
        d3d::VkQueueState& q = vk->universalQueue();
        for (int pass = 0; pass < 2; ++pass)
        {
            std::lock_guard lock(q.submit_mutex);
            VkCommandBuffer cb = vk->beginCommands(q);
            VkImageMemoryBarrier2 b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
            b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
            b.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = target.image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            VkDependencyInfo di{};
            di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            di.imageMemoryBarrierCount = 1;
            di.pImageMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cb, &di);
            // Blue, so a red/blue swap in the blit would show.
            const VkClearColorValue clear{{0.0f, 0.0f, 1.0f, 1.0f}};
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(cb, target.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &range);
            uint32_t logo_h = 0;
            CHECK(overlay.record(cb, target.image, extent, pass == 0 ? "stale text that is longer" : text));
            CHECK(overlay.recordLogo(cb, target.image, extent, pass == 0 ? "v0.0.0" : "DEV", d3d::PresentTarget::sdr,
                                     &logo_h));
            CHECK(logo_h > 0);
            const auto debug_off_y = static_cast<int32_t>(logo_h + 4 * d3d::VkTextOverlay::scaleFor(extent));
            CHECK(overlay.record(cb, target.image, extent, pass == 0 ? "stale debug" : debug_text,
                                 d3d::OverlayAnchor::top_left, debug_off_y));
            CHECK(overlay.record(cb, target.image, extent, pass == 0 ? "stale toast" : notif_text,
                                 d3d::OverlayAnchor::top_right));
            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            b.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            b.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
            vkCmdPipelineBarrier2(cb, &di);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {extent.width, extent.height, 1};
            vkCmdCopyImageToBuffer(cb, target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback, 1, &copy);
            vkEndCommandBuffer(cb);
            d3d::VkBackend& vkr = *vk;
            const uint64_t done =
                vk->submit(q, std::span(&cb, 1), {}, {}, [&vkr, &q, cb] { vkr.freeCommands(q, cb); });
            CHECK(done != 0);
        }
        CHECK(vk->waitSubmitted(q, 5 * kSecondNs));

        void* mapped = nullptr;
        CHECK(vkMapMemory(dev, readback_memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS);
        const auto* px = static_cast<const uint8_t*>(mapped);
        const d3d::TextBitmap bmp = d3d::rasterizeText(text);
        const d3d::TextBitmap logo = d3d::rasterizeStartupLogo("DEV");
        const d3d::TextBitmap dbg_bmp = d3d::rasterizeText(debug_text);
        const d3d::TextBitmap notif_bmp = d3d::rasterizeText(notif_text);
        // Debug HUD exceeds a single 64 KiB vkCmdUpdateBuffer chunk, exercising chunked uploads.
        CHECK(dbg_bmp.rgba.size() > 65536);
        const uint32_t scale = d3d::VkTextOverlay::scaleFor(extent);
        const uint32_t logo_scale = d3d::VkTextOverlay::logoScaleFor(extent);
        CHECK(scale == 2);
        CHECK(logo_scale == 2);
        const uint32_t margin = 4 * scale;
        const uint32_t x0 = margin;
        const uint32_t y0 = extent.height - margin - bmp.height * scale;
        const uint32_t dbg_x0 = margin;
        const uint32_t dbg_y0 = margin + logo.height * logo_scale + margin;
        const uint32_t notif_x0 = extent.width - margin - notif_bmp.width * scale;
        const uint32_t notif_y0 = margin;
        uint64_t mismatches = 0;
        uint64_t lit = 0;
        uint64_t logo_colored = 0;
        uint64_t dbg_lit = 0;
        uint64_t notif_lit = 0;
        for (uint32_t y = 0; y < extent.height && mapped; ++y)
        {
            for (uint32_t x = 0; x < extent.width; ++x)
            {
                const uint8_t* p = px + (size_t{y} * extent.width + x) * 4; // B, G, R, A
                const bool in_text = x >= x0 && x < x0 + bmp.width * scale && y >= y0 && y < y0 + bmp.height * scale;
                const bool in_logo = x >= margin && x < margin + logo.width * logo_scale && y >= margin &&
                                     y < margin + logo.height * logo_scale;
                const bool in_dbg = x >= dbg_x0 && x < dbg_x0 + dbg_bmp.width * scale && y >= dbg_y0 &&
                                    y < dbg_y0 + dbg_bmp.height * scale;
                const bool in_notif = x >= notif_x0 && x < notif_x0 + notif_bmp.width * scale && y >= notif_y0 &&
                                      y < notif_y0 + notif_bmp.height * scale;
                uint8_t want[4] = {255, 0, 0, 255};
                if (in_text)
                {
                    const uint8_t* s = &bmp.rgba[(size_t{(y - y0) / scale} * bmp.width + (x - x0) / scale) * 4];
                    want[0] = s[2];
                    want[1] = s[1];
                    want[2] = s[0];
                    want[3] = s[3];
                    lit += s[0] == 235;
                }
                else if (in_logo)
                {
                    const uint8_t* s =
                        &logo.rgba[(size_t{(y - margin) / logo_scale} * logo.width + (x - margin) / logo_scale) * 4];
                    want[0] = s[2];
                    want[1] = s[1];
                    want[2] = s[0];
                    want[3] = s[3];
                    logo_colored += (s[0] != 24 || s[1] != 24 || s[2] != 24);
                }
                else if (in_dbg)
                {
                    const uint8_t* s =
                        &dbg_bmp.rgba[(size_t{(y - dbg_y0) / scale} * dbg_bmp.width + (x - dbg_x0) / scale) * 4];
                    want[0] = s[2];
                    want[1] = s[1];
                    want[2] = s[0];
                    want[3] = s[3];
                    dbg_lit += s[0] == 235;
                }
                else if (in_notif)
                {
                    const uint8_t* s =
                        &notif_bmp.rgba[(size_t{(y - notif_y0) / scale} * notif_bmp.width + (x - notif_x0) / scale) * 4];
                    want[0] = s[2];
                    want[1] = s[1];
                    want[2] = s[0];
                    want[3] = s[3];
                    notif_lit += s[0] == 235;
                }
                mismatches += std::memcmp(p, want, 4) != 0;
            }
        }
        CHECK(lit > 100);
        CHECK(logo_colored > 10000);
        CHECK(dbg_lit > 500);
        CHECK(notif_lit > 100);
        CHECK(mismatches == 0);
        if (mismatches != 0)
        {
            std::fprintf(stderr, "[FAIL] %llu of %u texels differ from the scaled CPU raster\n",
                         static_cast<unsigned long long>(mismatches), extent.width * extent.height);
        }
        vkUnmapMemory(dev, readback_memory);
        vkDestroyBuffer(dev, readback, nullptr);
        vkFreeMemory(dev, readback_memory, nullptr);
        vkDestroyImage(dev, target.image, nullptr);
        vkFreeMemory(dev, target.memory, nullptr);
        return true;
    }
} // namespace

int main()
{
    testCounters();
    testOverlayTiming();
    testRaster();
    const bool gpu = testGpu();
    if (g_failures != 0)
    {
        std::fprintf(stderr, "[FAIL] %d overlay checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] PSO compile counters, overlay text and timing, font raster%s\n",
                gpu ? ", overlay drawing on Vulkan" : "");
    return 0;
}
