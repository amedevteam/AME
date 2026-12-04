// VkImageCache's lock while a texture wave is uploaded: one thread, as a bindless sync's draw does, uploads waves of
// 4 KiB-tiled textures the title rewrote (CPU detiled into staging, the submission cut between chunks), while four
// other threads, as the other queues' draws do, take the lock for short holds. Each cut's submission is held 5 ms
// longer, as a slow driver submit would be. Then the same waves as a draw's descriptor-table images upload them: no
// cuts, staged without the lock all the same. Prints the wave time and the other threads' lock waits (mean, 99th
// percentile, max). Fails only on a setup error or a lost upload. Needs uffd_wp write
// tracking; runs on the default GPU and on AMD (AME_VK_DEVICE=AMD); skips (77) without them.

#include "common/config.hpp"
#include "platform/host_vm.hpp"
#include "platform/host_write_tracker.hpp"
#include "xbox/d3d12/texture_layout.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace
{
    using namespace ame;
    using namespace ame::xbox::d3d12;
    using Clock = std::chrono::steady_clock;

    constexpr int kSkip = 77;
    constexpr uint32_t kSide = 512;
    constexpr uint32_t kMips = 3;
    constexpr uint32_t kBlockBits = 12; // 4 KiB blocks of 64x64 R8 elements, Morton order inside a block
    constexpr uint32_t kBlockSide = 64;
    constexpr uint64_t kPage64K = 64 * 1024;
    constexpr uint32_t kWaves = 30;
    constexpr uint32_t kContenders = 4;
    constexpr auto kSubmitStall = std::chrono::milliseconds(5); // added to each submission a wave cuts

    SwizzlePattern mortonPattern()
    {
        SwizzlePattern p{};
        p.block_bits = kBlockBits;
        p.x_bits = 6;
        p.y_bits = 6;
        for (uint32_t b = 0; b < 6; ++b)
        {
            p.x_offset[b] = static_cast<uint16_t>(1u << (2 * b));
            p.y_offset[b] = static_cast<uint16_t>(1u << (2 * b + 1));
        }
        return p;
    }

    TextureLayout tiledLayout(const SwizzlePattern& pattern)
    {
        TextureLayout l{};
        l.bytes_per_element = 1;
        l.mips = kMips;
        l.planes = 1;
        l.base_alignment = uint64_t{1} << kBlockBits;
        uint64_t offset = 0;
        for (uint32_t m = 0; m < kMips; ++m)
        {
            TextureLayout::Mip& lm = l.mip_levels[m];
            const uint32_t side = std::max(kSide >> m, kBlockSide);
            lm.offset = offset;
            lm.size = uint64_t{side} * side;
            lm.slice_2d_bytes = lm.size;
            lm.pitch_bytes = side;
            lm.pitch_elements = side;
            lm.padded_height_elements = side;
            lm.swizzle_mode = 5; // 4KB_S
            lm.swizzle = &pattern;
            offset += lm.size;
        }
        l.size = offset;
        l.array_slice_bytes = offset;
        return l;
    }

    double usOf(Clock::duration d) { return std::chrono::duration<double, std::micro>(d).count(); }

    bool run(VkBackend& vk, uint8_t* guest, uint64_t guest_bytes, bool cuts)
    {
        const SwizzlePattern pattern = mortonPattern();
        const TextureLayout layout = tiledLayout(pattern);
        const uint64_t stride = (layout.size + kPage64K - 1) / kPage64K * kPage64K;
        const uint32_t textures = static_cast<uint32_t>(std::min<uint64_t>(guest_bytes / stride, 256));
        VkImageCache images(vk);
        std::vector<VkGuestImage*> imgs;
        {
            std::lock_guard il(images.mutex());
            for (uint32_t i = 0; i < textures; ++i)
            {
                VkImageDesc desc{};
                desc.va = reinterpret_cast<uint64_t>(guest) + i * stride;
                desc.type = VK_IMAGE_TYPE_2D;
                desc.format = VK_FORMAT_R8_UNORM;
                desc.width = kSide;
                desc.height = kSide;
                desc.mips = kMips;
                desc.texel_bytes = 1;
                desc.layout = &layout;
                VkGuestImage* img = images.acquire(desc, ImageRole::sampled);
                if (!img)
                {
                    std::fprintf(stderr, "[FAIL] image %u not made\n", i);
                    return false;
                }
                imgs.push_back(img);
            }
        }

        VkQueueState& q = vk.universalQueue();
        std::atomic<bool> stop{false};
        std::vector<std::vector<double>> waits(kContenders);
        std::vector<std::thread> contenders;
        for (uint32_t t = 0; t < kContenders; ++t)
        {
            contenders.emplace_back([&, t] {
                uint32_t k = t;
                while (!stop.load(std::memory_order_relaxed))
                {
                    const auto t0 = Clock::now();
                    {
                        std::lock_guard il(images.mutex());
                        waits[t].push_back(usOf(Clock::now() - t0));
                        const VkGuestImage* img = imgs[k++ % imgs.size()];
                        images.find(img->desc.va, kSide, kSide);
                    }
                    std::this_thread::sleep_for(std::chrono::microseconds(20));
                }
            });
        }

        bool ok = true;
        double wave_ms = 0.0;
        uint32_t uploaded = 0;
        for (uint32_t w = 0; w < kWaves && ok; ++w)
        {
            // The title rewrites every texture: one byte per 4 KiB block marks them all written.
            for (uint32_t i = 0; i < textures; ++i)
            {
                for (uint64_t at = 0; at < layout.size; at += 4096)
                {
                    guest[i * stride + at] = static_cast<uint8_t>(w + 1);
                }
            }
            images.nextSubmission();
            images.harvestForTranslation();
            std::lock_guard ql(q.submit_mutex);
            VkCommandBuffer cb = vk.beginCommands(q);
            if (cb == VK_NULL_HANDLE)
            {
                return false;
            }
            std::vector<std::function<void()>> before;
            std::vector<std::function<void()>> after;
            std::vector<uint64_t> submitted;
            auto submit = [&](VkCommandBuffer piece) {
                vkEndCommandBuffer(piece);
                for (const auto& fn : std::exchange(before, {}))
                {
                    fn();
                }
                submitted.push_back(vk.submit(q, std::span(&piece, 1), {}, {},
                                              [&vk, &q, piece, fns = std::exchange(after, {})]() {
                                                  for (const auto& fn : fns)
                                                  {
                                                      fn();
                                                  }
                                                  vk.freeCommands(q, piece);
                                              }));
            };
            VkImageCache::PrepareSplit split{};
            split.allow_cpu_detile = true;
            split.before_submission = &before;
            split.unlock_to_stage = &images.mutex();
            if (cuts)
            {
                split.max_tasks_per_chunk = 4096u;
                split.max_bytes_per_chunk = 32ull << 20;
                split.split_cb = [&]() -> VkCommandBuffer {
                    // A driver that takes long to submit (NVIDIA's vkQueueSubmit2 alongside an acquire).
                    std::this_thread::sleep_for(kSubmitStall);
                    submit(cb);
                    cb = vk.beginCommands(q);
                    return cb;
                };
            }
            const auto t0 = Clock::now();
            {
                std::lock_guard il(images.mutex());
                std::vector<std::pair<VkGuestImage*, bool>> items;
                for (VkGuestImage* img : imgs)
                {
                    if (images.needsPrepare(*img, true))
                    {
                        items.emplace_back(img, true);
                    }
                }
                uploaded += static_cast<uint32_t>(items.size());
                images.prepareBatch(cb, items, &after, &split);
            }
            wave_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            submit(cb);
            for (uint64_t s : submitted)
            {
                ok = ok && s != 0;
            }
            ok = ok && vk.waitValue(q, submitted.back(), 10'000'000'000ull);
            vk.collect(q);
            images.nextFrame();
        }
        stop = true;
        for (std::thread& t : contenders)
        {
            t.join();
        }
        std::vector<double> all;
        for (const auto& w : waits)
        {
            all.insert(all.end(), w.begin(), w.end());
        }
        std::sort(all.begin(), all.end());
        double sum = 0.0;
        for (double v : all)
        {
            sum += v;
        }
        std::printf("[INFO] %s, %s: %u waves of %u textures %ux%u (4 KiB tiles, %u mips, %.1f MiB): %.2f ms per "
                    "wave, %u uploads\n",
                    vk.deviceName().c_str(), cuts ? "cut" : "uncut", kWaves, textures, kSide, kSide, kMips,
                    static_cast<double>(textures * layout.size) / 1048576.0, wave_ms / kWaves, uploaded);
        std::printf("[INFO]   %u other threads' locks: %zu, wait mean %.1f us, 99th percentile %.1f us, max %.1f us\n",
                    kContenders, all.size(), all.empty() ? 0.0 : sum / static_cast<double>(all.size()),
                    all.empty() ? 0.0 : all[all.size() * 99 / 100], all.empty() ? 0.0 : all.back());
        if (uploaded < kWaves * textures)
        {
            std::fprintf(stderr, "[FAIL] %u of %u uploads\n", uploaded, kWaves * textures);
            return false;
        }
        return ok;
    }
} // namespace

int main()
{
    auto& tracker = platform::WriteTracker::instance();
    if (tracker.mode() != platform::WriteTracking::uffd_wp)
    {
        std::printf("[SKIP] needs uffd_wp write tracking\n");
        return kSkip;
    }
    ame::ConfigOverride settings;
    settings->vk.zero_copy_images = false;
    std::string err;
    VkConfig config{};
    config.preferred_device = ame::config().vk.device;
    auto vk = VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    // Section pages, as xmem's physical pages are (RADV imports them as dma-bufs, so the images stay watched).
    const uint64_t section_bytes = vk->backingSlabBytes();
    const platform::VmSectionHandle section = platform::vmSectionCreate(section_bytes);
    void* placeholder = platform::vmReservePlaceholder(section_bytes, kPage64K);
    auto* view = static_cast<uint8_t*>(platform::vmMapView(section, 0, section_bytes, placeholder,
                                                           platform::VmPlacement::replace,
                                                           platform::VmProt::read | platform::VmProt::write));
    if (section == platform::kInvalidVmSection || !view)
    {
        std::fprintf(stderr, "[FAIL] section view\n");
        return 1;
    }
    const uint64_t va = reinterpret_cast<uint64_t>(view);
    tracker.registerRegion(va, section_bytes);
    vk->setPageSource([section, va, section_bytes](uint64_t at, size_t pages, VkHostPage* out) {
        if (at < va || at + pages * kPage64K > va + section_bytes)
        {
            return false;
        }
        for (size_t i = 0; i < pages; ++i)
        {
            out[i] = {at + i * kPage64K, section, at - va + i * kPage64K};
        }
        return true;
    });
    const bool ok = run(*vk, view, section_bytes, true) && run(*vk, view, section_bytes, false);
    vk->waitIdle();
    platform::vmSectionClose(section);
    if (!ok)
    {
        return 1;
    }
    std::printf("[PASS] vk_image_upload_lock_bench (%s)\n", vk->deviceName().c_str());
    return 0;
}
