// AME_DESCRIPTOR_AUDIT on commands that name an image directly, not through a descriptor (copies, clears,
// attachments, depth plane fills, uploads). A depth/stencil target's depth plane is filled from it in a submission held
// on the GPU (a host semaphore); meanwhile the target's guest memory is freed (VkImageCache::forget), which retires
// the target and its planes:
// - neither may be destroyed while the held submission has not completed, and the audit reports nothing;
// - once it has, both go, still without a report;
// - the plane's memory binding is noted for the fault report (AME_VK_ADDRESS_REPORT), as the image's is.
// Then the audit itself: an image destroyed while a command buffer that names it is recording, or while its
// submission has not completed, is reported; after the command buffer was freed unsubmitted or its submission
// completed, it is not. Runs on the default GPU and on AMD (AME_VK_DEVICE=AMD); skips (77) without a usable Vulkan
// device or a D32_SFLOAT_S8_UINT target.

#include "common/config.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace
{
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    constexpr size_t kGuestBlock = 64 * 1024;
    constexpr uint32_t kWidth = 64;
    constexpr uint32_t kHeight = 32;

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };

    int fail(const char* what)
    {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        return 1;
    }

    // A submission of `record` on `q` that waits for a timeline the test signals: work in flight.
    struct Held
    {
        VkBackend& vk;
        VkQueueState& q;
        VkSemaphore gate{VK_NULL_HANDLE};
        uint64_t value{0};

        Held(VkBackend& backend, VkQueueState& queue,
             const std::function<void(VkCommandBuffer, std::vector<std::function<void()>>&)>& record)
            : vk(backend), q(queue)
        {
            gate = vk.createTimeline(0);
            std::lock_guard lock(q.submit_mutex);
            VkCommandBuffer cb = vk.beginCommands(q);
            if (cb == VK_NULL_HANDLE)
            {
                return;
            }
            std::vector<std::function<void()>> after;
            record(cb, after);
            vkEndCommandBuffer(cb);
            const std::pair<VkSemaphore, uint64_t> wait{gate, 1u};
            VkBackend& b = vk;
            VkQueueState& bq = q;
            value = vk.submit(q, std::span(&cb, 1), std::span(&wait, 1), {},
                              [&b, &bq, cb, after = std::move(after)] {
                                  for (const auto& fn : after)
                                  {
                                      fn();
                                  }
                                  b.freeCommands(bq, cb);
                              });
        }
        Held(const Held&) = delete;
        Held& operator=(const Held&) = delete;

        bool release()
        {
            if (gate == VK_NULL_HANDLE)
            {
                return false;
            }
            VkSemaphoreSignalInfo si{};
            si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
            si.semaphore = gate;
            si.value = 1u;
            vkSignalSemaphore(vk.device(), &si);
            const bool done = value != 0 && vk.waitValue(q, value, 5'000'000'000ull);
            {
                std::lock_guard lock(q.submit_mutex);
                vk.collect(q);
            }
            vkDestroySemaphore(vk.device(), std::exchange(gate, VK_NULL_HANDLE), nullptr);
            return done;
        }
        ~Held()
        {
            release();
        }
    };

    // Records `record` on `q`, submits it and waits for it.
    bool run(VkBackend& vk, VkQueueState& q,
             const std::function<void(VkCommandBuffer, std::vector<std::function<void()>>&)>& record)
    {
        uint64_t submitted = 0;
        {
            std::lock_guard lock(q.submit_mutex);
            VkCommandBuffer cb = vk.beginCommands(q);
            if (cb == VK_NULL_HANDLE)
            {
                return false;
            }
            std::vector<std::function<void()>> after;
            record(cb, after);
            vkEndCommandBuffer(cb);
            submitted = vk.submit(q, std::span(&cb, 1), {}, {}, [&vk, &q, cb, after = std::move(after)]() {
                for (const auto& fn : after)
                {
                    fn();
                }
                vk.freeCommands(q, cb);
            });
        }
        if (submitted == 0 || !vk.waitValue(q, submitted, 5'000'000'000ull))
        {
            return false;
        }
        std::lock_guard lock(q.submit_mutex);
        vk.collect(q);
        return true;
    }

    // A cleared depth/stencil target at `va` with its depth plane: nullptr without one.
    VkGuestImage* clearedTarget(VkBackend& vk, VkImageCache& images, uint64_t va, VkGuestImage*& depth)
    {
        VkImageDesc target{};
        target.va = va;
        target.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
        target.width = kWidth;
        target.height = kHeight;
        target.texel_bytes = 8;
        target.writable = true;
        VkGuestImage* ds = images.acquire(target, ImageRole::target);
        if (!ds || ds->aspects != (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT))
        {
            return nullptr;
        }
        {
            std::lock_guard il(images.mutex());
            depth = images.plane(*ds, kPlaneDepth);
        }
        if (!depth)
        {
            return nullptr;
        }
        const bool ok = run(vk, vk.universalQueue(), [&](VkCommandBuffer cb, std::vector<std::function<void()>>&) {
            std::lock_guard il(images.mutex());
            images.prepare(cb, *ds, false);
            const VkClearDepthStencilValue value{0.5f, 3u};
            const VkImageSubresourceRange range{ds->aspects, 0, 1, 0, 1};
            vkCmdClearDepthStencilImage(cb, ds->image, VK_IMAGE_LAYOUT_GENERAL, &value, 1, &range);
            images.referenced(cb, *ds);
            images.aspectsWritten(*ds, {}, nullptr);
            ds->loaded = ds->gpu_written = true;
        });
        return ok ? ds : nullptr;
    }

    // The depth plane filled from its target in `cb` (VkImageCache::copyPlane).
    bool fillPlane(VkImageCache& images, VkGuestImage& depth, VkCommandBuffer cb,
                   std::vector<std::function<void()>>& after)
    {
        std::lock_guard il(images.mutex());
        if (!images.needsPrepare(depth, false))
        {
            return false;
        }
        const std::pair<VkGuestImage*, bool> items[] = {{&depth, false}};
        images.prepareBatch(cb, items, &after);
        return !images.needsPrepare(depth, false);
    }

    int retiredWhileHeld(VkBackend& vk, VkImageCache& images, DescriptorAudit& audit, uint64_t va)
    {
        VkGuestImage* depth = nullptr;
        VkGuestImage* ds = clearedTarget(vk, images, va, depth);
        if (!ds)
        {
            std::printf("[SKIP] no D32_SFLOAT_S8_UINT target with a depth plane\n");
            return kSkip;
        }
        if (vk.recordsImageAddresses() && depth->memory_address == 0)
        {
            return fail("the plane's memory binding is not noted for the fault report");
        }
        const uint64_t ds_id = ds->id;
        const uint64_t plane_id = depth->id;
        bool filled = false;
        Held held(vk, vk.universalQueue(), [&](VkCommandBuffer cb, std::vector<std::function<void()>>& after) {
            filled = fillPlane(images, *depth, cb, after);
        });
        if (held.value == 0 || !filled)
        {
            return fail("held plane fill");
        }
        auto reap = [&]() {
            images.nextFrame();
            std::lock_guard il(images.mutex());
            images.forget(1u, 1u); // reaps retired images whose marks passed
            return images.retiredAliveLocked(ds_id);
        };
        {
            std::lock_guard il(images.mutex());
            images.forget(va, kGuestBlock);
            if (images.findById(va, ds_id) != nullptr)
            {
                return fail("forget left the target in the cache");
            }
        }
        for (int i = 0; i < 8; ++i)
        {
            if (!reap())
            {
                return fail("the target and its plane went while a plane fill from it was in flight");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (audit.referencedAtDestroy() != 0)
        {
            return fail("the audit reported a reference while nothing was destroyed early");
        }
        if (!held.release())
        {
            return fail("held submission did not complete");
        }
        bool gone = false;
        for (int i = 0; i < 200 && !gone; ++i)
        {
            gone = !reap();
            if (!gone)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        if (!gone)
        {
            return fail("the retired target stayed after the plane fill completed");
        }
        if (audit.referencedAtDestroy() != 0)
        {
            return fail("the audit reported the target or its plane, destroyed after the work naming them");
        }
        std::printf("  target id %llu and depth plane id %llu stayed while their plane fill was held\n",
                    static_cast<unsigned long long>(ds_id), static_cast<unsigned long long>(plane_id));
        return 0;
    }

    int auditReports(VkBackend& vk, VkImageCache& images, DescriptorAudit& audit, uint64_t va)
    {
        VkGuestImage* depth = nullptr;
        VkGuestImage* ds = clearedTarget(vk, images, va, depth);
        if (!ds)
        {
            return fail("second depth/stencil target");
        }
        const uint64_t before = audit.referencedAtDestroy();
        // Only the audit is told: nothing is destroyed, so the GPU never reads freed memory here.
        {
            bool filled = false;
            Held held(vk, vk.universalQueue(), [&](VkCommandBuffer cb, std::vector<std::function<void()>>& after) {
                filled = fillPlane(images, *depth, cb, after);
            });
            if (held.value == 0 || !filled)
            {
                return fail("held plane fill");
            }
            audit.imageDestroyed(depth->id, {});
            audit.imageDestroyed(ds->id, {});
            if (audit.referencedAtDestroy() != before + 2u)
            {
                return fail("an image destroyed while its plane fill was in flight was not reported");
            }
            if (!held.release())
            {
                return fail("held submission did not complete");
            }
        }
        audit.imageDestroyed(depth->id, {});
        if (audit.referencedAtDestroy() != before + 2u)
        {
            return fail("an image destroyed after the work naming it completed was reported");
        }
        VkQueueState& q = vk.universalQueue();
        {
            std::lock_guard lock(q.submit_mutex);
            VkCommandBuffer cb = vk.beginCommands(q);
            if (cb == VK_NULL_HANDLE)
            {
                return fail("command buffer");
            }
            images.referenced(cb, *ds);
            audit.imageDestroyed(ds->id, {});
            vk.discardCommands(q, cb);
        }
        if (audit.referencedAtDestroy() != before + 3u)
        {
            return fail("an image destroyed while a recording command buffer named it was not reported");
        }
        audit.imageDestroyed(ds->id, {});
        if (audit.referencedAtDestroy() != before + 3u)
        {
            return fail("an image named by a command buffer freed unsubmitted was reported");
        }
        return 0;
    }
} // namespace

int main()
{
    setenv("AME_DESCRIPTOR_AUDIT", "1", 1);
    setenv("AME_VK_ADDRESS_REPORT", "1", 0);
    std::string err;
    VkConfig config{};
    config.preferred_device = ame::config().vk.device;
    auto vk = VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    DescriptorAudit* audit = vk->descriptorAudit();
    if (!audit)
    {
        std::printf("[SKIP] no descriptor audit (VK_EXT_descriptor_buffer)\n");
        return kSkip;
    }
    std::unique_ptr<VkImageCache> images = std::make_unique<VkImageCache>(*vk);
    std::unique_ptr<uint8_t[], AlignedFree> guest(
        static_cast<uint8_t*>(std::aligned_alloc(kGuestBlock, 2 * kGuestBlock)));
    std::memset(guest.get(), 0, 2 * kGuestBlock);
    const uint64_t va = reinterpret_cast<uint64_t>(guest.get());

    if (const int r = retiredWhileHeld(*vk, *images, *audit, va); r != 0)
    {
        return r;
    }
    if (const int r = auditReports(*vk, *images, *audit, va + kGuestBlock); r != 0)
    {
        return r;
    }
    vk->waitIdle();
    images.reset();
    std::printf("[PASS] vk_image_references (%s): images named by in-flight copies stay; the audit reports early "
                "destruction\n",
                vk->deviceName().c_str());
    return 0;
}
