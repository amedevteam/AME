// VkImageCache residency under the VRAM budget (capped with VkBackend::setDeviceBudgetCap):
//  1. Over 90% of the budget, sampled images idle for kEvictIdleFrames are evicted and one in use each frame stays;
//     an evicted image's next acquire creates it again from guest memory as it is then.
//  2. An idle image a submission still waits to use is taken out of the map but not destroyed until that
//     submission completes (the _vvl run traps on a use of a destroyed image).
//  3. An idle image a bindless heap references (VkImageCache::setReferencedQuery) is never evicted.
//  4. An image that went to host memory for want of budget comes back device-local once there is room.
//  5. An idle image the residency pass listed as a candidate, which a bindless heap took since, is not evicted for a
//     new image's memory: its slot's descriptors would name a freed view (NVIDIA hung reading the freed texture).
//  6. An idle image in host memory, in a block mostly free, is evicted so the block can go; one a bindless heap
//     references stays.
// Runs on the default GPU, on AMD (AME_VK_DEVICE=AMD) and under validation; skips (77) without a usable device.

#include "check.hpp"
#include "common/config.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace
{
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    // Larger than any slab image, so each has its own allocation and evicting it lowers the device usage.
    constexpr uint32_t kWidth = 2048;
    constexpr uint32_t kHeight = 2304;
    constexpr uint64_t kBytes = uint64_t{kWidth} * kHeight * 4;

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };
    using Block = std::unique_ptr<uint8_t[], AlignedFree>;

    struct HostBuffer
    {
        VkBackend* vk{nullptr};
        VkBuffer buffer{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        uint8_t* mapped{nullptr};

        bool create(VkBackend& backend, VkDeviceSize size)
        {
            vk = &backend;
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = size;
            bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            if (vkCreateBuffer(vk->device(), &bci, nullptr, &buffer) != VK_SUCCESS)
            {
                return false;
            }
            VkMemoryRequirements req{};
            vkGetBufferMemoryRequirements(vk->device(), buffer, &req);
            VkMemoryAllocRequest ar{};
            ar.requirements = req;
            ar.required_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            ar.priority = memory_priority::kStaging;
            memory = vk->allocateMemory(ar).memory;
            void* p = nullptr;
            if (memory == VK_NULL_HANDLE || vkBindBufferMemory(vk->device(), buffer, memory, 0) != VK_SUCCESS ||
                vkMapMemory(vk->device(), memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS)
            {
                return false;
            }
            mapped = static_cast<uint8_t*>(p);
            return true;
        }

        ~HostBuffer()
        {
            if (buffer != VK_NULL_HANDLE)
            {
                vkDestroyBuffer(vk->device(), buffer, nullptr);
            }
            if (memory != VK_NULL_HANDLE)
            {
                vkFreeMemory(vk->device(), memory, nullptr);
            }
        }
    };

    struct Guest
    {
        Block bytes{};
        uint64_t va{0};

        void fill(uint8_t seed)
        {
            for (uint64_t i = 0; i < kBytes; ++i)
            {
                bytes[i] = static_cast<uint8_t>(seed + i * 13 + (i >> 12));
            }
        }
    };

    Guest makeGuest(uint8_t seed)
    {
        Guest g{Block(static_cast<uint8_t*>(std::aligned_alloc(64 * 1024, kBytes)))};
        g.va = reinterpret_cast<uint64_t>(g.bytes.get());
        g.fill(seed);
        return g;
    }

    VkImageDesc descOf(const Guest& g)
    {
        VkImageDesc d{};
        d.va = g.va;
        d.type = VK_IMAGE_TYPE_2D;
        d.format = VK_FORMAT_R8G8B8A8_UNORM;
        d.width = kWidth;
        d.height = kHeight;
        d.texel_bytes = 4;
        return d;
    }

    void barrier(VkCommandBuffer cb)
    {
        VkMemoryBarrier2 mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        mb.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
        VkDependencyInfo di{};
        di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cb, &di);
    }

    // Records a copy of `img` into `back`, after an upload of its guest memory when `upload` is set; waits for
    // `wait` first when given. Returns the submission's value (0 on failure).
    uint64_t submitRead(VkBackend& vk, VkImageCache& images, VkGuestImage& img, HostBuffer& back, bool upload,
                        std::span<const std::pair<VkSemaphore, uint64_t>> wait = {})
    {
        VkQueueState& q = vk.universalQueue();
        std::lock_guard lock(q.submit_mutex);
        VkCommandBuffer cb = vk.beginCommands(q);
        if (cb == VK_NULL_HANDLE)
        {
            return 0;
        }
        std::vector<std::function<void()>> before;
        std::vector<std::function<void()>> after;
        if (upload)
        {
            images.nextSubmission();
            VkImageCache::PrepareSplit split{};
            split.allow_cpu_detile = true;
            split.before_submission = &before;
            const std::pair<VkGuestImage*, bool> item{&img, true};
            std::lock_guard il(images.mutex());
            images.prepareBatch(cb, std::span(&item, 1), &after, &split);
        }
        for (const auto& fn : before)
        {
            fn();
        }
        barrier(cb);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {kWidth, kHeight, 1};
        vkCmdCopyImageToBuffer(cb, img.image, VK_IMAGE_LAYOUT_GENERAL, back.buffer, 1, &copy);
        vkEndCommandBuffer(cb);
        return vk.submit(q, std::span(&cb, 1), wait, {}, [&vk, &q, cb, after = std::move(after)]() {
            for (const auto& fn : after)
            {
                fn();
            }
            vk.freeCommands(q, cb);
        });
    }

    bool uploadAndRead(VkBackend& vk, VkImageCache& images, VkGuestImage& img, HostBuffer& back)
    {
        const uint64_t value = submitRead(vk, images, img, back, true);
        if (value == 0 || !vk.waitValue(vk.universalQueue(), value, 10'000'000'000ull))
        {
            return false;
        }
        std::lock_guard lock(vk.universalQueue().submit_mutex);
        vk.collect(vk.universalQueue());
        return true;
    }

    VkGuestImage* acquire(VkImageCache& images, const Guest& g)
    {
        std::lock_guard il(images.mutex());
        return images.acquire(descOf(g), ImageRole::sampled);
    }

    bool present(VkImageCache& images, const Guest& g, uint64_t id)
    {
        std::lock_guard il(images.mutex());
        return images.findById(g.va, id) != nullptr;
    }

    // Caps the budget so the current usage is over 90% of it: evicting a few images brings it under 85%.
    void pressure(VkBackend& vk)
    {
        vk.setDeviceBudgetCap(std::nullopt);
        const VkMemoryBudget b = vk.queryMemoryBudget(true);
        vk.setDeviceBudgetCap(b.device_usage * 100 / 92);
    }

    // Enough frames for a residency pass after the images went idle.
    void frames(VkImageCache& images, uint64_t n, const std::function<void()>& each = {})
    {
        for (uint64_t i = 0; i < n; ++i)
        {
            images.nextFrame();
            if (each)
            {
                each();
            }
        }
    }
    constexpr uint64_t kIdle = VkImageCache::kEvictIdleFrames + 40;

    // 1. Idle images give way; the one in use stays; an evicted one comes back with guest memory as it is now.
    bool evictAndReload(VkBackend& vk, HostBuffer& back)
    {
        VkImageCache images(vk);
        std::array<Guest, 4> g{makeGuest(1), makeGuest(2), makeGuest(3), makeGuest(4)};
        std::array<uint64_t, 4> ids{};
        for (size_t i = 0; i < g.size(); ++i)
        {
            VkGuestImage* img = acquire(images, g[i]);
            REQUIRE(img && uploadAndRead(vk, images, *img, back));
            ids[i] = img->id;
        }
        (void)images.takeResidencyStats();
        pressure(vk);
        frames(images, kIdle, [&] { acquire(images, g[0]); });
        const VkImageCache::ResidencyStats s = images.takeResidencyStats();
        vk.setDeviceBudgetCap(std::nullopt);
        CHECK(present(images, g[0], ids[0])); // used each frame
        size_t evicted = g.size();
        for (size_t i = 1; i < g.size(); ++i)
        {
            evicted = present(images, g[i], ids[i]) ? evicted : i;
        }
        REQUIRE(s.evicted != 0 && evicted != g.size());
        CHECK(s.freed_at_once == s.evicted); // nothing that used them is in flight
        g[evicted].fill(77);
        VkGuestImage* again = acquire(images, g[evicted]);
        REQUIRE(again && again->id != ids[evicted] && uploadAndRead(vk, images, *again, back));
        CHECK(std::memcmp(back.mapped, g[evicted].bytes.get(), kBytes) == 0);
        CHECK(images.takeResidencyStats().reloaded == 1);
        vk.waitIdle();
        std::printf("[PASS] eviction and reload (%llu evicted)\n", static_cast<unsigned long long>(s.evicted));
        return true;
    }

    // 2. A submission waiting to read an idle image keeps it alive after it leaves the map.
    bool inFlightKept(VkBackend& vk, HostBuffer& back)
    {
        VkImageCache images(vk);
        Guest g = makeGuest(5);
        VkGuestImage* img = acquire(images, g);
        REQUIRE(img && uploadAndRead(vk, images, *img, back));
        const uint64_t id = img->id;
        VkSemaphoreTypeCreateInfo ti{};
        ti.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        si.pNext = &ti;
        VkSemaphore gate = VK_NULL_HANDLE;
        REQUIRE(vkCreateSemaphore(vk.device(), &si, nullptr, &gate) == VK_SUCCESS);
        const std::pair<VkSemaphore, uint64_t> wait{gate, 1};
        const uint64_t value = submitRead(vk, images, *img, back, false, std::span(&wait, 1));
        (void)images.takeResidencyStats();
        pressure(vk);
        frames(images, kIdle);
        const VkImageCache::ResidencyStats s = images.takeResidencyStats();
        vk.setDeviceBudgetCap(std::nullopt);
        VkSemaphoreSignalInfo sig{};
        sig.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        sig.semaphore = gate;
        sig.value = 1;
        vkSignalSemaphore(vk.device(), &sig);
        const bool done = value != 0 && vk.waitValue(vk.universalQueue(), value, 10'000'000'000ull);
        {
            std::lock_guard lock(vk.universalQueue().submit_mutex);
            vk.collect(vk.universalQueue());
        }
        vkDestroySemaphore(vk.device(), gate, nullptr);
        REQUIRE(done);
        CHECK(s.evicted == 1 && !present(images, g, id));
        CHECK(s.freed_at_once == 0); // the gated submission still reads it
        CHECK(std::memcmp(back.mapped, g.bytes.get(), kBytes) == 0);
        frames(images, kIdle); // destroyed once the submission's marks passed
        vk.waitIdle();
        std::printf("[PASS] an image in flight is not freed\n");
        return true;
    }

    // 3. Images a bindless heap references stay.
    bool bindlessHeldStay(VkBackend& vk, HostBuffer& back)
    {
        VkImageCache images(vk);
        Guest held = makeGuest(6);
        Guest loose = makeGuest(7);
        VkGuestImage* h = acquire(images, held);
        VkGuestImage* l = acquire(images, loose);
        REQUIRE(h && l && uploadAndRead(vk, images, *h, back) && uploadAndRead(vk, images, *l, back));
        const uint64_t held_id = h->id;
        const uint64_t loose_id = l->id;
        {
            std::lock_guard il(images.mutex());
            images.setReferencedQuery([held_id](std::span<const uint64_t> ids, std::vector<uint8_t>& referenced) {
                for (size_t i = 0; i < ids.size(); ++i)
                {
                    referenced[i] = ids[i] == held_id ? 1u : 0u;
                }
            });
        }
        pressure(vk);
        frames(images, kIdle);
        vk.setDeviceBudgetCap(std::nullopt);
        CHECK(present(images, held, held_id));
        CHECK(!present(images, loose, loose_id));
        vk.waitIdle();
        std::printf("[PASS] bindless-referenced images stay\n");
        return true;
    }

    // 4. An image that went to host memory comes back device-local when there is room.
    bool backFromHost(VkBackend& vk, HostBuffer& back)
    {
        VkImageCache images(vk);
        Guest g = makeGuest(8);
        vk.setDeviceBudgetCap(vk.queryMemoryBudget(true).device_usage);
        VkGuestImage* img = acquire(images, g);
        vk.setDeviceBudgetCap(std::nullopt);
        REQUIRE(img);
        if (img->device_local)
        {
            std::printf("[INFO] %s placed the image device-local over the budget; promotion not checked\n",
                        vk.deviceName().c_str());
            return true;
        }
        const uint64_t id = img->id;
        REQUIRE(uploadAndRead(vk, images, *img, back));
        (void)images.takeResidencyStats();
        uint64_t promoted = 0;
        for (uint64_t i = 0; i < kIdle && promoted == 0; ++i)
        {
            images.nextFrame();
            promoted = images.takeResidencyStats().promoted;
            if (promoted == 0)
            {
                acquire(images, g);
            }
        }
        REQUIRE(promoted == 1 && !present(images, g, id));
        VkGuestImage* moved = acquire(images, g);
        REQUIRE(moved && moved->device_local && uploadAndRead(vk, images, *moved, back));
        CHECK(std::memcmp(back.mapped, g.bytes.get(), kBytes) == 0);
        vk.waitIdle();
        std::printf("[PASS] host-memory image moved back device-local\n");
        return true;
    }

    // 5. A candidate of the last residency pass that a bindless heap holds now stays when a new image needs memory.
    bool heldCandidateStays(VkBackend& vk, HostBuffer& back)
    {
        VkImageCache images(vk);
        Guest held = makeGuest(9);
        Guest other = makeGuest(10);
        VkGuestImage* h = acquire(images, held);
        REQUIRE(h && uploadAndRead(vk, images, *h, back));
        if (!h->device_local)
        {
            std::printf("[INFO] %s placed the image in host memory; eviction for allocation not checked\n",
                        vk.deviceName().c_str());
            return true;
        }
        const uint64_t held_id = h->id;
        // Idle under the budget: the passes evict nothing and list it as a candidate for new images' memory.
        frames(images, kIdle);
        bool taken = false;
        {
            std::lock_guard il(images.mutex());
            images.setReferencedQuery([&taken, held_id](std::span<const uint64_t> ids, std::vector<uint8_t>& referenced) {
                for (size_t i = 0; i < ids.size(); ++i)
                {
                    referenced[i] = taken && ids[i] == held_id ? 1u : 0u;
                }
            });
        }
        taken = true; // a bindless slot views it from now on
        (void)images.takeResidencyStats();
        vk.setDeviceBudgetCap(vk.queryMemoryBudget(true).device_usage);
        VkGuestImage* o = acquire(images, other);
        vk.setDeviceBudgetCap(std::nullopt);
        const VkImageCache::ResidencyStats s = images.takeResidencyStats();
        REQUIRE(o);
        CHECK(s.evicted == 0);
        CHECK(present(images, held, held_id));
        vk.waitIdle();
        std::printf("[PASS] a candidate a bindless heap took since is not evicted for a new image\n");
        return true;
    }

    // 6. Idle images leave host memory (and mostly free host blocks, which are then freed); a bindless-held one stays.
    bool idleHostImagesGo(VkBackend& vk, HostBuffer& back)
    {
        VkImageCache images(vk);
        Guest held = makeGuest(11);
        Guest loose = makeGuest(12);
        vk.setDeviceBudgetCap(vk.queryMemoryBudget(true).device_usage);
        VkGuestImage* h = acquire(images, held);
        VkGuestImage* l = acquire(images, loose);
        vk.setDeviceBudgetCap(std::nullopt);
        REQUIRE(h && l);
        if (h->device_local || l->device_local)
        {
            std::printf("[INFO] %s placed the images device-local over the budget; host blocks not checked\n",
                        vk.deviceName().c_str());
            return true;
        }
        REQUIRE(uploadAndRead(vk, images, *h, back) && uploadAndRead(vk, images, *l, back));
        const uint64_t held_id = h->id;
        const uint64_t loose_id = l->id;
        uint64_t host_blocks = 0;
        {
            std::lock_guard il(images.mutex());
            host_blocks = images.memoryStatsLocked().host_blocks;
            images.setReferencedQuery([held_id](std::span<const uint64_t> ids, std::vector<uint8_t>& referenced) {
                for (size_t i = 0; i < ids.size(); ++i)
                {
                    referenced[i] = ids[i] == held_id ? 1u : 0u;
                }
            });
        }
        // No room to bring the held one back device-local.
        vk.setDeviceBudgetCap(vk.queryMemoryBudget(true).device_usage);
        frames(images, kIdle);
        CHECK(present(images, held, held_id));
        CHECK(!present(images, loose, loose_id));
        {
            std::lock_guard il(images.mutex());
            images.setReferencedQuery({});
        }
        frames(images, kIdle);
        vk.setDeviceBudgetCap(std::nullopt);
        CHECK(!present(images, held, held_id));
        uint64_t left = 0;
        {
            std::lock_guard il(images.mutex());
            left = images.memoryStatsLocked().host_blocks;
        }
        CHECK(left == 0);
        vk.waitIdle();
        std::printf("[PASS] idle host-memory images go and their blocks with them (%llu blocks)\n",
                    static_cast<unsigned long long>(host_blocks));
        return true;
    }
} // namespace

int main()
{
    // Zero-copy UMA images live in guest memory and are never evicted; the staged ones are under test.
    ame::ConfigOverride settings;
    settings->vk.zero_copy_images = false;
    settings->vk.image_evict = true;
    std::string err;
    VkConfig config{};
    config.preferred_device = ame::config().vk.device;
    config.validation = ame::config().vk.validation;
    auto vk = VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    if (vk->queryMemoryBudget(true).device_budget == 0)
    {
        std::printf("[SKIP] %s reports no device-local budget\n", vk->deviceName().c_str());
        return kSkip;
    }
    HostBuffer back;
    if (!back.create(*vk, kBytes))
    {
        std::fprintf(stderr, "[FAIL] readback buffer\n");
        return 1;
    }
    for (bool (*run)(VkBackend&, HostBuffer&) : {evictAndReload, inFlightKept, bindlessHeldStay, backFromHost, heldCandidateStays,
                                                      idleHostImagesGo})
    {
        run(*vk, back);
    }
    if (g_failures != 0)
    {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] vk_image_eviction (%s)\n", vk->deviceName().c_str());
    return 0;
}
