// Image memory allocation under VRAM overflow, the way the image cache makes it during the title's load: threads
// create images (BCn textures 1024-4096 with mips, 4K render targets), give each its own allocation through
// VkBackend::allocateMemory (dedicated, with memory priority, and with the capture-replay address flags when
// AME_VK_ADDRESS_REPORT=1), bind it, take its opaque address, view and descriptor, and free the oldest ones, all at
// once, while AME_STRESS_IMPORTERS threads (default 2) import and free 16 MiB host allocations as guest memory is
// imported. The device-local budget is capped (default 0 MiB, so every allocation that may spill goes to a host
// memory type first; AME_STRESS_CAP_MIB sets another cap, above the budget for real VRAM pressure: that holds most of
// the GPU's memory while it runs). AME_STRESS_SECONDS (default 20), AME_STRESS_THREADS (8) and AME_STRESS_LIVE (live
// images per thread, 24) size the run. Passes when every allocation, bind and free returns; skips (77) without a
// Vulkan device.
//
// AME_STRESS_HEAVY=1 (30 s, 10 threads x 80 images, 4 importers, no cap) is the configuration that faulted NVIDIA
// 620.73.04 inside libnvidia-glcore (SIGFPE at +0xA92A7F under vkFreeMemory) in 3 of about 17 runs while every
// allocation and free ran unlocked, and in 0 of 16 with them all under one lock (AME_STRESS_SERIAL=1 before
// VkBackend took that lock itself on NVIDIA; =alloc or =free locks only those calls in the test as well). It fills
// the GPU's memory: not a default ctest.
//
// AME_STRESS_OPS adds threads making the other driver calls that run during the title's load alongside allocations
// (residency priorities, mapped staging, budget queries, GPU submissions, command recording, shader objects, buffers).
// With allocations and frees serialized, none of them faulted 620.73.04 (about 35 heavy runs). Its fault at
// libnvidia-glcore+0xA93D87 (read of 0x43) inside vkAllocateMemory needs no other thread: it is how the driver
// handles a refused system memory allocation, reproduced by running one thread (AME_STRESS_THREADS=1
// AME_STRESS_IMPORTERS=0 AME_STRESS_OPS=none) under a scope MemoryMax its allocations reach, which VkBackend now
// refuses before calling the driver (VkBackend::guard_host_memory_). AME_STRESS_HOLD_MIB and AME_STRESS_VMAS hold
// memory or mappings to bring the process near its limits; AME_STRESS_SHAPE and AME_STRESS_MIPS fix the image shape.

#include "common/config.hpp"
#include "platform/native_exec.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <sys/mman.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <random>
#include <string_view>
#include <thread>
#include <vector>

namespace
{
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;

    // AME_STRESS_SERIAL=1: every allocation and free of device memory takes one lock, to tell a driver race from
    // the rest; =alloc or =free locks only those calls.
    const std::string_view g_serial = [] {
        const char* v = std::getenv("AME_STRESS_SERIAL");
        return std::string_view(v ? v : "");
    }();
    std::mutex g_memory_mutex;

    // AME_STRESS_OPS: the driver calls made alongside the allocations, comma-separated (default all): prio
    // (vkSetDeviceMemoryPriorityEXT on live device-local image memory, as the image cache retunes residency), map
    // (staging buffers allocated, mapped, written, unmapped and freed), budget (VK_EXT_memory_budget queries), submit
    // (render targets allocated and cleared by the GPU on the universal queue), record (large command buffers
    // recorded and their pool's memory released, as translations record), shader (compute shader objects created and
    // destroyed, as PSOs are), buffer (device-address buffers created and destroyed), view (image views and
    // descriptors of the images) and addr (their opaque capture addresses, with AME_VK_ADDRESS_REPORT=1). "none" turns
    // all off.
    const std::string_view g_ops = [] {
        const char* v = std::getenv("AME_STRESS_OPS");
        return std::string_view(v ? v : "all");
    }();

    bool opOn(std::string_view op)
    {
        if (g_ops == "all")
        {
            return true;
        }
        for (size_t pos = 0; pos <= g_ops.size();)
        {
            const size_t end = std::min(g_ops.find(',', pos), g_ops.size());
            if (g_ops.substr(pos, end - pos) == op)
            {
                return true;
            }
            pos = end + 1;
        }
        return false;
    }

    std::unique_lock<std::mutex> memoryLock(bool free)
    {
        const bool lock = g_serial == "1" || g_serial == (free ? "free" : "alloc");
        return lock ? std::unique_lock<std::mutex>(g_memory_mutex) : std::unique_lock<std::mutex>();
    }

    void freeMemory(VkBackend& vk, VkDeviceMemory memory)
    {
        const auto lock = memoryLock(true);
        vk.freeMemory(memory);
    }

    // Host faults are logged with a backtrace by the runtime's handler, as in a game run.
    bool refuseFault(const ame::platform::FaultInfo&, ame::platform::CpuContext&, void*)
    {
        return false;
    }

    uint64_t envNumber(const char* name, uint64_t fallback)
    {
        const char* v = std::getenv(name);
        return v && *v ? std::strtoull(v, nullptr, 0) : fallback;
    }

    struct Shape
    {
        VkFormat format;
        uint32_t width;
        uint32_t height;
        bool target;
    };

    constexpr std::array<Shape, 8> kShapes = {{
        {VK_FORMAT_BC7_UNORM_BLOCK, 4096, 4096, false},
        {VK_FORMAT_BC7_UNORM_BLOCK, 2048, 2048, false},
        {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 4096, 4096, false},
        {VK_FORMAT_BC3_UNORM_BLOCK, 4096, 2048, false},
        {VK_FORMAT_BC5_UNORM_BLOCK, 2048, 2048, false},
        {VK_FORMAT_R8G8B8A8_UNORM, 2048, 2048, false},
        {VK_FORMAT_BC7_UNORM_BLOCK, 1024, 1024, false},
        {VK_FORMAT_R16G16B16A16_SFLOAT, 3840, 2160, true},
    }};

    struct Live
    {
        VkImage image{VK_NULL_HANDLE};
        VkImageView view{VK_NULL_HANDLE};
        VkDeviceMemory memory{VK_NULL_HANDLE};
        bool device_local{false};
    };

    // Live device-local image memory whose priority the prio thread changes: like the image cache's images, an
    // allocation joins after it is made and leaves before it is freed, under the lock the priority changes hold.
    struct PriorityPool
    {
        std::mutex mutex;
        std::vector<VkDeviceMemory> memories;

        void add(VkDeviceMemory m)
        {
            std::lock_guard lock(mutex);
            memories.push_back(m);
        }
        void remove(VkDeviceMemory m)
        {
            std::lock_guard lock(mutex);
            for (size_t i = 0; i < memories.size(); ++i)
            {
                if (memories[i] == m)
                {
                    memories[i] = memories.back();
                    memories.pop_back();
                    return;
                }
            }
        }
    };
    PriorityPool g_prio_pool;

    struct Counts
    {
        std::atomic<uint64_t> allocations{0};
        std::atomic<uint64_t> host{0};
        std::atomic<uint64_t> host_bytes{0};
        std::atomic<uint64_t> failures{0};
        std::atomic<uint64_t> live{0};
        std::atomic<uint64_t> peak_live{0};
        std::atomic<uint64_t> priorities{0};
        std::atomic<uint64_t> maps{0};
        std::atomic<uint64_t> budgets{0};
        std::atomic<uint64_t> submits{0};
        std::atomic<uint64_t> records{0};
        std::atomic<uint64_t> shaders{0};
        std::atomic<uint64_t> buffers{0};
        std::atomic<uint64_t> slowest_alloc_us{0}; // reset by every progress line
        std::atomic<uint64_t> slowest_priority_us{0};
    };

    void noteSlowest(std::atomic<uint64_t>& slowest, std::chrono::steady_clock::time_point start)
    {
        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count());
        uint64_t prev = slowest.load(std::memory_order_relaxed);
        while (us > prev && !slowest.compare_exchange_weak(prev, us, std::memory_order_relaxed))
        {
        }
    }

    void release(VkBackend& vk, Live& l, Counts& c)
    {
        VkDevice dev = vk.device();
        if (l.device_local)
        {
            g_prio_pool.remove(l.memory);
        }
        vkDestroyImageView(dev, l.view, nullptr);
        vkDestroyImage(dev, l.image, nullptr);
        freeMemory(vk, l.memory);
        c.live.fetch_sub(1);
        l = {};
    }

    bool makeOne(VkBackend& vk, std::mt19937& rng, Live& out, Counts& c)
    {
        VkDevice dev = vk.device();
        // AME_STRESS_SHAPE=<index> makes every image that shape; AME_STRESS_MIPS=1 drops their mips (shape 5 is then
        // 16 MiB, the size of each spilled allocation in the title's faulting loads).
        static const uint64_t forced_shape = envNumber("AME_STRESS_SHAPE", kShapes.size());
        static const bool single_mip = envNumber("AME_STRESS_MIPS", 0) == 1;
        const Shape& s = kShapes[forced_shape < kShapes.size() ? forced_shape : rng() % kShapes.size()];
        uint32_t mips = 1;
        if (!s.target && !single_mip)
        {
            for (uint32_t d = std::max(s.width, s.height); d > 1; d >>= 1)
            {
                ++mips;
            }
        }
        VkImageCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ci.imageType = VK_IMAGE_TYPE_2D;
        ci.format = s.format;
        ci.extent = {s.width, s.height, 1};
        ci.mipLevels = mips;
        ci.arrayLayers = 1;
        ci.samples = VK_SAMPLE_COUNT_1_BIT;
        ci.tiling = VK_IMAGE_TILING_OPTIMAL;
        ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                   (s.target ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT : 0u);
        ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (vkCreateImage(dev, &ci, nullptr, &out.image) != VK_SUCCESS)
        {
            return false;
        }
        VkImageMemoryRequirementsInfo2 mri{};
        mri.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2;
        mri.image = out.image;
        VkMemoryDedicatedRequirements ded_req{};
        ded_req.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
        VkMemoryRequirements2 mr2{};
        mr2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        mr2.pNext = &ded_req;
        vkGetImageMemoryRequirements2(dev, &mri, &mr2);

        // As VkImageCache::bindImage chains it.
        VkMemoryDedicatedAllocateInfo dedicated{};
        dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        dedicated.image = out.image;
        VkMemoryAllocateFlagsInfo replay{};
        replay.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        replay.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT | VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_CAPTURE_REPLAY_BIT;
        if (vk.recordsImageAddresses())
        {
            dedicated.pNext = &replay;
        }
        VkMemoryAllocRequest req{};
        req.requirements = mr2.memoryRequirements;
        req.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        req.priority = s.target ? memory_priority::kTarget : memory_priority::kSampled;
        req.allow_host_overflow = true;
        req.next = &dedicated;
        const auto alloc_start = std::chrono::steady_clock::now();
        const VkMemoryAllocation alloc = [&] {
            const auto lock = memoryLock(false);
            return vk.allocateMemory(req);
        }();
        noteSlowest(c.slowest_alloc_us, alloc_start);
        c.allocations.fetch_add(1);
        if (alloc.memory == VK_NULL_HANDLE)
        {
            vkDestroyImage(dev, out.image, nullptr);
            out = {};
            c.failures.fetch_add(1);
            return false;
        }
        out.memory = alloc.memory;
        out.device_local = alloc.device_local;
        if (alloc.device_local)
        {
            g_prio_pool.add(out.memory);
        }
        if (!alloc.device_local)
        {
            if (c.host.fetch_add(1) == 0)
            {
                const VkMemoryType& t = vk.memoryProperties().memoryTypes[alloc.memory_type];
                std::printf("[INFO] first spill: memory type %u (flags 0x%X, heap %u) of type bits 0x%X\n",
                            alloc.memory_type, t.propertyFlags, t.heapIndex, req.requirements.memoryTypeBits);
            }
            c.host_bytes.fetch_add(req.requirements.size);
        }
        const uint64_t live = c.live.fetch_add(1) + 1;
        uint64_t peak = c.peak_live.load();
        while (live > peak && !c.peak_live.compare_exchange_weak(peak, live))
        {
        }
        if (vkBindImageMemory(dev, out.image, out.memory, 0) != VK_SUCCESS)
        {
            c.failures.fetch_add(1);
            release(vk, out, c);
            return false;
        }
        if (vk.recordsImageAddresses() && opOn("addr"))
        {
            VkDeviceMemoryOpaqueCaptureAddressInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_DEVICE_MEMORY_OPAQUE_CAPTURE_ADDRESS_INFO;
            ai.memory = out.memory;
            (void)vkGetDeviceMemoryOpaqueCaptureAddress(dev, &ai);
        }
        if (!opOn("view"))
        {
            return true;
        }
        VkImageViewCreateInfo vci{};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = out.image;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = s.format;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1};
        if (vkCreateImageView(dev, &vci, nullptr, &out.view) == VK_SUCCESS && vk.vkGetDescriptorEXT)
        {
            VkDescriptorImageInfo ii{VK_NULL_HANDLE, out.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkDescriptorGetInfoEXT gi{};
            gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            gi.type = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
            gi.data.pSampledImage = &ii;
            std::array<uint8_t, 256> desc{};
            vk.vkGetDescriptorEXT(dev, &gi, 64, desc.data());
        }
        return true;
    }

    // Residency priorities of live device-local image memory raised and lowered in bursts, as the image cache does
    // on lookups (raised for a new role) and every few frames (lowered for cold images): AME_STRESS_PRIO_BURST
    // (default 4) changes every 10 ms. Thousands a second stall NVIDIA's allocations once VRAM is full.
    void priorityLoop(VkBackend& vk, const std::atomic<bool>& stop, Counts& c)
    {
        constexpr std::array<float, 4> kPriorities = {memory_priority::kCold, memory_priority::kSampled,
                                                      memory_priority::kStorage, memory_priority::kTarget};
        const uint64_t burst = envNumber("AME_STRESS_PRIO_BURST", 4);
        std::mt19937 rng(0x51ED27u);
        while (!stop.load(std::memory_order_relaxed))
        {
            for (uint64_t i = 0; i < burst; ++i)
            {
                std::lock_guard lock(g_prio_pool.mutex);
                if (!g_prio_pool.memories.empty())
                {
                    const auto start = std::chrono::steady_clock::now();
                    vk.setMemoryPriority(g_prio_pool.memories[rng() % g_prio_pool.memories.size()],
                                         kPriorities[rng() % kPriorities.size()]);
                    noteSlowest(c.slowest_priority_us, start);
                    c.priorities.fetch_add(1, std::memory_order_relaxed);
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }

    // CPU staging buffers (1-16 MiB) as uploads make them: host memory or, every other one, host-visible device
    // memory, mapped and written, then unmapped and freed oldest first.
    void mapLoop(VkBackend& vk, const std::atomic<bool>& stop, Counts& c)
    {
        VkDevice dev = vk.device();
        struct Staging
        {
            VkBuffer buffer;
            VkDeviceMemory memory;
        };
        std::deque<Staging> ring;
        auto drop = [&](Staging& s) {
            vkUnmapMemory(dev, s.memory);
            vkDestroyBuffer(dev, s.buffer, nullptr);
            freeMemory(vk, s.memory);
        };
        std::mt19937 rng(0x3A9F1u);
        for (uint64_t n = 0; !stop.load(std::memory_order_relaxed); ++n)
        {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = (1ull + rng() % 16) << 20;
            bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            Staging s{VK_NULL_HANDLE, VK_NULL_HANDLE};
            if (vkCreateBuffer(dev, &bci, nullptr, &s.buffer) != VK_SUCCESS)
            {
                continue;
            }
            VkMemoryAllocRequest req{};
            vkGetBufferMemoryRequirements(dev, s.buffer, &req.requirements);
            req.required_flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if (n % 2 == 0)
            {
                req.preferred_flags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
                req.avoid_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                req.priority = memory_priority::kStaging;
            }
            else
            {
                req.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
                req.priority = memory_priority::kCritical;
                req.allow_host_overflow = true;
            }
            const VkMemoryAllocation alloc = [&] {
                const auto lock = memoryLock(false);
                return vk.allocateMemory(req);
            }();
            s.memory = alloc.memory;
            void* p = nullptr;
            if (s.memory == VK_NULL_HANDLE || vkBindBufferMemory(dev, s.buffer, s.memory, 0) != VK_SUCCESS ||
                vkMapMemory(dev, s.memory, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS || !p)
            {
                vkDestroyBuffer(dev, s.buffer, nullptr);
                if (s.memory != VK_NULL_HANDLE)
                {
                    freeMemory(vk, s.memory);
                }
                c.failures.fetch_add(1);
                continue;
            }
            std::memset(p, static_cast<int>(n), static_cast<size_t>(bci.size));
            c.maps.fetch_add(1, std::memory_order_relaxed);
            ring.push_back(s);
            while (ring.size() > 16)
            {
                drop(ring.front());
                ring.pop_front();
            }
        }
        for (Staging& s : ring)
        {
            drop(s);
        }
    }

    void budgetLoop(VkBackend& vk, const std::atomic<bool>& stop, Counts& c)
    {
        while (!stop.load(std::memory_order_relaxed))
        {
            (void)vk.queryMemoryBudget(true);
            c.budgets.fetch_add(1, std::memory_order_relaxed);
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }

    // GPU work over memory that may have spilled: 1080p render targets (8-16 live, freed once the GPU is done with
    // them) allocated, bound and all cleared by each submission on the universal queue, so the driver pages
    // device-local and host memory in and out while other threads allocate.
    void submitLoop(VkBackend& vk, const std::atomic<bool>& stop, Counts& c)
    {
        VkDevice dev = vk.device();
        VkQueueState& q = vk.universalQueue();
        std::deque<Live> ring;
        uint64_t last = 0;
        auto drop = [&](Live& l) {
            vkDestroyImage(dev, l.image, nullptr);
            freeMemory(vk, l.memory);
        };
        while (!stop.load(std::memory_order_relaxed))
        {
            Live l{};
            VkImageCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ci.imageType = VK_IMAGE_TYPE_2D;
            ci.format = VK_FORMAT_R16G16B16A16_SFLOAT;
            ci.extent = {1920, 1080, 1};
            ci.mipLevels = 1;
            ci.arrayLayers = 1;
            ci.samples = VK_SAMPLE_COUNT_1_BIT;
            ci.tiling = VK_IMAGE_TILING_OPTIMAL;
            ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
            vk.setSharing(ci.sharingMode, ci.queueFamilyIndexCount, ci.pQueueFamilyIndices);
            if (vkCreateImage(dev, &ci, nullptr, &l.image) != VK_SUCCESS)
            {
                break;
            }
            VkMemoryDedicatedAllocateInfo dedicated{};
            dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
            dedicated.image = l.image;
            VkMemoryAllocRequest req{};
            vkGetImageMemoryRequirements(dev, l.image, &req.requirements);
            req.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
            req.priority = memory_priority::kSampled;
            req.allow_host_overflow = true;
            req.next = &dedicated;
            const VkMemoryAllocation alloc = [&] {
                const auto lock = memoryLock(false);
                return vk.allocateMemory(req);
            }();
            l.memory = alloc.memory;
            if (l.memory == VK_NULL_HANDLE || vkBindImageMemory(dev, l.image, l.memory, 0) != VK_SUCCESS)
            {
                drop(l);
                c.failures.fetch_add(1);
                continue;
            }
            ring.push_back(l);
            {
                std::lock_guard lock(q.submit_mutex);
                VkCommandBuffer cmd = vk.beginCommands(q);
                if (cmd == VK_NULL_HANDLE)
                {
                    break;
                }
                const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                for (const Live& r : ring)
                {
                    VkImageMemoryBarrier2 b{};
                    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
                    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    b.dstStageMask = VK_PIPELINE_STAGE_2_CLEAR_BIT;
                    b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    b.image = r.image;
                    b.subresourceRange = range;
                    VkDependencyInfo dep{};
                    dep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                    dep.imageMemoryBarrierCount = 1;
                    dep.pImageMemoryBarriers = &b;
                    vkCmdPipelineBarrier2(cmd, &dep);
                    const VkClearColorValue color{{0.25f, 0.5f, 0.75f, 1.0f}};
                    vkCmdClearColorImage(cmd, r.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &range);
                }
                vkEndCommandBuffer(cmd);
                last = vk.submit(q, {&cmd, 1}, {}, {}, [&vk, &q, cmd] { vk.freeCommands(q, cmd); });
            }
            c.submits.fetch_add(1, std::memory_order_relaxed);
            if (ring.size() > 16)
            {
                if (last == 0 || !vk.waitValue(q, last, 10'000'000'000ull))
                {
                    break;
                }
                {
                    std::lock_guard lock(q.submit_mutex);
                    vk.collect(q);
                }
                while (ring.size() > 8)
                {
                    drop(ring.front());
                    ring.pop_front();
                }
            }
        }
        if (last != 0)
        {
            vk.waitValue(q, last, 10'000'000'000ull);
        }
        {
            std::lock_guard lock(q.submit_mutex);
            vk.collect(q);
        }
        for (Live& l : ring)
        {
            drop(l);
        }
    }

    // Command memory the driver allocates for itself: command buffers of a pool of this thread's grow to 2 MiB of
    // inline buffer updates, then the pool is reset with its memory released.
    void recordLoop(VkBackend& vk, const std::atomic<bool>& stop, Counts& c)
    {
        VkDevice dev = vk.device();
        VkCommandPoolCreateInfo pci{};
        pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pci.queueFamilyIndex = vk.universalQueue().family;
        VkCommandPool pool = VK_NULL_HANDLE;
        if (vkCreateCommandPool(dev, &pci, nullptr, &pool) != VK_SUCCESS)
        {
            return;
        }
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 65536;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        VkBuffer target = VK_NULL_HANDLE;
        vkCreateBuffer(dev, &bci, nullptr, &target);
        VkMemoryAllocRequest req{};
        vkGetBufferMemoryRequirements(dev, target, &req.requirements);
        req.preferred_flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        req.allow_host_overflow = true;
        const VkDeviceMemory memory = vk.allocateMemory(req).memory;
        if (memory != VK_NULL_HANDLE && vkBindBufferMemory(dev, target, memory, 0) == VK_SUCCESS)
        {
            std::vector<uint32_t> data(65536 / 4, 0x3F800000u);
            while (!stop.load(std::memory_order_relaxed))
            {
                std::array<VkCommandBuffer, 4> cmds{};
                VkCommandBufferAllocateInfo cai{};
                cai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
                cai.commandPool = pool;
                cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
                cai.commandBufferCount = static_cast<uint32_t>(cmds.size());
                if (vkAllocateCommandBuffers(dev, &cai, cmds.data()) != VK_SUCCESS)
                {
                    break;
                }
                for (VkCommandBuffer cmd : cmds)
                {
                    VkCommandBufferBeginInfo bi{};
                    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    vkBeginCommandBuffer(cmd, &bi);
                    for (int i = 0; i < 32; ++i)
                    {
                        vkCmdUpdateBuffer(cmd, target, 0, data.size() * 4, data.data());
                    }
                    vkEndCommandBuffer(cmd);
                    c.records.fetch_add(1, std::memory_order_relaxed);
                }
                vkFreeCommandBuffers(dev, pool, static_cast<uint32_t>(cmds.size()), cmds.data());
                vkResetCommandPool(dev, pool, VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT);
            }
        }
        vkDestroyCommandPool(dev, pool, nullptr);
        vkDestroyBuffer(dev, target, nullptr);
        freeMemory(vk, memory);
    }

    // Shader objects created and destroyed, each distinct (its local size) so no driver cache serves it: the driver
    // places their code in device memory of its own.
    void shaderLoop(VkBackend& vk, const std::atomic<bool>& stop, Counts& c)
    {
        // OpCapability Shader; OpMemoryModel Logical GLSL450; OpEntryPoint GLCompute %1 "main";
        // OpExecutionMode %1 LocalSize X 1 1; void main() {}
        std::array<uint32_t, 34> spv = {
            0x07230203u, 0x00010000u, 0u, 5u, 0u,
            0x00020011u, 1u,
            0x0003000Eu, 0u, 1u,
            0x0005000Fu, 5u, 1u, 0x6E69616Du, 0u,
            0x00060010u, 1u, 17u, 1u, 1u, 1u,
            0x00020013u, 2u,
            0x00030021u, 3u, 2u,
            0x00050036u, 2u, 1u, 0u, 3u,
            0x000200F8u, 4u,
            0x000100FDu,
        };
        std::vector<uint32_t> words(spv.begin(), spv.end());
        words.push_back(0x00010038u);
        std::deque<VkShaderEXT> ring;
        for (uint32_t n = 0; !stop.load(std::memory_order_relaxed); ++n)
        {
            words[18] = 1u + n % 1024u;
            VkShaderCreateInfoEXT si{};
            si.sType = VK_STRUCTURE_TYPE_SHADER_CREATE_INFO_EXT;
            si.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            si.codeType = VK_SHADER_CODE_TYPE_SPIRV_EXT;
            si.codeSize = words.size() * 4;
            si.pCode = words.data();
            si.pName = "main";
            VkShaderEXT shader = VK_NULL_HANDLE;
            if (vk.createShader(si, 0, &shader) != VK_SUCCESS)
            {
                c.failures.fetch_add(1);
                break;
            }
            c.shaders.fetch_add(1, std::memory_order_relaxed);
            ring.push_back(shader);
            while (ring.size() > 64)
            {
                vk.destroyShader(ring.front());
                ring.pop_front();
            }
        }
        for (VkShaderEXT s : ring)
        {
            vk.destroyShader(s);
        }
    }

    // Buffers with device addresses (capture-replay addresses when the device records them) created and destroyed
    // without memory, as descriptor and upload code creates them before binding.
    void bufferLoop(VkBackend& vk, const std::atomic<bool>& stop, Counts& c)
    {
        VkDevice dev = vk.device();
        std::deque<VkBuffer> ring;
        std::mt19937 rng(0xB0FFu);
        while (!stop.load(std::memory_order_relaxed))
        {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.size = (1ull + rng() % 64) << 16;
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            VkBuffer b = VK_NULL_HANDLE;
            if (vkCreateBuffer(dev, &bci, nullptr, &b) != VK_SUCCESS)
            {
                break;
            }
            VkMemoryRequirements mr{};
            vkGetBufferMemoryRequirements(dev, b, &mr);
            c.buffers.fetch_add(1, std::memory_order_relaxed);
            ring.push_back(b);
            while (ring.size() > 256)
            {
                vkDestroyBuffer(dev, ring.front(), nullptr);
                ring.pop_front();
            }
        }
        for (VkBuffer b : ring)
        {
            vkDestroyBuffer(dev, b, nullptr);
        }
    }

    // Guest memory reaches the GPU as host-pointer imports bound to device-address buffers, made and freed on other
    // threads while images are allocated. Returns false when the device cannot import.
    bool importLoop(VkBackend& vk, const std::atomic<bool>& stop, std::atomic<uint64_t>& imports)
    {
        VkDevice dev = vk.device();
        if (!vk.vkGetMemoryHostPointerPropertiesEXT)
        {
            return false;
        }
        constexpr size_t kBytes = 16ull << 20;
        constexpr size_t kLive = 32;
        struct Import
        {
            void* host;
            VkBuffer buffer;
            VkDeviceMemory memory;
        };
        std::deque<Import> ring;
        auto drop = [&](Import& i) {
            vkDestroyBuffer(dev, i.buffer, nullptr);
            freeMemory(vk, i.memory);
            std::free(i.host);
        };
        const size_t align = std::max<size_t>(vk.hostPointerAlignment(), 4096);
        while (!stop.load(std::memory_order_relaxed))
        {
            Import i{std::aligned_alloc(align, kBytes), VK_NULL_HANDLE, VK_NULL_HANDLE};
            VkMemoryHostPointerPropertiesEXT hp{};
            hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
            vk.vkGetMemoryHostPointerPropertiesEXT(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, i.host,
                                                   &hp);
            VkExternalMemoryBufferCreateInfo ext{};
            ext.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
            ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bci.pNext = &ext;
            bci.size = kBytes;
            bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            if (vkCreateBuffer(dev, &bci, nullptr, &i.buffer) != VK_SUCCESS)
            {
                std::free(i.host);
                return false;
            }
            VkMemoryRequirements mr{};
            vkGetBufferMemoryRequirements(dev, i.buffer, &mr);
            const auto type = vk.findMemoryType(mr.memoryTypeBits & hp.memoryTypeBits, 0, 0);
            VkImportMemoryHostPointerInfoEXT imp{};
            imp.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
            imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
            imp.pHostPointer = i.host;
            VkMemoryAllocateFlagsInfo flags{};
            flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
            flags.pNext = &imp;
            flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.pNext = &flags;
            mai.allocationSize = kBytes;
            mai.memoryTypeIndex = type.value_or(0);
            const VkResult r = [&] {
                const auto lock = memoryLock(false);
                return type ? vk.allocateDeviceMemory(mai, &i.memory) : VK_ERROR_UNKNOWN;
            }();
            if (r != VK_SUCCESS ||
                vkBindBufferMemory(dev, i.buffer, i.memory, 0) != VK_SUCCESS)
            {
                vkDestroyBuffer(dev, i.buffer, nullptr);
                if (i.memory != VK_NULL_HANDLE)
                {
                    freeMemory(vk, i.memory);
                }
                std::free(i.host);
                return false;
            }
            VkBufferDeviceAddressInfo ai{};
            ai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
            ai.buffer = i.buffer;
            (void)vkGetBufferDeviceAddress(dev, &ai);
            imports.fetch_add(1);
            ring.push_back(i);
            while (ring.size() > kLive)
            {
                drop(ring.front());
                ring.pop_front();
            }
        }
        for (Import& i : ring)
        {
            drop(i);
        }
        return true;
    }
} // namespace

int main()
{
    ame::platform::installNativeTraps(nullptr, refuseFault, nullptr);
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
    const bool heavy = envNumber("AME_STRESS_HEAVY", 0) != 0;
    const uint64_t seconds = envNumber("AME_STRESS_SECONDS", heavy ? 30 : 20);
    const uint64_t threads = std::max<uint64_t>(1, envNumber("AME_STRESS_THREADS", heavy ? 10 : 8));
    const uint64_t live_per_thread = std::max<uint64_t>(1, envNumber("AME_STRESS_LIVE", heavy ? 80 : 24));
    const uint64_t cap_mib = envNumber("AME_STRESS_CAP_MIB", heavy ? 1ull << 20 : 0);
    vk->setDeviceBudgetCap(cap_mib << 20);
    // AME_STRESS_HOLD_MIB: host memory the process holds (written, so charged to its cgroup) for the whole run, to
    // bring a memory-capped scope near its limit as the title's load does.
    std::vector<uint8_t> held(envNumber("AME_STRESS_HOLD_MIB", 0) << 20, 1);
    // AME_STRESS_VMAS: that many extra mappings held (every other page of a reservation made accessible), to bring
    // the process near vm.max_map_count as guest memory views do.
    if (const uint64_t vmas = envNumber("AME_STRESS_VMAS", 0); vmas != 0)
    {
        const size_t page = 4096;
        auto* base = static_cast<uint8_t*>(
            ::mmap(nullptr, vmas * 2 * page, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0));
        uint64_t made = 0;
        for (uint64_t i = 0; base != MAP_FAILED && i < vmas; ++i, ++made)
        {
            if (::mprotect(base + (2 * i + 1) * page, page, PROT_READ) != 0)
            {
                break;
            }
        }
        std::printf("[INFO] holding about %llu extra mappings\n", static_cast<unsigned long long>(made * 2));
    }
    std::printf("[INFO] %s: %llu threads x %llu live images for %llu s, device-local cap %llu MiB, capture-replay "
                "addresses %d, pageable %d, ops %.*s\n",
                vk->deviceName().c_str(), static_cast<unsigned long long>(threads),
                static_cast<unsigned long long>(live_per_thread), static_cast<unsigned long long>(seconds),
                static_cast<unsigned long long>(cap_mib), vk->recordsImageAddresses() ? 1 : 0,
                vk->pageableDeviceLocalMemory() ? 1 : 0, static_cast<int>(g_ops.size()), g_ops.data());
    std::fflush(stdout);

    Counts counts;
    std::atomic<bool> stop{false};
    std::vector<std::thread> workers;
    std::atomic<uint64_t> imports{0};
    const uint64_t importers = envNumber("AME_STRESS_IMPORTERS", heavy ? 4 : 2);
    for (uint64_t t = 0; t < importers; ++t)
    {
        workers.emplace_back([&] {
            if (!importLoop(*vk, stop, imports))
            {
                std::printf("[INFO] host-pointer imports unavailable\n");
            }
        });
    }
    if (opOn("prio"))
    {
        workers.emplace_back([&] { priorityLoop(*vk, stop, counts); });
    }
    if (opOn("map"))
    {
        workers.emplace_back([&] { mapLoop(*vk, stop, counts); });
    }
    if (opOn("budget"))
    {
        workers.emplace_back([&] { budgetLoop(*vk, stop, counts); });
    }
    if (opOn("submit"))
    {
        workers.emplace_back([&] { submitLoop(*vk, stop, counts); });
    }
    if (opOn("record"))
    {
        workers.emplace_back([&] { recordLoop(*vk, stop, counts); });
    }
    if (opOn("shader"))
    {
        workers.emplace_back([&] { shaderLoop(*vk, stop, counts); });
    }
    if (opOn("buffer"))
    {
        workers.emplace_back([&] { bufferLoop(*vk, stop, counts); });
    }
    for (uint64_t t = 0; t < threads; ++t)
    {
        workers.emplace_back([&, t] {
            std::mt19937 rng(static_cast<uint32_t>(0x9E3779B9u * (t + 1)));
            std::deque<Live> ring;
            while (!stop.load(std::memory_order_relaxed))
            {
                Live l{};
                if (makeOne(*vk, rng, l, counts))
                {
                    ring.push_back(l);
                }
                while (ring.size() > live_per_thread)
                {
                    release(*vk, ring.front(), counts);
                    ring.pop_front();
                }
            }
            for (Live& l : ring)
            {
                release(*vk, l, counts);
            }
        });
    }
    const auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < std::chrono::seconds(seconds))
    {
        std::this_thread::sleep_for(std::chrono::seconds(1));
        std::printf("[INFO] %llu allocations (%llu to host memory, %.1f GiB), %llu failed, %llu live (peak %llu), "
                    "%llu imports, %llu priorities, %llu maps, %llu budgets, %llu submits, %llu records, %llu shaders, "
                    "%llu buffers; slowest image allocation "
                    "%.1f ms, priority change %.1f ms\n",
                    static_cast<unsigned long long>(counts.allocations.load()),
                    static_cast<unsigned long long>(counts.host.load()), counts.host_bytes.load() / 1073741824.0,
                    static_cast<unsigned long long>(counts.failures.load()),
                    static_cast<unsigned long long>(counts.live.load()),
                    static_cast<unsigned long long>(counts.peak_live.load()), static_cast<unsigned long long>(imports.load()),
                    static_cast<unsigned long long>(counts.priorities.load()),
                    static_cast<unsigned long long>(counts.maps.load()),
                    static_cast<unsigned long long>(counts.budgets.load()),
                    static_cast<unsigned long long>(counts.submits.load()),
                    static_cast<unsigned long long>(counts.records.load()),
                    static_cast<unsigned long long>(counts.shaders.load()),
                    static_cast<unsigned long long>(counts.buffers.load()),
                    counts.slowest_alloc_us.exchange(0) / 1000.0, counts.slowest_priority_us.exchange(0) / 1000.0);
        std::fflush(stdout);
    }
    stop = true;
    for (std::thread& w : workers)
    {
        w.join();
    }
    if (counts.allocations.load() == counts.failures.load())
    {
        std::fprintf(stderr, "[FAIL] no allocation succeeded\n");
        return 1;
    }
    std::printf("[PASS] %llu image allocations, %llu to host memory\n",
                static_cast<unsigned long long>(counts.allocations.load()),
                static_cast<unsigned long long>(counts.host.load()));
    return 0;
}
