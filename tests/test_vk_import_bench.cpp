// Cost of the two ways to make remapped 64 KiB guest pages GPU-visible, on the default device (AME_VK_DEVICE picks
// another): a host-pointer import per page (vkCreateBuffer + vkAllocateMemory, later vkFreeMemory), as guest ranges
// were imported before, against rebinding pages of a sparse buffer into one long-lived import of the backing
// (vkQueueBindSparse, waited for), one page per call and batched. Where sparse buffers cannot bind imported memory
// (NVIDIA) the rebinds go to device memory, for their cost alone. Also counts the process memory maps that live
// imports add. Prints the numbers; fails only when a Vulkan call fails. Skips (77) without a device, host-pointer
// import or a sparse binding queue.

#include "platform/host_vm.hpp"
#include "xbox/d3d12/vk_backend.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace
{
    constexpr int kSkip = 77;
    constexpr uint64_t kPage = 64 * 1024;
    constexpr uint64_t kBacking = 64ull << 20; // 1024 pages
    constexpr size_t kPages = kBacking / kPage;

    double nowUs()
    {
        return static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now().time_since_epoch())
                                       .count()) /
               1e3;
    }

    size_t mapCount()
    {
        std::ifstream maps("/proc/self/maps");
        size_t n = 0;
        for (std::string line; std::getline(maps, line);)
        {
            ++n;
        }
        return n;
    }

    int fail(const char* what)
    {
        std::fprintf(stderr, "[FAIL] %s\n", what);
        return 1;
    }
} // namespace

int main()
{
    using namespace ame;
    xbox::d3d12::VkConfig config{};
    if (const char* device = std::getenv("AME_VK_DEVICE"))
    {
        config.preferred_device = device;
    }
    std::string err;
    auto vk = xbox::d3d12::VkBackend::create(config, &err);
    if (!vk)
    {
        std::printf("[SKIP] no Vulkan device: %s\n", err.c_str());
        return kSkip;
    }
    if (!vk->vkGetMemoryHostPointerPropertiesEXT || vk->sparseQueue() == VK_NULL_HANDLE)
    {
        std::printf("[SKIP] %s: no host-pointer import or no sparse binding queue\n", vk->deviceName().c_str());
        return kSkip;
    }
    VkDevice dev = vk->device();

    // Backing like one of xmem's physical chunks: shared memory with a permanent host view.
    const platform::VmSectionHandle section = platform::vmSectionCreate(kBacking);
    auto* host = static_cast<uint8_t*>(platform::vmMapView(section, 0, kBacking, nullptr, platform::VmPlacement::anywhere,
                                                           platform::VmProt::read | platform::VmProt::write));
    if (!host)
    {
        return fail("mapping the backing");
    }
    std::memset(host, 0x5A, kBacking);
    bool owned_host = false;

    VkExternalMemoryBufferCreateInfo ext{};
    ext.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    ext.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    auto bufferInfo = [&](VkDeviceSize size, VkBufferCreateFlags flags) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.pNext = &ext;
        bci.flags = flags;
        bci.size = size;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        return bci;
    };
    VkMemoryHostPointerPropertiesEXT hpp{};
    hpp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    auto queryHost = [&] {
        return vk->vkGetMemoryHostPointerPropertiesEXT(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host,
                                                       &hpp) == VK_SUCCESS;
    };
    auto importHost = [&](void* at, VkDeviceSize size, uint32_t type_bits) -> VkDeviceMemory {
        const auto type = vk->findMemoryType(type_bits & hpp.memoryTypeBits, 0);
        if (!type)
        {
            return VK_NULL_HANDLE;
        }
        VkImportMemoryHostPointerInfoEXT info{};
        info.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
        info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        info.pHostPointer = at;
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.pNext = &info;
        mai.allocationSize = size;
        mai.memoryTypeIndex = *type;
        VkDeviceMemory m = VK_NULL_HANDLE;
        return vkAllocateMemory(dev, &mai, nullptr, &m) == VK_SUCCESS ? m : VK_NULL_HANDLE;
    };

    // amdgpu userptr refuses shared memory (RADV imports xmem's backing as udmabufs): measure on private memory.
    const char* backing_kind = "shared memory";
    VkDeviceMemory probe = queryHost() ? importHost(host, kPage, ~0u) : VK_NULL_HANDLE;
    if (probe == VK_NULL_HANDLE)
    {
        platform::vmUnmapView(host, kBacking);
        host = static_cast<uint8_t*>(std::aligned_alloc(kPage, kBacking));
        owned_host = true;
        backing_kind = "private memory";
        std::memset(host, 0x5A, kBacking);
        probe = queryHost() ? importHost(host, kPage, ~0u) : VK_NULL_HANDLE;
        if (probe == VK_NULL_HANDLE)
        {
            std::printf("[SKIP] %s refuses host-pointer imports\n", vk->deviceName().c_str());
            return kSkip;
        }
    }
    vkFreeMemory(dev, probe, nullptr);

    // Per-page imports: create every page's buffer and memory, then free them all (the old churn).
    constexpr size_t kChurnPages = 256;
    std::vector<VkBuffer> buffers(kChurnPages);
    std::vector<VkDeviceMemory> memories(kChurnPages);
    const size_t maps_before = mapCount();
    double t0 = nowUs();
    for (size_t i = 0; i < kChurnPages; ++i)
    {
        VkBufferCreateInfo bci = bufferInfo(kPage, 0);
        if (vkCreateBuffer(dev, &bci, nullptr, &buffers[i]) != VK_SUCCESS)
        {
            return fail("vkCreateBuffer (per-page import)");
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(dev, buffers[i], &req);
        memories[i] = importHost(host + i * kPage, kPage, req.memoryTypeBits);
        if (memories[i] == VK_NULL_HANDLE || vkBindBufferMemory(dev, buffers[i], memories[i], 0) != VK_SUCCESS)
        {
            return fail("per-page host-pointer import");
        }
    }
    const double t_alloc = nowUs() - t0;
    const size_t maps_live = mapCount();
    t0 = nowUs();
    for (size_t i = 0; i < kChurnPages; ++i)
    {
        vkDestroyBuffer(dev, buffers[i], nullptr);
        vkFreeMemory(dev, memories[i], nullptr);
    }
    const double t_free = nowUs() - t0;

    // One import of the whole backing and a sparse buffer over it, rebound page by page.
    VkBufferCreateInfo sbci =
        bufferInfo(kBacking, VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_ALIASED_BIT);
    VkBuffer sparse = VK_NULL_HANDLE;
    if (vkCreateBuffer(dev, &sbci, nullptr, &sparse) != VK_SUCCESS)
    {
        return fail("vkCreateBuffer (sparse)");
    }
    VkMemoryRequirements sreq{};
    vkGetBufferMemoryRequirements(dev, sparse, &sreq);
    // A whole-backing import like a slab (pins every page: the first one faults them in).
    t0 = nowUs();
    VkDeviceMemory slab = importHost(host, kBacking, ~0u);
    const double t_backing = nowUs() - t0;
    if (slab == VK_NULL_HANDLE)
    {
        return fail("64 MiB host-pointer import");
    }
    t0 = nowUs();
    vkFreeMemory(dev, slab, nullptr);
    const double t_backing_free = nowUs() - t0;
    VkDeviceMemory backing = importHost(host, kBacking, sreq.memoryTypeBits);
    const char* bound_kind = "the imported backing";
    if (backing == VK_NULL_HANDLE)
    {
        // NVIDIA: sparse buffers take only device-local types, never imported host memory. Bind device memory
        // instead, to show what a rebind costs there at all.
        std::printf("note: imported host memory (types 0x%X) cannot back sparse buffers (types 0x%X)\n",
                    hpp.memoryTypeBits, sreq.memoryTypeBits);
        bound_kind = "device-local memory";
        const auto type = vk->findMemoryType(sreq.memoryTypeBits, 0);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = kBacking;
        mai.memoryTypeIndex = type.value_or(0);
        if (!type || vkAllocateMemory(dev, &mai, nullptr, &backing) != VK_SUCCESS)
        {
            vkDestroyBuffer(dev, sparse, nullptr);
            return fail("device memory for the sparse buffer");
        }
    }
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    vkCreateFence(dev, &fci, nullptr, &fence);
    // Page p of the buffer shows backing page (p * 7 + round) % kPages: every round moves every page.
    auto bindPages = [&](size_t first, size_t count, size_t round) -> bool {
        std::vector<VkSparseMemoryBind> binds(count);
        for (size_t i = 0; i < count; ++i)
        {
            const size_t p = first + i;
            binds[i] = VkSparseMemoryBind{p * kPage, kPage, backing, ((p * 7 + round) % kPages) * kPage, 0};
        }
        VkSparseBufferMemoryBindInfo buf{sparse, static_cast<uint32_t>(count), binds.data()};
        VkBindSparseInfo bind{};
        bind.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
        bind.bufferBindCount = 1;
        bind.pBufferBinds = &buf;
        vkResetFences(dev, 1, &fence);
        return vkQueueBindSparse(vk->sparseQueue(), 1, &bind, fence) == VK_SUCCESS &&
               vkWaitForFences(dev, 1, &fence, VK_TRUE, 5'000'000'000ull) == VK_SUCCESS;
    };
    if (!bindPages(0, kPages, 0))
    {
        return fail("initial sparse bind");
    }
    struct Result
    {
        size_t batch;
        double us_per_call;
        double us_per_page;
    };
    std::vector<Result> results;
    size_t round = 1;
    for (size_t batch : {size_t{1}, size_t{16}, size_t{256}, kPages})
    {
        const size_t calls = std::min<size_t>(kPages / batch, 256);
        t0 = nowUs();
        for (size_t c = 0; c < calls; ++c)
        {
            if (!bindPages((c * batch) % kPages, batch, round))
            {
                return fail("sparse rebind");
            }
        }
        const double t = nowUs() - t0;
        results.push_back({batch, t / static_cast<double>(calls), t / static_cast<double>(calls * batch)});
        ++round;
    }
    vkDestroyFence(dev, fence, nullptr);
    vkDestroyBuffer(dev, sparse, nullptr);
    vkFreeMemory(dev, backing, nullptr);
    if (owned_host)
    {
        std::free(host);
    }
    else
    {
        platform::vmUnmapView(host, kBacking);
    }
    platform::vmSectionClose(section);

    std::printf("%s, 64 KiB pages of %s:\n", vk->deviceName().c_str(), backing_kind);
    std::printf("  per-page import: %.1f us (create buffer + vkAllocateMemory), free %.1f us; %zu live imports add %lld "
                "memory maps\n",
                t_alloc / kChurnPages, t_free / kChurnPages, kChurnPages,
                static_cast<long long>(maps_live) - static_cast<long long>(maps_before));
    std::printf("  one 64 MiB backing import: %.1f us, free %.1f us; sparse pages bound to %s\n", t_backing,
                t_backing_free, bound_kind);
    for (const Result& r : results)
    {
        std::printf("  sparse rebind, %4zu pages per vkQueueBindSparse (fence waited): %.1f us per call, %.2f us per "
                    "page\n",
                    r.batch, r.us_per_call, r.us_per_page);
    }
    std::printf("[PASS] import vs rebind micro-benchmark\n");
    return 0;
}
