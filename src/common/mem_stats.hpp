#pragma once

// Process-wide memory accounting by category; AME_MEM_STATS=<seconds> logs samples.

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace ame::mem_stats
{
    enum class Category : uint8_t
    {
        guest_private,    // committed private memory (NtAllocateVirtualMemory and every MemorySpace commit)
        guest_views,      // mapped section views (MemorySpace::mapShared)
        xmem_physical,    // XMemAllocatePhysicalPages pages
        xmem_default,     // XMemAllocDefault blocks
        vk_imports,       // guest ranges imported as Vulkan buffers (host pointer, dma-buf or sparse)
        vk_sparse_pages,  // per-page imports behind sparse buffers
        vk_retired,       // imports and pages waiting for the GPU before they are destroyed
        vk_images,        // shadow images (device memory)
        vk_arenas,        // descriptor-buffer arenas
        vk_compiles,      // driver shader compiles in progress (estimated host heap)
        vk_shaders,       // live shader objects (their SPIR-V sizes; the driver keeps more host memory)
        host_private,     // resident private host memory of the whole process (sampled by the launcher)
        count,
    };

    struct Counter
    {
        std::atomic<int64_t> bytes{0};
        std::atomic<int64_t> objects{0};
        std::atomic<int64_t> peak_bytes{0};
        std::atomic<int64_t> created{0}; // objects added since the last logSummary (churn)
    };

    Counter& get(Category c) noexcept;
    const char* name(Category c) noexcept;

    inline void add(Category c, int64_t bytes, int64_t objects = 1) noexcept
    {
        Counter& k = get(c);
        const int64_t now = k.bytes.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        k.objects.fetch_add(objects, std::memory_order_relaxed);
        if (objects > 0)
        {
            k.created.fetch_add(objects, std::memory_order_relaxed);
        }
        int64_t peak = k.peak_bytes.load(std::memory_order_relaxed);
        while (now > peak && !k.peak_bytes.compare_exchange_weak(peak, now, std::memory_order_relaxed))
        {
        }
    }
    inline void sub(Category c, int64_t bytes, int64_t objects = 1) noexcept
    {
        add(c, -bytes, -objects);
    }
    // For sampled figures: replaces the byte count.
    inline void set(Category c, int64_t bytes) noexcept
    {
        Counter& k = get(c);
        add(c, bytes - k.bytes.load(std::memory_order_relaxed), 0);
    }

    // Upper bound for a category, in bytes (0 = none). The launcher sets the guest ones from the console profile.
    void setBound(Category c, int64_t bytes) noexcept;
    // Logs an error for each category over its bound (once per category until it drops below again); returns
    // how many are over.
    size_t checkBounds() noexcept;
    // One log line with every non-empty category.
    void logSummary(const char* prefix) noexcept;
} // namespace ame::mem_stats
