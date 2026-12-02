#include "common/mem_stats.hpp"

#include "common/log.hpp"

#include <array>
#include <cinttypes>
#include <cstdio>
#include <string>

namespace ame::mem_stats
{
    namespace
    {
        constexpr size_t kCount = static_cast<size_t>(Category::count);

        struct Registry
        {
            std::array<Counter, kCount> counters{};
            std::array<std::atomic<int64_t>, kCount> bounds{};
            std::array<std::atomic<bool>, kCount> over{};
        };

        Registry& reg() noexcept
        {
            static Registry r{};
            return r;
        }

        constexpr std::array<const char*, kCount> kNames = {
            "guest_private", "guest_views", "xmem_physical", "xmem_default", "vk_imports",
            "vk_sparse_pages", "vk_retired", "vk_images", "vk_arenas", "vk_compiles", "vk_shaders",
            "host_private",
        };

        double mib(int64_t bytes) noexcept
        {
            return static_cast<double>(bytes) / (1024.0 * 1024.0);
        }
    } // namespace

    Counter& get(Category c) noexcept
    {
        return reg().counters[static_cast<size_t>(c)];
    }

    const char* name(Category c) noexcept
    {
        return kNames[static_cast<size_t>(c)];
    }

    void setBound(Category c, int64_t bytes) noexcept
    {
        reg().bounds[static_cast<size_t>(c)].store(bytes, std::memory_order_relaxed);
    }

    size_t checkBounds() noexcept
    {
        size_t over = 0;
        for (size_t i = 0; i < kCount; ++i)
        {
            const int64_t bound = reg().bounds[i].load(std::memory_order_relaxed);
            const int64_t bytes = reg().counters[i].bytes.load(std::memory_order_relaxed);
            const bool exceeded = bound > 0 && bytes > bound;
            over += exceeded ? 1 : 0;
            if (reg().over[i].exchange(exceeded) != exceeded && exceeded)
            {
                AME_LOG_ERROR("mem", "%s holds %.1f MiB (%" PRId64 " objects), over its %.1f MiB bound", kNames[i],
                              mib(bytes), reg().counters[i].objects.load(std::memory_order_relaxed), mib(bound));
            }
        }
        return over;
    }

    void logSummary(const char* prefix) noexcept
    {
        std::string line;
        for (size_t i = 0; i < kCount; ++i)
        {
            Counter& k = reg().counters[i];
            const int64_t bytes = k.bytes.load(std::memory_order_relaxed);
            const int64_t objects = k.objects.load(std::memory_order_relaxed);
            const int64_t created = k.created.exchange(0, std::memory_order_relaxed);
            if (bytes == 0 && objects == 0)
            {
                continue;
            }
            char buf[160];
            std::snprintf(buf, sizeof(buf), " %s=%.1fMiB/%" PRId64 "(peak %.1f, +%" PRId64 ")", kNames[i], mib(bytes),
                          objects, mib(k.peak_bytes.load(std::memory_order_relaxed)), created);
            line += buf;
        }
        AME_LOG_INFO("mem", "%s%s", prefix, line.c_str());
    }
} // namespace ame::mem_stats
