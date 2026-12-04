// RangeAllocator, the suballocator of VkImageCache's memory blocks:
//  1. Best fit, alignment, coalescing of freed neighbours, refused double and out-of-block frees.
//  2. Random allocations and frees checked against a byte map: no two live ranges overlap, the free byte count and
//     the free gaps match, and freeing everything leaves one gap.
//  3. A texture-streaming simulation (BC textures with mip chains, 32-2048 texels a side, a working set churned at
//     random) over block sizes of 16-128 MiB: driver allocations and frees per image and the block bytes held per
//     live byte. Prints the table the block size was chosen from; fails only on an allocator error.

#include "check.hpp"
#include "common/range_allocator.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

namespace
{
    using ame::RangeAllocator;

    bool basics()
    {
        RangeAllocator a(1024);
        CHECK(a.allocate(0, 1) == std::nullopt);
        CHECK(a.allocate(2048, 1) == std::nullopt);
        const auto x = a.allocate(100, 64);
        const auto y = a.allocate(100, 64);
        const auto z = a.allocate(100, 64);
        REQUIRE(x && y && z);
        CHECK(*x == 0 && *y == 128 && *z == 256); // aligned, in order
        CHECK(a.live() == 3 && a.freeBytes() == 1024 - 300);
        CHECK(a.free(*y, 100));
        CHECK(!a.free(*y, 100)); // twice
        CHECK(!a.free(1000, 100)); // past the end
        CHECK(!a.free(*x + 50, 100)); // overlaps a free gap
        // Best fit: y's range merged with the alignment gaps around it into [100, 256), the smaller gap.
        const auto w = a.allocate(28, 1);
        REQUIRE(w);
        CHECK(*w == 100);
        // 120 bytes go into the rest of it, [128, 256), not the tail [356, 1024).
        const auto v = a.allocate(120, 8);
        REQUIRE(v);
        CHECK(*v == 128);
        CHECK(a.free(*x, 100) && a.free(*w, 28) && a.free(*v, 120) && a.free(*z, 100));
        CHECK(a.empty() && a.freeBytes() == 1024);
        CHECK(a.freeRanges().size() == 1 && a.largestFree() == 1024); // merged back
        std::printf("[PASS] best fit, alignment, coalescing\n");
        return true;
    }

    void randomized()
    {
        constexpr uint64_t kSize = 1u << 20;
        RangeAllocator a(kSize);
        std::vector<uint8_t> used(kSize, 0);
        struct Live
        {
            uint64_t offset, size;
        };
        std::vector<Live> live;
        std::mt19937_64 rng(7);
        bool ok = true;
        for (int step = 0; step < 20000 && ok; ++step)
        {
            if (live.empty() || rng() % 100 < 55)
            {
                const uint64_t size = 1 + rng() % 8192;
                const uint64_t align = uint64_t{1} << (rng() % 13);
                if (const auto off = a.allocate(size, align))
                {
                    ok &= *off % align == 0 && *off + size <= kSize;
                    for (uint64_t i = *off; i < *off + size && ok; ++i)
                    {
                        ok &= used[i] == 0;
                        used[i] = 1;
                    }
                    live.push_back({*off, size});
                }
            }
            else
            {
                const size_t i = rng() % live.size();
                ok &= a.free(live[i].offset, live[i].size);
                std::fill_n(used.begin() + static_cast<ptrdiff_t>(live[i].offset), live[i].size, uint8_t{0});
                live[i] = live.back();
                live.pop_back();
            }
            if (step % 1000 == 0)
            {
                uint64_t free_bytes = 0;
                for (uint8_t u : used)
                {
                    free_bytes += u == 0;
                }
                ok &= free_bytes == a.freeBytes() && a.live() == live.size();
                uint64_t prev_end = 0;
                bool first = true;
                for (const ame::Interval& r : a.freeRanges())
                {
                    ok &= r.start < r.end && (first || r.start > prev_end); // never touching
                    for (uint64_t i = r.start; i < r.end && ok; ++i)
                    {
                        ok &= used[i] == 0;
                    }
                    prev_end = r.end;
                    first = false;
                }
            }
        }
        CHECK(ok);
        for (const Live& l : live)
        {
            CHECK(a.free(l.offset, l.size));
        }
        CHECK(a.empty() && a.freeRanges().size() == 1 && a.freeBytes() == kSize);
        std::printf("[PASS] 20000 random allocations and frees against a byte map\n");
    }

    // VkImageCache's policy in small: blocks per bucket (images up to 64 KiB apart from larger ones), the first
    // two a bucket opens a quarter and half the block size, empty blocks kept up to 128 MiB in all, images over the
    // largest suballocated size dedicated.
    struct Sim
    {
        uint64_t block_bytes;
        uint64_t max_image;
        uint64_t allocs{0};
        uint64_t frees{0};
        uint64_t live_bytes{0};
        uint64_t held_bytes{0};
        uint64_t peak_held{0};
        double waste_sum{0.0};
        uint64_t waste_samples{0};
        struct Block
        {
            std::unique_ptr<RangeAllocator> ranges;
            int bucket;
        };
        std::vector<Block> blocks;

        struct Image
        {
            uint64_t size;
            int block{-1}; // index, -1 dedicated
            uint64_t offset{0};
        };

        void place(Image& img)
        {
            const uint64_t align = img.size >= (64u << 10) ? (64u << 10) : 4096u;
            live_bytes += img.size;
            if (img.size > max_image)
            {
                ++allocs;
                held_bytes += img.size;
                return;
            }
            const int bucket = img.size <= (64u << 10) ? 0 : 1;
            int in_bucket = 0;
            for (size_t i = 0; i < blocks.size(); ++i)
            {
                if (!blocks[i].ranges || blocks[i].bucket != bucket)
                {
                    continue;
                }
                ++in_bucket;
                if (const auto off = blocks[i].ranges->allocate(img.size, align))
                {
                    img.block = static_cast<int>(i);
                    img.offset = *off;
                    return;
                }
            }
            const uint64_t size = std::max(in_bucket == 0   ? block_bytes / 4
                                           : in_bucket == 1 ? block_bytes / 2
                                                            : block_bytes,
                                           img.size);
            ++allocs;
            held_bytes += size;
            Block b{std::make_unique<RangeAllocator>(size), bucket};
            img.offset = *b.ranges->allocate(img.size, align);
            auto slot = std::find_if(blocks.begin(), blocks.end(), [](const Block& x) { return !x.ranges; });
            if (slot == blocks.end())
            {
                blocks.push_back(std::move(b));
                img.block = static_cast<int>(blocks.size() - 1);
            }
            else
            {
                *slot = std::move(b);
                img.block = static_cast<int>(slot - blocks.begin());
            }
        }

        bool release(const Image& img)
        {
            live_bytes -= img.size;
            if (img.block < 0)
            {
                ++frees;
                held_bytes -= img.size;
                return true;
            }
            Block& b = blocks[static_cast<size_t>(img.block)];
            if (!b.ranges->free(img.offset, img.size))
            {
                return false;
            }
            if (b.ranges->empty())
            {
                uint64_t empty = 0;
                for (const Block& o : blocks)
                {
                    empty += o.ranges && o.ranges->empty() && &o != &b ? o.ranges->size() : 0;
                }
                if (empty + b.ranges->size() > (128ull << 20))
                {
                    ++frees;
                    held_bytes -= b.ranges->size();
                    b.ranges.reset();
                }
            }
            return true;
        }

        void sample()
        {
            peak_held = std::max(peak_held, held_bytes);
            if (live_bytes != 0)
            {
                waste_sum += static_cast<double>(held_bytes) / static_cast<double>(live_bytes);
                ++waste_samples;
            }
        }
    };

    // A BC texture with its mip chain: sides 32-2048 (smaller ones more often), square or 2:1, 4 or 8 bits a texel.
    uint64_t textureBytes(std::mt19937_64& rng)
    {
        static constexpr std::array<uint32_t, 7> kWeights{10, 15, 20, 20, 17, 12, 6}; // 32 .. 2048
        uint32_t pick = static_cast<uint32_t>(rng() % 100);
        uint32_t level = 0;
        while (pick >= kWeights[level])
        {
            pick -= kWeights[level];
            ++level;
        }
        const uint64_t side = uint64_t{32} << level;
        const uint64_t texels = side * (rng() % 3 == 0 ? side / 2 : side);
        const uint64_t bytes = (rng() % 2 ? texels : texels / 2) * 4 / 3;
        return std::max<uint64_t>(bytes, 4096u);
    }

    void simulate()
    {
        constexpr uint64_t kWorkingSet = 3ull << 30; // device-local image bytes the title keeps, about
        constexpr int kChurn = 200000;               // images replaced (streaming and eviction)
        std::printf("[INFO] texture streaming, 3 GiB working set, %d images replaced:\n", kChurn);
        std::printf("[INFO]   block MiB  max image MiB  driver allocs/1k images  frees/1k  held/live mean  peak "
                    "held MiB\n");
        for (const auto& [block_mib, image_mib] : std::array<std::pair<uint64_t, uint64_t>, 6>{
                 {{16, 4}, {16, 16}, {32, 16}, {64, 16}, {128, 16}, {128, 32}}})
        {
            Sim sim{.block_bytes = block_mib << 20, .max_image = image_mib << 20, .blocks = {}};
            std::mt19937_64 rng(11);
            std::vector<Sim::Image> images;
            while (sim.live_bytes < kWorkingSet)
            {
                images.push_back({textureBytes(rng)});
                sim.place(images.back());
            }
            const uint64_t created_before = images.size();
            bool ok = true;
            for (int i = 0; i < kChurn && ok; ++i)
            {
                const size_t victim = rng() % images.size();
                ok &= sim.release(images[victim]);
                images[victim] = {textureBytes(rng)};
                sim.place(images[victim]);
                // The working set drifts by a quarter either way, as the title streams in and out.
                while (sim.live_bytes > kWorkingSet + kWorkingSet / 4)
                {
                    const size_t j = rng() % images.size();
                    ok &= sim.release(images[j]);
                    images[j] = images.back();
                    images.pop_back();
                }
                if (sim.live_bytes < kWorkingSet - kWorkingSet / 4)
                {
                    images.push_back({textureBytes(rng)});
                    sim.place(images.back());
                }
                if (i % 100 == 0)
                {
                    sim.sample();
                }
            }
            CHECK(ok);
            const double per_k = 1000.0 / static_cast<double>(created_before + kChurn);
            std::printf("[INFO]   %9llu  %13llu  %23.1f  %8.1f  %14.3f  %13.0f\n",
                        static_cast<unsigned long long>(block_mib), static_cast<unsigned long long>(image_mib),
                        static_cast<double>(sim.allocs) * per_k, static_cast<double>(sim.frees) * per_k,
                        sim.waste_sum / static_cast<double>(std::max<uint64_t>(sim.waste_samples, 1)),
                        static_cast<double>(sim.peak_held) / (1 << 20));
        }
        std::printf("[PASS] streaming simulation\n");
    }
} // namespace

int main()
{
    basics();
    randomized();
    simulate();
    return g_failures == 0 ? 0 : 1;
}
