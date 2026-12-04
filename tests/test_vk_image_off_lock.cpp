// VkImageCache images and views made without its lock (acquireOrPlan / createImage / bindImage / createView, as the
// bindless heaps make them), and objects destroyed by its memory thread:
//  1. An image built off the lock while another thread entered one for the same use: publishing returns that one
//     and discards the build; with none entered, the build itself.
//  2. The same view made twice off the lock: the second publish returns the first view.
//  3. A pinned image another thread drops while a view of it is made off the lock is not destroyed before unpin.
//  4. Slabs the memory thread allocates ahead are taken by the next image that finds no room.
//  5. Threads building, viewing and dropping the same images at once (the _vvl run traps on a destroyed or leaked
//     object).
// Runs on the default GPU, on AMD (AME_VK_DEVICE=AMD) and under validation; skips (77) without a usable device.

#include "check.hpp"
#include "common/config.hpp"
#include "xbox/d3d12/vk_backend.hpp"
#include "xbox/d3d12/vk_images.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace
{
    using namespace ame::xbox::d3d12;

    constexpr int kSkip = 77;
    // Slab-sized on every device (slabs take images up to 4 MiB on discrete GPUs).
    constexpr uint32_t kSide = 512;
    constexpr uint64_t kBytes = uint64_t{kSide} * kSide * 4;

    struct AlignedFree
    {
        void operator()(void* p) const noexcept { std::free(p); }
    };
    using Block = std::unique_ptr<uint8_t[], AlignedFree>;

    struct Guest
    {
        Block bytes{};
        uint64_t va{0};
    };

    Guest makeGuest()
    {
        Guest g{Block(static_cast<uint8_t*>(std::aligned_alloc(64 * 1024, kBytes)))};
        g.va = reinterpret_cast<uint64_t>(g.bytes.get());
        return g;
    }

    VkImageDesc descOf(const Guest& g)
    {
        VkImageDesc d{};
        d.va = g.va;
        d.type = VK_IMAGE_TYPE_2D;
        d.format = VK_FORMAT_R8G8B8A8_UNORM;
        d.width = kSide;
        d.height = kSide;
        d.texel_bytes = 4;
        return d;
    }

    std::optional<VkImageCache::ViewRequest> request(VkImageCache& images, VkGuestImage& img)
    {
        return images.viewRequestLocked(img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 0u, VkComponentMapping{},
                                        0u, 1u, 0u, 1u);
    }

    // What a bindless slot does: plans under the lock, builds the image and its view without it, publishes both
    // under it, then takes the view of the image the cache holds now (made here or by another thread).
    VkImageView acquireOffLock(VkImageCache& images, const VkImageDesc& d)
    {
        std::optional<VkImageCache::ImageBuild> build;
        VkGuestImage* img = nullptr;
        std::optional<VkImageCache::ViewRequest> req;
        VkImage image = VK_NULL_HANDLE;
        {
            std::lock_guard il(images.mutex());
            img = images.acquireOrPlan(d, ImageRole::sampled, build);
            if (!img && !build)
            {
                return VK_NULL_HANDLE;
            }
            req = request(images, img ? *img : *build->img);
            if (!req)
            {
                return VK_NULL_HANDLE;
            }
            if (img && req->view != VK_NULL_HANDLE)
            {
                return req->view;
            }
            image = img ? img->image : VK_NULL_HANDLE;
            if (build)
            {
                build->unlocked = true;
            }
            images.pin();
        }
        if (build)
        {
            images.createImage(*build);
            {
                std::lock_guard il(images.mutex());
                images.reserveMemoryLocked(*build);
            }
            images.bindImage(*build);
            image = build->failed ? VK_NULL_HANDLE : build->img->image;
        }
        const VkImageView made = image != VK_NULL_HANDLE ? images.createView(image, *req) : VK_NULL_HANDLE;
        std::lock_guard il(images.mutex());
        images.unpin();
        if (build)
        {
            if (made != VK_NULL_HANDLE)
            {
                build->img->views.emplace(req->key, made);
            }
            img = images.publishLocked(*build);
        }
        else if (made != VK_NULL_HANDLE)
        {
            images.publishViewLocked(*img, *req, made);
        }
        if (!img)
        {
            return VK_NULL_HANDLE;
        }
        return images.view(*img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 0u, VkComponentMapping{}, 0u, 1u,
                           0u, 1u);
    }

    // Builds an image for `d` up to publishing.
    bool buildOffLock(VkImageCache& images, const VkImageDesc& d, std::optional<VkImageCache::ImageBuild>& build)
    {
        {
            std::lock_guard il(images.mutex());
            REQUIRE(images.acquireOrPlan(d, ImageRole::sampled, build) == nullptr && build);
            build->unlocked = true;
        }
        images.createImage(*build);
        {
            std::lock_guard il(images.mutex());
            images.reserveMemoryLocked(*build);
        }
        images.bindImage(*build);
        REQUIRE(!build->failed);
        return true;
    }

    // 1. Publishing takes the image another thread entered for the same use meanwhile.
    bool publishRace(VkBackend& vk)
    {
        VkImageCache images(vk);
        Guest g = makeGuest();
        const VkImageDesc d = descOf(g);
        std::optional<VkImageCache::ImageBuild> build;
        REQUIRE(buildOffLock(images, d, build));
        const VkGuestImage* built = build->img.get();
        std::unique_lock il(images.mutex());
        VkGuestImage* winner = images.acquire(d, ImageRole::sampled);
        REQUIRE(winner && winner != built);
        CHECK(images.publishLocked(*build) == winner);
        CHECK(images.findById(d.va, winner->id) == winner);
        il.unlock();

        Guest h = makeGuest();
        std::optional<VkImageCache::ImageBuild> alone;
        REQUIRE(buildOffLock(images, descOf(h), alone));
        il.lock();
        const VkGuestImage* mine = alone->img.get();
        VkGuestImage* entered = images.publishLocked(*alone);
        CHECK(entered == mine);
        CHECK(entered && images.find(h.va, kSide, kSide) == entered);
        std::printf("[PASS] publishing an image built off the lock\n");
        return true;
    }

    // 2. The same view made twice off the lock: one stays.
    bool viewRace(VkBackend& vk)
    {
        VkImageCache images(vk);
        Guest g = makeGuest();
        std::unique_lock il(images.mutex());
        VkGuestImage* img = images.acquire(descOf(g), ImageRole::sampled);
        REQUIRE(img);
        const std::optional<VkImageCache::ViewRequest> req = request(images, *img);
        REQUIRE(req && req->view == VK_NULL_HANDLE);
        images.pin();
        il.unlock();
        const VkImageView a = images.createView(img->image, *req);
        const VkImageView b = images.createView(img->image, *req);
        il.lock();
        images.unpin();
        REQUIRE(a != VK_NULL_HANDLE && b != VK_NULL_HANDLE);
        CHECK(images.publishViewLocked(*img, *req, a) == a);
        CHECK(images.publishViewLocked(*img, *req, b) == a);
        CHECK(images.view(*img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_R8G8B8A8_UNORM, 0u, VkComponentMapping{}, 0u, 1u, 0u,
                          1u) == a);
        std::printf("[PASS] a view made twice off the lock\n");
        return true;
    }

    // 3. While pinned, an image another thread drops is retired but not destroyed.
    bool pinnedLifetime(VkBackend& vk)
    {
        VkImageCache images(vk);
        Guest g = makeGuest();
        Guest other = makeGuest();
        std::unique_lock il(images.mutex());
        VkGuestImage* img = images.acquire(descOf(g), ImageRole::sampled);
        REQUIRE(img);
        const uint64_t id = img->id;
        const VkImage image = img->image;
        const std::optional<VkImageCache::ViewRequest> req = request(images, *img);
        REQUIRE(req);
        images.pin();
        il.unlock();
        std::thread dropper([&] {
            {
                std::lock_guard l(images.mutex());
                images.forget(g.va, kBytes);
            }
            for (int i = 0; i < 3; ++i)
            {
                images.nextFrame();
            }
            // Reaps what it may: nothing while pinned.
            std::lock_guard l(images.mutex());
            images.acquire(descOf(other), ImageRole::sampled);
        });
        dropper.join();
        const VkImageView made = images.createView(image, *req);
        il.lock();
        CHECK(images.findById(g.va, id) == nullptr);
        REQUIRE(made != VK_NULL_HANDLE);
        CHECK(images.publishViewLocked(*img, *req, made) == made);
        images.unpin();
        il.unlock();
        for (int i = 0; i < 3; ++i)
        {
            images.nextFrame();
        }
        il.lock();
        images.acquire(descOf(g), ImageRole::sampled); // reaps the retired image and its view
        std::printf("[PASS] a pinned image outlives its retirement\n");
        return true;
    }

    // 4. A slab allocated ahead is taken by the image that finds the slabs full.
    bool slabAhead(VkBackend& vk)
    {
        VkImageCache images(vk);
        std::vector<Guest> guests;
        guests.push_back(makeGuest());
        {
            std::lock_guard il(images.mutex());
            REQUIRE(images.acquire(descOf(guests.back()), ImageRole::sampled));
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (images.readySlabCount() == 0 && std::chrono::steady_clock::now() < deadline)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        if (images.readySlabCount() == 0)
        {
            std::printf("[INFO] %s: no slab allocated ahead (budget tight or the image not in a slab)\n",
                        vk.deviceName().c_str());
            return true;
        }
        const size_t slabs = images.slabCount();
        for (int i = 0; i < 256 && images.slabCount() == slabs; ++i)
        {
            guests.push_back(makeGuest());
            std::lock_guard il(images.mutex());
            REQUIRE(images.acquire(descOf(guests.back()), ImageRole::sampled));
        }
        CHECK(images.slabCount() == slabs + 1);
        CHECK(images.readySlabCount() == 0);
        std::printf("[PASS] slab allocated ahead taken (%zu images)\n", guests.size());
        return true;
    }

    // 5. Threads building, viewing and dropping the same images at once.
    bool stress(VkBackend& vk)
    {
        VkImageCache images(vk);
        std::array<Guest, 6> g{makeGuest(), makeGuest(), makeGuest(), makeGuest(), makeGuest(), makeGuest()};
        constexpr int kThreads = 4;
        constexpr int kIterations = 150;
        std::array<int, kThreads> failures{};
        std::vector<std::thread> threads;
        for (int t = 0; t < kThreads; ++t)
        {
            threads.emplace_back([&, t] {
                for (int i = 0; i < kIterations; ++i)
                {
                    const Guest& guest = g[static_cast<size_t>(i * 7 + t * 3) % g.size()];
                    if (t == 0 && i % 5 == 4)
                    {
                        {
                            std::lock_guard l(images.mutex());
                            images.forget(guest.va, kBytes);
                        }
                        images.nextFrame();
                        continue;
                    }
                    if (acquireOffLock(images, descOf(guest)) == VK_NULL_HANDLE)
                    {
                        ++failures[static_cast<size_t>(t)];
                    }
                }
            });
        }
        for (std::thread& th : threads)
        {
            th.join();
        }
        for (int f : failures)
        {
            CHECK(f == 0);
        }
        std::printf("[PASS] %d threads building, viewing and dropping images\n", kThreads);
        return true;
    }
} // namespace

int main()
{
    // Zero-copy UMA images are not built: the staged ones are under test.
    ame::ConfigOverride settings;
    settings->vk.zero_copy_images = false;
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
    for (bool (*run)(VkBackend&) : {publishRace, viewRace, pinnedLifetime, slabAhead, stress})
    {
        run(*vk);
        vk->waitIdle();
    }
    if (g_failures != 0)
    {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] vk_image_off_lock (%s)\n", vk->deviceName().c_str());
    return 0;
}
